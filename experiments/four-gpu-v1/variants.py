"""Single-factor, worker-local adapters for the exact accepted MVP source.

Use one context per independent worker process; concurrent threads/nested contexts
on the same upstream module are unsupported. No weights or torch APIs are patched.
"""
import ast
from contextlib import contextmanager, redirect_stdout
import difflib
import hashlib
import io
from pathlib import Path

UPSTREAM_SHA256 = '1145fbbdd3eea6f78c636d98db62292cb0be681f5a70ec7ad59810fdac1af5fc'
VARIANT_IDS = ('baseline', 'marginal_coverage', 'half_crop', 'mean_head')
HALF_WIDTH = 644
HALF_HEIGHT = 364
_ACTIVE = '__four_gpu_v1_active_variant__'
_MAX_LINE = 'attention_weights = attention_weights.max(dim=1)[0]'
_MEAN_LINE = 'attention_weights = attention_weights.mean(dim=1)'

DESCRIPTIONS = {
    'baseline': 'Unmodified accepted MVP inference and aggregation.',
    'marginal_coverage': 'Keep the first original ranked crop; choose the second original crop for maximum newly covered top-attention positions, then original total coverage and stable original order. With zero new coverage retain the original second crop.',
    'half_crop': 'Rank 644x364 crops for narrower context/fewer distractors. Keep the original 2x crop resize and coordinate conversion; do not increase magnification.',
    'mean_head': 'Replace only across-head attention-weight max with mean after the original softmax; keep all candidate geometry, ranking, inference and aggregation unchanged.',
}


def covered_position_indices(region, positions):
    """Inclusive coverage of actual integer crop bounds, using position identity."""
    left, top, right, bottom = region
    return {i for i, (x, y) in enumerate(positions)
            if left <= x <= right and top <= y <= bottom}


def choose_marginal_second(ranked_regions, positions):
    """Pure selection among the complete original stable-ranked unique pool.

    Original coverage metadata is retained, including upstream's float-boundary
    coverage calculation. Only new coverage uses the actual returned crop bounds.
    Inputs and candidate dictionaries are not mutated.
    """
    original = list(ranked_regions[:2])
    if len(original) < 2:
        return original
    first_covered = covered_position_indices(original[0]['region'], positions)

    def score(candidate):
        new = covered_position_indices(candidate['region'], positions) - first_covered
        return len(new), candidate['coverage']

    second = max(ranked_regions[1:], key=score)  # Stable on equal tuple scores.
    if score(second)[0] == 0:
        return original
    return [original[0], second]


def _checked_source(upstream):
    path = Path(upstream.__file__).resolve()
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != UPSTREAM_SHA256:
        raise ValueError('Upstream source differs from accepted fixed SHA256')
    return path, data.decode('utf-8')


def mean_head_source(source):
    """Extract just one hash-checked function and make the one-line replacement."""
    if hashlib.sha256(source.encode('utf-8')).hexdigest() != UPSTREAM_SHA256:
        raise ValueError('Mean-head patch requires the exact accepted source')
    nodes = [n for n in ast.parse(source).body
             if isinstance(n, ast.FunctionDef) and n.name == 'get_top_attention_regions']
    if len(nodes) != 1:
        raise ValueError('Expected exactly one attention-region function')
    node = nodes[0]
    function = ast.get_source_segment(source, node)
    if function.count(_MAX_LINE) != 1:
        raise ValueError('Expected exactly one across-head max expression')
    return function.replace(_MAX_LINE, _MEAN_LINE, 1), node.lineno


def mean_head_diff(source):
    """Reviewable full-file diff; exactly the head-reduction line is changed."""
    mean_head_source(source)  # Check the source and replacement before diffing.
    changed = source.replace(_MAX_LINE, _MEAN_LINE, 1)
    return ''.join(difflib.unified_diff(
        source.splitlines(keepends=True), changed.splitlines(keepends=True),
        fromfile='accepted-upstream/mvp_sspro_qwen3vl.py',
        tofile='mean-head-adapter/mvp_sspro_qwen3vl.py'))


@contextmanager
def variant_context(upstream, variant_id):
    """Temporarily adapt only this worker's upstream module; restore on any exit.

    Caller keeps process_single_image(..., max_inferences=2,
    consistency_threshold=14), model configuration, prompt, and aggregation fixed.
    Returned metadata is JSON-safe and contains no examples or model outputs.
    """
    if variant_id not in VARIANT_IDS:
        raise ValueError('Unknown fixed variant ID')
    if hasattr(upstream, _ACTIVE):
        raise RuntimeError('Nested/concurrent variants on one module are prohibited')
    path, source = _checked_source(upstream)
    rank = upstream.rank_regions_by_coverage
    attention = upstream.get_top_attention_regions
    metadata = dict(variant_id=variant_id, description=DESCRIPTIONS[variant_id],
                    upstream_sha256=UPSTREAM_SHA256, changed_symbol=None,
                    weights_changed=False, additional_fixed_generate_passes=0,
                    actual_generate_call_count='Measure at runtime; unique crop count may differ within the unchanged maximum of two crops.',
                    aggregation='unchanged upstream process_single_image',
                    max_crop_inferences=2, original_crop_resize_factor=2,
                    visual_token_absence_fallback='unchanged upstream behavior')
    replacement = None
    if variant_id == 'marginal_coverage':
        def marginal_rank(positions, width, height, max_regions=10,
                          subimage_width=1288, subimage_height=728):
            if max_regions not in (1, 2):
                raise ValueError('Fixed marginal variant supports at most two crops')
            if len(positions) == 0 or max_regions == 1:
                return rank(positions, width, height, max_regions,
                            subimage_width, subimage_height)
            # Reuse every original geometry/coverage calculation. This expands
            # only a small CPU candidate pool, not model inference or crop count.
            with redirect_stdout(io.StringIO()):
                pool = rank(positions, width, height, len(positions),
                            subimage_width, subimage_height)
            selected = choose_marginal_second(pool, positions)
            print('Marginal coverage: original candidates=' + str(len(pool))
                  + ', selected crops=' + str(len(selected)))
            return selected
        metadata['changed_symbol'] = 'rank_regions_by_coverage'
        metadata['new_coverage_definition'] = 'Inclusive actual integer crop bounds; top-position identities; total-coverage tie uses original metadata.'
        replacement = marginal_rank
    elif variant_id == 'half_crop':
        def half_rank(positions, width, height, max_regions=10,
                      subimage_width=1288, subimage_height=728):
            # get_top_attention_regions passes its 1288/728 defaults explicitly;
            # override those arguments here, not merely this wrapper's defaults.
            return rank(positions, width, height, max_regions, HALF_WIDTH, HALF_HEIGHT)
        metadata.update(changed_symbol='rank_regions_by_coverage',
                        ranked_crop_width=HALF_WIDTH, ranked_crop_height=HALF_HEIGHT)
        replacement = half_rank
    elif variant_id == 'mean_head':
        function_source, lineno = mean_head_source(source)
        namespace = {}
        # Compile only this function definition. Its global namespace remains the
        # worker's original module; no imports or rest of upstream are re-executed.
        exec(compile('\n' * (lineno - 1) + function_source + '\n',
                     str(path) + '::<mean_head>', 'exec'), upstream.__dict__, namespace)
        replacement = namespace['get_top_attention_regions']
        metadata.update(changed_symbol='get_top_attention_regions',
                        reduction_before='max(dim=1)[0]', reduction_after='mean(dim=1)',
                        function_source_sha256=hashlib.sha256(function_source.encode()).hexdigest(),
                        patch_sha256=hashlib.sha256(mean_head_diff(source).encode()).hexdigest())
    setattr(upstream, _ACTIVE, variant_id)
    try:
        if metadata['changed_symbol']:
            setattr(upstream, metadata['changed_symbol'], replacement)
        yield metadata
    finally:
        upstream.rank_regions_by_coverage = rank
        upstream.get_top_attention_regions = attention
        delattr(upstream, _ACTIVE)
