"""Synthetic-only tests; import no real model, torch, image, or dataset."""
import ast
from contextlib import nullcontext, redirect_stdout
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock

import variants


def source_path():
    root = Path(__file__).resolve().parents[2]
    local = root / 'code-tracking/experiments/baseline-v1/upstream/mvp_sspro_qwen3vl.py'
    return local if local.is_file() else root / 'repo/mvp_sspro_qwen3vl.py'


def synthetic_upstream():
    """Load only three plain function definitions, with lightweight fake globals."""
    path = source_path()
    source = path.read_text()
    module = ModuleType('synthetic_upstream')
    module.__file__ = str(path)
    module.np = SimpleNamespace(array=lambda x: x, ceil=math.ceil, sqrt=math.sqrt)
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in {
                'rank_regions_by_coverage', 'get_default_subimage_regions', 'get_top_attention_regions'}:
            exec(compile('\n' * (node.lineno-1) + ast.get_source_segment(source, node),
                         str(path), 'exec'), module.__dict__)
    return module


def region(bounds, coverage):
    return dict(region=bounds, coverage=coverage, center=(0, 0))


class PureSelectionTests(unittest.TestCase):
    def test_preserve_first_and_pick_complementary_second(self):
        pool = [region((0, 0, 10, 10), 3), region((0, 0, 11, 10), 3),
                region((9, 0, 30, 10), 3)]
        points = [(1, 1), (2, 2), (9, 3), (21, 1), (22, 2)]
        before = copy.deepcopy((pool, points))
        chosen = variants.choose_marginal_second(pool, points)
        self.assertIs(chosen[0], pool[0]); self.assertIs(chosen[1], pool[2])
        self.assertEqual(chosen[1]['coverage'], 3)  # New coverage is only 2.
        self.assertEqual((pool, points), before)

    def test_tie_uses_total_coverage_then_stable_original_order(self):
        first = region((0, 0, 10, 10), 3)
        low = region((20, 0, 30, 10), 1)
        higher = region((10, 0, 20, 10), 2)
        tied = region((10, 0, 21, 10), 2)
        points = [(10, 1), (20, 1)]
        chosen = variants.choose_marginal_second([first, low, higher, tied], points)
        self.assertIs(chosen[1], higher)

    def test_no_new_coverage_keeps_exact_original_second(self):
        pool = [region((0, 0, 30, 10), 5), region((0, 0, 10, 10), 1),
                region((10, 0, 30, 10), 99)]
        chosen = variants.choose_marginal_second(pool, [(1, 1), (20, 1)])
        self.assertIs(chosen[1], pool[1])
        self.assertEqual(variants.choose_marginal_second([], []), [])
        self.assertEqual(variants.choose_marginal_second(pool[:1], []), pool[:1])

    def test_inclusive_integer_bounds_and_duplicate_position_identities(self):
        self.assertEqual(variants.covered_position_indices((0, 0, 10, 10),
                         [(0, 0), (10, 10), (10, 10), (10.1, 10)]), {0, 1, 2})


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.upstream = synthetic_upstream()
        self.original_rank = self.upstream.rank_regions_by_coverage
        self.original_attention = self.upstream.get_top_attention_regions

    def test_baseline_changes_no_function_and_restores_marker(self):
        with variants.variant_context(self.upstream, 'baseline') as metadata:
            self.assertIs(self.upstream.rank_regions_by_coverage, self.original_rank)
            self.assertIs(self.upstream.get_top_attention_regions, self.original_attention)
            self.assertIsNone(metadata['changed_symbol'])
            self.assertFalse(metadata['weights_changed'])
        self.assertFalse(hasattr(self.upstream, variants._ACTIVE))

    def test_every_variant_metadata_is_json_serializable(self):
        for variant in variants.VARIANT_IDS:
            with self.subTest(variant=variant), variants.variant_context(self.upstream, variant) as metadata:
                self.assertEqual(json.loads(json.dumps(metadata, allow_nan=False)), metadata)

    def test_unknown_and_wrong_source_fail_before_patch(self):
        with self.assertRaises(ValueError):
            with variants.variant_context(self.upstream, 'tuned'): pass
        with tempfile.TemporaryDirectory() as d:
            altered = Path(d) / 'upstream.py'; altered.write_text('# unrelated source\n')
            self.upstream.__file__ = str(altered)
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                with variants.variant_context(self.upstream, 'half_crop'): pass
        self.assertIs(self.upstream.rank_regions_by_coverage, self.original_rank)

    def test_half_forces_dimensions_even_when_caller_passes_old_defaults(self):
        points = [(1000, 1000), (2000, 1000)]
        with redirect_stdout(io.StringIO()):
            expected = self.original_rank(points, 4000, 3000, 2, 644, 364)
            with variants.variant_context(self.upstream, 'half_crop') as metadata:
                actual = self.upstream.rank_regions_by_coverage(points, 4000, 3000, 2, 1288, 728)
                self.assertIs(self.upstream.get_top_attention_regions, self.original_attention)
        self.assertEqual(actual, expected)
        self.assertEqual(metadata['original_crop_resize_factor'], 2)
        self.assertIn('narrower context', metadata['description'])
        self.assertIs(self.upstream.rank_regions_by_coverage, self.original_rank)

    def test_half_leaves_empty_attention_default_fallback_unchanged(self):
        expected = self.original_rank([], 4000, 3000, 2)
        with variants.variant_context(self.upstream, 'half_crop'):
            self.assertEqual(self.upstream.rank_regions_by_coverage([], 4000, 3000, 2), expected)

    def test_marginal_uses_original_pool_and_changes_only_second_crop(self):
        points = [(1000, 1000), (1010, 1000), (1020, 1000), (3000, 1000)]
        with redirect_stdout(io.StringIO()):
            baseline = self.original_rank(points, 5000, 2500, 2)
            pool = self.original_rank(points, 5000, 2500, len(points))
            with variants.variant_context(self.upstream, 'marginal_coverage'):
                actual = self.upstream.rank_regions_by_coverage(points, 5000, 2500, 2)
                one = self.upstream.rank_regions_by_coverage(points, 5000, 2500, 1)
                self.assertIs(self.upstream.get_top_attention_regions, self.original_attention)
                with self.assertRaises(ValueError):
                    self.upstream.rank_regions_by_coverage(points, 5000, 2500, 3)
        self.assertEqual(actual[0], baseline[0])
        self.assertEqual(actual[1], pool[-1])
        self.assertNotEqual(actual[1], baseline[1])
        self.assertEqual(one, baseline[:1])
        self.assertEqual(len(actual), 2)

    def test_all_adapters_restore_after_exception_and_reject_nesting(self):
        for variant in variants.VARIANT_IDS:
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(RuntimeError, 'synthetic interruption'):
                    with variants.variant_context(self.upstream, variant):
                        with self.assertRaisesRegex(RuntimeError, 'Nested'):
                            with variants.variant_context(self.upstream, 'baseline'): pass
                        raise RuntimeError('synthetic interruption')
                self.assertIs(self.upstream.rank_regions_by_coverage, self.original_rank)
                self.assertIs(self.upstream.get_top_attention_regions, self.original_attention)
                self.assertFalse(hasattr(self.upstream, variants._ACTIVE))

    def test_mean_head_diff_contains_exactly_one_changed_code_line(self):
        source = source_path().read_text()
        changed, _ = variants.mean_head_source(source)
        original_node = next(n for n in ast.parse(source).body
                             if isinstance(n, ast.FunctionDef) and n.name == 'get_top_attention_regions')
        original = ast.get_source_segment(source, original_node)
        self.assertEqual(changed.replace(variants._MEAN_LINE, variants._MAX_LINE), original)
        diff = variants.mean_head_diff(source)
        removed = [line for line in diff.splitlines() if line.startswith('-') and not line.startswith('---')]
        added = [line for line in diff.splitlines() if line.startswith('+') and not line.startswith('+++')]
        self.assertEqual(len(removed), 1); self.assertEqual(len(added), 1)
        self.assertIn(variants._MAX_LINE, removed[0]); self.assertIn(variants._MEAN_LINE, added[0])

    def test_mean_head_calls_mean_after_softmax_without_patching_global_torch(self):
        class Scores:
            def __truediv__(self, value): return self
            def squeeze(self, axis): return self
        class Inputs(dict):
            def to(self, device): return self
        class Processor:
            image_processor = SimpleNamespace(patch_size=16, merge_size=2, min_pixels=1, max_pixels=100000)
            def apply_chat_template(self, *args, **kwargs): return 'synthetic prompt'
            def __call__(self, **kwargs):
                return Inputs(input_ids=[SimpleNamespace(eq=lambda token: token)])
        weights = SimpleNamespace(mean=Mock(return_value=object()), max=Mock(side_effect=AssertionError('max reduction used')))
        global_max = object()
        self.upstream.torch = SimpleNamespace(no_grad=nullcontext, matmul=lambda q,k: Scores(),
                                             where=lambda mask: ([],), max=global_max)
        softmax = Mock(return_value=weights)
        self.upstream.nn = SimpleNamespace(functional=SimpleNamespace(softmax=softmax))
        self.upstream.math = math
        self.upstream.smart_resize = lambda height, width, **kwargs: (height, width)
        self.upstream.process_vision_info = lambda messages: ([], None)
        self.upstream.SYSTEM_PROMPT = 'height {height} width {width}'
        query = SimpleNamespace(shape=(1, 2, 1, 2))
        key = SimpleNamespace(transpose=lambda *args: object())
        model = SimpleNamespace(generate=Mock(), get_captured_states=lambda: dict(query_states=query, key_states=key))
        image = SimpleNamespace(size=(1000, 1000), resize=lambda size: object())
        before = hashlib.sha256(source_path().read_bytes()).hexdigest()
        with variants.variant_context(self.upstream, 'mean_head') as metadata:
            result = self.upstream.get_top_attention_regions(image, 'synthetic', Processor(), model, 'synthetic', max_regions=2)
            self.assertIs(self.upstream.rank_regions_by_coverage, self.original_rank)
            self.assertIs(self.upstream.torch.max, global_max)
        self.assertEqual(len(result[0]), 2)
        weights.mean.assert_called_once_with(dim=1); weights.max.assert_not_called()
        model.generate.assert_called_once(); softmax.assert_called_once()
        self.assertEqual(metadata['additional_fixed_generate_passes'], 0)
        self.assertEqual(before, hashlib.sha256(source_path().read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
