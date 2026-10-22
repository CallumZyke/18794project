"""One fixed correlation-aware vote; no model calls, labels, or tuned parameters."""
import math
import re

IOU_THRESHOLD = 0.5


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = x * y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def parseable(text):
    # Detect the original parser's success; do not change coordinates or parsing semantics.
    try:
        matches = re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", text)
        point = tuple(map(int, matches[0]))
        return all(math.isfinite(v) for v in point)
    except (ValueError, IndexError, TypeError, OverflowError):
        return False


def coverage(candidate):
    value = candidate.get('coverage', 0)
    return 0 if isinstance(value, str) else value


def select(baseline):
    original = baseline['final_prediction']['point']
    candidates = baseline['all_predictions']
    groups = baseline['groups']
    full = baseline['full_image_prediction']
    if not groups or not parseable(full['output']):
        return {'point': original, 'reason': 'original_fallback'}
    stage_index = {p['stage']: i for i, p in enumerate(candidates)}
    if len(stage_index) != len(candidates) or 'full_image' not in stage_index:
        raise ValueError('Expected unique candidate stages and one full image candidate')
    full_index = stage_index['full_image']
    parent = list(range(len(candidates)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    crops = [i for i in range(len(candidates)) if i != full_index]
    for pos, i in enumerate(crops):
        for j in crops[pos + 1:]:
            if iou(candidates[i]['region'], candidates[j]['region']) >= IOU_THRESHOLD:
                parent[root(j)] = root(i)
    votes = [len({root(stage_index[p['stage']]) for p in group}) for group in groups]
    top = [i for i, score in enumerate(votes) if score == max(votes)]
    full_groups = [i for i in top if any(p['stage'] == 'full_image' for p in groups[i])]
    if len(top) > 1 and full_groups:
        point, reason = full['point'], 'tied_independent_votes_full'
        selected_group = full_groups[0]
    else:
        # Python max preserves original order on equal coverage, as upstream does.
        selected_group = max(top, key=lambda i: sum(coverage(p) for p in groups[i]) / len(groups[i]))
        point = max(groups[selected_group], key=coverage)['point']
        reason = 'independent_votes_then_original_coverage'
    return {'point': point, 'reason': reason, 'group_votes': votes,
            'selected_group': selected_group,
            'crop_components': len({root(i) for i in crops})}
