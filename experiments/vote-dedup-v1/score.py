#!/usr/bin/env python3
"""Separate, fail-closed scoring of one frozen vote-dedup split.

No model imports or method changes. Original labels are opened only after the
prediction journal's hash, count, identities and candidate membership pass.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

WORK = Path(__file__).resolve().parent
ROOT = Path('/tmp/mvp-repro-20261021')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _point(value, label):
    _require(isinstance(value, (list, tuple)) and len(value) == 2 and all(_number(v) for v in value), label + ': invalid point')
    return tuple(value)


def exact_one_sided_p(gains, losses):
    """P[Binomial(gains + losses, 1/2) >= gains]; zero discordance is 1."""
    _require(all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (gains, losses)), 'Invalid discordant counts')
    n = gains + losses
    return sum(math.comb(n, k) for k in range(gains, n + 1)) / (1 << n)


def validate_records(rows, predictions):
    """Label-free structural validation, also used before opening raw labels."""
    _require(isinstance(rows, list) and rows, 'Selection must be a nonempty list')
    _require(isinstance(predictions, list), 'Predictions must be a list')
    _require(len(predictions) == len(rows), 'Prediction count differs from selection')
    expected_ids = []
    for row in rows:
        _require(isinstance(row, dict), 'Invalid selection row')
        index = row.get('source_index')
        _require(isinstance(index, int) and not isinstance(index, bool) and index >= 0, 'Invalid selection source_index')
        _require(row.get('id') == 'v2-' + str(index), 'Selection ID/source_index mismatch')
        _require(isinstance(row.get('instruction'), str) and isinstance(row.get('source_filename'), str) and row['source_filename'], row['id'] + ': missing source identity')
        expected_ids.append(row['id'])
    _require(len(set(expected_ids)) == len(expected_ids), 'Duplicate selection IDs')
    _require(all(isinstance(p, dict) for p in predictions), 'Invalid prediction row')
    prediction_ids = [p.get('id') for p in predictions]
    _require(prediction_ids == expected_ids, 'Prediction IDs/order differ from selection')
    _require(len(set(prediction_ids)) == len(prediction_ids), 'Duplicate prediction IDs')
    for p in predictions:
        identity = p['id']
        baseline, variant = p.get('baseline'), p.get('variant')
        _require(isinstance(baseline, dict) and isinstance(variant, dict), identity + ': missing predictions')
        candidates = baseline.get('all_predictions')
        _require(isinstance(candidates, list) and candidates and all(isinstance(c, dict) for c in candidates), identity + ': missing original candidates')
        candidate_points = [_point(c.get('point'), identity + '/candidate') for c in candidates]
        for name in ('full_image_prediction', 'final_prediction'):
            _require(isinstance(baseline.get(name), dict), identity + ': missing ' + name)
            point = _point(baseline[name].get('point'), identity + '/' + name)
            _require(point in candidate_points, identity + ': ' + name + ' is not an original candidate')
        chosen = _point(variant.get('point'), identity + '/variant')
        _require(chosen in candidate_points, identity + ': variant point is not an original full/crop point')
        started = p.get('baseline_call_started_at')
        finished = p.get('prediction_finished_at')
        _require(_number(started) and _number(finished), identity + ': missing/nonfinite prediction timestamps')
        _require(started <= finished, identity + ': prediction timestamps are reversed')


def _inclusive_hit(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def score_records(rows, predictions, label_by_id):
    """Return (metrics, selected_labels) using only the supplied selected IDs.

    label_by_id maps v2-ID to an original ScreenSpot-v2 row with img_filename,
    instruction and pixel-xywh bbox. No unselected label is inspected.
    """
    validate_records(rows, predictions)
    _require(isinstance(label_by_id, dict), 'Labels must be an ID mapping')
    labels = []
    baseline_hits = variant_hits = full_hits = gains = losses = gains_full = losses_full = 0
    full_adoptions = switched_to_full = crop_recoveries = 0
    for row, prediction in zip(rows, predictions):
        identity = row['id']
        _require(identity in label_by_id, identity + ': selected label missing')
        source = label_by_id[identity]
        _require(isinstance(source, dict), identity + ': invalid source record')
        _require(source.get('instruction') == row['instruction'], identity + ': instruction identity mismatch')
        _require(source.get('img_filename') == row['source_filename'], identity + ': source filename identity mismatch')
        if 'source_index' in source:
            _require(source['source_index'] == row['source_index'], identity + ': label source_index mismatch')
        if 'id' in source:
            _require(source['id'] == identity, identity + ': label ID mismatch')
        xywh = source.get('bbox')
        _require(isinstance(xywh, (list, tuple)) and len(xywh) == 4 and all(_number(v) for v in xywh), identity + ': invalid source bbox')
        x, y, width, height = xywh
        _require(width > 0 and height > 0, identity + ': nonpositive source bbox size')
        box = [x, y, x + width, y + height]
        _require(all(_number(v) for v in box), identity + ': nonfinite source bbox boundary')
        baseline = prediction['baseline']
        bp = tuple(baseline['final_prediction']['point'])
        vp = tuple(prediction['variant']['point'])
        fp = tuple(baseline['full_image_prediction']['point'])
        bh, vh, fh = (_inclusive_hit(p, box) for p in (bp, vp, fp))
        baseline_hits += bh
        variant_hits += vh
        full_hits += fh
        gains += vh and not bh
        losses += bh and not vh
        gains_full += vh and not fh
        losses_full += fh and not vh
        full_adoptions += vp == fp
        switched_to_full += vp == fp and bp != fp
        crop_recoveries += vh and not fh
        labels.append(dict(id=identity, source_index=row['source_index'], source_filename=row['source_filename'], bbox_xyxy=box, baseline_hit=bh, variant_hit=vh, full_hit=fh))
    n = len(rows)
    metrics = dict(
        total=n, baseline_hits=baseline_hits, variant_hits=variant_hits, full_hits=full_hits,
        baseline_accuracy=baseline_hits / n, variant_accuracy=variant_hits / n, full_accuracy=full_hits / n,
        gains=gains, losses=losses, net_gain=gains - losses,
        gains_vs_full=gains_full, losses_vs_full=losses_full, net_gain_vs_full=gains_full - losses_full,
        exact_one_sided_p=exact_one_sided_p(gains, losses),
        exact_one_sided_p_vs_full=exact_one_sided_p(gains_full, losses_full),
        full_point_adoption_count=full_adoptions,
        changed_from_baseline_to_full_count=switched_to_full,
        crop_recoveries_when_full_wrong=crop_recoveries,
        full_coverage=True, infrastructure_exceptions=0, errors=[],
        reasons=dict(Counter(p['variant'].get('reason', 'unspecified') for p in predictions)),
        metric_definitions={
            'gains/losses': 'Variant correctness versus original baseline correctness.',
            'gains_vs_full/losses_vs_full': 'Variant correctness versus original full-image correctness.',
            'full_point_adoption_count': 'Number of variant outputs equal to the original full-image point, including unchanged baseline outputs.',
            'changed_from_baseline_to_full_count': 'Number of variant outputs equal to the full-image point when the baseline point was different.',
            'crop_recoveries_when_full_wrong': 'Variant correct and full-image wrong; candidate membership ensures the successful point is an original crop point.',
        },
    )
    return metrics, labels


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _load_selected_labels(root, selected_ids, expected_annotation_sha256):
    """Match the original pool's desktop-then-web, first-unique-pair order."""
    selected = set(selected_ids)
    labels, hashes, seen = {}, {}, set()
    expected_names = {'screenspot_desktop_v2.json', 'screenspot_web_v2.json'}
    _require(isinstance(expected_annotation_sha256, dict) and set(expected_annotation_sha256) == expected_names, 'Incomplete original annotation hash contract')
    verified_bytes = {}
    # Validate both byte streams before parsing either stream or extracting GT.
    for platform in ('desktop', 'web'):
        name = 'screenspot_' + platform + '_v2.json'
        path = root / 'development/screenspot-v2-v1/download' / name
        data = path.read_bytes()
        hashes[name] = _sha_bytes(data)
        _require(hashes[name] == expected_annotation_sha256[name], 'Original annotation SHA256 mismatch: ' + name)
        verified_bytes[name] = data
    index = 0
    for platform in ('desktop', 'web'):
        name = 'screenspot_' + platform + '_v2.json'
        rows = json.loads(verified_bytes[name])
        _require(isinstance(rows, list), 'Invalid original annotation list: ' + name)
        for source in rows:
            key = (source['img_filename'], source['instruction'])
            if key in seen:
                continue
            seen.add(key)
            identity = 'v2-' + str(index)
            if identity in selected:
                labels[identity] = dict(source, source_index=index, id=identity)
            index += 1
    _require(set(labels) == selected, 'Selected IDs missing from original annotations')
    return labels, hashes


def _write_new(path, value):
    import os
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def run_score(split, work=WORK, root=ROOT, *, runtime_guard=True):
    _require(split in ('screen', 'sealed'), 'Unknown split')
    work, root = Path(work), Path(root)
    verified_preregistration = None
    original_source_hashes = None
    if runtime_guard:
        import runtime
        verified_preregistration = runtime.verify_frozen()
        original_source_hashes = runtime.verify_sources()
    preregistration_bytes = (work / 'preregistration.json').read_bytes()
    preregistration = json.loads(preregistration_bytes)
    preregistration_hash = _sha_bytes(preregistration_bytes)
    if runtime_guard:
        _require(preregistration == verified_preregistration, 'Scorer workspace differs from verified preregistration')
    data_contract_bytes = (work / 'data_source_contract.json').read_bytes()
    _require(preregistration.get('implementation_sha256', {}).get('data_source_contract.json') == _sha_bytes(data_contract_bytes), 'Data source contract is not bound by preregistration')
    data_contract = json.loads(data_contract_bytes)
    _require(isinstance(data_contract, dict) and isinstance(data_contract.get('annotation_sha256'), dict), 'Missing original annotation hash contract')
    if runtime_guard:
        _require(preregistration.get('development_dataset_revision') == data_contract.get('revision'), 'Development dataset revision differs from preregistration')
    metrics_path = work / (split + '_metrics.json')
    labels_path = work / (split + '_labels_and_scores.json')
    _require(not metrics_path.exists() and not labels_path.exists(), 'Split scoring output already exists; refusing to overwrite')
    selection_bytes = (work / 'selection.json').read_bytes()
    selection = json.loads(selection_bytes)
    _require(isinstance(selection, dict) and split in selection, 'Selected split missing')
    rows = selection[split]
    frozen_bytes = (work / (split + '_predictions_frozen.json')).read_bytes()
    frozen = json.loads(frozen_bytes)
    prediction_bytes = (work / (split + '_predictions.jsonl')).read_bytes()
    prediction_hash = _sha_bytes(prediction_bytes)
    _require(isinstance(frozen, dict) and frozen.get('sha256') == prediction_hash, 'Frozen prediction SHA256 mismatch')
    _require(frozen.get('preregistration_sha256') == preregistration_hash, 'Prediction freeze/preregistration hash mismatch')
    _require(isinstance(frozen.get('count'), int) and not isinstance(frozen['count'], bool), 'Invalid frozen count')
    _require(_number(frozen.get('timestamp')), 'Invalid freeze timestamp')
    started_at = time.time()
    _require(frozen['timestamp'] <= started_at, 'Freeze timestamp is in the future')
    predictions = [json.loads(line) for line in prediction_bytes.splitlines() if line.strip()]
    _require(len(predictions) == frozen['count'], 'Frozen prediction count mismatch')
    validate_records(rows, predictions)
    _require(all(p['prediction_finished_at'] <= frozen['timestamp'] for p in predictions), 'Prediction timestamp follows freeze')
    # The first label access occurs only after every preceding verification.
    labels, label_hashes = _load_selected_labels(root, [r['id'] for r in rows], data_contract['annotation_sha256'])
    metrics, selected_scores = score_records(rows, predictions, labels)
    metrics.update(split=split, prediction_sha256=prediction_hash, prediction_frozen_at=frozen['timestamp'], preregistration_sha256=preregistration_hash, original_source_sha256=original_source_hashes, runtime_guard_verified=runtime_guard, scoring_started_at=started_at, timestamp=time.time(), source_sha256=dict(label_hashes, **{'data_source_contract.json': _sha_bytes(data_contract_bytes), 'selection.json': _sha_bytes(selection_bytes), split + '_predictions_frozen.json': _sha_bytes(frozen_bytes), 'score.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
    _write_new(labels_path, selected_scores)
    _write_new(metrics_path, metrics)
    # Aggregate metrics only; never emit selected or unselected label contents.
    print(json.dumps(metrics, ensure_ascii=False, allow_nan=False))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('screen', 'sealed'))
    run_score(parser.parse_args().split)
