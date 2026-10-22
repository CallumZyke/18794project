"""Batch-only scoring after complete frozen predictions for the allowed phase.

Dev scores all four frozen variants together. Sealed scores only the baseline
and the single winner authorized by the hash-bound selection decision.
"""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import time

WORK = Path(__file__).resolve().parent
ROOT = Path('/tmp/mvp-repro-20261021')
VARIANTS = ('baseline', 'marginal_coverage', 'half_crop', 'mean_head')
CANDIDATE_KEYS = {'point', 'output', 'region', 'coverage', 'stage'}
RESULT_KEYS = {'all_predictions', 'groups', 'full_image_prediction', 'final_prediction'}


def require(condition, message):
    if not condition: raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def point(value):
    require(isinstance(value, list) and len(value) == 2 and all(finite_number(x) for x in value), 'Invalid candidate point')
    return tuple(value)


def validate_predictions(rows, predictions):
    require(isinstance(rows, list) and rows and isinstance(predictions, list), 'Nonempty selection and predictions required')
    expected = [row['id'] for row in rows]
    require(len(expected) == len(set(expected)), 'Duplicate selected IDs')
    require([p['id'] for p in predictions] == expected, 'Prediction IDs/count/order differ from selection')
    for row, prediction in zip(rows, predictions):
        index = row['source_index']
        require(isinstance(index, int) and not isinstance(index, bool) and index >= 0 and row['id'] == 'v2-' + str(index), 'Invalid source ID/index')
        require(isinstance(row['instruction'], str) and isinstance(row['source_filename'], str), 'Missing original source identity')
        start, finish = prediction.get('started_at'), prediction.get('finished_at')
        require(finite_number(start) and finite_number(finish) and start <= finish, 'Missing/nonfinite/reversed prediction timestamps')
        calls = prediction.get('calls_cumulative')
        require(isinstance(calls,int) and not isinstance(calls,bool) and calls >= 0, 'Missing/invalid cumulative model-call count')
        result = prediction.get('result')
        require(isinstance(result, dict) and set(result) == RESULT_KEYS, 'Prediction result must use the explicit candidate whitelist')
        candidates = result['all_predictions']
        require(isinstance(candidates, list) and candidates, 'Missing original candidates')
        for candidate in candidates + [result['full_image_prediction'], result['final_prediction']] + [c for group in result['groups'] for c in group]:
            require(isinstance(candidate, dict) and set(candidate) == CANDIDATE_KEYS, 'Unexpected candidate fields')
            point(candidate['point'])
            require(isinstance(candidate['output'], str) and isinstance(candidate['stage'], str), 'Invalid candidate text/stage')
        candidate_points = [point(c['point']) for c in candidates]
        require(point(result['full_image_prediction']['point']) in candidate_points and point(result['final_prediction']['point']) in candidate_points, 'Full/final point is not an original candidate')
        require(all(c in candidates for group in result['groups'] for c in group), 'Group contains a nonoriginal candidate')


def exact_one_sided_p(gains, losses):
    require(all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in (gains, losses)), 'Invalid paired counts')
    n = gains + losses
    return sum(math.comb(n, k) for k in range(gains, n + 1)) / (1 << n)


def score_records(rows, predictions, label_by_id, baseline_predictions=None):
    """Pure function returning (aggregate_metrics, selected_audit_labels).

    Common baseline and full-only controls come from baseline_predictions. With
    no baseline_predictions supplied, the predictions themselves are controls.
    Labels are original pixel-xywh rows. Unselected labels are never inspected.
    """
    baseline_predictions = predictions if baseline_predictions is None else baseline_predictions
    validate_predictions(rows, predictions); validate_predictions(rows, baseline_predictions)
    totals = Counter(); labels = []
    for row, prediction, baseline_prediction in zip(rows, predictions, baseline_predictions):
        identity = row['id']; source = label_by_id[identity]
        require(source.get('instruction') == row['instruction'] and source.get('img_filename') == row['source_filename'], 'Original annotation identity mismatch')
        if 'source_index' in source: require(source['source_index'] == row['source_index'], 'Original annotation index mismatch')
        xywh = source.get('bbox')
        require(isinstance(xywh, list) and len(xywh) == 4 and all(finite_number(v) for v in xywh), 'Invalid original bbox')
        x, y, width, height = xywh
        require(width > 0 and height > 0, 'Nonpositive original bbox size')
        box = [x, y, x+width, y+height]
        require(all(finite_number(v) for v in box), 'Invalid bbox boundary')
        def hit(p): return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
        current = prediction['result']; base = baseline_prediction['result']
        bp, vp, fp = (base['final_prediction']['point'], current['final_prediction']['point'], base['full_image_prediction']['point'])
        own_fp = current['full_image_prediction']['point']
        bh, vh, fh, own_fh = map(hit, (bp, vp, fp, own_fp))
        oracle = any(hit(c['point']) for c in current['all_predictions'])
        base_oracle = any(hit(c['point']) for c in base['all_predictions'])
        observations = dict(baseline_hits=bh, variant_hits=vh, full_hits=fh, variant_full_hits=own_fh,
            gains=vh and not bh, losses=bh and not vh, gains_vs_full=vh and not fh, losses_vs_full=fh and not vh,
            full_point_adoption_count=vp == fp, changed_from_baseline_to_full_count=vp == fp and bp != fp,
            own_full_point_adoption_count=vp == own_fp, full_point_difference_count=own_fp != fp,
            crop_recoveries_when_full_wrong=vh and not fh and not own_fh, own_crop_recoveries_when_own_full_wrong=vh and not own_fh,
            common_full_error_recoveries=vh and not fh,
            candidate_oracle_hits=oracle, baseline_candidate_oracle_hits=base_oracle,
            candidate_oracle_gains=oracle and not base_oracle, candidate_oracle_losses=base_oracle and not oracle)
        totals.update({k: int(v) for k,v in observations.items()})
        labels.append(dict(id=identity,source_index=row['source_index'],source_filename=row['source_filename'],bbox_xyxy=box,baseline_hit=bh,variant_hit=vh,full_hit=fh,variant_full_hit=own_fh,candidate_oracle_hit=oracle,baseline_candidate_oracle_hit=base_oracle))
    metrics = dict(totals); n = len(rows)
    metrics.update(total=n, baseline_accuracy=totals['baseline_hits']/n, variant_accuracy=totals['variant_hits']/n,
        full_accuracy=totals['full_hits']/n, candidate_oracle_accuracy=totals['candidate_oracle_hits']/n,
        net_gain=totals['gains']-totals['losses'], net_gain_vs_full=totals['gains_vs_full']-totals['losses_vs_full'],
        candidate_oracle_net_gain=totals['candidate_oracle_gains']-totals['candidate_oracle_losses'],
        exact_one_sided_p=exact_one_sided_p(totals['gains'],totals['losses']),
        exact_one_sided_p_vs_full=exact_one_sided_p(totals['gains_vs_full'],totals['losses_vs_full']),
        full_coverage=True, infrastructure_exceptions=0, errors=[],
        comparison_control='Same-phase baseline final and baseline full-image predictions; never a variant-dependent full control.',
        metric_definitions={
            'full_point_adoption_count':'Variant final point equals the common baseline full-image point.',
            'full_point_difference_count':'Variant own full-image point differs from the baseline full-image point.',
            'crop_recoveries_when_full_wrong':'Variant correct while both the common baseline full-image control and this variant own full prediction are wrong; a full-output change alone cannot satisfy the crop-rescue gate.',
            'candidate_oracle_hits':'At least one original candidate of this variant is inside the target; descriptive oracle, never a chosen prediction.',
        })
    return metrics, labels


def load_selected_labels(root, selected_ids, expected_hashes):
    names = ('screenspot_desktop_v2.json','screenspot_web_v2.json')
    require(isinstance(expected_hashes, dict) and set(expected_hashes) == set(names), 'Missing exact annotation hash contract')
    verified = {}; actual = {}
    for name in names:
        payload = (Path(root)/'development/screenspot-v2-v1/download'/name).read_bytes()
        actual[name] = digest(payload)
        require(actual[name] == expected_hashes[name], 'Original annotation hash mismatch: '+name)
        verified[name] = payload
    selected = set(selected_ids); labels = {}; seen = set(); index = 0
    for name in names:
        for row in json.loads(verified[name]):
            pair = (row['img_filename'],row['instruction'])
            if pair in seen: continue
            seen.add(pair); identity = 'v2-'+str(index)
            if identity in selected:
                # No bbox field from an unselected row is accessed here.
                labels[identity] = dict(img_filename=row['img_filename'],instruction=row['instruction'],bbox=row['bbox'],source_index=index)
            index += 1
    require(set(labels) == selected, 'Some selected IDs are absent from original annotations')
    return labels, actual


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def score_frozen_batch(work, phase, variants, *, root=ROOT, runtime_guard=True):
    """Verify all required artifacts, then score and persist one aggregate batch.

    Freeze schema: sha256, count, timestamp, prereg_sha256. A sealed decision
    must bind prereg_sha256 and dev_batch_metrics_sha256. No CLI bypass exists.
    Per-shard timestamps/counters need not be globally monotonic after merging.
    """
    work, root = Path(work), Path(root)
    require(phase in ('dev','sealed'), 'Unknown scoring phase')
    require(isinstance(variants,(list,tuple)) and len(set(variants)) == len(variants), 'Duplicate/invalid variants')
    require(set(variants) <= set(VARIANTS), 'Unknown variant')
    verified_prereg = None; source_hashes = None
    if runtime_guard:
        import runtime
        verified_prereg = runtime.verify_frozen(); source_hashes = runtime.verify_sources()
    prereg_bytes = (work/'preregistration.json').read_bytes(); prereg = json.loads(prereg_bytes); prereg_sha = digest(prereg_bytes)
    if runtime_guard: require(prereg == verified_prereg, 'Verified runtime and batch workspace disagree')
    decision_sha = None
    if phase == 'dev':
        require(set(variants) == set(VARIANTS) and len(variants) == 4, 'Dev requires all four variants in one batch')
    else:
        decision_bytes = (work/'selection_decision.json').read_bytes(); decision = json.loads(decision_bytes)
        winner = decision.get('selected_variant')
        require(winner in VARIANTS[1:] and set(variants) == {'baseline',winner} and len(variants) == 2, 'Sealed is restricted to baseline and the single selected winner')
        require(decision.get('dev_gate_passed') is True and decision.get('prereg_sha256') == prereg_sha, 'Sealed scoring is not authorized by the frozen dev decision')
        require(decision.get('dev_batch_metrics_sha256') == digest((work/'dev_batch_metrics.json').read_bytes()), 'Dev decision metrics hash mismatch')
        decision_sha = digest(decision_bytes)
    metric_path = work/(phase+'_batch_metrics.json'); label_path = work/(phase+'_labels_and_scores.json')
    require(not metric_path.exists() and not label_path.exists(), 'Batch scoring outputs already exist; refusing overwrite')
    selection_bytes = (work/'selection.json').read_bytes(); selection = json.loads(selection_bytes)
    require(prereg.get('implementation_sha256',{}).get('selection.json') == digest(selection_bytes), 'Selection is not bound by preregistration')
    selected_rows = selection[phase]
    require(len(selected_rows) == (192 if phase == 'dev' else 253), 'Unexpected phase selection size')
    data_bytes = (work/'data_source_contract.json').read_bytes()
    require(prereg.get('implementation_sha256',{}).get('data_source_contract.json') == digest(data_bytes), 'Data source contract is not bound by preregistration')
    data_contract = json.loads(data_bytes)
    require(prereg.get('development_dataset_revision') == data_contract.get('revision'), 'Development data revision mismatch')
    predictions = {}; artifact_hashes = {}; timestamps = {}
    # No label access occurs until every allowed variant is fully validated.
    for variant in variants:
        prefix = variant+'_'+phase+'_predictions'
        raw_bytes = (work/(prefix+'.jsonl')).read_bytes(); freeze_bytes = (work/(prefix+'_frozen.json')).read_bytes(); freeze = json.loads(freeze_bytes)
        require(freeze.get('sha256') == digest(raw_bytes) and freeze.get('prereg_sha256') == prereg_sha, 'Prediction freeze hash/preregistration mismatch: '+variant)
        require(isinstance(freeze.get('count'),int) and not isinstance(freeze['count'],bool) and freeze['count'] == len(selected_rows), 'Prediction freeze count mismatch: '+variant)
        require(finite_number(freeze.get('timestamp')) and freeze['timestamp'] <= time.time(), 'Invalid prediction freeze timestamp: '+variant)
        records = [json.loads(line) for line in raw_bytes.splitlines() if line.strip()]
        validate_predictions(selected_rows,records)
        require(all(p['finished_at'] <= freeze['timestamp'] for p in records), 'Prediction completed after freeze: '+variant)
        if 'frozen_at_unix' in prereg:
            require(all(prereg['frozen_at_unix'] <= p['started_at'] for p in records), 'Prediction precedes preregistration: '+variant)
        predictions[variant] = records
        artifact_hashes[variant] = dict(predictions_sha256=digest(raw_bytes),freeze_sha256=digest(freeze_bytes))
        timestamps[variant] = freeze['timestamp']
    scoring_started = time.time()
    selected_labels, annotation_hashes = load_selected_labels(root,[r['id'] for r in selected_rows],data_contract['annotation_sha256'])
    aggregated = {}; audit_labels = {}
    for variant in variants:
        aggregated[variant], audit_labels[variant] = score_records(selected_rows,predictions[variant],selected_labels,predictions['baseline'])
        job_calls = {}
        for prediction in predictions[variant]:
            job = prediction.get('job_prefix',variant+'_'+phase)
            require(isinstance(job,str) and job, 'Invalid job-prefix metadata')
            job_calls[job] = max(job_calls.get(job,0),prediction['calls_cumulative'])
        aggregated[variant].update(model_generate_calls=sum(job_calls.values()),generate_calls=sum(job_calls.values()),generate_calls_by_job=job_calls)
        if phase == 'dev':
            partition_metrics = {}
            for name, start, stop in (('old64',0,64),('new128',64,192)):
                partition,_ = score_records(selected_rows[start:stop],predictions[variant][start:stop],selected_labels,predictions['baseline'][start:stop])
                partition_metrics[name] = {key:value for key,value in partition.items() if key not in {'comparison_control','metric_definitions'}}
            aggregated[variant]['by_dev_partition'] = partition_metrics
    if runtime_guard:
        import runtime
        require(runtime.verify_frozen() == prereg, 'Frozen configuration changed during scoring')
        require(runtime.verify_sources() == source_hashes, 'Original sources changed during scoring')
    batch = dict(phase=phase,total=len(selected_rows),variants=aggregated,all_variants_complete=True,
        prereg_sha256=prereg_sha,selection_sha256=digest(selection_bytes),data_source_contract_sha256=digest(data_bytes),
        prediction_artifacts=artifact_hashes,prediction_frozen_at=timestamps,selection_decision_sha256=decision_sha,
        annotation_sha256=annotation_hashes,original_source_sha256=source_hashes,runtime_guard_verified=runtime_guard,
        scoring_started_at=scoring_started,timestamp=time.time(),full_coverage=True,errors=[])
    # Both objects are complete before either is saved. No individual variant's
    # metrics are published during the batch, and labels are never printed.
    write_new(label_path,dict(phase=phase,ids=[r['id'] for r in selected_rows],variants=audit_labels))
    write_new(metric_path,batch)
    return batch
