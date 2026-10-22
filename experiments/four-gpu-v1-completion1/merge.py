"""Verify frozen parent caches and merge one bounded, append-only completion."""
import hashlib
import json
import os
from pathlib import Path
import time

WORK = Path(__file__).resolve().parent
VARIANTS = ('baseline', 'marginal_coverage')
PARENT_VARIANTS = ('baseline', 'marginal_coverage', 'half_crop', 'mean_head')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and __import__('math').isfinite(value)


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def decode_lines(payload):
    require(not payload or payload.endswith(b'\n'), 'Prediction bytes must end with newline')
    lines = payload.splitlines()
    require(all(line.strip() for line in lines), 'Blank prediction line')
    return [json.loads(line) for line in lines]


def _parent_context(work, *, runtime_guard=True):
    work = Path(work)
    verified = None
    if runtime_guard:
        import runtime
        verified = runtime.verify_frozen()
    prereg = read(work/'preregistration.json')
    if runtime_guard:
        require(verified == prereg, 'Runtime workspace/preregistration mismatch')
    implementation = prereg['implementation_sha256']
    require(all(not Path(name).is_absolute() and '..' not in Path(name).parts and sha(work/name) == digest for name,digest in implementation.items()), 'Completion implementation/input hash mismatch')
    require(sha(work/'completion_contract.json') == implementation.get('completion_contract.json'), 'Completion contract is not frozen')
    contract = read(work/'completion_contract.json')
    required = {'inputs/'+name for name in ('selection.json','preregistration.json','dev_batch_metrics.json','selection_decision.json','worker_result.json','backup_manifest.json')}
    prefixes = [f'{v}_sealed_part{part}' for v in VARIANTS for part in range(2)]
    required.update('inputs/'+prefix+'_predictions.jsonl' for prefix in prefixes)
    require(required <= set(contract['input_sha256']), 'Missing frozen parent input')
    for name, expected in contract['input_sha256'].items():
        require(name.startswith('inputs/') and not Path(name).is_absolute() and '..' not in Path(name).parts, 'Unsafe parent input path')
        require(implementation.get(name) == expected and sha(work/name) == expected, 'Parent input is not bound by both contract and preregistration')
    parent = read(work/'inputs/preregistration.json')
    parent_hash = sha(work/'inputs/preregistration.json')
    require(parent_hash == contract['parent_preregistration_sha256'], 'Parent preregistration hash mismatch')
    require(contract['winner'] == 'marginal_coverage' and contract['extra_budget_gpu_seconds'] == 600, 'Completion scope differs from authorization')
    require(contract['parent_budget_gpu_seconds'] == parent['budget_gpu_seconds'], 'Parent budget identity mismatch')
    selection = read(work/'inputs/selection.json')
    require(sha(work/'selection.json') == sha(work/'inputs/selection.json') == parent['implementation_sha256']['selection.json'], 'Selection differs from frozen parent')
    require(set(selection) == {'dev','sealed'} and len(selection['dev']) == 192 and len(selection['sealed']) == 253, 'Unexpected parent selection')
    require(len({r['id'] for r in selection['sealed']}) == 253, 'Duplicate sealed ID')
    for name in ('source_contract.json','data_source_contract.json','score.py','variants.py'):
        require(sha(work/name) == parent['implementation_sha256'][name], 'Parent method/scorer/source contract changed: '+name)
    source = read(work/'source_contract.json'); data = read(work/'data_source_contract.json')
    require(prereg['model_revision'] == parent['model_revision'] == source['model_revision'] and prereg['dataset_revision'] == parent['dataset_revision'] == source['dataset_revision'], 'Model/Pro identity differs')
    require(prereg['development_dataset_revision'] == parent['development_dataset_revision'] == data['revision'], 'Development dataset identity differs')
    decision = read(work/'inputs/selection_decision.json'); dev = read(work/'inputs/dev_batch_metrics.json')
    require(sha(work/'inputs/selection_decision.json') == contract['parent_selection_decision_sha256'], 'Parent decision hash mismatch')
    require(decision['prereg_sha256'] == parent_hash and decision['dev_batch_metrics_sha256'] == sha(work/'inputs/dev_batch_metrics.json'), 'Parent decision provenance differs')
    require(dev['prereg_sha256'] == parent_hash and dev['selection_sha256'] == sha(work/'selection.json'), 'Parent dev batch identity differs')
    eligible = [v for v in PARENT_VARIANTS[1:] if dev['variants'][v]['net_gain'] > 0 and dev['variants'][v]['variant_hits'] >= dev['variants'][v]['full_hits'] and all(dev['variants'][v]['by_dev_partition'][part]['net_gain'] >= 0 for part in ('old64','new128'))]
    winner = min(eligible, key=lambda v:(-dev['variants'][v]['variant_hits'],dev['variants'][v]['losses'],dev['variants'][v]['model_generate_calls'],PARENT_VARIANTS.index(v))) if eligible else None
    require(winner == contract['winner'] == decision['selected_variant'] and decision['dev_gate_passed'] is True and decision['eligible_variants'] == eligible, 'Parent fixed winner/gate mismatch')
    worker = read(work/'inputs/worker_result.json')
    require(worker['status'] == 'budget_exhausted' and worker['sealed'] is None and worker['pro'] == 'not_run' and worker['prereg_sha256'] == parent_hash, 'Parent terminal scope differs')
    require(worker['dev'] == dev and finite(worker['finished_at']) and finite(prereg['frozen_at_unix']) and worker['finished_at'] <= prereg['frozen_at_unix'], 'Parent completion/development provenance differs')
    manifest = read(work/'inputs/backup_manifest.json')
    require(sha(work/'inputs/backup_manifest.json') == contract['parent_backup_manifest_sha256'], 'Parent backup manifest hash mismatch')
    by_path = {entry['path']:entry['sha256'] for entry in manifest['files']}
    for name in required - {'inputs/backup_manifest.json'}:
        original = 'development/four-gpu-v1/'+Path(name).name
        require(by_path.get(original) == contract['input_sha256'][name], 'Parent backup does not bind cached input')
    require(set(contract['prefix_counts']) == set(prefixes) == set(contract['expected_missing_counts']), 'Unexpected completion shard set')
    from score import validate_predictions
    caches = {}; missing = 0
    for prefix in prefixes:
        part = int(prefix[-1]); rows = selection['sealed'][253*part//2:253*(part+1)//2]
        raw = (work/'inputs'/(prefix+'_predictions.jsonl')).read_bytes(); records = decode_lines(raw)
        count = contract['prefix_counts'][prefix]
        require(isinstance(count,int) and not isinstance(count,bool) and 0 < count < len(rows) and len(records) == count, 'Cached prefix count mismatch')
        require(contract['expected_missing_counts'][prefix] == len(rows)-count, 'Expected missing suffix count differs')
        validate_predictions(rows[:count], records)
        require(all(r['job_prefix'] == prefix and parent['frozen_at_unix'] <= r['started_at'] <= r['finished_at'] <= worker['finished_at'] for r in records), 'Cached prefix time/job identity mismatch')
        require(all(a['finished_at'] <= b['started_at'] and a['calls_cumulative'] < b['calls_cumulative'] for a,b in zip(records,records[1:])), 'Cached prefix counters/times are not ordered')
        caches[prefix] = {'bytes':raw,'records':records,'rows':rows,'count':count}
        missing += len(rows)-count
    require(missing == 61, 'Completion must append exactly the 61 frozen missing rows')
    return {'work':work,'contract':contract,'selection':selection,'prereg':prereg,'prereg_sha256':sha(work/'preregistration.json'),'parent_prereg':parent,'parent_worker':worker,'source':source,'caches':caches}


def verify_parent_inputs(work=WORK, *, runtime_guard=True):
    """Worker pre-model guard. No labels are loaded by this helper."""
    context = _parent_context(work, runtime_guard=runtime_guard)
    return context['contract'], context['selection']


def _plans(context):
    from score import validate_predictions
    work=context['work']; contract=context['contract']; prereg=context['prereg']; plans={}
    for variant in VARIANTS:
        pieces=[]; all_records=[]; provenance=[]; old_calls=0; new_calls=0
        for part in range(2):
            prefix=f'{variant}_sealed_part{part}'; cache=context['caches'][prefix]
            path=work/(prefix+'_new_predictions.jsonl'); freeze_path=work/(prefix+'_new_predictions_frozen.json')
            frozen=read(freeze_path); payload=path.read_bytes(); records=decode_lines(payload)
            expected=cache['rows'][cache['count']:]
            require(frozen['sha256'] == hashlib.sha256(payload).hexdigest() and frozen['prereg_sha256'] == context['prereg_sha256'], 'New suffix hash/preregistration mismatch')
            require(frozen['count'] == len(expected) and frozen['variant'] == variant and frozen['phase'] == 'sealed' and frozen['part'] == part and frozen['parts'] == 2, 'New suffix identity/count mismatch')
            require(frozen['parent_cached_sha256'] == contract['input_sha256']['inputs/'+prefix+'_predictions.jsonl'] and frozen['reused_count'] == cache['count'], 'New suffix cached-prefix provenance mismatch')
            require(frozen['source_before'] == context['source']['source_sha256'] == frozen['source_after'], 'New suffix original source hashes differ')
            require(finite(frozen['timestamp']) and frozen['timestamp'] <= time.time(), 'Invalid new suffix freeze timestamp')
            validate_predictions(expected,records)
            require(all(r['job_prefix'] == prefix+'_completion1' and prereg['frozen_at_unix'] <= r['started_at'] <= r['finished_at'] <= frozen['timestamp'] for r in records), 'New suffix time/job identity mismatch')
            require(all(a['finished_at'] <= b['started_at'] and a['calls_cumulative'] < b['calls_cumulative'] for a,b in zip(records,records[1:])), 'New suffix counters/times are not ordered')
            require(frozen['model_generate_calls'] == records[-1]['calls_cumulative'] and records[0]['calls_cumulative'] > 0, 'New exact model-call count mismatch')
            require(finite(frozen['first_generate_at']) and records[0]['started_at'] <= frozen['first_generate_at'] <= records[0]['finished_at'], 'First suffix generate timestamp differs')
            legacy=cache['records'][-1]['calls_cumulative']; exact=frozen['model_generate_calls'];old_calls+=legacy;new_calls+=exact
            pieces.extend((cache['bytes'],payload));all_records.extend(cache['records']+records)
            provenance.append({'part':part,'prefix':prefix,'cached_path':'inputs/'+prefix+'_predictions.jsonl','cached_sha256':hashlib.sha256(cache['bytes']).hexdigest(),'cached_count':cache['count'],'new_path':path.name,'new_sha256':hashlib.sha256(payload).hexdigest(),'new_count':len(records),'new_freeze_path':freeze_path.name,'new_freeze_sha256':sha(freeze_path),'new_freeze_timestamp':frozen['timestamp'],'legacy_model_generate_calls_lower_bound':legacy,'new_model_generate_calls_exact':exact})
        validate_predictions(context['selection']['sealed'],all_records)
        require(len(all_records) == 253 and len({r['id'] for r in all_records}) == 253, 'Merged complete unique coverage required')
        merged=b''.join(pieces)
        require(decode_lines(merged) == all_records, 'Raw byte concatenation changed records')
        plans[variant]={'bytes':merged,'records':all_records,'provenance':provenance,'legacy_model_generate_calls_lower_bound':old_calls,'new_model_generate_calls_exact':new_calls}
    return plans


def _freeze_fields(context, variant, plan):
    return {'sha256':hashlib.sha256(plan['bytes']).hexdigest(),'count':253,'prereg_sha256':context['prereg_sha256'],
        'phase':'sealed','variant':variant,'parent_preregistration_sha256':context['contract']['parent_preregistration_sha256'],
        'completion_contract_sha256':sha(context['work']/'completion_contract.json'),'parent_selection_decision_sha256':context['contract']['parent_selection_decision_sha256'],
        'provenance':plan['provenance'],'legacy_model_generate_calls_lower_bound':plan['legacy_model_generate_calls_lower_bound'],
        'new_model_generate_calls_exact':plan['new_model_generate_calls_exact'],
        'model_generate_calls_lower_bound':plan['legacy_model_generate_calls_lower_bound']+plan['new_model_generate_calls_exact'],
        'model_generate_calls_is_exact':False,'cached_prediction_bytes_preserved':True}


def merge_all(work=WORK, *, runtime_guard=True):
    context=_parent_context(work,runtime_guard=runtime_guard);work=context['work']
    if runtime_guard:
        import runtime
        require(runtime.verify_sources() == context['source']['source_sha256'], 'Live source mismatch')
    plans=_plans(context)
    outputs=[work/(v+'_sealed_predictions'+suffix) for v in VARIANTS for suffix in ('.jsonl','_frozen.json')]
    require(not any(p.exists() for p in outputs), 'Merged outputs already exist; no overwrite/retry')
    write_new(work/'merge.claim',{'timestamp':time.time(),'prereg_sha256':context['prereg_sha256'],'variants':list(VARIANTS)})
    result={}
    for variant in VARIANTS:
        plan=plans[variant];prefix=variant+'_sealed_predictions'
        with (work/(prefix+'.jsonl')).open('xb') as stream:
            stream.write(plan['bytes']);stream.flush();os.fsync(stream.fileno())
        frozen={**_freeze_fields(context,variant,plan),'timestamp':time.time()}
        write_new(work/(prefix+'_frozen.json'),frozen);result[variant]=frozen
    return result


def verify_merged(work=WORK, *, runtime_guard=True):
    """Read-only all-input/all-output validation before any scoring label access."""
    context=_parent_context(work,runtime_guard=runtime_guard);plans=_plans(context);work=context['work'];freezes={}
    for variant in VARIANTS:
        path=work/(variant+'_sealed_predictions.jsonl');frozen=read(work/(variant+'_sealed_predictions_frozen.json'))
        require(path.read_bytes() == plans[variant]['bytes'], 'Merged bytes do not preserve frozen prefix/suffix records')
        expected=_freeze_fields(context,variant,plans[variant])
        require(set(frozen) == set(expected)|{'timestamp'} and all(frozen[k] == v for k,v in expected.items()), 'Merged freeze provenance mismatch')
        require(finite(frozen['timestamp']) and max(p['new_freeze_timestamp'] for p in plans[variant]['provenance']) <= frozen['timestamp'] <= time.time(), 'Invalid merged freeze time')
        freezes[variant]=frozen
    return context,plans,freezes


if __name__=='__main__':
    result=merge_all()
    print(json.dumps({'merged':{name:row['count'] for name,row in result.items()},'labels_accessed':False}))
