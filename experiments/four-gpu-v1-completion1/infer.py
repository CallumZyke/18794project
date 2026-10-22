"""Complete only a frozen missing suffix; cached parent predictions remain immutable."""
import argparse
import fcntl
import json
import os
import sys
import time
from runtime import ROOT, REPO, WORK, MODEL, read, write, sha, verify_frozen, verify_sources, whitelist
from variants import variant_context
from merge import verify_parent_inputs


def plan_job(variant, part, parts, contract, selection):
    if variant not in ['baseline', contract['winner']] or parts != 2 or part not in [0, 1]:
        raise ValueError('Unregistered completion shard')
    prefix = f'{variant}_sealed_part{part}'
    rows = selection['sealed']
    rows = rows[len(rows)*part//parts:len(rows)*(part+1)//parts]
    reused = contract['prefix_counts'][prefix]
    missing = rows[reused:]
    if not 0 < reused < len(rows) or len(missing) != contract['expected_missing_counts'][prefix]:
        raise ValueError('Frozen prefix/missing count mismatch')
    return prefix, reused, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['sealed'], required=True)
    parser.add_argument('--variant', choices=['baseline', 'marginal_coverage'], required=True)
    parser.add_argument('--part', type=int, required=True)
    parser.add_argument('--parts', type=int, required=True)
    args = parser.parse_args()
    prereg = verify_frozen()
    contract, selection = verify_parent_inputs(WORK)
    prefix, reused, rows = plan_job(args.variant, args.part, args.parts, contract, selection)
    assigned = next(j['gpu'] for j in contract['jobs'] if j['variant'] == args.variant and j['part'] == args.part)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(assigned):
        raise ValueError('GPU assignment differs from frozen job')
    lock = (WORK/(prefix+'.lock')).open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(prefix+'.claim', {'pid': os.getpid(), 'time': time.time(), 'reused': reused, 'new': len(rows)})
    before = verify_sources()
    sys.path.insert(0, str(REPO))
    import mvp_sspro_qwen3vl as upstream
    import torch
    config = upstream.Qwen3VLConfig.from_pretrained(str(MODEL))
    config.target_token_id = ','
    config.target_layer_idx = 24
    model = upstream.Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL), config=config, torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2', device_map='cuda:0')
    model.eval()
    processor = upstream.AutoProcessor.from_pretrained(str(MODEL), min_pixels=3136, max_pixels=4096*2160)
    calls = 0
    first_generate_at = None
    generate = model.generate
    def counted(*a, **kw):
        nonlocal calls, first_generate_at
        if first_generate_at is None:
            first_generate_at = time.time()
        calls += 1
        return generate(*a, **kw)
    model.generate = counted
    with variant_context(upstream, args.variant) as adapter:
        with (WORK/(prefix+'_new_predictions.jsonl')).open('x') as out:
            for index, row in enumerate(rows):
                if sha(row['img_filename']) != row['encoded_sha256']:
                    raise ValueError('Image changed: '+row['id'])
                data = {k: row[k] for k in ['id', 'img_filename', 'instruction', 'platform', 'ui_type']}
                data['bbox'] = [-1000000, -1000000, -999999, -999999]
                started = time.time()
                result = upstream.process_single_image(data, model, processor, '', 'cuda:0',
                                                       max_inferences=2, consistency_threshold=14)
                if result is None:
                    raise RuntimeError('Inference infrastructure failure: '+row['id'])
                torch.cuda.synchronize()
                record = {'id': row['id'], 'result': whitelist(result), 'started_at': started,
                          'finished_at': time.time(), 'calls_cumulative': calls,
                          'job_prefix': prefix+'_completion1'}
                out.write(json.dumps(record, ensure_ascii=False)+'\n')
                out.flush()
                os.fsync(out.fileno())
                (WORK/(prefix+'_status.json')).write_text(json.dumps({
                    'new_completed': index+1, 'new_total': len(rows), 'reused_count': reused,
                    'combined_completed': reused+index+1, 'pid': os.getpid(), 'time': time.time(),
                    'variant': args.variant, 'part': args.part, 'phase': 'sealed'}))
        adapter_metadata = adapter
    verify_frozen()
    verify_parent_inputs(WORK)
    after = verify_sources()
    write(prefix+'_new_predictions_frozen.json', {
        'sha256': sha(WORK/(prefix+'_new_predictions.jsonl')), 'count': len(rows), 'timestamp': time.time(),
        'first_generate_at': first_generate_at, 'model_generate_calls': calls,
        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
        'source_before': before, 'source_after': after, 'prereg_sha256': sha(WORK/'preregistration.json'),
        'variant': args.variant, 'phase': 'sealed', 'part': args.part, 'parts': args.parts,
        'assigned_cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'adapter': adapter_metadata,
        'parent_cached_sha256': contract['input_sha256']['inputs/'+prefix+'_predictions.jsonl'],
        'reused_count': reused, 'count_scope': 'New suffix only; cached parent rows are not regenerated.'})


if __name__ == '__main__':
    main()
