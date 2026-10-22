"""Fixed baseline inference plus deterministic selector; accepts no ground-truth input."""
import fcntl
import json
import os
import sys
import time
from runtime import ROOT, REPO, WORK, MODEL, read, write, sha, verify_frozen, verify_sources, whitelist, status
from method import select


def main(split):
    if split not in ('screen', 'sealed'):
        raise ValueError(split)
    lock = (WORK / (split + '.lock')).open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (WORK / (split + '.claim')).open('x').write(str(os.getpid()))
    verify_frozen(); before = verify_sources()
    rows = read('selection.json')[split]
    if split == 'sealed':
        screen = read('screen_metrics.json')
        if screen['net_gain'] <= 0 or screen['variant_hits'] < screen['full_hits']:
            raise ValueError('Screening did not permit sealed inference')
    sys.path.insert(0, str(REPO))
    import mvp_sspro_qwen3vl as upstream
    import torch
    config = upstream.Qwen3VLConfig.from_pretrained(str(MODEL))
    config.target_token_id = ','; config.target_layer_idx = 24
    model = upstream.Qwen3VLForConditionalGeneration.from_pretrained(
        str(MODEL), config=config, torch_dtype=torch.bfloat16,
        attn_implementation='flash_attention_2', device_map='cuda:0')
    model.eval()
    processor = upstream.AutoProcessor.from_pretrained(str(MODEL), min_pixels=3136, max_pixels=4096*2160)
    calls = 0
    first_generate_at = None
    generate = model.generate
    def counted_generate(*args, **kwargs):
        nonlocal calls, first_generate_at
        if first_generate_at is None:
            first_generate_at = time.time()
        calls += 1
        return generate(*args, **kwargs)
    model.generate = counted_generate
    started = time.time()
    with (WORK / (split + '_predictions.jsonl')).open('x') as journal:
        for index, row in enumerate(rows):
            if sha(row['img_filename']) != row['encoded_sha256']:
                raise ValueError('Selected image changed: ' + row['id'])
            data = {k: row[k] for k in ['id', 'img_filename', 'instruction', 'platform', 'ui_type']}
            data['bbox'] = [-1000000, -1000000, -999999, -999999]
            call_started = time.time()
            result = upstream.process_single_image(data, model, processor, '', 'cuda:0',
                                                   max_inferences=2, consistency_threshold=14)
            if result is None:
                raise RuntimeError('Original baseline infrastructure failure: ' + row['id'])
            baseline = whitelist(result)
            variant = select(baseline)
            record = {'id': row['id'], 'baseline': baseline, 'variant': variant,
                      'baseline_call_started_at': call_started,
                      'prediction_finished_at': time.time(), 'model_generate_calls_cumulative': calls}
            journal.write(json.dumps(record, ensure_ascii=False) + '\n')
            journal.flush(); os.fsync(journal.fileno())
            status(split + '_inference', completed=index+1, total=len(rows), active_pids=[os.getpid()])
    verify_frozen(); after = verify_sources()
    write(split + '_predictions_frozen.json', {'sha256': sha(WORK / (split + '_predictions.jsonl')),
          'count': len(rows), 'timestamp': time.time(), 'inference_started_at': started,
          'first_generate_at': first_generate_at, 'model_generate_calls': calls,
          'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated(),
          'source_before': before, 'source_after': after,
          'preregistration_sha256': sha(WORK / 'preregistration.json')})


if __name__ == '__main__':
    main(sys.argv[1])
