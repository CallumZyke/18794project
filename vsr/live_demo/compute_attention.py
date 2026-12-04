"""Recompute the first-pass attention map of Qwen3-VL-8B for the demo examples.

The paper's cache keeps the crop boxes MVP chose but not the dense attention map, so this script
reruns the full-screenshot pass with MVP's own code path (MVP repo: modified qwen3_vl with a q/k
capture hook, mvp_sspro_qwen3vl.get_top_attention_regions) and stores, per example:
  * the model output text and the predicted click,
  * the attention of the first ',' token over the visual tokens (Layer 24, max over heads),
  * the top-100 attended tokens and the candidate 1288x728 regions ranked by how many of them
    they cover (MVP's crop selection), so the demo can show how the two crops were chosen.
It also checks that the recomputed click and crop boxes match the cached ones.

Run in the `jev` env (transformers 4.57.6, flash-attn) on one GPU:
    CUDA_VISIBLE_DEVICES=0 python compute_attention.py
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
# MVP's code (modified qwen3_vl with the capture hook): the team repo's third_party/MVP when this file
# sits in vsr/live_demo/, otherwise the local MVP reproduction
MVP_DIR = next((p for p in (HERE.parents[1] / 'third_party' / 'MVP', Path.home() / '18794/project/MVP')
                if (p / 'mvp_sspro_qwen3vl.py').exists()), Path.home() / '18794/project/MVP')
_local_8b = Path.home() / '18794/project/models/Qwen3-VL-8B-Instruct'
MODEL = _local_8b if _local_8b.exists() else 'Qwen/Qwen3-VL-8B-Instruct'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', default=str(HERE / 'assets'))
    ap.add_argument('--layers', type=int, nargs='+', default=[24])
    ap.add_argument('--mvp_dir', default=str(MVP_DIR))
    ap.add_argument('--model', default=str(MODEL))
    args = ap.parse_args()

    sys.path.insert(0, args.mvp_dir)
    from PIL import Image
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor
    from qwen3_vl import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from mvp_sspro_qwen3vl import SYSTEM_PROMPT, rank_regions_by_coverage, extract_coordinates

    config = Qwen3VLConfig.from_pretrained(args.model)
    config.target_token_id, config.target_layer_idx = ',', args.layers[0]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, config=config, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
        device_map='cuda:0').eval()
    processor = AutoProcessor.from_pretrained(args.model, min_pixels=3136, max_pixels=4096 * 2160)
    ip = processor.image_processor
    patch = ip.patch_size * ip.merge_size

    assets = Path(args.assets)
    meta = json.loads((assets / 'examples.json').read_text())
    for ex in meta['examples']:
        image = Image.open(assets / ex['image']).convert('RGB')
        width, height = image.size
        rh, rw = smart_resize(height, width, factor=patch, min_pixels=ip.min_pixels, max_pixels=ip.max_pixels)
        resized = image.resize((rw, rh))
        msgs = [{'role': 'system', 'content': SYSTEM_PROMPT.format(height=rh, width=rw)},
                {'role': 'user', 'content': [{'type': 'image', 'image': resized},
                                             {'type': 'text', 'text': ex['instruction']}]}]
        image_inputs, video_inputs = process_vision_info(msgs)
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True,
                           return_tensors='pt').to('cuda:0')
        ids = inputs['input_ids'][0]
        v0 = int(torch.where(ids.eq(151652))[0][0]) + 1
        v1 = int(torch.where(ids.eq(151653))[0][0])
        gh, gw = rh // patch, rw // patch
        assert v1 - v0 == gh * gw, (v1 - v0, gh, gw)

        out = {'sample_id': ex['sample_id'], 'resized_size': [rw, rh], 'grid': [gw, gh], 'layers': {}}
        for layer in args.layers:
            model.set_capture_targets(',', layer)
            model.clear_captured_states()
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=32, do_sample=False, temperature=0.0,
                                     use_cache=True, pad_token_id=151645)
            torch.cuda.synchronize()
            secs = time.time() - t0
            out_text = processor.batch_decode(gen[:, ids.shape[0]:], skip_special_tokens=True)[0]
            px, py = extract_coordinates(out_text)
            point = [int(px / 1000 * width), int(py / 1000 * height)]
            st = model.get_captured_states()
            q, k = st['query_states'], st['key_states']
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
            weights = nn.functional.softmax(scores.squeeze(2).float(), dim=-1).max(dim=1)[0]  # (1, L)
            vis = weights[0, v0:v1]
            top = torch.topk(vis, 100).indices.cpu().numpy()
            positions = [((i % gw + 0.5) * patch * width / rw, (i // gw + 0.5) * patch * height / rh) for i in top]
            regions = rank_regions_by_coverage(positions, width, height, max_regions=10)
            out['layers'][str(layer)] = {
                'output_text': out_text, 'point': point, 'seconds_on_this_gpu': secs,
                'attention': vis.reshape(gh, gw).cpu().numpy().round(7).tolist(),
                'visual_mass': float(vis.sum()),
                'top100': [int(i) for i in top],
                'regions': [{'region': list(r['region']), 'coverage': int(r['coverage']),
                             'center': [float(c) for c in r['center']]} for r in regions]}
            cached = {k: ex['slots'][k] for k in ('sub1', 'sub2')}
            got = [r['region'] for r in regions[:2]]
            print(f"{ex['sample_id']} layer {layer}: output {out_text!r} -> {point} "
                  f"(cached p0 {ex['slots']['full']['point']}); {secs:.1f} s")
            for k, g, r in zip(('sub1', 'sub2'), got, regions[:2]):
                print(f"   {k}: recomputed {list(g)} cov {r['coverage']}  |  cached {cached[k]['box']} "
                      f"cov {cached[k]['coverage']}  match={list(g) == list(cached[k]['box'])}")
        (assets / f"attention_{ex['sample_id']}.json").write_text(json.dumps(out))


if __name__ == '__main__':
    main()
