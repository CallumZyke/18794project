"""Live MVP and V2S pipelines on real models, built on the team's own modules.

Models and code:
  * 8B grounder: Qwen3-VL-8B-Instruct through the team's `MVPMergedEngine`
    (18794project/vsr/src/mvp_engine.py, branch andrew-vsr-final).
    - It captures the Layer-24 attention at the first ',' token during the coordinate pass.
    - Crops come from `rank_attention_regions` (1288x728 boxes covering most of the top-100 tokens).
    - The crop pass uses zoom_factor=2.0 with float mapping, as in the paper's paired rerun.
  * 2B critic: GUI-Actor-Verifier-2B plus the gui_actor_native_crop500 LoRA, through the team's
    `CriticScorer` (src/critic.py).
    - Input: a 500x500 patch with a hollow red circle.
    - Score: logsumexp(True variants) - logsumexp(False variants), then s = sigmoid(z / T*).
  * Policies, as in the paper (Table 3):
    - MVP (public code): 4 passes; a second full pass is run only to read attention.
    - MVP-Merged: 3 passes.
    - V2S two exits: tau_1 = 0.77, tau_2 = 0.57, tau_agree = 0.46 with 14 px agreement.

`run_mvp` / `run_v2s` emit events (stage start/end with outputs, done) through a callback, so the
live demo can draw every stage the moment it finishes. `python pipeline.py validate ...` runs every
stage for every query (all candidates, all three critic seeds) and replays the policies, to check the
whole pipeline against the paper.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME_18794 = Path.home() / '18794'          # where the course machine keeps local copies


def _first(env, *candidates, fallback=None):
    """$env if set, else the first candidate path that exists, else fallback (e.g. a HF model id)."""
    if os.environ.get(env):
        return os.environ[env]
    for c in candidates:
        if Path(c).exists():
            return str(c)
    return fallback


# the team's vsr/ folder: $VSR_CODE, or the parent when this folder is vsr/live_demo/ in the team repo
if os.environ.get('VSR_CODE'):
    TEAM_VSR = Path(os.environ['VSR_CODE'])
elif (HERE.parent / 'src' / 'mvp_engine.py').exists():
    TEAM_VSR = HERE.parent
else:
    TEAM_VSR = HOME_18794 / '18794project' / 'vsr'
GROUNDER = _first('GROUNDER_MODEL', HOME_18794 / 'project' / 'models' / 'Qwen3-VL-8B-Instruct',
                  fallback='Qwen/Qwen3-VL-8B-Instruct')
CRITIC = _first('CRITIC_MODEL', HOME_18794 / 'project' / 'models' / 'GUI-Actor-Verifier-2B',
                fallback='microsoft/GUI-Actor-Verifier-2B')
IMAGES = Path(_first('SSPRO_IMAGES', HOME_18794 / 'project' / 'data' / 'screenspot-pro' / 'images',
                     fallback='screenspot-pro/images'))
META = Path(_first('SSPRO_META', TEAM_VSR / 'artifacts' / 'all_candidates.jsonl',
                   HERE.parent / 'Final Report' / 'data' / 'raw_jsonl' / 'all_candidates.jsonl',
                   fallback=str(TEAM_VSR / 'artifacts' / 'all_candidates.jsonl')))


def lora_dir(seed):
    """gui_actor_native_crop500 LoRA of one seed: $CRITIC_LORA/<name>, the team repo, or ~/18794/18794_CV/lora."""
    name = f'gui_actor_native_crop500_seed{seed}'
    cands = [Path(os.environ['CRITIC_LORA']) / name] if os.environ.get('CRITIC_LORA') else []
    cands += [TEAM_VSR / 'artifacts' / 'checkpoints' / name,                     # seed 42 in the repo
              TEAM_VSR / 'artifacts' / 'phase2_holdout' / 'checkpoints' / name,  # seeds 1024, 2026
              HOME_18794 / '18794_CV' / 'lora' / name]                           # Drive download
    for c in cands:
        if (c / 'adapter_model.safetensors').exists():
            return c
    raise FileNotFoundError(f'LoRA {name} not found; tried ' + ', '.join(map(str, cands)))

SEEDS = (42, 1024, 2026)
T_STAR = {42: 1.3919547470833544, 1024: 1.5524142319268845, 2026: 1.3846577800172555}
TAU_1, TAU_2, TAU_AGREE, AGREE_PX = 0.77, 0.57, 0.46, 14.0
ZOOM = 2.0
VIEW_MODE = 'gui_actor_native_crop500'


def _team_imports():
    if str(TEAM_VSR) not in sys.path:
        sys.path.insert(0, str(TEAM_VSR))
    from src import critic as critic_mod, mvp_engine
    return mvp_engine, critic_mod


def sigmoid_temp(z, temperature):
    v = max(-60.0, min(60.0, z / temperature))
    return 1.0 / (1.0 + math.exp(-v)) if v >= 0 else math.exp(v) / (1.0 + math.exp(v))


def in_bbox(point, bbox):
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]


def rounded(p):
    return int(round(p[0])), int(round(p[1]))


def mvp_knn_select(candidates, threshold=14):
    """MVP's mutual L_inf (<= 14 px) clique clustering, largest group, best crop coverage."""
    def close(a, b):
        return abs(a[0] - b[0]) <= threshold and abs(a[1] - b[1]) <= threshold
    groups, assigned = [], set()
    for i in range(len(candidates)):
        if i in assigned:
            continue
        idx = [i]
        assigned.add(i)
        for j in range(len(candidates)):
            if j not in assigned and all(close(candidates[k]['point'], candidates[j]['point']) for k in idx):
                idx.append(j)
                assigned.add(j)
        groups.append([candidates[k] for k in idx])
    groups.sort(key=len, reverse=True)
    scored = sorted(((len(g) + sum(c['coverage'] for c in g) / len(g) / 1000.0, g) for g in groups),
                    key=lambda t: t[0], reverse=True)
    best_group = scored[0][1]
    best = max(best_group, key=lambda c: c['coverage'])
    return {'point': list(rounded(best['point'])), 'stage': best['stage'],
            'groups': [[c['stage'] for c in g] for g in groups]}


# ---------------------------------------------------------------- models
def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load_grounder(device='cuda:0'):
    mvp_engine, _ = _team_imports()
    return mvp_engine.MVPMergedEngine.from_pretrained(
        model_path=str(GROUNDER), attn_layer=24, target_token_id=',', min_pixels=3136,
        max_pixels=4096 * 2160, attn_implementation='sdpa', device_map=device)


class Critic:
    """GUI-Actor-Verifier-2B with one or more LoRA seeds (the paper's MultiSeedCritic setup)."""

    def __init__(self, seeds=(42,), device='cuda:0'):
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        _, critic_mod = _team_imports()
        base = Qwen2VLForConditionalGeneration.from_pretrained(
            str(CRITIC), torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device)
        model = PeftModel.from_pretrained(base, str(lora_dir(seeds[0])), adapter_name=f'seed{seeds[0]}')
        for s in seeds[1:]:
            model.load_adapter(str(lora_dir(s)), adapter_name=f'seed{s}')
        model.set_adapter(f'seed{seeds[0]}')
        model.eval()
        processor = AutoProcessor.from_pretrained(str(CRITIC), min_pixels=critic_mod.DEFAULT_MIN_PIXELS,
                                                  max_pixels=critic_mod.DEFAULT_MAX_PIXELS)
        processor.image_processor.min_pixels = critic_mod.DEFAULT_MIN_PIXELS
        processor.image_processor.max_pixels = critic_mod.DEFAULT_MAX_PIXELS
        processor.tokenizer.padding_side = 'left'
        self.model, self.seeds = model, tuple(seeds)
        self.scorer = critic_mod.CriticScorer(model=model, processor=processor, model_path=str(CRITIC),
                                              view_mode=VIEW_MODE)
        self.render = critic_mod.render_gui_actor_native_crop500

    def logit(self, image, point, instruction, seed=42):
        """Logit margin z(c) of one candidate under one LoRA seed (batch of one, as in a live run)."""
        self.model.set_adapter(f'seed{seed}')
        return float(self.scorer.score_candidate(image, point, instruction)['margin_all'])


# ---------------------------------------------------------------- stages
def full_pass(engine, image, instruction):
    """One 8B pass over the whole screenshot: click, raw output and first-',' attention grid."""
    out = engine.run_full_pass(image, instruction, max_new_tokens=32)
    sync()
    return {'point': [float(v) for v in out['point']], 'raw': out['raw_output'].strip(),
            'attention': out['visual_attention_grid'], 'captured_ok': bool(out['captured_ok']),
            'tokens': int(out['visual_tokens']), 'resized_size': list(out['resized_size'])}


def select_crops(attention, img_size):
    mvp_engine, _ = _team_imports()
    regions = mvp_engine.rank_attention_regions(attention, tuple(img_size), top_k=100, max_regions=10)
    return [{'box': [int(v) for v in r['region']], 'coverage': float(r['coverage'])} for r in regions[:2]]


def crop_pass(engine, image, box, instruction):
    out = engine.run_crop_pass(image, tuple(box), instruction, max_new_tokens=32, zoom_factor=ZOOM)
    sync()
    return {'point': [float(v) for v in out['point']], 'raw': out['raw_output'].strip(),
            'tokens': int(out['visual_tokens'])}


class Timer:
    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.s = time.perf_counter() - self.t0


# ---------------------------------------------------------------- live lanes
def run_mvp(engine, image, instruction, emit, public=True):
    """MVP as released (public=True: an extra full pass only to read attention) or MVP-Merged."""
    W, H = image.size

    emit('stage_start', kind='full', slot='full')
    p0 = full_pass(engine, image, instruction)
    emit('stage_end', kind='full', slot='full', point=p0['point'], raw=p0['raw'], tokens=p0['tokens'],
         **({} if public else {'attention': p0['attention']}))
    attention = p0['attention']
    if public:
        emit('stage_start', kind='attn', slot='full')
        again = full_pass(engine, image, instruction)
        attention = again['attention']
        emit('stage_end', kind='attn', slot='full', attention=attention)
    crops = select_crops(attention, (W, H))
    slots = {'full': {'point': p0['point'], 'coverage': 0.0}}
    for k, c in zip(('sub1', 'sub2'), crops):
        emit('stage_start', kind='crop', slot=k, box=c['box'], coverage=c['coverage'])
        out = crop_pass(engine, image, c['box'], instruction)
        slots[k] = {'point': out['point'], 'coverage': c['coverage']}
        emit('stage_end', kind='crop', slot=k, point=out['point'], raw=out['raw'], tokens=out['tokens'],
             box=c['box'], coverage=c['coverage'])
    sel = mvp_knn_select([{'stage': k, **v} for k, v in slots.items()])
    emit('done', point=sel['point'], slot=sel['stage'], groups=sel['groups'],
         passes=(len(crops) + (2 if public else 1)), critic_calls=0)


def run_v2s(engine, critic, image, instruction, emit, seed=42,
            tau_1=TAU_1, tau_2=TAU_2, tau_agree=TAU_AGREE, agree_px=AGREE_PX):
    """V2S with two exits; the critic scores each distinct rounded coordinate once."""
    W, H = image.size
    T = T_STAR[seed]
    pts, scores, seen = {}, {}, {}
    n_critic = 0

    def score(slot):
        nonlocal n_critic
        key = rounded(pts[slot])
        emit('stage_start', kind='critic', slot=slot, reuse=key in seen)
        if key in seen:
            z = seen[key]
        else:
            z = critic.logit(image, pts[slot], instruction, seed)
            seen[key] = z
            n_critic += 1
        scores[slot] = sigmoid_temp(z, T)
        emit('stage_end', kind='critic', slot=slot, logit=z, score=scores[slot])
        return scores[slot]

    emit('stage_start', kind='full', slot='full')
    p0 = full_pass(engine, image, instruction)
    pts['full'] = p0['point']
    emit('stage_end', kind='full', slot='full', point=p0['point'], raw=p0['raw'], tokens=p0['tokens'],
         attention=p0['attention'])
    s0 = score('full')
    if s0 >= tau_1:
        emit('done', point=list(rounded(pts['full'])), slot='full', exit_stage=1, passes=1,
             critic_calls=n_critic, rule=f's0 >= tau_1')
        return
    crops = select_crops(p0['attention'], (W, H))
    emit('stage_start', kind='crop', slot='sub1', box=crops[0]['box'], coverage=crops[0]['coverage'])
    c1 = crop_pass(engine, image, crops[0]['box'], instruction)
    pts['sub1'] = c1['point']
    emit('stage_end', kind='crop', slot='sub1', point=c1['point'], raw=c1['raw'], tokens=c1['tokens'],
         box=crops[0]['box'], coverage=crops[0]['coverage'])
    s1 = score('sub1')
    m = max(s0, s1)
    d01 = math.dist(pts['full'], pts['sub1'])
    if m >= tau_2 or (d01 <= agree_px and m >= tau_agree):
        sel = max(('full', 'sub1'), key=lambda k: scores[k])
        emit('done', point=list(rounded(pts[sel])), slot=sel, exit_stage=2, passes=2, critic_calls=n_critic,
             rule='max >= tau_2' if m >= tau_2 else 'agree & max >= tau_agree')
        return
    emit('stage_start', kind='crop', slot='sub2', box=crops[1]['box'], coverage=crops[1]['coverage'])
    c2 = crop_pass(engine, image, crops[1]['box'], instruction)
    pts['sub2'] = c2['point']
    emit('stage_end', kind='crop', slot='sub2', point=c2['point'], raw=c2['raw'], tokens=c2['tokens'],
         box=crops[1]['box'], coverage=crops[1]['coverage'])
    score('sub2')
    sel = max(('full', 'sub1', 'sub2'), key=lambda k: scores[k])
    emit('done', point=list(rounded(pts[sel])), slot=sel, exit_stage=3, passes=3, critic_calls=n_critic,
         rule='argmax s')


# ---------------------------------------------------------------- batch validation
def load_meta(split='holdout'):
    rows = []
    for line in META.open(encoding='utf-8'):
        r = json.loads(line)
        if split == 'all' or r['split_role'] == split:
            rows.append(r)
    return rows


def validate_worker(args):
    """Run every stage for every query of one shard; one JSON line per query (resumable)."""
    from PIL import Image
    out_path = Path(args.out) / f'shard{args.shard}.jsonl'
    done = set()
    if out_path.exists():
        done = {json.loads(l)['sample_id'] for l in out_path.open()}
    rows = [r for i, r in enumerate(load_meta(args.split)) if i % args.nshards == args.shard]
    if args.limit:
        rows = rows[:args.limit]
    rows = [r for r in rows if r['sample_id'] not in done]
    engine = load_grounder('cuda:0')
    critic = Critic(seeds=SEEDS, device='cuda:0')
    warm = Image.new('RGB', (640, 360), (40, 40, 48))         # first calls pay CUDA warm-up costs
    full_pass(engine, warm, 'warm up')
    crop_pass(engine, warm, (0, 0, 320, 180), 'warm up')
    critic.logit(warm, (100, 100), 'warm up', 42)
    with out_path.open('a') as f:
        for n, r in enumerate(rows):
            image = Image.open(IMAGES / r['img_filename']).convert('RGB')
            instr, bbox = r['instruction'], r['target_bbox']
            rec = {'sample_id': r['sample_id'], 'img_size': list(image.size), 'target_bbox': bbox,
                   'instruction': instr, 'ui_type': r['ui_type'], 'target_area_ratio': r['target_area_ratio']}
            with Timer() as t:
                p0 = full_pass(engine, image, instr)
            crops = select_crops(p0['attention'], image.size)
            rec['full'] = {'point': p0['point'], 'raw': p0['raw'], 'tokens': p0['tokens'], 's': t.s,
                           'captured_ok': p0['captured_ok']}
            for k, c in zip(('sub1', 'sub2'), crops):
                with Timer() as t:
                    o = crop_pass(engine, image, c['box'], instr)
                rec[k] = {'point': o['point'], 'raw': o['raw'], 'tokens': o['tokens'], 's': t.s,
                          'box': c['box'], 'coverage': c['coverage']}
            for k in ('full', 'sub1', 'sub2'):
                rec[k]['ok'] = in_bbox(rec[k]['point'], bbox)
                rec[k]['logit'], rec[k]['critic_s'] = {}, {}
                for s in SEEDS:
                    with Timer() as t:
                        rec[k]['logit'][str(s)] = critic.logit(image, rec[k]['point'], instr, s)
                    rec[k]['critic_s'][str(s)] = t.s
            f.write(json.dumps(rec) + '\n')
            f.flush()
            print(f"[shard {args.shard}] {n + 1}/{len(rows)} {r['sample_id']} "
                  f"full {rec['full']['s']:.2f}s crops {rec['sub1']['s']:.2f}/{rec['sub2']['s']:.2f}s", flush=True)


def replay(rec, method, seed=42, public=True):
    """Apply a policy to one validated record. Returns (ok, passes, seconds, exit_stage)."""
    s = {k: rec[k] for k in ('full', 'sub1', 'sub2')}
    bbox = rec['target_bbox']
    if method == 'mvp':
        sel = mvp_knn_select([{'stage': k, 'point': v['point'], 'coverage': v.get('coverage', 0.0)}
                              for k, v in s.items()])
        sec = s['full']['s'] * (2 if public else 1) + s['sub1']['s'] + s['sub2']['s']
        return in_bbox(sel['point'], bbox), (4 if public else 3), sec, 3
    T = T_STAR[seed]
    sc = {k: sigmoid_temp(v['logit'][str(seed)], T) for k, v in s.items()}
    if sc['full'] >= TAU_1:
        visited, ex = ('full',), 1
    else:
        m = max(sc['full'], sc['sub1'])
        d01 = math.dist(s['full']['point'], s['sub1']['point'])
        if m >= TAU_2 or (d01 <= AGREE_PX and m >= TAU_AGREE):
            visited, ex = ('full', 'sub1'), 2
        else:
            visited, ex = ('full', 'sub1', 'sub2'), 3
    sel = max(visited, key=lambda k: sc[k])
    seen, sec = set(), 0.0
    for k in visited:
        sec += s[k]['s']
        key = rounded(s[k]['point'])
        if key not in seen:
            seen.add(key)
            sec += s[k]['critic_s'][str(seed)]
    return in_bbox(rounded(s[sel]['point']), bbox), len(visited), sec, ex


def summarize(path):
    recs = [json.loads(l) for f in sorted(Path(path).glob('shard*.jsonl')) for l in f.open()]
    n = len(recs)
    out = {'n': n}
    for name, kw in (('mvp_public', dict(method='mvp', public=True)), ('mvp_merged', dict(method='mvp', public=False))):
        res = [replay(r, **kw) for r in recs]
        out[name] = {'acc': 100 * sum(x[0] for x in res) / n, 'passes': sum(x[1] for x in res) / n,
                     'latency_s': sum(x[2] for x in res) / n}
    seeds = []
    for seed in SEEDS:
        res = [replay(r, 'v2s', seed) for r in recs]
        v = {'acc': 100 * sum(x[0] for x in res) / n, 'passes': sum(x[1] for x in res) / n,
             'latency_s': sum(x[2] for x in res) / n,
             'exit1': 100 * sum(x[3] == 1 for x in res) / n, 'exit2': 100 * sum(x[3] == 2 for x in res) / n}
        out[f'v2s_seed{seed}'] = v
        seeds.append(v)
    out['v2s_mean'] = {k: sum(v[k] for v in seeds) / len(seeds) for k in seeds[0]}
    out['single_view_acc'] = 100 * sum(r['full']['ok'] for r in recs) / n
    out['oracle_acc'] = 100 * sum(r['full']['ok'] or r['sub1']['ok'] or r['sub2']['ok'] for r in recs) / n
    out['stage_seconds'] = {'full': sum(r['full']['s'] for r in recs) / n,
                            'crop': sum(r['sub1']['s'] + r['sub2']['s'] for r in recs) / (2 * n),
                            'critic': sum(r[k]['critic_s']['42'] for r in recs for k in ('full', 'sub1', 'sub2')) / (3 * n)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('validate', help='run all stages for one shard of a split')
    v.add_argument('--out', required=True)
    v.add_argument('--split', default='holdout', choices=['holdout', 'dev', 'all'])
    v.add_argument('--shard', type=int, default=0)
    v.add_argument('--nshards', type=int, default=1)
    v.add_argument('--limit', type=int, default=0)
    s = sub.add_parser('summarize', help='replay the policies on validated shards')
    s.add_argument('--out', required=True)
    args = ap.parse_args()
    if args.cmd == 'validate':
        validate_worker(args)
    else:
        print(json.dumps(summarize(args.out), indent=1))


if __name__ == '__main__':
    main()
