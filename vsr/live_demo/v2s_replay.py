"""Per-query replay of MVP and V2S from the paper's paired L4 rerun cache.

Everything comes from `Final Report/data/v15_overnight/raw_jsonl/zoom_full_candidates.jsonl`
(stage outputs, critic logits and per-stage L4 timings for the 1,026 Fold-1/Fold-2 queries) and
`Final Report/data/raw_jsonl/all_candidates.jsonl` (instruction, image file, UI type).
The policy and latency code follows `run_v15_overnight_eval.py`:

  * MVP-Merged: full pass + crop 1 + crop 2, MVP's 14 px L_inf clique clustering.
  * MVP (public code): the same outputs with one extra full-image pass for attention.
  * V2S (two exits, Initial Hybrid, 2.0x crops): tau_1 = 0.77, tau_2 = 0.57, tau_agree = 0.46,
    critic scores sigmoid(logit / T*_seed); the critic runs once per distinct rounded coordinate.
  * Latency = sum of the measured stage times (full pass, crop passes, critic calls).

`python v2s_replay.py` checks the aggregates against Table 3 of the paper and ranks the holdout
queries by the per-query time saving of V2S over MVP.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _first(env, *candidates):
    import os
    if os.environ.get(env):
        return Path(os.environ[env])
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


# the paper cache lives in the Overleaf copy (Final Report/data/...); all_candidates is also in the team repo
ZOOM_JSONL = _first('ZOOM_JSONL', HERE.parent / 'Final Report/data/v15_overnight/raw_jsonl/zoom_full_candidates.jsonl',
                    HERE / 'cache' / 'zoom_full_candidates.jsonl')
META_JSONL = _first('SSPRO_META', HERE.parent / 'Final Report/data/raw_jsonl/all_candidates.jsonl',
                    HERE.parent / 'artifacts' / 'all_candidates.jsonl')

SEEDS = (42, 1024, 2026)
TAU_1, TAU_2, TAU_AGREE, AGREE_PX = 0.77, 0.57, 0.46, 14.0
ZOOM = '2.0'


def sigmoid_temp(logit, temperature):
    z = max(-60.0, min(60.0, logit / temperature))
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def in_bbox(point, bbox):
    return bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]


def rounded(point):
    return int(round(point[0])), int(round(point[1]))


def mvp_knn_select(candidates, threshold=14):
    """MVP's mutual L_inf (<= 14 px) clique clustering with group-size and coverage tie-break."""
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
    return {'point': list(rounded(best['point'])), 'stage': best['stage'], 'group_size': len(best_group),
            'groups': [[c['stage'] for c in g] for g in groups]}


def load_records():
    meta = {}
    for line in META_JSONL.open(encoding='utf-8'):
        r = json.loads(line)
        meta[r['sample_id']] = r
    records = []
    for line in ZOOM_JSONL.open(encoding='utf-8'):
        row = json.loads(line)
        m = meta[row['sample_id']]
        z = row['zoom_results'][ZOOM]
        bbox = [float(v) for v in row['target_bbox']]
        slots = {
            'full': {'point': [float(v) for v in row['full']['point']], 'coverage': 0.0,
                     'ms': float(row['full']['full_ms_gpu']), 'logits': row['full']['critic_logits'],
                     'critic_ms': float(row['full']['critic_ms']), 'box': [0, 0, *row['img_size']],
                     'tokens': row['full']['visual_tokens'], 'raw': row['full']['pred_norm']},
        }
        for k in ('sub1', 'sub2'):
            slots[k] = {'point': [float(v) for v in z[k]['point']], 'coverage': float(row[f'{k}_coverage']),
                        'ms': float(z[k]['crop_ms']), 'logits': z[k]['critic_logits'],
                        'critic_ms': float(z[k]['critic_ms']), 'box': row[f'{k}_box'],
                        'tokens': z[k]['visual_tokens'], 'raw': z[k]['pred_norm']}
        for s in slots.values():
            s['ok'] = in_bbox(s['point'], bbox)
        records.append({
            'sample_id': row['sample_id'], 'fold': row['fold'], 'split_role': row['split_role'],
            'app_group': row['app_group'], 'application': m['application'], 'platform': m['platform'],
            'ui_type': row['ui_type'], 'instruction': m['instruction'], 'img_filename': m['img_filename'],
            'img_size': row['img_size'], 'target_bbox': bbox, 'target_area_ratio': row['target_area_ratio'],
            't_opts': {int(k): float(v) for k, v in row['t_opts'].items()}, 'slots': slots,
            'mvp_merged_point_cached': z['mvp_merged_point'],
        })
    return records


def replay_mvp(rec):
    s = rec['slots']
    sel = mvp_knn_select([{'stage': k, 'point': s[k]['point'], 'coverage': s[k]['coverage']}
                          for k in ('full', 'sub1', 'sub2')])
    t_merged = s['full']['ms'] + s['sub1']['ms'] + s['sub2']['ms']
    return {'point': sel['point'], 'stage': sel['stage'], 'groups': sel['groups'],
            'ok': in_bbox(sel['point'], rec['target_bbox']),
            'ms_merged': t_merged, 'ms_public': t_merged + s['full']['ms'],
            'passes_merged': 3, 'passes_public': 4}


def replay_v2s(rec, seed=42, tau_1=TAU_1, tau_2=TAU_2, tau_agree=TAU_AGREE, agree_px=AGREE_PX):
    s = rec['slots']
    temp = rec['t_opts'][seed]
    score = {k: sigmoid_temp(float(s[k]['logits'][str(seed)]), temp) for k in s}
    if score['full'] >= tau_1:
        exit_stage, visited, sel = 1, ('full',), 'full'
    else:
        p0, p1 = s['full']['point'], s['sub1']['point']
        d01 = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
        m = max(score['full'], score['sub1'])
        if m >= tau_2 or (d01 <= agree_px and m >= tau_agree):
            exit_stage, visited = 2, ('full', 'sub1')
        else:
            exit_stage, visited = 3, ('full', 'sub1', 'sub2')
        sel = max(visited, key=lambda k: score[k])
    # timeline: 8B pass for every visited slot, critic once per distinct rounded coordinate
    events, seen = [], set()
    for k in visited:
        events.append({'kind': '8b', 'slot': k, 'ms': s[k]['ms']})
        rp = rounded(s[k]['point'])
        if rp in seen:
            events.append({'kind': 'critic_reuse', 'slot': k, 'ms': 0.0})
        else:
            seen.add(rp)
            events.append({'kind': 'critic', 'slot': k, 'ms': s[k]['critic_ms']})
    return {'exit_stage': exit_stage, 'selected': sel, 'point': list(rounded(s[sel]['point'])),
            'ok': s[sel]['ok'], 'scores': score, 'visited': list(visited), 'events': events,
            'ms': sum(e['ms'] for e in events), 'passes': len(visited),
            'critic_calls': sum(e['kind'] == 'critic' for e in events)}


def summarize(records):
    n = len(records)
    mvp = [replay_mvp(r) for r in records]
    out = {'n': n,
           'mvp_acc': 100 * sum(m['ok'] for m in mvp) / n,
           'mvp_merged_s': sum(m['ms_merged'] for m in mvp) / n / 1000,
           'mvp_public_s': sum(m['ms_public'] for m in mvp) / n / 1000,
           'mvp_matches_cache': sum(m['point'] == list(map(int, r['mvp_merged_point_cached']))
                                    for m, r in zip(mvp, records))}
    for seed in SEEDS:
        v = [replay_v2s(r, seed) for r in records]
        out[f'v2s_{seed}'] = {
            'acc': 100 * sum(x['ok'] for x in v) / n,
            'passes': sum(x['passes'] for x in v) / n,
            'exit1': 100 * sum(x['exit_stage'] == 1 for x in v) / n,
            'exit2': 100 * sum(x['exit_stage'] == 2 for x in v) / n,
            'latency_s': sum(x['ms'] for x in v) / n / 1000}
    return out


def export_assets(records, sample_ids, image_root, out_dir, seed, summ):
    """Write the chosen examples (stage outputs, scores, timings) and their screenshots to out_dir."""
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r['sample_id']: r for r in records}
    # rank by time saved among holdout queries that both methods answer correctly
    ranks = {}
    for key in ('ms_public', 'ms_merged'):
        elig = []
        for r in records:
            if r['fold'] != 2:
                continue
            m, v = replay_mvp(r), replay_v2s(r, seed)
            if m['ok'] and v['ok']:
                elig.append((m[key] - v['ms'], r['sample_id']))
        elig.sort(reverse=True)
        ranks[key] = {sid: (i + 1, len(elig)) for i, (_, sid) in enumerate(elig)}
    examples = []
    for sid in sample_ids:
        r = by_id[sid]
        src = Path(image_root) / r['img_filename']
        dst = out_dir / f'{sid}.png'
        shutil.copyfile(src, dst)
        v = replay_v2s(r, seed)
        slots = {k: {kk: s[kk] for kk in ('point', 'ok', 'ms', 'critic_ms', 'box', 'coverage', 'tokens', 'raw')}
                 for k, s in r['slots'].items()}
        for k in slots:
            slots[k]['score'] = v['scores'][k]
        examples.append({
            'sample_id': sid, 'application': r['application'], 'platform': r['platform'],
            'instruction': r['instruction'], 'image': dst.name, 'img_size': r['img_size'],
            'target_bbox': r['target_bbox'], 'target_area_ratio': r['target_area_ratio'], 'ui_type': r['ui_type'],
            'slots': slots, 'mvp': replay_mvp(r), 'v2s': v,
            'saving_rank': {k.replace('ms_', ''): ranks[k].get(sid) for k in ranks},
            'v2s_all_seeds': {s: {k: replay_v2s(r, s)[k] for k in ('exit_stage', 'selected', 'ok', 'ms')}
                              for s in SEEDS}})
    meta = {'seed': seed, 'thresholds': {'tau_1': TAU_1, 'tau_2': TAU_2, 'tau_agree': TAU_AGREE,
                                         'agree_px': AGREE_PX, 'zoom': ZOOM},
            'holdout_summary': summ, 'examples': examples}
    (out_dir / 'examples.json').write_text(json.dumps(meta, indent=1))
    print(f'wrote {out_dir / "examples.json"} and {len(examples)} screenshots')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--top', type=int, default=15)
    ap.add_argument('--export', nargs='*', default=None, metavar='SAMPLE_ID',
                    help='write these holdout examples to --assets for make_demo.py')
    ap.add_argument('--image_root', default=str(Path.home() / '18794/project/data/screenspot-pro/images'),
                    help='ScreenSpot-Pro images folder')
    ap.add_argument('--assets', default=str(HERE / 'assets'))
    args = ap.parse_args()

    records = load_records()
    holdout = [r for r in records if r['fold'] == 2]
    summ = summarize(holdout)
    if args.export:
        export_assets(records, args.export, args.image_root, Path(args.assets), args.seed, summ)
        return
    print(f"Holdout n={summ['n']}  (paper Table 3: MVP-Merged 61.54% 11.57 s, MVP 15.96 s; "
          f"V2S two exits 61.54±0.33% 2.21 passes 25.5%/27.9% exits 9.00 s)")
    print(f"  MVP / MVP-Merged acc {summ['mvp_acc']:.2f}%  latency merged {summ['mvp_merged_s']:.2f} s, "
          f"public {summ['mvp_public_s']:.2f} s  (cached MVP point reproduced {summ['mvp_matches_cache']}/{summ['n']})")
    seeds = [summ[f'v2s_{s}'] for s in SEEDS]
    for s, v in zip(SEEDS, seeds):
        print(f"  V2S seed {s}: acc {v['acc']:.2f}%  passes {v['passes']:.2f}  exit1 {v['exit1']:.1f}%  "
              f"exit2 {v['exit2']:.1f}%  latency {v['latency_s']:.2f} s")
    mean = {k: sum(v[k] for v in seeds) / 3 for k in seeds[0]}
    print(f"  V2S 3-seed mean: acc {mean['acc']:.2f}%  passes {mean['passes']:.2f}  exit1 {mean['exit1']:.1f}%  "
          f"exit2 {mean['exit2']:.1f}%  latency {mean['latency_s']:.2f} s")

    # rank holdout queries by time saved against MVP (public code); both methods correct and the
    # V2S decision identical for all three critic seeds, so the example does not hinge on one seed
    rows = []
    for r in holdout:
        m = replay_mvp(r)
        vs = [replay_v2s(r, s) for s in SEEDS]
        v = vs[SEEDS.index(args.seed)]
        stable = len({(x['exit_stage'], x['selected']) for x in vs}) == 1
        rows.append((m['ms_public'] - v['ms'], r, m, v, stable))
    rows.sort(key=lambda t: t[0], reverse=True)
    print(f"\nTop holdout queries by time saved vs MVP (seed {args.seed}); "
          "columns: saved | MVP s | merged s | V2S s | exit | MVP ok | V2S ok | seed-stable | ui | size | instruction")
    shown = 0
    for saved, r, m, v, stable in rows:
        if not (m['ok'] and v['ok'] and stable):
            continue
        print(f"  {saved/1000:5.2f}  {m['ms_public']/1000:5.2f}  {m['ms_merged']/1000:5.2f}  {v['ms']/1000:5.2f}  "
              f"E{v['exit_stage']}  {int(m['ok'])} {int(v['ok'])}  {int(stable)}  {r['ui_type']:4s}  "
              f"{r['img_size'][0]}x{r['img_size'][1]}  {r['sample_id']:24s} {r['instruction'][:60]}")
        shown += 1
        if shown >= args.top:
            break


if __name__ == '__main__':
    main()
