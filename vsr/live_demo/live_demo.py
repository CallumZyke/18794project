"""Live split-screen demo: MVP (top) and V2S (bottom) really run, side by side, one GPU each.

Each lane is a worker process that owns one GPU:
  * MVP: Qwen3-VL-8B through the team's MVPMergedEngine.
  * V2S: the same 8B model plus the GUI-Actor-Verifier-2B + LoRA (seed 42) critic.
The pipelines are in pipeline.py.

How a run works:
  * Both workers load their models and warm up on a 3840x2160 dummy screenshot, so the first live
    run is timed fairly.
  * When the presenter starts an example, both lanes begin at the same monotonic instant.
  * Every stage reports its result (click, raw output, attention map, crop box, critic score) the
    moment it finishes. This process draws the split screen from those events and streams it to a
    browser tab, or to an OpenCV window.

    python live_demo.py --gpus 0,1                     # http://localhost:8765, keys as in make_demo.py
    python live_demo.py --gpus 0,1 --samples excel_macos_3 vscode_macos_26
    python live_demo.py --gpus 0,1 --image shot.png --instruction "open settings"   # no ground truth
Run it in the `jev` env (torch, transformers 4.57, peft, qwen_vl_utils).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

import make_demo as md

HERE = Path(__file__).resolve().parent
INF = float('inf')
LANES = ('mvp', 'v2s')


# ---------------------------------------------------------------- GPU workers
def worker(lane, gpu, baseline, cmd_q, evt_q):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    import pipeline as P

    def send(etype, **kw):
        evt_q.put(dict(lane=lane, type=etype, t=time.monotonic(), **kw))

    try:
        send('status', text='loading models')
        engine = P.load_grounder('cuda:0')
        critic = P.Critic(seeds=(42,), device='cuda:0') if lane == 'v2s' else None
        send('status', text='warming up')
        warm = Image.new('RGB', (3840, 2160), (40, 40, 48))
        for _ in range(2):
            P.full_pass(engine, warm, 'warm up')
            P.crop_pass(engine, warm, (0, 0, 1288, 728), 'warm up')
            if critic is not None:
                critic.logit(warm, (100, 100), 'warm up', 42)
        send('ready', gpu_name=torch.cuda.get_device_name(0), gpu=str(gpu))
    except Exception as e:                       # report and stay alive so the page can show it
        send('fatal', text=f'{type(e).__name__}: {e}')
        return

    while True:
        cmd = cmd_q.get()
        if cmd['type'] == 'quit':
            return
        run_id = cmd['run_id']
        image = Image.open(cmd['image']).convert('RGB')      # decoded before the start signal

        def emit(etype, **kw):          # pipeline passes the stage name as kind=...
            evt_q.put(dict(lane=lane, run_id=run_id, type=etype, t=time.monotonic(), **kw))

        while time.monotonic() < cmd['t_start']:
            time.sleep(0.0005)
        try:
            if lane == 'mvp':
                P.run_mvp(engine, image, cmd['instruction'], emit, public=(baseline == 'public'))
            else:
                P.run_v2s(engine, critic, image, cmd['instruction'], emit)
        except Exception as e:
            emit('error', text=f'{type(e).__name__}: {e}')


# ---------------------------------------------------------------- scene driven by live events
class LiveScene(md.Scene):
    dynamic_axis = True
    zoom_caption = 'zoomed in around the target'

    def __init__(self, ex, image_path, baseline, number, count, thresholds):
        self.ex, self.number, self.count, self.baseline, self.speed = ex, number, count, baseline, 1.0
        self.meta, self.attn, self.thr = None, None, thresholds
        self.image_path = str(image_path)
        self.img = Image.open(image_path).convert('RGB')
        self.shot, self.shot_s = md.fit(self.img, md.SHOT[2], md.SHOT[3])
        self.shot_off = ((md.SHOT[2] - self.shot.width) // 2, (md.SHOT[3] - self.shot.height) // 2)
        self.view_full, self.view_full_s = md.fit(self.img, md.VIEW_AREA[2], md.VIEW_AREA[3])
        self._crop_cache, self._patch_cache, self._zoom_cache = {}, {}, {}
        self.gpu_note = ''
        self.status = ''
        self.reset()
        self.static = self._static()

    def reset(self, run_id=None, t_start=None):
        self.run_id, self.t_start = run_id, t_start
        self.events = {n: [] for n in LANES}
        self._attn = {}                 # lane -> (attention grid, overlay, ghost crop boxes)
        self.T, self.axis_max = INF, 12
        self.lanes = {n: self._build(n, -1.0) for n in LANES}

    def header_notes(self):
        return ['ScreenSpot-Pro holdout · app unseen during development' if self.ex.get('target_bbox')
                else 'custom screenshot · no ground truth',
                self.gpu_note or 'running live, one GPU per method',
                'Qwen3-VL-8B grounder · GUI-Actor-Verifier-2B + LoRA critic (seed 42)']

    def add_event(self, e):
        self.events[e['lane']].append(e)

    def done(self, lane):
        return any(e['type'] in ('done', 'error') for e in self.events[lane])

    def zoom_for(self, lane):
        pts = [lane['slots'][k]['point'] for k in lane['produced']] + [lane['result']['point']]
        return self._zoom_window(pts)

    # -- turn the event log of one lane into the structure the drawing code expects
    def _build(self, name, t):
        evs = self.events[name] if self.t_start is not None else []
        steps, slots, result, total, error = [], {}, None, INF, None
        attn_time = None
        for e in evs:
            et = e['t'] - self.t_start
            if e['type'] == 'stage_start':
                steps.append(dict(kind=e['kind'], slot=e['slot'], start=et, end=INF, reuse=e.get('reuse', False)))
                if e['kind'] == 'crop':
                    slots.setdefault(e['slot'], {}).update(box=e['box'], coverage=e['coverage'])
            elif e['type'] == 'stage_end':
                steps[-1]['end'] = et
                sl = slots.setdefault(e['slot'], {})
                for k in ('point', 'raw', 'tokens', 'score', 'logit'):
                    if k in e:
                        sl[k] = e[k]
                if e.get('attention') is not None:
                    attn_time = et
                    if name not in self._attn:
                        self._attn[name] = self._attention_bundle(e['attention'])
            elif e['type'] == 'done':
                total = et
                steps.append(dict(kind='cluster' if name == 'mvp' else 'decide', slot=None, start=et, end=et))
                bbox = self.ex.get('target_bbox')
                result = dict(point=e['point'], slot=e['slot'], passes=e['passes'], critic=e['critic_calls'],
                              ok=md_in_bbox(e['point'], bbox) if bbox else None, groups=e.get('groups'),
                              exit_stage=e.get('exit_stage'))
            elif e['type'] == 'error':
                error, total = e['text'], et
                result = dict(point=[0, 0], slot='full', passes=0, critic=0, ok=False)
        finished = t >= total
        rows = self._rows(name, steps, slots, result, finished)
        attn = self._attn.get(name)
        return dict(method=name, steps=steps, rows=rows, total=total, result=result, slots=slots,
                    produced=[k for k in ('full', 'sub1', 'sub2') if 'point' in slots.get(k, {})],
                    skipped=[], attn_overlay=attn[1] if attn else None, attn_time=attn_time,
                    ghost_boxes=attn[2] if attn else {}, error=error)

    def _attention_bundle(self, grid):
        import numpy as np
        grid = np.asarray(grid, dtype=np.float64)
        top = [int(i) for i in np.argsort(-grid.ravel(), kind='stable')[:100]]
        overlay = self._attention_overlay(self.shot, grid, top)
        import pipeline as P                     # CPU only: the team's crop ranking on numpy
        crops = P.select_crops(grid, self.img.size)
        return grid, overlay, {k: c['box'] for k, c in zip(('sub1', 'sub2'), crops)}

    def _rows(self, name, steps, slots, result, finished):
        def find(kind, slot):
            return [i for i, s in enumerate(steps) if s['kind'] == kind and s['slot'] == slot]

        def row(match, title, sub_run, sub_done, gauge=None):
            idx = [i for m in match for i in find(*m)]
            r = dict(steps=idx, title=title, sub_run=sub_run, sub_done=sub_done if idx else '', gauge=gauge)
            if finished and not idx:
                r.update(skipped=True, sub_done='skipped')
            return r

        out = (lambda k: md.out_str(slots, k) if 'point' in slots.get(k, {}) else '')
        t1, t2, ta = self.thr['tau_1'], self.thr['tau_2'], self.thr['tau_agree']
        if name == 'mvp':
            public = self.baseline == 'public'
            n = 3 if public else 2
            rows = [row([('full', 'full')], '8B pass 1 · full screenshot', 'predicting a click…', out('full'))]
            if public:
                rows.append(row([('attn', 'full')], '8B pass 2 · same screenshot again',
                                'only to read the attention map…', '2 crops placed over the top-100 attended tokens'))
            rows.append(row([('crop', 'sub1')], f'8B pass {n} · crop 1, upsampled 2×', 'predicting a click…', out('sub1')))
            rows.append(row([('crop', 'sub2')], f'8B pass {n + 1} · crop 2, upsampled 2×', 'predicting a click…',
                            out('sub2')))
            sub = ''
            if result and result.get('groups'):
                big = max(result['groups'], key=len)
                sub = f"largest group {{{', '.join(md.PT_NAME[k] for k in big)}}} → answer {md.PT_NAME[result['slot']]}"
            rows.append(row([('cluster', None)], 'Cluster p0, p1, p2 (14 px)', '', sub))
            if finished:                       # the cluster row is never "skipped"
                rows[-1].pop('skipped', None)
            return rows

        sc = {k: v['score'] for k, v in slots.items() if 'score' in v}
        dec1 = dec2 = ''
        if 'full' in sc:
            s0 = sc['full']
            dec1 = (f"s0 = {s0:.2f} ≥ τ1 = {t1:.2f} → stop, answer p0" if s0 >= t1 else
                    f"s0 = {s0:.2f} < τ1 = {t1:.2f} → look closer")
        if 'full' in sc and 'sub1' in sc:
            m = max(sc['full'], sc['sub1'])
            best = md.PT_NAME[max(('full', 'sub1'), key=lambda k: sc[k])]
            d01 = math.dist(slots['full']['point'], slots['sub1']['point'])
            if m >= t2:
                dec2 = f"max(s0, s1) = {m:.2f} ≥ τ2 = {t2:.2f} → stop, answer {best}"
            elif d01 <= 14 and m >= ta:
                dec2 = f"p0, p1 agree ({d01:.0f} px) and max = {m:.2f} ≥ {ta:.2f} → stop, answer {best}"
            else:
                dec2 = f"max(s0, s1) = {m:.2f} < τ2 = {t2:.2f} → look at crop 2"
        last = ''
        if 'sub2' in sc and result:
            last = (f"p2 = {md.fmt_pt(slots['sub2']['point'])}, s2 = {sc['sub2']:.2f} → "
                    f"answer {md.PT_NAME[result['slot']]}")
        return [row([('full', 'full')], '8B pass 1 · full screenshot',
                    'predicting a click (attention captured in the same pass)…',
                    out('full') + (' + attention' if out('full') else '')),
                row([('critic', 'full')], '2B critic · is p0 the right control?', 'scoring a 500×500 patch around p0…',
                    dec1, gauge=('full', t1)),
                row([('crop', 'sub1')], '8B pass 2 · crop 1, upsampled 2×', 'predicting a click…', out('sub1')),
                row([('critic', 'sub1')], '2B critic · check p1', 'scoring p1…', dec2, gauge=('sub1', t2)),
                row([('crop', 'sub2'), ('critic', 'sub2')], '8B pass 3 · crop 2, then pick best',
                    'predicting and scoring p2…', last)]

    def render(self, t):
        self.lanes = {n: self._build(n, t) for n in LANES}
        totals = [l['total'] for l in self.lanes.values()]
        self.T = max(totals)
        horizon = max([t] + [x for x in totals if x < INF])
        self.axis_max = max(10, 2 * math.ceil((horizon + 1.0) / 2))
        im = super().render(t)
        d = ImageDraw.Draw(im, 'RGBA')
        for name in LANES:
            err = self.lanes[name].get('error')
            if err:
                md.text(d, (md.LANE_X + md.LOG[0] + 18, md.LANE_Y[name] + md.LOG[1] + 330), err[:90], 'semi', 14,
                        md.BAD, 'ls')
        if self.status:
            w = md.text_w(self.status, 'semi', 20) + 40
            x0, y0 = (md.W - w) / 2, md.LANE_Y['v2s'] - 30
            d.rounded_rectangle([x0, y0, x0 + w, y0 + 44], 12, fill=(28, 28, 32, 235))
            md.text(d, (md.W / 2, y0 + 22), self.status, 'semi', 20, (255, 255, 255), 'mm')
        return im


def md_in_bbox(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


# ---------------------------------------------------------------- player: presenter keys + runs
class LivePlayer:
    HOLD_S = 6.0

    def __init__(self, scenes, cmd_qs, evt_q, auto=False, loop=False, gpus=('?', '?'), once=False):
        self.items = list(scenes) + ['end']
        self.cmd_qs, self.evt_q = cmd_qs, evt_q
        self.auto, self.loop, self.quit, self.once = auto or once, loop, False, once
        self.lock = threading.Lock()
        self.ready, self.busy, self.fatal = {}, {n: None for n in LANES}, {}
        self.status = {n: 'starting' for n in LANES}
        self.gpus, self.gpu_name = gpus, ''
        self.run_id, self.history = 0, []
        self.idx, self.entered, self.state = 0, time.monotonic(), 'ready'
        self.done_at = None

    # -- events from the workers
    def _drain(self):
        while True:
            try:
                e = self.evt_q.get_nowait()
            except queue.Empty:
                return
            lane = e['lane']
            if e['type'] == 'status':
                self.status[lane] = e['text']
            elif e['type'] == 'ready':
                self.ready[lane], self.gpu_name = True, e['gpu_name']
                self.status[lane] = 'ready'
            elif e['type'] == 'fatal':
                self.fatal[lane] = e['text']
                print(f'[{lane}] FATAL {e["text"]}', flush=True)
            else:
                if e['type'] in ('done', 'error') and self.busy.get(lane) == e.get('run_id'):
                    self.busy[lane] = None
                if e['type'] == 'error':
                    print(f'[{lane}] error: {e["text"]}', flush=True)
                item = self.items[self.idx]
                if item != 'end' and e.get('run_id') == item.run_id:
                    item.add_event(e)

    def status_json(self):
        with self.lock:
            self._tick(time.monotonic())
            item = self.items[self.idx]
            return dict(ready=self.ready, status=self.status, fatal=self.fatal, busy=self.busy, idx=self.idx,
                        item='end' if item == 'end' else item.ex['sample_id'], state=self.state,
                        run_id=self.run_id, gpu_name=self.gpu_name,
                        history=[dict(sample=h['example']['sample_id'],
                                      mvp=dict(total=h['mvp']['total'], ok=h['mvp']['result']['ok'],
                                               passes=h['mvp']['result']['passes'],
                                               stages=[(s['kind'], s['slot'], round(s['end'] - s['start'], 3))
                                                       for s in h['mvp']['steps']],
                                               point=h['mvp']['result']['point']),
                                      v2s=dict(total=h['v2s']['total'], ok=h['v2s']['result']['ok'],
                                               passes=h['v2s']['result']['passes'],
                                               exit=h['v2s']['result'].get('exit_stage'),
                                               stages=[(s['kind'], s['slot'], round(s['end'] - s['start'], 3))
                                                       for s in h['v2s']['steps']],
                                               point=h['v2s']['result']['point'],
                                               scores={k: v.get('score') for k, v in h['v2s']['slots'].items()}))
                                 for h in self.history])

    def _can_start(self):
        return all(self.ready.get(n) for n in LANES) and not any(self.busy.values())

    def _start(self, now):
        sc = self.items[self.idx]
        self.run_id += 1
        t_start = now + 0.3
        sc.reset(self.run_id, t_start)
        for n in LANES:
            self.busy[n] = self.run_id
            self.cmd_qs[n].put(dict(type='run', run_id=self.run_id, image=sc.image_path,
                                    instruction=sc.ex['instruction'], t_start=t_start))
        self.state, self.done_at = 'running', None

    def _enter(self, idx, now):
        self.idx = max(0, min(idx, len(self.items) - 1))
        self.entered, self.state, self.done_at = now, 'ready', None
        item = self.items[self.idx]
        if item != 'end':
            item.reset()

    def key(self, action, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            self._tick(now)
            item = self.items[self.idx]
            if action in ('space', 'advance', 'restart') and item != 'end':
                if self.state == 'ready' or action == 'restart':
                    if self._can_start():
                        self._start(now)
                    return
                if action == 'advance' and self.state == 'done':
                    self._enter(self.idx + 1, now)
                return
            if action in ('advance', 'next'):
                if item == 'end' and self.loop:
                    self._enter(0, now)
                elif item != 'end':
                    self._enter(self.idx + 1, now)
            elif action == 'prev':
                self._enter(self.idx - 1, now)
            elif action == 'auto':
                self.auto = not self.auto
            elif action == 'quit':
                self.quit = True

    def _tick(self, now):
        """Read worker events, notice finished runs, apply auto-play. Caller holds the lock."""
        self._drain()
        item = self.items[self.idx]
        if item != 'end' and self.state == 'running' and all(item.done(n) for n in LANES):
            self.state, self.done_at = 'done', now
            lanes = {n: item._build(n, INF) for n in LANES}
            self.history.append(dict(example=item.ex, mvp=lanes['mvp'], v2s=lanes['v2s']))
        if self.auto:
            if item != 'end' and self.state == 'ready' and now - self.entered > 1.0 and self._can_start():
                self._start(now)
            elif item != 'end' and self.state == 'done' and now - self.done_at > self.HOLD_S:
                self._enter(self.idx + 1, now)
            elif item == 'end' and self.loop and now - self.entered > 9.0:
                self._enter(0, now)
            elif item == 'end' and self.once and now - self.entered > 9.0:
                self.quit = True

    def all_ready(self):
        return all(self.ready.get(n) for n in LANES)

    def frame(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            self._tick(now)
            item = self.items[self.idx]
            if item == 'end':
                return live_end_card(now - self.entered, self.history, self.gpu_name)
            note = (f'running live now · MVP on GPU {self.gpus[0]}, V2S on GPU {self.gpus[1]}'
                    + (f' ({self.gpu_name})' if self.gpu_name else ''))
            if note != item.gpu_note:            # the page header is pre-rendered
                item.gpu_note = note
                item.static = item._static()
            if self.fatal:
                item.status = 'worker failed: ' + '; '.join(f'{k}: {v}' for k, v in self.fatal.items())[:110]
            elif not all(self.ready.get(n) for n in LANES):
                item.status = ('loading models — ' + ', '.join(f'{n.upper()} {self.status[n]}' for n in LANES))
            elif self.state == 'ready' and any(self.busy.values()):
                item.status = 'waiting for the GPUs to finish the previous run…'
            elif self.state == 'ready':
                item.status = 'ready · press space to start both pipelines'
            else:
                item.status = ''
            t = (now - item.t_start) if (self.state != 'ready' and item.t_start is not None) else -1e-3
            return item.render(t)


class Recorder:
    """Writes the frames the server renders to an mp4 with video time = wall-clock time (frames are
    repeated if rendering falls behind). Starts once both GPU workers are ready."""

    def __init__(self, path, fps, player):
        import subprocess
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            import shutil
            exe = shutil.which('ffmpeg')
        self.path, self.fps, self.player, self.t0, self.n = path, fps, player, None, 0
        self.lock, self.closed = threading.Lock(), False
        self.proc = subprocess.Popen(
            [exe, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{md.W}x{md.H}',
             '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
             '-movflags', '+faststart', str(path)], stdin=subprocess.PIPE)

    def __call__(self, img):
        if self.t0 is None and not self.player.all_ready():
            return
        with self.lock:
            if self.closed:
                return
            now = time.monotonic()
            self.t0 = now if self.t0 is None else self.t0
            data = img.tobytes()
            while self.n < int((now - self.t0) * self.fps) + 1:
                self.proc.stdin.write(data)
                self.n += 1

    def close(self):
        with self.lock:
            self.closed = True
            self.proc.stdin.close()
        self.proc.wait()
        print(f'recorded {self.path}: {self.n} frames, {self.n / self.fps:.1f} s', flush=True)


def live_end_card(t, history, gpu_name):
    im = Image.new('RGB', (md.W, md.H), md.BG)
    d = ImageDraw.Draw(im)
    md.text(d, (md.W / 2, 200), 'Live runs in this session', 'bold', 40, md.INK, 'mm')
    md.text(d, (md.W / 2, 250), f'measured wall-clock time, one {gpu_name or "GPU"} per method', 'reg', 22,
            md.MUTED, 'mm')
    cols = [260, 1020, 1300, 1580]
    y = 330
    for x, h in zip(cols, ['instruction', 'MVP', 'V2S', 'saved']):
        md.text(d, (x, y), h, 'semi', 24, md.MUTED, 'lm' if x == cols[0] else 'mm')
    y += 30
    d.line([(cols[0] - 20, y), (1680, y)], fill=md.BORDER, width=2)
    for h in history[-8:]:
        y += 54
        mv, vs = h['mvp'], h['v2s']
        instr = h['example']['instruction']
        md.text(d, (cols[0], y), f"“{instr[:44]}{'…' if len(instr) > 44 else ''}”", 'semi', 24, md.INK, 'lm')
        for x, lane in ((cols[1], mv), (cols[2], vs)):
            ok = lane['result']['ok'] if lane['result'] else None
            mark = '' if ok is None else (' ✓' if ok else ' ✗')
            md.text(d, (x, y), f"{lane['total']:.2f} s{mark}", 'mono', 26,
                    md.INK if ok is None else md.GOOD if ok else md.BAD, 'mm')
        md.text(d, (cols[3], y), f"{mv['total'] - vs['total']:+.2f} s", 'mono', 26, md.INK, 'mm')
    if not history:
        md.text(d, (md.W / 2, 430), 'no runs yet', 'reg', 24, md.MUTED, 'mm')
    y += 70
    md.text(d, (md.W / 2, y), 'Paper (520 holdout queries, L4 replay): same accuracy 61.54%, 2.21 vs 4 passes of '
            'the 8B grounder, 9.0 s vs 16.0 s per query.', 'reg', 22, md.INK, 'mm')
    summ = HERE / 'runs' / 'holdout' / 'summary.json'      # pipeline.py validate + summarize, same code
    if summ.exists():
        s = json.loads(summ.read_text())
        v, m = s['v2s_mean'], s['mvp_public']
        md.text(d, (md.W / 2, y + 40),
                f"This pipeline on all {s['n']} holdout queries (L40): MVP {m['acc']:.2f}% at {m['latency_s']:.1f} s, "
                f"V2S {v['acc']:.2f}% with {v['passes']:.2f} passes at {v['latency_s']:.1f} s.",
                'reg', 22, md.INK, 'mm')
    return md.fade(im, t, INF)


# ---------------------------------------------------------------- examples
def load_examples(args):
    thresholds = {'tau_1': 0.77, 'tau_2': 0.57, 'tau_agree': 0.46}
    out = []
    if args.image:
        img = Image.open(args.image)
        ex = dict(sample_id='custom', application='custom screenshot', platform='', instruction=args.instruction,
                  img_size=list(img.size), target_bbox=None, target_area_ratio=None)
        out.append((ex, Path(args.image)))
    assets = HERE / 'assets'
    cached = ({e['sample_id']: e for e in json.loads((assets / 'examples.json').read_text())['examples']}
              if (assets / 'examples.json').exists() else {})
    default = list(cached) or ['excel_macos_3', 'linux_common_linux_15']     # the two demo examples
    ids = args.samples if args.samples else ([] if args.image else default)
    meta = None
    for sid in ids:
        if sid in cached:
            out.append((cached[sid], assets / cached[sid]['image']))
            continue
        if meta is None:
            import pipeline as P
            meta = {r['sample_id']: r for r in P.load_meta('all')}
            images = P.IMAGES
        r = meta[sid]
        out.append((dict(sample_id=sid, application=r['application'], platform=r['platform'],
                         instruction=r['instruction'], img_size=r['img_size'], target_bbox=r['target_bbox'],
                         target_area_ratio=r['target_area_ratio']), images / r['img_filename']))
    return [LiveScene(ex, path, args.baseline, i + 1, len(out), thresholds) for i, (ex, path) in enumerate(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus', default='0,1', help='two GPU ids: MVP lane, V2S lane')
    ap.add_argument('--samples', nargs='*', help='ScreenSpot-Pro sample ids (default: the two demo examples)')
    ap.add_argument('--image', help='a custom screenshot (no ground truth)')
    ap.add_argument('--instruction', help='instruction for --image')
    ap.add_argument('--baseline', choices=['public', 'merged'], default='public')
    ap.add_argument('--serve', type=int, default=8765, metavar='PORT', help='browser mode port (default)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--window', action='store_true', help='OpenCV window instead of the browser')
    ap.add_argument('--auto', action='store_true', help='run the examples back to back without key presses')
    ap.add_argument('--loop', action='store_true')
    ap.add_argument('--once', action='store_true', help='auto-run every example once, show the end card, exit')
    ap.add_argument('--record', help='also save what is shown to this mp4 (real time, from when the models are ready)')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--quality', type=int, default=85, help='JPEG quality of the browser stream (lower = less bandwidth)')
    args = ap.parse_args()
    if args.image and not args.instruction:
        ap.error('--image needs --instruction')

    gpus = args.gpus.split(',')
    assert len(gpus) == 2, '--gpus needs two ids'
    scenes = load_examples(args)
    ctx = mp.get_context('spawn')
    evt_q = ctx.Queue()
    cmd_qs = {n: ctx.Queue() for n in LANES}
    procs = [ctx.Process(target=worker, args=(n, g, args.baseline, cmd_qs[n], evt_q), daemon=True)
             for n, g in zip(LANES, gpus)]
    for p in procs:
        p.start()
    player = LivePlayer(scenes, cmd_qs, evt_q, auto=args.auto, loop=args.loop, gpus=gpus, once=args.once)
    recorder = Recorder(args.record, args.fps, player) if args.record else None
    try:
        if args.window:
            md.run_window(player, fps=args.fps)
        else:
            md.run_server(player, port=args.serve, host=args.host, fps=args.fps, quality=args.quality,
                          on_frame=recorder)
    finally:
        if recorder is not None:
            recorder.close()
        for n in LANES:
            cmd_qs[n].put(dict(type='quit'))
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


if __name__ == '__main__':
    main()
