"""Split-screen demo video: MVP (top) vs V2S (bottom) on ScreenSpot-Pro holdout queries.

Both lanes start at t = 0 and advance in real time (1x). Every click, crop box and critic score
shown is the cached output of the paper's paired L4 rerun, and every stage lasts exactly as long as
it took for that query on the NVIDIA L4 (see v2s_replay.py, which reproduces Table 3). The
first-pass attention map (assets/attention_*.json) is recomputed by compute_attention.py with the
same model and MVP code, since the paper's cache keeps only the crop boxes it produced.

    python v2s_replay.py --export excel_macos_3 linux_common_linux_15   # writes assets/
    CUDA_VISIBLE_DEVICES=0 python compute_attention.py                    # attention maps (env jev)
    python make_demo.py --out v2s_vs_mvp_demo.mp4                         # renders the video
    python make_demo.py --preview 10 30 60                                # PNG stills at these times
Real-time playback with presenter keys (space start/pause, right arrow next, left arrow previous):
    python make_demo.py --live [--fullscreen]      # OpenCV window, on a machine with a display
    python make_demo.py --serve [PORT]             # browser tab at http://localhost:8765
    add --auto (--loop) to play everything without key presses.
Options: --baseline merged (3-pass MVP-Merged instead of MVP's public 4-pass code), --speed 2.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 30

# ---------------------------------------------------------------- style
BG = (243, 243, 240)
PANEL = (255, 255, 255)
BORDER = (218, 218, 222)
INK = (28, 28, 32)
MUTED = (112, 112, 120)
FAINT = (190, 190, 196)
MVP_C = (64, 104, 170)
V2S_C = (214, 84, 52)
GOOD = (30, 150, 70)
BAD = (200, 40, 40)
TARGET = (20, 170, 70)
SEG = {'full': (58, 70, 92), 'attn': (150, 158, 172), 'crop': (102, 130, 184), 'critic': (236, 166, 40)}
PT = {'full': (0, 150, 165), 'sub1': (200, 45, 140), 'sub2': (125, 80, 205)}
PT_NAME = {'full': 'p0', 'sub1': 'p1', 'sub2': 'p2'}

FONTS = HERE / 'fonts'          # bundled copies (see fonts/README.txt), so any machine renders the same
FONT_FILES = {
    'reg': [FONTS / 'OpenSans-Regular.ttf', 'DejaVuSans.ttf', 'Arial.ttf'],
    'semi': [FONTS / 'OpenSans-Semibold.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf'],
    'bold': [FONTS / 'OpenSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'Arial Bold.ttf'],
    'mono': [FONTS / 'SourceCodePro-Semibold.otf', 'DejaVuSansMono-Bold.ttf', 'Menlo.ttc', 'Courier New.ttf'],
    # glyphs missing from Open Sans (check mark, cross, arrow) are drawn with DejaVu
    'sym': [FONTS / 'DejaVuSans.ttf', 'DejaVuSans.ttf', 'Arial Unicode.ttf'],
    'symb': [FONTS / 'DejaVuSans-Bold.ttf', 'DejaVuSans-Bold.ttf', 'Arial Unicode.ttf'],
}
SYMBOLS = set('✓✗→')
_fonts = {}


def font(kind, size):
    key = (kind, size)
    if key not in _fonts:
        for path in FONT_FILES[kind]:
            try:
                _fonts[key] = ImageFont.truetype(str(path), size)
                break
            except OSError:
                continue
        else:
            _fonts[key] = ImageFont.load_default(size=size)
    return _fonts[key]


def mix(c1, c2, a):
    """a = 0 -> c1, a = 1 -> c2"""
    return tuple(int(round(x + (y - x) * a)) for x, y in zip(c1, c2))


def _runs(s, kind, size):
    """Split s into runs drawn with the main font or the symbol font."""
    runs = []
    for ch in s:
        sym = ch in SYMBOLS
        if runs and runs[-1][0] == sym:
            runs[-1][1] += ch
        else:
            runs.append([sym, ch])
    sym_kind = 'sym' if kind in ('reg', 'mono') else 'symb'
    return [(font(sym_kind if sym else kind, size), part) for sym, part in runs]


def text(d, xy, s, kind='reg', size=16, fill=INK, anchor='la', halo=0):
    """Draw text; anchor as in PIL (horizontal l/m/r, vertical a/m/s/d). halo = white outline width.
    Rendered strings are cached as RGBA tiles: glyph rasterisation dominates the frame time, and
    almost every string repeats from frame to frame (live playback needs ~20 ms frames)."""
    if not s:
        return
    target = getattr(d, '_image', None)        # the image behind the ImageDraw (private in Pillow)
    if target is None:
        _draw_text(d, xy, s, kind, size, tuple(fill), anchor, halo)
        return
    tile, dx, dy = _text_tile(s, kind, size, tuple(fill), anchor, halo)
    if tile is not None:
        target.paste(tile, (int(round(xy[0] + dx)), int(round(xy[1] + dy))), tile)


@functools.lru_cache(maxsize=4096)
def _text_tile(s, kind, size, fill, anchor, halo):
    w = int(text_w(s, kind, size)) + 2 * halo + 8
    h = 4 * size + 4 * halo + 8
    ox, oy = w + 4, h // 2 + 4                         # anchor point, with room on every side
    canvas = Image.new('RGBA', (2 * w + 8, h + 8), (0, 0, 0, 0))
    _draw_text(ImageDraw.Draw(canvas), (ox, oy), s, kind, size, fill, anchor, halo)
    box = canvas.getbbox()
    if box is None:
        return None, 0, 0
    return canvas.crop(box), box[0] - ox, box[1] - oy


def _draw_text(d, xy, s, kind, size, fill, anchor, halo):
    extra = dict(stroke_width=halo, stroke_fill=PANEL + ((fill[3],) if len(fill) == 4 else ())) if halo else {}
    runs = _runs(s, kind, size)
    if len(runs) == 1:
        d.text(xy, s, font=runs[0][0], fill=fill, anchor=anchor, **extra)
        return
    # mixed fonts: place every run on a common baseline computed from the main font
    ascent, descent = font(kind, size).getmetrics()
    x, y = xy
    total = sum(f.getlength(p) for f, p in runs)
    x -= {'l': 0, 'm': total / 2, 'r': total}[anchor[0]]
    y += {'a': ascent, 't': ascent, 'm': (ascent - descent) / 2, 's': 0, 'd': -descent}[anchor[1]]
    for f, p in runs:
        d.text((x, y), p, font=f, fill=fill, anchor='ls', **extra)
        x += f.getlength(p)


def text_w(s, kind, size):
    return sum(f.getlength(p) for f, p in _runs(s, kind, size))


def fit(img, w, h, upscale=True):
    s = min(w / img.width, h / img.height)
    if not upscale:
        s = min(s, 1.0)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS), s


def fmt_pt(p):
    return f'({int(round(p[0]))}, {int(round(p[1]))})'


def critic_patch(img, point, crop_size=500, radius=7, width=3):
    """Exactly the critic's input (team code: src/critic.py render_gui_actor_native_crop500): a
    500x500 patch centred on the rounded click, padded with black off-screen, hollow red circle."""
    cx, cy = int(round(point[0])), int(round(point[1]))
    half = crop_size // 2
    left, top = cx - half, cy - half
    canvas = Image.new('RGB', (crop_size, crop_size), (0, 0, 0))
    src = (max(0, left), max(0, top), min(img.width, left + crop_size), min(img.height, top + crop_size))
    if src[2] > src[0] and src[3] > src[1]:
        canvas.paste(img.crop(src), (src[0] - left, src[1] - top))
    ImageDraw.Draw(canvas).ellipse([half - radius, half - radius, half + radius, half + radius],
                                   outline=(255, 0, 0), width=width)
    return canvas


def qwen_visual_tokens(width, height, factor=32, min_pixels=3136, max_pixels=4096 * 2160):
    """Visual tokens Qwen3-VL-8B gets for an image (qwen_vl_utils.smart_resize at the MVP settings)."""
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return (h // factor) * (w // factor)


def out_str(slots, k):
    """'output "(935, 194)" -> p0 = (3590, 419)': the 8B model's raw 0-1000 output and the pixel click."""
    raw = slots[k].get('raw')
    if raw is None:
        return f"click {PT_NAME[k]} = {fmt_pt(slots[k]['point'])}"
    where = '' if k == 'full' else ' in the crop'
    shown = raw.strip()[:24] if isinstance(raw, str) else f'({raw[0]}, {raw[1]})'   # live text / cached pair
    return f"output “{shown}”{where} → {PT_NAME[k]} = {fmt_pt(slots[k]['point'])}"


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def draw_icon(d, cx, cy, state, color, t):
    r = 10
    if state == 'done':
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        d.line([(cx - 5, cy), (cx - 1, cy + 4), (cx + 5, cy - 4)], fill=PANEL, width=3)
    elif state == 'running':
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=mix(color, PANEL, 0.6), width=3)
        a = (t * 360 * 0.9) % 360
        d.arc([cx - r, cy - r, cx + r, cy + r], a, a + 100, fill=color, width=3)
    elif state == 'skipped':
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=FAINT, width=2)
        d.line([(cx - 5, cy), (cx + 5, cy)], fill=FAINT, width=2)
    else:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=FAINT, width=2)


def draw_marker(d, x, y, color, label=None, r=6, pulse=0.0, hollow=False):
    if pulse > 0:
        rr = r + 18 * pulse
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=color, width=2)
    if hollow:
        d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], outline=PANEL, width=5)
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=3)
    else:
        d.ellipse([x - r - 2, y - r - 2, x + r + 2, y + r + 2], fill=PANEL)
        d.ellipse([x - r, y - r, x + r, y + r], fill=color)
    if label:
        text(d, (x + r + 4, y - r - 2), label, 'bold', 15, color, 'ls', halo=3)


def draw_cross(d, x, y, color, r=14):
    d.ellipse([x - r, y - r, x + r, y + r], outline=PANEL, width=6)
    d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=3)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line([(x + dx * (r - 6), y + dy * (r - 6)), (x + dx * (r + 7), y + dy * (r + 7))], fill=color, width=3)


def dashed_rect(d, box, color, width=2, dash=7):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = math.hypot(bx - ax, by - ay)
        n = max(1, int(length // dash))
        for i in range(0, n, 2):
            s0, s1 = i / n, min(1.0, (i + 1) / n)
            d.line([(ax + (bx - ax) * s0, ay + (by - ay) * s0), (ax + (bx - ax) * s1, ay + (by - ay) * s1)],
                   fill=color, width=width)


def dashed_vline(d, x, y0, y1, color, width=2, dash=6):
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y1, y + dash))], fill=color, width=width)
        y += 2 * dash


# ---------------------------------------------------------------- lane scripts
def build_lane(ex, method, baseline, thr):
    """Return the stage steps (start/end seconds) and the stage-log rows of one lane."""
    s = ex['slots']
    steps, t = [], 0.0

    def add(kind, slot, dur, **kw):
        nonlocal t
        steps.append(dict(kind=kind, slot=slot, start=t, end=t + dur, **kw))
        t += dur
        return len(steps) - 1

    rows = []
    if method == 'mvp':
        m = ex['mvp']
        i0 = add('full', 'full', s['full']['ms'] / 1000)
        rows.append(dict(steps=[i0], title='8B pass 1 · full screenshot',
                         sub_run='predicting a click…', sub_done=out_str(s, 'full')))
        n = 2
        if baseline == 'public':
            ia = add('attn', 'full', s['full']['ms'] / 1000)
            rows.append(dict(steps=[ia], title='8B pass 2 · same screenshot again',
                             sub_run='only to read the attention map…',
                             sub_done='2 crops placed over the top-100 attended tokens'))
            n = 3
        i1 = add('crop', 'sub1', s['sub1']['ms'] / 1000)
        rows.append(dict(steps=[i1], title=f'8B pass {n} · crop 1, upsampled 2×',
                         sub_run='predicting a click…', sub_done=out_str(s, 'sub1')))
        i2 = add('crop', 'sub2', s['sub2']['ms'] / 1000)
        rows.append(dict(steps=[i2], title=f'8B pass {n + 1} · crop 2, upsampled 2×',
                         sub_run='predicting a click…', sub_done=out_str(s, 'sub2')))
        ic = add('cluster', None, 0.0)
        big = max(m['groups'], key=len)
        grp = '{' + ', '.join(PT_NAME[k] for k in big) + '}'
        rows.append(dict(steps=[ic], title='Cluster p0, p1, p2 (14 px)',
                         sub_run='', sub_done=f"largest group {grp} → answer {PT_NAME[m['stage']]}"))
        result = dict(point=m['point'], ok=m['ok'], slot=m['stage'], passes=len(steps) - 1, critic=0)
        return dict(method='mvp', steps=steps, rows=rows, total=t, result=result,
                    produced=['full', 'sub1', 'sub2'])

    v = ex['v2s']
    sc = {k: s[k]['score'] for k in s}
    ev = v['events']
    idx = {}
    for e in ev:
        kind = 'critic' if e['kind'].startswith('critic') else ('full' if e['slot'] == 'full' else 'crop')
        idx[(kind if kind == 'critic' else '8b', e['slot'])] = add(kind, e['slot'], e['ms'] / 1000,
                                                                  reuse=e['kind'] == 'critic_reuse')
    p = {k: s[k]['point'] for k in s}
    t1, t2, ta = thr['tau_1'], thr['tau_2'], thr['tau_agree']
    ex_stage = v['exit_stage']

    def skipped_row(title, saved):
        return dict(steps=[], title=title, skipped=True,
                    sub_done='skipped' + (f' · saves {saved:.2f} s' if saved > 0.005 else ''))

    rows.append(dict(steps=[idx[('8b', 'full')]], title='8B pass 1 · full screenshot',
                     sub_run='predicting a click (attention captured in the same pass)…',
                     sub_done=out_str(s, 'full') + ' + attention'))
    if sc['full'] >= t1:
        dec1 = f"s0 = {sc['full']:.2f} ≥ τ1 = {t1:.2f} → stop, answer p0"
    else:
        dec1 = f"s0 = {sc['full']:.2f} < τ1 = {t1:.2f} → look closer"
    rows.append(dict(steps=[idx[('critic', 'full')]], title='2B critic · is p0 the right control?',
                     sub_run='scoring a 500×500 patch around p0…', sub_done=dec1,
                     gauge=('full', t1)))
    if ex_stage == 1:
        rows.append(skipped_row('8B pass 2 · crop 1, upsampled 2×', s['sub1']['ms'] / 1000))
        rows.append(skipped_row('2B critic · check p1', 0.0))
        rows.append(skipped_row('8B pass 3 · crop 2, then pick best', s['sub2']['ms'] / 1000))
    else:
        rows.append(dict(steps=[idx[('8b', 'sub1')]], title='8B pass 2 · crop 1, upsampled 2×',
                         sub_run='predicting a click…', sub_done=out_str(s, 'sub1')))
        m01 = max(sc['full'], sc['sub1'])
        d01 = math.dist(p['full'], p['sub1'])
        if ex_stage == 2:
            if m01 >= t2:
                dec2 = f"max(s0, s1) = {m01:.2f} ≥ τ2 = {t2:.2f} → stop, answer {PT_NAME[v['selected']]}"
            else:
                dec2 = (f"p0, p1 agree ({d01:.0f} px) and max = {m01:.2f} ≥ {ta:.2f} → stop, "
                        f"answer {PT_NAME[v['selected']]}")
        else:
            dec2 = f"max(s0, s1) = {m01:.2f} < τ2 = {t2:.2f} → look at crop 2"
        rows.append(dict(steps=[idx[('critic', 'sub1')]], title='2B critic · check p1',
                         sub_run='scoring p1…', sub_done=dec2, gauge=('sub1', t2)))
        if ex_stage == 2:
            rows.append(skipped_row('8B pass 3 · crop 2, then pick best', s['sub2']['ms'] / 1000))
        else:
            rows.append(dict(steps=[idx[('8b', 'sub2')], idx[('critic', 'sub2')]],
                             title='8B pass 3 · crop 2, then pick best',
                             sub_run='predicting and scoring p2…',
                             sub_done=f"p2 = {fmt_pt(p['sub2'])}, s2 = {sc['sub2']:.2f} → "
                                      f"answer {PT_NAME[v['selected']]}"))
    skipped_steps = []
    if ex_stage < 3:   # what V2S did not run, drawn as ghost segments on its time bar
        tt = t
        for slot in (['sub1', 'sub2'] if ex_stage == 1 else ['sub2']):
            skipped_steps.append(dict(kind='crop', slot=slot, start=tt, end=tt + s[slot]['ms'] / 1000))
            tt += s[slot]['ms'] / 1000
    result = dict(point=v['point'], ok=v['ok'], slot=v['selected'], passes=v['passes'],
                  critic=v['critic_calls'])
    return dict(method='v2s', steps=steps, rows=rows, total=t, result=result, skipped=skipped_steps,
                produced=v['visited'])


# ---------------------------------------------------------------- per-example scene
LANE_X, LANE_W, LANE_H = 16, 1888, 476
LANE_Y = {'mvp': 104, 'v2s': 596}
SHOT = (0, 50, 640, 350)      # screenshot panel, relative to the lane
VIEW = (652, 50, 560, 350)    # model-input panel
LOG = (1224, 50, 664, 350)    # stage log
GANTT_Y = 420
VIEW_AREA = (8, 34, 544, 284)  # image area inside the model-input panel


class Scene:
    def __init__(self, ex, meta, assets, baseline, number, count, speed=1.0):
        self.ex, self.meta, self.number, self.count = ex, meta, number, count
        self.baseline, self.speed = baseline, speed
        self.thr = meta['thresholds']
        self.img = Image.open(assets / ex['image']).convert('RGB')
        attn_file = assets / f"attention_{ex['sample_id']}.json"     # from compute_attention.py
        self.attn = json.loads(attn_file.read_text()) if attn_file.exists() else None
        self.lanes = {'mvp': build_lane(ex, 'mvp', baseline, self.thr),
                      'v2s': build_lane(ex, 'v2s', baseline, self.thr)}
        self.T = max(l['total'] for l in self.lanes.values())
        self.axis_max = 2 * math.ceil((self.T + 0.6) / 2)
        self._prepare_images()
        self.static = self._static()

    # -- images reused by every frame
    def _prepare_images(self):
        ex, img = self.ex, self.img
        self.shot, self.shot_s = fit(img, SHOT[2], SHOT[3])
        self.shot_off = ((SHOT[2] - self.shot.width) // 2, (SHOT[3] - self.shot.height) // 2)
        aw, ah = VIEW_AREA[2], VIEW_AREA[3]
        self.view_full, self.view_full_s = fit(img, aw, ah)
        self._crop_cache, self._patch_cache, self._zoom_cache = {}, {}, {}
        # replay: both lanes share the cached candidates, the attention map and one zoom window
        shot_attn = None
        if self.attn:
            lay = self.attn['layers']['24']
            shot_attn = self._attention_overlay(self.shot, lay['attention'], lay['top100'])
        for name, lane in self.lanes.items():
            lane['slots'] = ex['slots']
            lane['attn_overlay'] = shot_attn
            src = 'attn' if (name == 'mvp' and self.baseline == 'public') else 'full'
            lane['attn_time'] = next((st['end'] for st in lane['steps'] if st['kind'] == src), None)
            lane['ghost_boxes'] = {k: ex['slots'][k]['box'] for k in ('sub1', 'sub2')}
        pts = [ex['slots'][k]['point'] for k in ('full', 'sub1', 'sub2')]
        pts += [self.lanes['mvp']['result']['point'], self.lanes['v2s']['result']['point']]
        self.shared_zoom = self._zoom_window(pts)

    # -- views built on demand (live runs only know crops and clicks once they happen)
    def crop_view(self, box):
        key = tuple(int(v) for v in box)
        if key not in self._crop_cache:
            ci, cs = fit(self.img.crop(key), VIEW_AREA[2], VIEW_AREA[3])
            self._crop_cache[key] = (ci, cs, key)
        return self._crop_cache[key]

    def critic_view(self, point):
        key = (int(round(point[0])), int(round(point[1])))
        if key not in self._patch_cache:
            self._patch_cache[key] = critic_patch(self.img, key)
        return self._patch_cache[key]

    def _zoom_window(self, pts):
        """Window around the target and the given clicks, at the aspect of the view area."""
        aw, ah = VIEW_AREA[2], VIEW_AREA[3]
        key = tuple((round(p[0]), round(p[1])) for p in pts)
        if key in self._zoom_cache:
            return self._zoom_cache[key]
        img, bx = self.img, self.ex.get('target_bbox')
        xs = [p[0] for p in pts] + ([bx[0], bx[2]] if bx else [])
        ys = [p[1] for p in pts] + ([bx[1], bx[3]] if bx else [])
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        zw = min(img.width, max(440, (max(xs) - min(xs)) + 160, ((max(ys) - min(ys)) + 120) * aw / ah))
        zh = zw * ah / aw
        x0 = min(max(0, cx - zw / 2), img.width - zw)
        y0 = min(max(0, cy - zh / 2), max(0, img.height - zh))
        box = (x0, y0, x0 + zw, y0 + zh)
        zi = img.crop(tuple(int(round(v)) for v in box)).resize((aw, ah), Image.LANCZOS)
        self._zoom_cache[key] = (zi, box, aw / zw)
        return self._zoom_cache[key]

    def zoom_for(self, lane):
        return self.shared_zoom

    @staticmethod
    def _attention_overlay(thumb, attention, top):
        """Thumbnail with the first-pass attention: one red cell per visual token (32x32 px) among the
        100 most attended ones, which MVP uses to place its crops; opacity follows log attention."""
        import numpy as np
        A = np.asarray(attention, dtype=np.float64)
        gh, gw = A.shape
        vals = [max(float(A[divmod(int(i), gw)]), 1e-12) for i in top]
        lo, hi = math.log(min(vals)), math.log(max(vals))
        ov = Image.new('RGBA', thumb.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        cw, ch = thumb.width / gw, thumb.height / gh     # the token grid spans the whole screenshot
        for idx, a in zip(top, vals):
            y, x = divmod(int(idx), gw)
            v = (math.log(a) - lo) / max(1e-9, hi - lo)
            d.rectangle([x * cw, y * ch, (x + 1) * cw, (y + 1) * ch], fill=(235, 35, 20, int(110 + 145 * v)))
        dim = Image.blend(thumb, Image.new('RGB', thumb.size, (40, 40, 48)), 0.35).convert('RGBA')
        return Image.alpha_composite(dim, ov).convert('RGB')

    # -- background drawn once per example
    def _static(self):
        ex = self.ex
        im = Image.new('RGB', (W, H), BG)
        d = ImageDraw.Draw(im)
        app = {'excel': 'Excel', 'linux_common': 'Ubuntu desktop'}.get(ex['application'],
                                                                     ex['application'].replace('_', ' ').title())
        plat = {'macos': 'macOS', 'linux': 'Linux', 'windows': 'Windows'}.get(ex['platform'], ex['platform'])
        where = f'{app.upper()} ({plat})' if plat else app.upper()
        line = f"EXAMPLE {self.number} OF {self.count}  ·  {where}  ·  {ex['img_size'][0]}×{ex['img_size'][1]} SCREENSHOT"
        if ex.get('target_bbox'):
            bw = ex['target_bbox'][2] - ex['target_bbox'][0]
            bh = ex['target_bbox'][3] - ex['target_bbox'][1]
            line += f"  ·  TARGET {bw:.0f}×{bh:.0f} PX ({100 * ex['target_area_ratio']:.3f}% OF THE SCREEN)"
        text(d, (24, 14), line, 'semi', 15, MUTED)
        text(d, (24, 38), f"“{ex['instruction']}”", 'semi', 34, INK)
        for i, note in enumerate(self.header_notes()):
            text(d, (W - 24, 16 + 23 * i), note, 'reg', 15, MUTED, 'ra')
        for name in ('mvp', 'v2s'):
            self._static_lane(im, d, name)
        return im

    def header_notes(self):
        notes = ['ScreenSpot-Pro holdout · app unseen during development',
                 'outputs and stage times from our NVIDIA L4 run, '
                 + ('replayed in real time' if self.speed == 1 else f'replayed at {self.speed:g}× speed')]
        if self.attn:
            notes.append('attention map recomputed with the same model and MVP code')
        return notes

    dynamic_axis = False      # live runs grow the time axis as they go
    zoom_caption = 'zoomed in around the target (same window in both lanes)'

    def _draw_axis(self, d, name):
        gx0, gx1 = LANE_X + 16, LANE_X + LANE_W - 16
        gy = LANE_Y[name] + GANTT_Y
        step = 2 if self.axis_max <= 30 else 5
        for s in range(0, int(self.axis_max) + 1, step):
            x = gx0 + (gx1 - gx0) * s / self.axis_max
            d.line([(x, gy + 26), (x, gy + 31)], fill=FAINT, width=1)
            text(d, (x, gy + 33), f'{s} s', 'reg', 13, MUTED, 'ma')

    def _static_lane(self, im, d, name):
        lx, ly = LANE_X, LANE_Y[name]
        col = MVP_C if name == 'mvp' else V2S_C
        d.rounded_rectangle([lx, ly, lx + LANE_W, ly + LANE_H], 12, fill=mix(col, PANEL, 0.93),
                            outline=mix(col, PANEL, 0.7), width=2)
        # header
        tag = 'MVP' if name == 'mvp' else 'V2S'
        tw = text_w(tag, 'bold', 22) + 28
        d.rounded_rectangle([lx + 12, ly + 9, lx + 12 + tw, ly + 41], 8, fill=col)
        text(d, (lx + 12 + tw / 2, ly + 25), tag, 'bold', 22, PANEL, 'mm')
        if name == 'mvp':
            desc = ('baseline · public code: always 4 passes of the 8B grounder' if self.baseline == 'public'
                    else 'baseline · MVP-Merged: always 3 passes of the 8B grounder')
        else:
            desc = 'ours · a 2B critic decides after each pass whether to stop (1–3 passes)'
        text(d, (lx + 24 + tw, ly + 25), desc, 'semi', 19, INK, 'lm')
        # panels
        for (px, py, pw, ph) in (SHOT, VIEW, LOG):
            d.rounded_rectangle([lx + px, ly + py, lx + px + pw, ly + py + ph], 8, fill=PANEL, outline=BORDER)
        sx, sy = lx + SHOT[0] + self.shot_off[0], ly + SHOT[1] + self.shot_off[1]
        im.paste(self.shot, (sx, sy))
        # time axis
        gx0, gx1 = lx + 16, lx + LANE_W - 16
        gy = ly + GANTT_Y
        d.rounded_rectangle([gx0, gy, gx1, gy + 26], 5, fill=PANEL, outline=BORDER)
        if not self.dynamic_axis:
            self._draw_axis(d, name)

    # -- helpers
    def to_shot(self, name, p):
        lx, ly = LANE_X, LANE_Y[name]
        return (lx + SHOT[0] + self.shot_off[0] + p[0] * self.shot_s,
                ly + SHOT[1] + self.shot_off[1] + p[1] * self.shot_s)

    def gx(self, s):
        gx0, gx1 = LANE_X + 16, LANE_X + LANE_W - 16
        return gx0 + (gx1 - gx0) * min(s, self.axis_max) / self.axis_max

    # -- one frame
    def render(self, t):
        im = self.static.copy()
        d = ImageDraw.Draw(im, 'RGBA')
        for name in ('mvp', 'v2s'):
            if self.dynamic_axis:
                self._draw_axis(d, name)
            self._lane(im, d, name, t)
        v_end = self.lanes['v2s']['total']
        if t >= v_end:     # V2S finish line on both time bars
            for name in ('mvp', 'v2s'):
                ly = LANE_Y[name] + GANTT_Y
                x = self.gx(v_end)
                dashed_vline(d, x, ly - 6, ly + 32, V2S_C, 2)
            text(d, (self.gx(v_end) + 6, LANE_Y['mvp'] + GANTT_Y - 4), f'V2S done · {v_end:.2f} s',
                 'semi', 13, V2S_C, 'ls')
        if t >= self.T + 0.4:
            self._summary(d, ease((t - self.T - 0.4) / 0.6))
        return im

    def _summary(self, d, a):
        """Result card drawn over the page header once both lanes are done."""
        mv, vs = self.lanes['mvp'], self.lanes['v2s']
        x0, y0, x1, y1 = 16, 6, W - 16, 96
        d.rounded_rectangle([x0, y0, x1, y1], 14, fill=(255, 255, 255, int(255 * a)),
                            outline=V2S_C + (int(255 * a),), width=3)
        oks = (mv['result']['ok'], vs['result']['ok'])
        saved = mv['total'] - vs['total']
        if None in oks:
            head = 'No ground truth for this screenshot.'
        elif all(oks):
            head = 'Both clicks land inside the target.'
        else:
            head = f"MVP {'correct' if oks[0] else 'wrong'}, V2S {'correct' if oks[1] else 'wrong'}."
        line1 = (f"{head}   V2S {vs['total']:.2f} s  vs  MVP {mv['total']:.2f} s   →   {saved:.2f} s saved "
                 f"({mv['total'] / vs['total']:.1f}× faster)")
        crit = sum(st['end'] - st['start'] for st in vs['steps'] if st['kind'] == 'critic')
        if vs['result']['passes'] == 1:
            line2 = (f"1 vs {mv['result']['passes']} passes of the 8B grounder: the 2B critic ({crit:.2f} s) "
                     f"judged the first click reliable, so V2S skipped both crops.")
        else:
            line2 = (f"{vs['result']['passes']} vs {mv['result']['passes']} passes of the 8B grounder, "
                     f"{vs['result']['critic']} critic calls ({crit:.2f} s).")
        text(d, (W / 2, y0 + 30), line1, 'bold', 26, INK + (int(255 * a),), 'mm')
        text(d, (W / 2, y0 + 66), line2, 'reg', 19, MUTED + (int(255 * a),), 'mm')

    def _lane_state(self, name, t):
        lane = self.lanes[name]
        cur, done = None, []
        for i, st in enumerate(lane['steps']):
            if t >= st['end'] and not (st['end'] == st['start'] and t < st['start']):
                done.append(i)
            elif st['start'] <= t < st['end']:
                cur = i
        finished = t >= lane['total']
        return lane, cur, set(done), finished

    def _lane(self, im, d, name, t):
        lane, cur, done, finished = self._lane_state(name, t)
        lx, ly = LANE_X, LANE_Y[name]
        col = MVP_C if name == 'mvp' else V2S_C
        steps = lane['steps']
        # ---------------- header counters + timer
        el = max(0.0, min(t, lane['total']))
        n8 = sum(1 for i in done if steps[i]['kind'] in ('full', 'attn', 'crop'))
        if cur is not None and steps[cur]['kind'] in ('full', 'attn', 'crop'):
            n8 += 1
        n2 = sum(1 for i in done if steps[i]['kind'] == 'critic' and not steps[i].get('reuse'))
        if cur is not None and steps[cur]['kind'] == 'critic':
            n2 += 1
        tot8 = 4 if (name == 'mvp' and self.baseline == 'public') else 3
        rx = lx + LANE_W - 14
        timer = f'{el:5.2f} s'
        pill_w = 112
        if finished:
            ok = lane['result']['ok']
            d.rounded_rectangle([rx - pill_w, ly + 9, rx, ly + 41], 16,
                                fill=INK if ok is None else GOOD if ok else BAD)
            text(d, (rx - pill_w / 2, ly + 25), 'DONE' if ok is None else 'DONE ✓' if ok else 'DONE ✗', 'bold', 17,
                 PANEL, 'mm')
        elif t >= 0:
            d.rounded_rectangle([rx - pill_w, ly + 9, rx, ly + 41], 16, outline=col, width=2)
            text(d, (rx - pill_w / 2, ly + 25), 'RUNNING', 'bold', 16, col, 'mm')
        else:
            d.rounded_rectangle([rx - pill_w, ly + 9, rx, ly + 41], 16, outline=FAINT, width=2)
            text(d, (rx - pill_w / 2, ly + 25), 'READY', 'bold', 16, MUTED, 'mm')
        text(d, (rx - pill_w - 18, ly + 26), timer, 'mono', 30, col if not finished else INK, 'rm')
        tw = text_w(timer, 'mono', 30)
        cnt = (f'8B passes {n8}/{tot8}' if name == 'mvp' else f'8B passes {n8}   ·   2B critic calls {n2}')
        text(d, (rx - pill_w - 18 - tw - 26, ly + 26), cnt, 'semi', 18, INK, 'rm')

        # ---------------- screenshot overlays
        # attention becomes available when the pass that reads it ends: MVP's extra attention pass,
        # or V2S's (and MVP-Merged's) first pass
        slots = lane['slots']
        attn_t = lane.get('attn_time')
        attn_on = lane.get('attn_overlay') is not None and attn_t is not None and t >= attn_t
        sx, sy = lx + SHOT[0] + self.shot_off[0], ly + SHOT[1] + self.shot_off[1]
        if attn_on:
            a = ease((t - attn_t) / 0.4)
            im.paste(lane['attn_overlay'] if a >= 1 else Image.blend(self.shot, lane['attn_overlay'], a), (sx, sy))
            text(d, (sx + 8, sy + self.shot.height - 8), 'red cells: top-100 attended visual tokens (Layer 24)',
                 'bold', 14, (205, 30, 20), 'ls', halo=3)
        bx = self.ex.get('target_bbox')
        if bx:
            a0 = self.to_shot(name, bx[:2])
            a1 = self.to_shot(name, bx[2:])
            pad = 3
            d.rectangle([a0[0] - pad, a0[1] - pad, a1[0] + pad, a1[1] + pad], outline=TARGET, width=2)
        live = list(done) + ([cur] if cur is not None else [])
        for k in ('sub1', 'sub2'):
            executed = any(steps[i]['kind'] == 'crop' and steps[i]['slot'] == k for i in live)
            b = (slots.get(k) or {}).get('box') if executed or name == 'mvp' else None
            b = b or lane.get('ghost_boxes', {}).get(k)
            if b is None:
                continue
            c0, c1 = self.to_shot(name, b[:2]), self.to_shot(name, b[2:])
            lab = f'crop {k[-1]}'
            if (name == 'mvp' and (attn_on or executed)) or (name == 'v2s' and executed):
                active = cur is not None and steps[cur]['slot'] == k and steps[cur]['kind'] == 'crop'
                d.rectangle([c0[0], c0[1], c1[0], c1[1]], outline=PT[k] + ((255,) if active else (170,)),
                            width=3 if active else 2)
                c = PT[k]
            elif name == 'v2s' and finished and attn_on:     # where V2S would have zoomed in
                dashed_rect(d, (c0[0], c0[1], c1[0], c1[1]), (235, 235, 240), 2, 6)
                lab, c = f'crop {k[-1]} · skipped', (90, 90, 100)
            else:
                continue
            if k == 'sub1':
                text(d, (c0[0] + 5, c0[1] + 3), lab, 'bold', 13, c, 'la', halo=2)
            else:
                text(d, (c0[0] + 5, c1[1] - 4), lab, 'bold', 13, c, 'ls', halo=2)
        for i in sorted(done):
            st = steps[i]
            if st['kind'] in ('full', 'crop') and st['slot'] in PT and 'point' in slots.get(st['slot'], {}):
                x, y = self.to_shot(name, slots[st['slot']]['point'])
                pulse = max(0.0, 1 - (t - st['end']) / 0.6)
                draw_marker(d, x, y, PT[st['slot']], None, 5, pulse)
        if finished:
            x, y = self.to_shot(name, lane['result']['point'])
            draw_cross(d, x, y, col, 11)

        # ---------------- model-input panel
        self._view(im, d, name, lane, cur, done, finished, t)

        # ---------------- stage log
        self._log(im, d, name, lane, cur, done, finished, t)

        # ---------------- time bar
        gy = ly + GANTT_Y
        for i, st in enumerate(steps):
            if st['end'] - st['start'] <= 0 or t < st['start']:
                continue
            e = min(t, st['end'])
            x0, x1 = self.gx(st['start']), self.gx(e)
            if x1 - x0 < 1:
                x1 = x0 + 1
            c = SEG[st['kind'] if st['kind'] != 'critic' else 'critic']
            d.rectangle([x0, gy + 3, x1, gy + 23], fill=c)
            if x1 - x0 > 8:
                d.line([(x1, gy + 3), (x1, gy + 23)], fill=PANEL, width=1)
            label = {'full': '8B full screenshot', 'attn': '8B attention only', 'crop': f"8B crop {str(st['slot'])[-1]}",
                     'critic': ''}[st['kind']]
            if label and x1 - x0 > text_w(label, 'semi', 13) + 12:
                text(d, ((x0 + x1) / 2, gy + 13), label, 'semi', 13, PANEL, 'mm')
        if finished and lane.get('skipped'):
            for st in lane['skipped']:
                x0, x1 = self.gx(st['start']), self.gx(st['end'])
                dashed_rect(d, (x0 + 1, gy + 4, x1 - 1, gy + 22), FAINT, 1, 5)
                lab = f"skipped crop {st['slot'][-1]}"
                if x1 - x0 > text_w(lab, 'reg', 13) + 10:
                    text(d, ((x0 + x1) / 2, gy + 13), lab, 'reg', 13, MUTED, 'mm')
        if 0 <= t < lane['total']:
            x = self.gx(t)
            d.line([(x, gy - 4), (x, gy + 30)], fill=col, width=3)

    def _view(self, im, d, name, lane, cur, done, finished, t):
        lx, ly = LANE_X, LANE_Y[name]
        vx, vy = lx + VIEW[0], ly + VIEW[1]
        ax, ay, aw, ah = VIEW_AREA
        col = MVP_C if name == 'mvp' else V2S_C
        steps = lane['steps']
        ex = self.ex

        def paste_center(img):
            ox = vx + ax + (aw - img.width) // 2
            oy = vy + ay + (ah - img.height) // 2
            im.paste(img, (ox, oy))
            return ox, oy

        caption, sub = '', ''
        cap_y, sub_y = vy + 18, vy + ay + ah + 15
        slots = lane['slots']
        if finished:
            zoom_img, zoom_box, zs = self.zoom_for(lane)
            ox, oy = paste_center(zoom_img)
            zx0, zy0 = zoom_box[:2]

            def zp(p):
                return ox + (p[0] - zx0) * zs, oy + (p[1] - zy0) * zs
            b = ex.get('target_bbox')
            if b:
                p0, p1 = zp(b[:2]), zp(b[2:])
                d.rectangle([p0[0] - 2, p0[1] - 2, p1[0] + 2, p1[1] + 2], outline=TARGET, width=3)
                text(d, (p1[0] + 6, p1[1] + 2), 'target', 'bold', 15, TARGET, 'la', halo=3)
            # candidates of this lane; coincident ones share one marker ("p1 = p2")
            groups = []
            for k in lane['produced']:
                x, y = zp(slots[k]['point'])
                for g in groups:
                    if math.dist(g['xy'], (x, y)) < 5:
                        g['keys'].append(k)
                        break
                else:
                    groups.append({'xy': (x, y), 'keys': [k]})
            r = 7
            fx, fy = zp(lane['result']['point'])
            boxes = [(g['xy'][0] - r - 2, g['xy'][1] - r - 2, g['xy'][0] + r + 2, g['xy'][1] + r + 2) for g in groups]
            boxes.append((fx - 20, fy - 20, fx + 20, fy + 20))
            for g in groups:
                draw_marker(d, *g['xy'], PT[g['keys'][-1]], None, r, hollow=True)
            cross_box = boxes[-1]
            for g in groups:   # put each label on the side where it overlaps the least
                x, y = g['xy']
                final = math.dist((x, y), (fx, fy)) < 1
                o = 20 if final else r + 4      # the final click's label goes outside the crosshair
                lab = ' = '.join(PT_NAME[k] for k in g['keys'])
                lw, lh = text_w(lab, 'bold', 15), 17
                options = [((x + o, y - o + 4), 'ls', (x + o, y - o + 4 - lh, x + o + lw, y - o + 4)),
                           ((x - o, y - o + 4), 'rs', (x - o - lw, y - o + 4 - lh, x - o, y - o + 4)),
                           ((x + o, y + o - 4), 'la', (x + o, y + o - 4, x + o + lw, y + o - 4 + lh)),
                           ((x - o, y + o - 4), 'ra', (x - o - lw, y + o - 4, x - o, y + o - 4 + lh))]
                own = (x - r - 2, y - r - 2, x + r + 2, y + r + 2)
                obstacles = [b for b in boxes if b != own and not (final and b is cross_box)]

                def overlap(b):
                    return sum(max(0, min(b[2], q[2]) - max(b[0], q[0])) * max(0, min(b[3], q[3]) - max(b[1], q[1]))
                               for q in obstacles)
                pos, anc, box = min(options, key=lambda opt: overlap(opt[2]))
                text(d, pos, lab, 'bold', 15, PT[g['keys'][-1]], anc, halo=3)
                boxes.append(box)
            draw_cross(d, fx, fy, col, 17)
            ok = lane['result']['ok']
            text(d, (vx + 12, cap_y), f"Final click = {PT_NAME[lane['result']['slot']]} "
                                      f"{fmt_pt(lane['result']['point'])}", 'semi', 16, INK, 'lm')
            if ok is not None:
                text(d, (vx + VIEW[2] - 12, cap_y), 'inside the target ✓' if ok else 'outside the target ✗',
                     'semi', 16, GOOD if ok else BAD, 'rm')
            text(d, (vx + 12, sub_y), self.zoom_caption, 'reg', 14, MUTED, 'lm')
            return
        if t < 0 or cur is None:
            img = self.view_full.copy()
            ox, oy = paste_center(img)
            d.rectangle([ox, oy, ox + img.width, oy + img.height], fill=(255, 255, 255, 120))
            text(d, (vx + 12, cap_y), 'waiting to start', 'semi', 16, MUTED, 'lm')
            return
        st = steps[cur]
        if st['kind'] in ('full', 'attn'):
            ox, oy = paste_center(self.view_full)
            if st['kind'] == 'full':
                caption = 'What the 8B grounder sees: the full screenshot'
                sub = (f"{ex['img_size'][0]}×{ex['img_size'][1]} px · "
                       f"{qwen_visual_tokens(*ex['img_size']) / 1000:.1f}k visual tokens")
            else:
                caption = 'What the 8B grounder sees: the same screenshot again'
                sub = 'this pass is run only to read the Layer-24 attention map'
        elif st['kind'] == 'crop':
            ci, cs, box = self.crop_view(slots[st['slot']]['box'])
            ox, oy = paste_center(ci)
            caption = f"What the 8B grounder sees: crop {st['slot'][-1]}"
            tok = qwen_visual_tokens(2 * (box[2] - box[0]), 2 * (box[3] - box[1]))
            sub = f"{box[2] - box[0]}×{box[3] - box[1]} px region, upsampled 2× · {tok / 1000:.1f}k visual tokens"
        elif st['kind'] == 'critic':
            patch, _ = fit(self.critic_view(slots[st['slot']]['point']), ah, ah)
            ox, oy = vx + ax + 16, vy + ay
            im.paste(patch, (ox, oy))
            gx0, gx1, gy = ox + patch.width + 30, vx + VIEW[2] - 30, vy + ay + ah / 2
            d.rounded_rectangle([gx0, gy - 10, gx1, gy + 10], 6, fill=(235, 235, 238))
            if 'score' in slots[st['slot']] and math.isfinite(st['end']):   # replay: animate to the score
                frac = ease((t - st['start']) / max(1e-6, st['end'] - st['start']))
                score = slots[st['slot']]['score'] * frac
                text(d, (gx0, gy - 50), f"critic score s = {score:.2f}", 'semi', 20, INK)
                d.rounded_rectangle([gx0, gy - 10, gx0 + (gx1 - gx0) * score, gy + 10], 6, fill=SEG['critic'])
            else:                                                         # live: score not known yet
                text(d, (gx0, gy - 50), 'critic scoring…', 'semi', 20, INK)
            caption = f"What the 2B critic sees: a 500×500 patch around {PT_NAME[st['slot']]}"
            sub = 'the proposed click is marked with a red circle'
        text(d, (vx + 12, cap_y), caption, 'semi', 16, INK, 'lm')
        if sub:
            text(d, (vx + 12, sub_y), sub, 'reg', 14, MUTED, 'lm')

    def _log(self, im, d, name, lane, cur, done, finished, t):
        lx, ly = LANE_X, LANE_Y[name]
        px, py, pw, ph = lx + LOG[0], ly + LOG[1], LOG[2], LOG[3]
        col = MVP_C if name == 'mvp' else V2S_C
        steps = lane['steps']
        rh = 56
        for r, row in enumerate(lane['rows']):
            y = py + 8 + r * rh
            idxs = row['steps']
            skipped = row.get('skipped', False)
            if skipped:
                state = 'skipped' if finished else 'pending'
                # a skipped row only becomes visible as skipped once the lane stopped
            elif idxs and all(i in done for i in idxs):
                state = 'done'
            elif cur is not None and cur in idxs:
                state = 'running'
            else:
                state = 'pending'
            if r > 0:
                d.line([(px + 12, y - 2), (px + pw - 12, y - 2)], fill=(238, 238, 241), width=1)
            draw_icon(d, px + 24, y + 18, state, col, t)
            tcol = INK if state in ('done', 'running') else FAINT if state == 'skipped' else MUTED
            text(d, (px + 44, y + 6), row['title'], 'semi', 17, tcol)
            if state == 'done' or state == 'skipped':
                sub = row['sub_done']
            elif state == 'running':
                sub = row['sub_run']
            else:
                sub = ''
            if sub:
                scol = MUTED if state != 'skipped' else FAINT
                if state == 'done' and row.get('gauge'):
                    k, thr = row['gauge']
                    scol = GOOD if lane['slots'][k].get('score', 0) >= thr else MUTED
                text(d, (px + 44, y + 31), sub, 'semi' if state == 'done' and row.get('gauge') else 'reg', 15, scol)
            # duration
            if idxs and state in ('running', 'done'):
                dur = sum(min(max(t, steps[i]['start']), steps[i]['end']) - steps[i]['start'] for i in idxs)
                if any(steps[i]['end'] > steps[i]['start'] for i in idxs):
                    text(d, (px + pw - 14, y + 16), f'{dur:.2f} s', 'mono', 17, INK if state == 'done' else col, 'rm')
            # critic gauge with threshold tick
            if row.get('gauge') and state in ('running', 'done') and 'score' in lane['slots'].get(row['gauge'][0], {}):
                k, thr = row['gauge']
                st = steps[idxs[0]]
                frac = 1.0 if state == 'done' else ease((t - st['start']) / max(1e-6, st['end'] - st['start']))
                sc = lane['slots'][k]['score'] * frac
                gx0, gx1, gy = px + pw - 250, px + pw - 100, y + 16
                d.rounded_rectangle([gx0, gy - 5, gx1, gy + 5], 4, fill=(235, 235, 238))
                d.rounded_rectangle([gx0, gy - 5, gx0 + max(6, (gx1 - gx0) * sc), gy + 5], 4,
                                    fill=GOOD if sc >= thr else SEG['critic'])
                tx = gx0 + (gx1 - gx0) * thr
                d.line([(tx, gy - 10), (tx, gy + 10)], fill=INK, width=2)
                text(d, (tx, gy - 11), f'τ {thr:.2f}', 'reg', 11, INK, 'ms')
            if state == 'running' and idxs and math.isfinite(steps[idxs[-1]]['end']):   # replay only
                s0 = steps[idxs[0]]['start']
                s1 = steps[idxs[-1]]['end']
                frac = (t - s0) / max(1e-6, s1 - s0)
                d.rectangle([px + 44, y + rh - 6, px + 44 + (pw - 58) * min(1, frac), y + rh - 4], fill=col)
        # result line
        y = py + 8 + 5 * rh + 4
        d.line([(px + 12, y), (px + pw - 12, y)], fill=BORDER, width=1)
        if finished:
            res = lane['result']
            ok = res['ok']
            mark = '' if ok is None else ('✓  ' if ok else '✗  ')
            text(d, (px + 18, y + 26), f"{mark}answer in {lane['total']:.2f} s", 'bold', 22,
                 INK if ok is None else GOOD if ok else BAD, 'lm')
            cost = (f"{res['passes']} × 8B" if name == 'mvp' else
                    f"{res['passes']} × 8B + {res['critic']} × 2B")
            text(d, (px + pw - 16, y + 26), cost, 'semi', 18, INK, 'rm')
        elif t >= 0:
            text(d, (px + 18, y + 26), 'working…', 'reg', 18, MUTED, 'lm')


# ---------------------------------------------------------------- end card
def end_card(t, dur, meta, baseline, examples):
    s = meta['holdout_summary']
    seeds = [s[k] for k in s if k.startswith('v2s_')]
    v_acc = sum(v['acc'] for v in seeds) / len(seeds)
    v_pass = sum(v['passes'] for v in seeds) / len(seeds)
    v_lat = sum(v['latency_s'] for v in seeds) / len(seeds)
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (W / 2, 290), f"Across all {s['n']} holdout queries (10 apps not used in development)", 'bold', 40, INK, 'mm')
    cols = [380, 1010, 1270, 1530]
    y = 390
    for x, h in zip(cols, ['', 'Accuracy', '8B passes', 'L4 latency']):
        text(d, (x, y), h, 'semi', 24, MUTED, 'mm' if h else 'lm')
    rows = [('MVP (public code)', MVP_C, s['mvp_acc'], 4.0, s['mvp_public_s']),
            ('MVP-Merged (attention read in pass 1)', MVP_C, s['mvp_acc'], 3.0, s['mvp_merged_s']),
            ('V2S (ours, mean of 3 critic seeds)', V2S_C, v_acc, v_pass, v_lat)]
    y += 30
    d.line([(cols[0] - 20, y), (1640, y)], fill=BORDER, width=2)
    for name, col, acc, pas, lat in rows:
        y += 56
        text(d, (cols[0], y), name, 'semi', 26, col, 'lm')
        text(d, (cols[1], y), f'{acc:.2f}%', 'mono', 28, INK, 'mm')
        text(d, (cols[2], y), f'{pas:.2f}', 'mono', 28, INK, 'mm')
        text(d, (cols[3], y), f'{lat:.1f} s', 'mono', 28, INK, 'mm')
    y += 40
    d.line([(cols[0] - 20, y), (1640, y)], fill=BORDER, width=2)
    key = 'public' if baseline == 'public' else 'merged'
    sav = [e['mvp']['ms_' + key] / 1000 - e['v2s']['ms'] / 1000 for e in examples]
    rk = [e.get('saving_rank', {}).get(key) for e in examples]
    lines = [f"Same accuracy with {v_pass:.2f} instead of 4 grounder passes "
             f"(no significant difference, McNemar p = 1.00).",
             f"The average saving is {s['mvp_public_s'] - v_lat:.1f} s per query against MVP "
             f"and {s['mvp_merged_s'] - v_lat:.1f} s against MVP-Merged."]
    if all(rk):
        ranks = ' and '.join(f'#{r[0]}' for r in rk)
        lines.append(f"The examples shown save {' and '.join(f'{x:.1f} s' for x in sav)}; they rank {ranks} by time saved "
                     f"among the {rk[0][1]} holdout queries both methods answer correctly.")
    y += 60
    for ln in lines:
        text(d, (W / 2, y), ln, 'reg', 23, INK, 'mm')
        y += 40
    return fade(im, t, dur)


def fade(im, t, dur, f=0.4):
    a = min(1.0, t / f, (dur - t) / f)
    if a >= 1:
        return im
    return Image.blend(Image.new('RGB', (W, H), BG), im, max(0.0, a))


# ---------------------------------------------------------------- timeline
def build_timeline(meta, assets, baseline, speed=1.0, pre=1.0, hold=5.5, end=9.0):
    exs = meta['examples']
    segs = []
    for i, ex in enumerate(exs):
        sc = Scene(ex, meta, assets, baseline, i + 1, len(exs), speed)
        segs.append(('scene', pre + sc.T / speed + hold, (sc, pre, speed)))
    segs.append(('end', end, None))
    return segs


def frame_at(segs, T, meta, baseline):
    """Frame at video time T. Only the replay inside a scene runs at --speed; cards run at 1x."""
    for kind, dur, payload in segs:
        if T < dur:
            if kind == 'end':
                return end_card(T, dur, meta, baseline, meta['examples'])
            sc, pre, speed = payload
            local = T - pre
            if local < 0:
                ts = local
            elif local < sc.T / speed:
                ts = local * speed
            else:
                ts = sc.T + (local - sc.T / speed)
            return fade(sc.render(ts), T, dur, 0.35)
        T -= dur
    return end_card(segs[-1][1] - 1e-3, segs[-1][1], meta, baseline, meta['examples'])


# ---------------------------------------------------------------- real-time playback
HELP = ('space: start / pause / resume   → or n: next   ← or p: previous   r: restart   '
        'a: auto-play on/off   f: fullscreen   q or Esc: quit')


class Player:
    """Plays the examples in real time with presenter controls. A display backend calls frame(now)
    as often as it can and forwards key presses to key(); both are thread-safe.

    Manual mode (default): each example waits at t = 0 (READY) until space is pressed and, once both
    lanes are done, holds its result until the presenter moves on. Auto mode plays everything back to
    back like the video (1 s at READY, 5.5 s hold, end card), looping if loop=True."""

    READY_S, HOLD_S, END_S = 1.0, 5.5, 9.0

    def __init__(self, scenes, meta, baseline, speed=1.0, auto=False, loop=False):
        import threading
        self.items = list(scenes) + ['end']
        self.meta, self.baseline, self.speed = meta, baseline, speed
        self.auto, self.loop, self.quit = auto, loop, False
        self.lock = threading.Lock()
        self._enter(0, time.monotonic())

    def _enter(self, idx, now, start=False):
        self.idx = idx % len(self.items)
        self.entered = now
        self.state = 'running' if start else 'ready'
        self.t0, self.paused_at = (now if start else None), None

    def _clock(self, now):
        """Scene time: runs at `speed` while the pipelines run, then at 1x for the result hold."""
        if self.state == 'ready':
            return -1e-3
        if self.state == 'paused':
            return self.paused_at
        sc, local = self.items[self.idx], now - self.t0
        return local * self.speed if local < sc.T / self.speed else sc.T + local - sc.T / self.speed

    def _resume_t0(self, clock, now):
        sc = self.items[self.idx]
        return now - (clock / self.speed if clock < sc.T else sc.T / self.speed + clock - sc.T)

    def key(self, action, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            item = self.items[self.idx]
            if action == 'space':
                if item == 'end':
                    return
                if self.state == 'ready':
                    self._enter(self.idx, now, start=True)
                elif self.state == 'running':
                    self.paused_at, self.state = self._clock(now), 'paused'
                else:
                    self.t0, self.state = self._resume_t0(self.paused_at, now), 'running'
            elif action == 'advance':              # start a waiting example, otherwise go to the next one
                if self.state == 'ready' and item != 'end':
                    self._enter(self.idx, now, start=True)
                elif self.idx < len(self.items) - 1 or self.loop:
                    self._enter(self.idx + 1, now)
            elif action == 'next':
                self._enter(min(self.idx + 1, len(self.items) - 1) if not self.loop else self.idx + 1, now)
            elif action == 'prev':
                self._enter(max(self.idx - 1, 0), now)
            elif action == 'restart':
                self._enter(self.idx, now)
            elif action == 'auto':
                self.auto = not self.auto
            elif action == 'quit':
                self.quit = True

    def frame(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            item = self.items[self.idx]
            if self.auto:
                if item == 'end':
                    if now - self.entered >= self.END_S and self.loop:
                        self._enter(0, now)
                elif self.state == 'ready' and now - self.entered >= self.READY_S:
                    self._enter(self.idx, now, start=True)
                elif self.state == 'running' and self._clock(now) >= item.T + self.HOLD_S:
                    self._enter(self.idx + 1, now)
                item = self.items[self.idx]
            if item == 'end':
                return end_card(now - self.entered, float('inf'), self.meta, self.baseline, self.meta['examples'])
            return item.render(self._clock(now))


# OpenCV key codes: letters are ASCII; arrows and Page Up/Down differ per platform (GTK, Cocoa, Win32).
# Presentation clickers send Page Down / Page Up or the arrow keys.
CV_KEYS = {32: 'space', 13: 'advance', ord('n'): 'advance', ord('p'): 'prev', ord('r'): 'restart',
           ord('a'): 'auto', ord('q'): 'quit', 27: 'quit', ord('f'): 'fullscreen',
           65363: 'advance', 65361: 'prev', 65366: 'advance', 65365: 'prev',          # Linux
           63235: 'advance', 63234: 'prev', 63277: 'advance', 63276: 'prev',          # macOS
           2555904: 'advance', 2424832: 'prev', 2228224: 'advance', 2162688: 'prev'}  # Windows


def run_window(player, fps=30, fullscreen=False, size=(1600, 900)):
    """Real-time playback in an OpenCV window (pip install opencv-python, not the headless build)."""
    import cv2
    import numpy as np
    name = 'V2S vs MVP - live replay'
    # GUI_NORMAL hides the toolbar and status bar that the Qt build adds by default
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(name, *size)
    if fullscreen:
        cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    print(HELP, flush=True)
    while not player.quit:
        start = time.monotonic()
        frame = np.asarray(player.frame(start))
        cv2.imshow(name, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        k = cv2.waitKeyEx(max(1, int(1000 / fps - (time.monotonic() - start) * 1000)))
        if k != -1:
            action = CV_KEYS.get(k) or CV_KEYS.get(k & 0xFFFF)
            if action == 'fullscreen':
                fullscreen = not fullscreen
                cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif action:
                player.key(action)
        if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:    # window closed
            break
    cv2.destroyAllWindows()


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>V2S vs MVP - live replay</title>
<style>
 html, body { margin: 0; height: 100%; background: #f3f3f0; }
 img { width: 100vw; height: 100vh; object-fit: contain; display: block; }
 #help { position: fixed; bottom: 14px; left: 50%; transform: translateX(-50%); color: #fff;
         font: 14px system-ui, sans-serif; background: rgba(0,0,0,.7); padding: 6px 14px;
         border-radius: 8px; transition: opacity 1s; white-space: nowrap; }
</style></head>
<body><img src="/stream" alt="live replay"><div id="help">__HELP__</div>
<script>
 const map = {' ': 'space', 'ArrowRight': 'advance', 'PageDown': 'advance', 'Enter': 'advance',
              'n': 'advance', 'ArrowLeft': 'prev', 'PageUp': 'prev', 'p': 'prev', 'r': 'restart',
              'a': 'auto'};
 const help = document.getElementById('help');
 let timer = setTimeout(() => help.style.opacity = 0, 6000);
 document.addEventListener('keydown', e => {
   if (e.key === 'f') {
     document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
   } else if (e.key === 'h' || e.key === '?') {
     help.style.opacity = 1; clearTimeout(timer); timer = setTimeout(() => help.style.opacity = 0, 6000);
   } else if (map[e.key]) {
     e.preventDefault(); fetch('/key?k=' + map[e.key]);
   }
 });
</script></body></html>"""


def run_server(player, port=8765, host='127.0.0.1', fps=25, quality=85, on_frame=None):
    """Real-time playback in a browser: frames are rendered here and streamed as MJPEG, keys come
    back from the page. Needs only Pillow. From a remote machine, forward the port (VS Code does it
    automatically; or ssh -L PORT:localhost:PORT). on_frame(image) is called for every rendered frame
    (e.g. a recorder); with it, frames are rendered even when nobody is watching. The server stops
    when player.quit becomes true."""
    import io
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    shared = {'jpeg': b'', 'seq': 0, 'clients': 0}
    cond = threading.Condition()

    def produce():                       # render only while somebody is watching (or recording)
        while True:
            if shared['clients'] == 0 and on_frame is None:
                time.sleep(0.05)
                continue
            start = time.monotonic()
            img = player.frame(start)
            if on_frame is not None:
                on_frame(img)
            if shared['clients']:
                buf = io.BytesIO()
                img.save(buf, 'JPEG', quality=quality)
                with cond:
                    shared['jpeg'], shared['seq'] = buf.getvalue(), shared['seq'] + 1
                    cond.notify_all()
            time.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))

    def watch_quit():
        while not getattr(player, 'quit', False):
            time.sleep(0.2)
        server.shutdown()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body=b'', ctype='text/html; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/':
                self._send(200, PAGE.replace('__HELP__', HELP.replace('q or Esc: quit', 'h: show keys')).encode())
            elif url.path == '/key':
                action = parse_qs(url.query).get('k', [''])[0]
                if action in ('space', 'advance', 'next', 'prev', 'restart', 'auto'):
                    player.key(action)
                self._send(204)
            elif url.path == '/status' and hasattr(player, 'status_json'):
                self._send(200, json.dumps(player.status_json()).encode(), 'application/json')
            elif url.path == '/stream':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                with cond:
                    shared['clients'] += 1
                seq = shared['seq']
                try:
                    while True:
                        with cond:
                            cond.wait_for(lambda: shared['seq'] != seq, timeout=1.0)
                            seq, jpeg = shared['seq'], shared['jpeg']
                        if jpeg:
                            self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                             + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with cond:
                        shared['clients'] -= 1
            else:
                self._send(404, b'not found', 'text/plain')

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=produce, daemon=True).start()
    threading.Thread(target=watch_quit, daemon=True).start()
    print(f'Live replay at http://{host if host != "0.0.0.0" else "localhost"}:{port}/  (Ctrl+C to stop)', flush=True)
    print('Keys in the browser tab: ' + HELP.replace('q or Esc: quit', 'h: show keys'), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--assets', default=str(HERE / 'assets'))
    ap.add_argument('--out', default=str(HERE / 'v2s_vs_mvp_demo.mp4'))
    ap.add_argument('--baseline', choices=['public', 'merged'], default='public')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed of the replay (1 = real time)')
    ap.add_argument('--fps', type=int, default=FPS)
    ap.add_argument('--preview', type=float, nargs='*', help='write PNG stills at these video times instead')
    live = ap.add_argument_group('real-time playback (instead of writing a video)')
    live.add_argument('--live', action='store_true', help='play in a window (needs opencv-python with GUI)')
    live.add_argument('--serve', type=int, nargs='?', const=8765, default=None, metavar='PORT',
                      help='play in a browser tab at http://localhost:PORT (default port 8765)')
    live.add_argument('--host', default='127.0.0.1', help='--serve: address to listen on')
    live.add_argument('--auto', action='store_true', help='play all examples back to back without key presses')
    live.add_argument('--loop', action='store_true', help='with --auto: start over after the end card')
    live.add_argument('--fullscreen', action='store_true', help='--live: open the window fullscreen')
    args = ap.parse_args()

    assets = Path(args.assets)
    meta = json.loads((assets / 'examples.json').read_text())
    segs = build_timeline(meta, assets, args.baseline, args.speed)
    total = sum(s[1] for s in segs)
    if args.live or args.serve is not None:
        scenes = [payload[0] for kind, _, payload in segs if kind == 'scene']
        player = Player(scenes, meta, args.baseline, args.speed, auto=args.auto, loop=args.loop)
        if args.live:
            run_window(player, fps=args.fps, fullscreen=args.fullscreen)
        else:
            run_server(player, port=args.serve, host=args.host, fps=min(args.fps, 25))
        return
    if args.preview is not None:
        for T in args.preview:
            out = Path(args.out).with_name(f'preview_{T:06.2f}.png')
            frame_at(segs, T, meta, args.baseline).save(out)
            print('wrote', out)
        return

    import imageio_ffmpeg
    n = int(math.ceil(total * args.fps))
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{W}x{H}', '-r', str(args.fps), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(n):
        T = f / args.fps
        proc.stdin.write(frame_at(segs, T, meta, args.baseline).tobytes())
        if f % (args.fps * 10) == 0:
            print(f'frame {f}/{n}  ({time.time() - t0:.0f} s)', flush=True)
    proc.stdin.close()
    proc.wait()
    print(f'wrote {args.out}: {n} frames, {n / args.fps:.1f} s')


if __name__ == '__main__':
    main()
