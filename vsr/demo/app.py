"""VSR · GUI Grounding Lab — Interactive Gradio Workbench (Milestone M3).

Strict hygiene invariants:
1. Top-level imports avoid `torch`, `transformers`, `qwen_vl_utils`, network calls,
   and `.launch()`. GPU models are lazy-loaded only inside `preload_models()` /
   `LiveGPUVSRBackend`.
2. Uploaded or example screenshots are clamped to `MAX_PIXELS_8B = 4096 * 2160`
   (`8_847_360` pixels) before inference to prevent OOM, while 2B Critic inputs
   enforce `MAX_PIXELS_2B = 2_116_800`.
3. Curated examples come strictly from the Dev Pool (`Fold 0` / `Fold 1`).
"""

from __future__ import annotations

import hashlib
import html
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Protocol

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src.mvp_engine import (  # noqa: E402
    compute_attention_metrics,
    compute_iou,
    gaussian_soft_suppression,
    grid_to_pixel,
    pixel_to_grid,
    rank_attention_regions,
    select_recovery_crop,
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

MAX_PIXELS_8B = 4096 * 2160  # 8,847,360
MIN_PIXELS_8B = 3136
MAX_PIXELS_2B = 2_116_800

DEFAULT_GROUNDER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_CRITIC_MODEL = "microsoft/GUI-Actor-Verifier-2B"
DEFAULT_CRITIC_VIEW_MODE = "gui_actor_native_crop500"
DEFAULT_TAU_EXIT = 0.77
DEFAULT_TAU_MID = 0.57
DEFAULT_TAU_RECOVER = 0.70
DEFAULT_DELTA_REC = 0.05
DEFAULT_TEMPERATURE = 1.3920
DEFAULT_LAM = 0.8
DEFAULT_SIGMA = 2.0
DEFAULT_IOU_THRESHOLD = 0.6
DEFAULT_CROP_W = 1288
DEFAULT_CROP_H = 728


def _resolve_default_lora_path() -> str | None:
    """Resolve default trained seed42 LoRA checkpoint path if present on disk."""
    env_override = os.environ.get("VSR_CRITIC_LORA_PATH", "").strip()
    if env_override:
        if env_override.lower() in {"none", "zero_shot", "zeroshot", "off"}:
            return None
        return env_override
    cand = VSR_ROOT / "artifacts" / "checkpoints" / "gui_actor_native_crop500_seed42"
    if (cand / "adapter_config.json").is_file() and (cand / "adapter_model.safetensors").is_file():
        return str(cand)
    return None

# ---------------------------------------------------------------------------
# 3 Curated Dev Examples (Strictly Fold 0 & Fold 1)
# ---------------------------------------------------------------------------

CURATED_EXAMPLES: list[dict[str, Any]] = [
    {
        "label": "Case 1 (Skip): PyCharm 5K — Run Current Code [Fold 1 / both_correct]",
        "sample_id": "pycharm_macos_20",
        "app_group": "pycharm_macos",
        "application": "pycharm",
        "platform": "macos",
        "category_group": "Dev",
        "ui_type": "icon",
        "fold": 1,
        "split_role": "dev",
        "img_filename": "pycharm_mac/screenshot_2024-10-23_14-55-52.png",
        "img_size": [5120, 2880],
        "instruction": "run current code",
        "instruction_cn": "运行当前代码",
        "target_bbox": [2536, 84, 2606, 146],
        "target_area_ratio": 0.00029432508680555554,
        "candidates_raw": [
            {
                "stage": "full_image",
                "point": [2554, 112],
                "in_bbox": True,
                "output": "(499, 39)",
                "region": [0, 0, 5120, 2880],
                "coverage": 0,
            },
            {
                "stage": "subimage_1",
                "point": [2565, 110],
                "in_bbox": True,
                "output": "(505, 152)",
                "region": [1916, 0, 3204, 728],
                "coverage": 30,
            },
            {
                "stage": "subimage_2",
                "point": [2566, 110],
                "in_bbox": True,
                "output": "(539, 152)",
                "region": [1874, 0, 3162, 728],
                "coverage": 30,
            },
        ],
        "mvp_centroid_candidate": {
            "point": [2561.6666666666665, 110.66666666666667],
            "in_bbox": True,
            "group_size": 3,
        },
        "mvp_final_prediction": {
            "stage": "group_1_best_coverage",
            "point": [2565, 110],
            "in_bbox": True,
            "output": "(505, 152)",
            "region": [1916, 0, 3204, 728],
            "coverage": 30,
        },
        "error_type": "both_correct",
        "type_c_covered": False,
        "mock_preset": {
            "logits": {"full": 3.4, "sub1": 3.2, "sub2": 3.1, "rec": 0.0},
            "mean_logprob": -0.08,
            "attn_peaks_norm": [(2560 / 5120, 115 / 2880, 1.0)],
        },
    },
    {
        "label": "Case 2 (Verify Rescue): Word macOS — Formatting Marks [Fold 0 / rescued_by_mvp]",
        "sample_id": "word_macos_57",
        "app_group": "word_macos",
        "application": "word",
        "platform": "macos",
        "category_group": "Office",
        "ui_type": "icon",
        "fold": 0,
        "split_role": "dev",
        "img_filename": "word_mac/screenshot_2024-10-23_20-40-46.png",
        "img_size": [2560, 1440],
        "instruction": "show/hide formatting marks in word",
        "instruction_cn": "在 Word 中显示/隐藏格式标记",
        "target_bbox": [1190, 192, 1220, 221],
        "target_area_ratio": 0.00023600260416666667,
        "candidates_raw": [
            {
                "stage": "full_image",
                "point": [704, 144],
                "in_bbox": False,
                "output": "(275, 100)",
                "region": [0, 0, 2560, 1440],
                "coverage": 0,
            },
            {
                "stage": "subimage_1",
                "point": [1200, 205],
                "in_bbox": True,
                "output": "(932, 283)",
                "region": [0, 0, 1288, 728],
                "coverage": 73,
            },
            {
                "stage": "subimage_2",
                "point": [1202, 205],
                "in_bbox": True,
                "output": "(924, 283)",
                "region": [12, 0, 1300, 728],
                "coverage": 73,
            },
        ],
        "mvp_centroid_candidate": {
            "point": [1201.0, 205.0],
            "in_bbox": True,
            "group_size": 2,
        },
        "mvp_final_prediction": {
            "stage": "group_1_best_coverage",
            "point": [1200, 205],
            "in_bbox": True,
            "output": "(932, 283)",
            "region": [0, 0, 1288, 728],
            "coverage": 73,
        },
        "error_type": "rescued_by_mvp",
        "type_c_covered": False,
        "mock_preset": {
            "logits": {"full": -1.8, "sub1": 2.9, "sub2": 2.7, "rec": 0.0},
            "mean_logprob": -1.15,
            "attn_peaks_norm": [
                (644 / 2560, 364 / 1440, 0.85),
                (1205 / 2560, 206 / 1440, 0.70),
            ],
        },
    },
    {
        "label": "Case 3 (Recover vs Verify-Skip): Blender — Set Position Node [Fold 0 / both_wrong]",
        "sample_id": "blender_windows_24",
        "app_group": "blender_windows",
        "application": "blender",
        "platform": "windows",
        "category_group": "Creative",
        "ui_type": "text",
        "fold": 0,
        "split_role": "dev",
        "img_filename": "blender_windows/screenshot_2024-12-02_13-32-22.png",
        "img_size": [2560, 1440],
        "instruction": "Add a Set Position Node",
        "instruction_cn": "新增一个设置位置节点",
        "target_bbox": [1969, 853, 2219, 873],
        "target_area_ratio": 0.0013563368055555555,
        "candidates_raw": [
            {
                "stage": "full_image",
                "point": [1080, 885],
                "in_bbox": False,
                "output": "(422, 615)",
                "region": [0, 0, 2560, 1440],
                "coverage": 0,
            },
            {
                "stage": "subimage_1",
                "point": [1297, 733],
                "in_bbox": False,
                "output": "(874, 31)",
                "region": [172, 712, 1460, 1440],
                "coverage": 86,
            },
            {
                "stage": "subimage_2",
                "point": [1307, 735],
                "in_bbox": False,
                "output": "(832, 127)",
                "region": [236, 644, 1524, 1372],
                "coverage": 86,
            },
        ],
        "mvp_centroid_candidate": {
            "point": [1302.0, 734.0],
            "in_bbox": False,
            "group_size": 2,
        },
        "mvp_final_prediction": {
            "stage": "group_1_best_coverage",
            "point": [1297, 733],
            "in_bbox": False,
            "output": "(874, 31)",
            "region": [172, 712, 1460, 1440],
            "coverage": 86,
        },
        "error_type": "both_wrong",
        "type_c_covered": False,
        "mock_preset": {
            "logits": {"full": -2.1, "sub1": -1.7, "sub2": -1.5, "rec": 2.4},
            "mean_logprob": -1.65,
            "attn_peaks_norm": [
                (850 / 2560, 1040 / 1440, 1.0),
                (2094 / 2560, 863 / 1440, 0.36),
            ],
            "rec_point": [2094, 863],
        },
    },
]


# ---------------------------------------------------------------------------
# Image Clamping & Coordinate Helpers
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _compute_clamped_dims(width: int, height: int, max_pixels: int) -> tuple[int, int, bool]:
    if width <= 0 or height <= 0 or max_pixels <= 0:
        raise ValueError(f"Invalid dimensions ({width}x{height}) or max_pixels={max_pixels}")
    if width * height <= max_pixels:
        return int(width), int(height), False
    scale = math.sqrt(float(max_pixels) / float(width * height))
    new_w = max(1, int(math.floor(width * scale)))
    new_h = max(1, int(math.floor(height * scale)))
    while new_w * new_h > max_pixels:
        if new_w >= new_h and new_w > 1:
            new_w -= 1
        elif new_h > 1:
            new_h -= 1
        else:
            break
    return new_w, new_h, True


def clamp_image_with_meta(
    image: Image.Image,
    max_pixels: int = MAX_PIXELS_8B,
) -> tuple[Image.Image, dict[str, Any]]:
    """Clamp PIL image pixel count to `<= max_pixels` while preserving aspect ratio."""
    if image is None:
        raise ValueError("image must not be None")
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image)).convert("RGB")
    else:
        image = image.convert("RGB")

    orig_w, orig_h = image.size
    new_w, new_h, clamped = _compute_clamped_dims(orig_w, orig_h, int(max_pixels))
    if clamped:
        out_img = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        out_img = image

    meta = {
        "original_size": [orig_w, orig_h],
        "clamped_size": [new_w, new_h],
        "scale_x": float(new_w) / float(orig_w),
        "scale_y": float(new_h) / float(orig_h),
        "clamped": clamped,
        "max_pixels": int(max_pixels),
        "pixels": int(new_w * new_h),
    }
    return out_img, meta


def clamp_image_max_pixels(
    image: Image.Image,
    max_pixels: int = MAX_PIXELS_8B,
) -> Image.Image:
    """Return a PIL image with `width * height <= max_pixels` (OOM prevention guard)."""
    out_img, _ = clamp_image_with_meta(image, max_pixels=max_pixels)
    return out_img


def _point_in_bbox(point: tuple[float, float] | list[float], bbox: list[int] | tuple[int, int, int, int] | None) -> bool | None:
    if bbox is None or len(bbox) != 4:
        return None
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return bool(x1 <= x <= x2 and y1 <= y <= y2)


def _scale_example_meta(example_meta: dict[str, Any], target_size: tuple[int, int]) -> dict[str, Any]:
    """Scale curated Dev bbox & candidate coordinates to match a clamped canvas size."""
    orig_w, orig_h = example_meta["img_size"]
    tgt_w, tgt_h = target_size
    if orig_w == tgt_w and orig_h == tgt_h:
        return dict(example_meta)
    sx = float(tgt_w) / float(orig_w)
    sy = float(tgt_h) / float(orig_h)

    scaled = dict(example_meta)
    scaled["img_size"] = [tgt_w, tgt_h]
    tb = example_meta.get("target_bbox")
    if tb:
        scaled["target_bbox"] = [
            int(round(tb[0] * sx)),
            int(round(tb[1] * sy)),
            int(round(tb[2] * sx)),
            int(round(tb[3] * sy)),
        ]
    scaled_cands = []
    for c in example_meta.get("candidates_raw", []):
        nc = dict(c)
        pt = c["point"]
        nc["point"] = [int(round(pt[0] * sx)), int(round(pt[1] * sy))]
        reg = c["region"]
        nc["region"] = [
            int(round(reg[0] * sx)),
            int(round(reg[1] * sy)),
            int(round(reg[2] * sx)),
            int(round(reg[3] * sy)),
        ]
        scaled_cands.append(nc)
    scaled["candidates_raw"] = scaled_cands

    preset = dict(example_meta.get("mock_preset", {}))
    if "rec_point" in preset:
        rp = preset["rec_point"]
        preset["rec_point"] = [int(round(rp[0] * sx)), int(round(rp[1] * sy))]
    scaled["mock_preset"] = preset
    return scaled


# ---------------------------------------------------------------------------
# Deterministic Synthetic GUI Renderer & Example Image Resolver
# ---------------------------------------------------------------------------

def render_synthetic_gui_screenshot(
    example_meta: dict[str, Any],
    max_pixels: int = MAX_PIXELS_8B,
) -> Image.Image:
    """Render a deterministic synthetic desktop GUI screenshot matching `example_meta`."""
    orig_w, orig_h = [int(v) for v in example_meta.get("img_size", [2560, 1440])]
    w, h, _ = _compute_clamped_dims(orig_w, orig_h, max_pixels)
    scaled_meta = _scale_example_meta(example_meta, (w, h))

    app = str(scaled_meta.get("application", "desktop")).lower()
    platform = str(scaled_meta.get("platform", "windows")).lower()
    ui_type = str(scaled_meta.get("ui_type", "icon")).lower()
    sid = str(scaled_meta.get("sample_id", "dev_sample"))

    dark_theme = app in {"pycharm", "blender"}
    if dark_theme:
        bg_color = (30, 31, 34) if app == "pycharm" else (40, 40, 40)
        panel_color = (43, 45, 48)
        canvas_color = (24, 25, 28)
        border_color = (64, 67, 72)
        text_color = (224, 226, 232)
        muted_color = (138, 144, 156)
        accent_color = (53, 116, 240) if app == "pycharm" else (230, 126, 34)
    else:
        bg_color = (243, 244, 246)
        panel_color = (255, 255, 255)
        canvas_color = (252, 252, 254)
        border_color = (203, 213, 225)
        text_color = (30, 41, 59)
        muted_color = (100, 116, 139)
        accent_color = (43, 87, 154)

    img = Image.new("RGB", (w, h), bg_color)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Structural chrome dimensions
    top_bar_h = max(24, int(0.03 * h))
    toolbar_top = top_bar_h
    toolbar_bottom = max(top_bar_h + 36, int(0.14 * h))
    status_h = max(22, int(0.028 * h))
    left_w = max(80, int(0.18 * w))
    right_x = int(0.73 * w)

    # Top OS bar
    draw.rectangle([0, 0, w, top_bar_h], fill=accent_color if not dark_theme else (38, 40, 44))
    if platform == "macos":
        r = max(5, top_bar_h // 5)
        cy = top_bar_h // 2
        for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            cx = 16 + idx * (r * 3)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        draw.text((16 + r * 10, max(4, cy - 6)), f"{app.title()} — Workspace (Dev)", fill=(240, 244, 248), font=font)
    else:
        draw.text((14, max(4, top_bar_h // 2 - 6)), f"{app.title()} Studio — Dev Preview", fill=text_color, font=font)
        for idx, label in enumerate(("_", "[]", "X")):
            bx = w - (3 - idx) * 34
            draw.rectangle([bx, 4, bx + 26, top_bar_h - 4], outline=border_color, width=1)
            draw.text((bx + 8, max(5, top_bar_h // 2 - 6)), label, fill=text_color, font=font)

    # Toolbar / Ribbon
    draw.rectangle([0, toolbar_top, w, toolbar_bottom], fill=panel_color, outline=border_color, width=1)
    # Left Dock & Right Inspector
    draw.rectangle([0, toolbar_bottom, left_w, h - status_h], fill=panel_color, outline=border_color, width=1)
    draw.rectangle([right_x, toolbar_bottom, w, h - status_h], fill=panel_color, outline=border_color, width=1)
    # Central Viewport
    draw.rectangle([left_w, toolbar_bottom, right_x, h - status_h], fill=canvas_color, outline=border_color, width=1)
    # Bottom Status Bar
    draw.rectangle([0, h - status_h, w, h], fill=panel_color, outline=border_color, width=1)
    draw.text((12, h - status_h + 5), f"Sample: {sid} | {w}x{h} | Dev Split", fill=muted_color, font=font)

    # Deterministic decorative toolbar buttons & sidebar/canvas rows
    seed_int = int(hashlib.sha256(sid.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed_int)

    btn_y1 = toolbar_top + max(6, int(0.18 * (toolbar_bottom - toolbar_top)))
    btn_y2 = toolbar_bottom - max(6, int(0.18 * (toolbar_bottom - toolbar_top)))
    x_cursor = 24
    while x_cursor + 44 < w - 24:
        bw = int(rng.integers(32, 68))
        draw.rounded_rectangle(
            [x_cursor, btn_y1, x_cursor + bw, btn_y2],
            radius=5,
            fill=bg_color,
            outline=border_color,
            width=1,
        )
        x_cursor += bw + 12

    # Sidebar tree items
    for row_idx in range(12):
        ry = toolbar_bottom + 24 + row_idx * max(28, int(0.045 * h))
        if ry + 20 >= h - status_h:
            break
        indent = 16 + int(row_idx % 3) * 14
        draw.rectangle([indent, ry, left_w - 18, ry + 18], fill=bg_color, outline=border_color, width=1)

    # Central viewport grid / document lines
    if not dark_theme:
        doc_x1 = left_w + int(0.08 * (right_x - left_w))
        doc_x2 = right_x - int(0.08 * (right_x - left_w))
        draw.rectangle([doc_x1, toolbar_bottom + 24, doc_x2, h - status_h - 24], fill=(255, 255, 255), outline=border_color, width=2)
        for line_idx in range(14):
            ly = toolbar_bottom + 64 + line_idx * max(26, int(0.04 * h))
            if ly + 10 >= h - status_h - 32:
                break
            lw = int((doc_x2 - doc_x1 - 60) * (0.55 + 0.4 * rng.random()))
            draw.rectangle([doc_x1 + 30, ly, doc_x1 + 30 + lw, ly + 8], fill=(218, 224, 232))
    else:
        for gx in range(left_w + 48, right_x, 72):
            draw.line([(gx, toolbar_bottom), (gx, h - status_h)], fill=(45, 48, 54), width=1)
        for gy in range(toolbar_bottom + 48, h - status_h, 72):
            draw.line([(left_w, gy), (right_x, gy)], fill=(45, 48, 54), width=1)

    # Right inspector / node menu items
    for row_idx in range(14):
        ry = toolbar_bottom + 24 + row_idx * max(28, int(0.045 * h))
        if ry + 22 >= h - status_h:
            break
        draw.rounded_rectangle([right_x + 18, ry, w - 18, ry + 22], radius=4, fill=bg_color, outline=border_color, width=1)

    # Draw distractors near failed initial candidates so Dual-View illustrates hard negatives
    for cand in scaled_meta.get("candidates_raw", []):
        if not cand.get("in_bbox", False):
            cx, cy = [int(v) for v in cand["point"]]
            dw = max(24, int(0.018 * w))
            dh = max(18, int(0.016 * h))
            draw.rounded_rectangle(
                [cx - dw, cy - dh, cx + dw, cy + dh],
                radius=4,
                fill=panel_color,
                outline=(120, 130, 145),
                width=2,
            )
            draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=muted_color)

    # Draw authentic target widget inside target_bbox
    tb = scaled_meta.get("target_bbox")
    if tb and len(tb) == 4:
        x1, y1, x2, y2 = [int(v) for v in tb]
        draw.rounded_rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], radius=4, fill=panel_color, outline=accent_color, width=2)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        if ui_type == "icon":
            if app == "pycharm":
                # Green Run play triangle
                r = max(6, min(x2 - x1, y2 - y1) // 3)
                draw.polygon([(cx - r // 2, cy - r), (cx - r // 2, cy + r), (cx + r, cy)], fill=(73, 182, 117))
            elif app == "word":
                # Formatting pilcrow glyph approximation
                r = max(5, min(x2 - x1, y2 - y1) // 3)
                draw.ellipse([cx - r, cy - r, cx, cy], fill=accent_color)
                draw.line([(cx, cy - r), (cx, cy + r)], fill=accent_color, width=2)
                draw.line([(cx + 4, cy - r), (cx + 4, cy + r)], fill=accent_color, width=2)
            else:
                r = max(5, min(x2 - x1, y2 - y1) // 3)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=accent_color)
        else:
            label_txt = str(scaled_meta.get("instruction", "Target"))[:26]
            draw.text((x1 + 6, max(y1 + 2, cy - 6)), label_txt, fill=text_color, font=font)

    return img


def resolve_example_image(
    example_meta: dict[str, Any],
    image_dir: str | Path | None = None,
    max_pixels: int = MAX_PIXELS_8B,
) -> tuple[Image.Image, str]:
    """Load real ScreenSpot-Pro PNG if present locally, else render deterministic Dev GUI canvas."""
    candidate_dirs: list[Path] = []
    if image_dir is not None:
        candidate_dirs.append(Path(image_dir))
    env_dir = os.environ.get("SCREENSPOT_PRO_IMAGE_DIR", "").strip()
    if env_dir:
        candidate_dirs.append(Path(env_dir))
    candidate_dirs.append(Path("/content/data/screenspot-pro/images"))

    rel_name = str(example_meta.get("img_filename", ""))
    if rel_name:
        for base in candidate_dirs:
            full_path = base / rel_name
            if full_path.is_file():
                with Image.open(full_path) as raw_im:
                    return clamp_image_max_pixels(raw_im, max_pixels=max_pixels), str(full_path)

    return render_synthetic_gui_screenshot(example_meta, max_pixels=max_pixels), "synthetic_dev_render"


# ---------------------------------------------------------------------------
# Lazy M4 (`src.critic`) & M6 (`src.vsr_policy`) Adapters + Pure-PIL Fallbacks
# ---------------------------------------------------------------------------

def _crop_centered_with_padding(
    image: Image.Image,
    point_px: tuple[float, float],
    crop_w: int,
    crop_h: int,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Extract a `crop_w x crop_h` crop centered at `point_px` with symmetric edge padding."""
    rgb = image.convert("RGB")
    img_w, img_h = rgb.size
    cx = int(round(float(point_px[0])))
    cy = int(round(float(point_px[1])))
    half_w = crop_w // 2
    half_h = crop_h // 2

    src_x1 = cx - half_w
    src_y1 = cy - half_h
    src_x2 = src_x1 + crop_w
    src_y2 = src_y1 + crop_h

    pad_left = max(0, -src_x1)
    pad_top = max(0, -src_y1)
    pad_right = max(0, src_x2 - img_w)
    pad_bottom = max(0, src_y2 - img_h)

    if pad_left == 0 and pad_top == 0 and pad_right == 0 and pad_bottom == 0:
        crop = rgb.crop((src_x1, src_y1, src_x2, src_y2))
    else:
        arr = np.asarray(rgb)
        padded = np.pad(
            arr,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="edge",
        )
        crop = Image.fromarray(
            padded[
                src_y1 + pad_top : src_y2 + pad_top,
                src_x1 + pad_left : src_x2 + pad_left,
            ]
        )

    clamped_box = (
        max(0, src_x1),
        max(0, src_y1),
        min(img_w, src_x2),
        min(img_h, src_y2),
    )
    return crop, clamped_box


def _render_dual_view_crosshair_fallback(
    image: Image.Image,
    point_px: tuple[float, float],
    local_size: int = 512,
    global_size: tuple[int, int] = (640, 360),
) -> tuple[Image.Image, Image.Image]:
    """Pure-PIL fallback matching Dual-View Clear-Center Crosshair + Global BBox contract."""
    local_img, crop_box = _crop_centered_with_padding(image, point_px, local_size, local_size)
    local_draw = ImageDraw.Draw(local_img)
    cx = local_size // 2
    cy = local_size // 2
    r_inner = 14
    r_outer = 38

    # Outward hollow crosshair (central 28x28 area completely clear)
    ticks = [
        ((cx, cy - r_outer), (cx, cy - r_inner)),
        ((cx, cy + r_inner), (cx, cy + r_outer)),
        ((cx - r_outer, cy), (cx - r_inner, cy)),
        ((cx + r_inner, cy), (cx + r_outer, cy)),
    ]
    for p0, p1 in ticks:
        local_draw.line([p0, p1], fill=(0, 0, 0), width=5)
        local_draw.line([p0, p1], fill=(239, 68, 68), width=3)

    # Global letterboxed thumbnail with local crop box highlight
    gw, gh = int(global_size[0]), int(global_size[1])
    rgb = image.convert("RGB")
    iw, ih = rgb.size
    scale = min(float(gw) / float(iw), float(gh) / float(ih))
    nw = max(1, int(round(iw * scale)))
    nh = max(1, int(round(ih * scale)))
    resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)

    global_img = Image.new("RGB", (gw, gh), (15, 23, 42))
    ox = (gw - nw) // 2
    oy = (gh - nh) // 2
    global_img.paste(resized, (ox, oy))

    gdraw = ImageDraw.Draw(global_img)
    if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
        bx1 = ox + int(round(crop_box[0] * scale))
        by1 = oy + int(round(crop_box[1] * scale))
        bx2 = ox + int(round(crop_box[2] * scale))
        by2 = oy + int(round(crop_box[3] * scale))
        if bx2 > bx1 and by2 > by1:
            gdraw.rectangle([bx1, by1, bx2, by2], outline=(245, 158, 11), width=3)
    gpx = max(0, min(gw - 1, ox + int(round(float(point_px[0]) * scale))))
    gpy = max(0, min(gh - 1, oy + int(round(float(point_px[1]) * scale))))
    gdraw.ellipse([gpx - 4, gpy - 4, gpx + 4, gpy + 4], fill=(239, 68, 68), outline=(255, 255, 255))
    return local_img, global_img


def _render_gui_actor_native_crop500_fallback(
    image: Image.Image,
    point_px: tuple[float, float],
    radius: int = 7,
    width: int = 3,
    crop_size: int = 500,
) -> Image.Image:
    """Pure-PIL fallback matching GUI-Actor-Verifier-2B 500x500 hollow red circle."""
    crop_img, _ = _crop_centered_with_padding(image, point_px, crop_size, crop_size)
    draw = ImageDraw.Draw(crop_img)
    cx = crop_size // 2
    cy = crop_size // 2
    r = int(radius)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 0), width=int(width))
    return crop_img


def _load_critic_helpers() -> tuple[Any, Any, Any]:
    """Lazily import M4 `src.critic` renderers/scorer, falling back cleanly if M4 is absent."""
    try:
        from src.critic import (  # type: ignore
            CriticScorer,
            render_dual_view_crosshair,
            render_gui_actor_native_crop500,
        )
        return render_dual_view_crosshair, render_gui_actor_native_crop500, CriticScorer
    except ImportError:
        return (
            _render_dual_view_crosshair_fallback,
            _render_gui_actor_native_crop500_fallback,
            None,
        )


def _load_policy_module() -> Any | None:
    """Lazily import M6 `src.vsr_policy` if available."""
    try:
        import src.vsr_policy as vsr_policy  # type: ignore

        return vsr_policy
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Visualization Renderers (Annotated Overlay, Attention Heatmap, Dual-View)
# ---------------------------------------------------------------------------

def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int] | list[int],
    color: tuple[int, int, int],
    width: int = 3,
    dash: int = 14,
) -> None:
    x1, y1, x2, y2 = [int(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return
    for x in range(x1, x2, dash * 2):
        draw.line([(x, y1), (min(x2, x + dash), y1)], fill=color, width=width)
        draw.line([(x, y2), (min(x2, x + dash), y2)], fill=color, width=width)
    for y in range(y1, y2, dash * 2):
        draw.line([(x1, y), (x1, min(y2, y + dash))], fill=color, width=width)
        draw.line([(x2, y), (x2, min(y2, y + dash))], fill=color, width=width)


def _render_annotated_overlay(
    image: Image.Image,
    candidates: list[dict[str, Any]],
    selected_idx: int,
    target_bbox: list[int] | tuple[int, int, int, int] | None = None,
) -> Image.Image:
    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    w, h = out.size
    r = max(8, min(18, min(w, h) // 90))

    if target_bbox and len(target_bbox) == 4:
        _draw_dashed_rect(draw, target_bbox, (16, 185, 129), width=3, dash=10)
        tx1, ty1 = int(target_bbox[0]), max(0, int(target_bbox[1]) - 14)
        draw.text((tx1, ty1), "GT", fill=(16, 185, 129), font=font)

    stage_colors = {
        "full_image": (217, 119, 6),   # Amber
        "subimage_1": (2, 132, 199),   # Cyan
        "subimage_2": (79, 70, 229),   # Indigo
        "recover_crop": (124, 58, 237),  # Purple
    }

    for idx, cand in enumerate(candidates):
        stage = str(cand.get("stage", "cand"))
        col = stage_colors.get(stage, (245, 158, 11))
        reg = cand.get("region")
        if reg and stage != "full_image":
            _draw_dashed_rect(draw, reg, col, width=max(2, r // 4), dash=16)

        px, py = [int(round(float(v))) for v in cand["point"]]
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(255, 255, 255), width=4)
        draw.ellipse([px - r, py - r, px + r, py + r], outline=col, width=2)
        tag = f"{cand.get('label', stage)} (s={cand['score']:.2f})"
        draw.text((min(w - 140, px + r + 4), max(2, py - 8)), tag, fill=col, font=font)

    if 0 <= selected_idx < len(candidates):
        sel = candidates[selected_idx]
        sx, sy = [int(round(float(v))) for v in sel["point"]]
        sr = r + 6
        sel_col = (5, 150, 105)
        draw.line([(sx - sr, sy), (sx + sr, sy)], fill=(255, 255, 255), width=5)
        draw.line([(sx, sy - sr), (sx, sy + sr)], fill=(255, 255, 255), width=5)
        draw.line([(sx - sr, sy), (sx + sr, sy)], fill=sel_col, width=3)
        draw.line([(sx, sy - sr), (sx, sy + sr)], fill=sel_col, width=3)
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=sel_col, outline=(255, 255, 255))

    return out


def _apply_jet_colormap(norm_grid: np.ndarray) -> np.ndarray:
    """Map normalized `[0, 1]` 2D array to RGB uint8 `(H, W, 3)` without external GPU deps."""
    x = np.clip(norm_grid, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _overlay_single_heatmap(
    base_img: Image.Image,
    attn_grid: np.ndarray,
    title: str,
    alpha: float = 0.45,
) -> Image.Image:
    arr = np.asarray(attn_grid, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo > 1e-12:
        norm = (arr - lo) / (hi - lo)
    else:
        norm = np.zeros_like(arr, dtype=np.float64)

    heat_small = Image.fromarray(_apply_jet_colormap(norm), mode="RGB")
    heat_full = heat_small.resize(base_img.size, Image.Resampling.BILINEAR)
    blended = Image.blend(base_img.convert("RGB"), heat_full, alpha=alpha)
    if blended.width >= 16 and blended.height >= 36:
        box_x2 = min(blended.width - 8, 340)
        if box_x2 > 8:
            draw = ImageDraw.Draw(blended)
            draw.rectangle([8, 8, box_x2, 34], fill=(15, 23, 42))
            draw.text((16, 14), title, fill=(248, 250, 252), font=ImageFont.load_default())
    return blended


def _render_attention_heatmap(
    base_img: Image.Image,
    raw_grid: np.ndarray,
    suppressed_grid: np.ndarray | None = None,
) -> Image.Image:
    raw_overlay = _overlay_single_heatmap(base_img, raw_grid, "Layer-24 ',' Attention A(u)")
    if suppressed_grid is None:
        return raw_overlay

    sup_overlay = _overlay_single_heatmap(
        base_img, suppressed_grid, "Gaussian Soft-Suppressed A'(u)"
    )
    w, h = raw_overlay.size
    gap = 12
    canvas = Image.new("RGB", (w * 2 + gap, h), (15, 23, 42))
    canvas.paste(raw_overlay, (0, 0))
    canvas.paste(sup_overlay, (w + gap, 0))
    # Keep display image compact while preserving detail
    if canvas.width > 1920:
        scale = 1920.0 / float(canvas.width)
        canvas = canvas.resize(
            (1920, max(1, int(round(canvas.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    return canvas


def _compose_dual_view_panel(local_view: Image.Image, global_view: Image.Image) -> Image.Image:
    """Combine 512x512 local crosshair view and 640x360 global bbox view side-by-side."""
    lw, lh = local_view.size
    gw, gh = global_view.size
    header_h = 28
    pad = 12
    total_w = lw + gw + pad * 3
    total_h = max(lh, gh) + header_h + pad * 2
    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((pad, 8), f"Dual-View Local ({lw}x{lh}) Clear-Center Crosshair", fill=(226, 232, 240), font=font)
    draw.text((pad * 2 + lw, 8), f"Dual-View Global ({gw}x{gh}) Crop Context", fill=(226, 232, 240), font=font)
    canvas.paste(local_view, (pad, header_h + pad // 2))
    canvas.paste(global_view, (pad * 2 + lw, header_h + pad // 2 + max(0, (lh - gh) // 2)))
    return canvas


def _format_decision_html(
    branch: str,
    selected: dict[str, Any],
    calls_8b: int,
    calls_2b: int,
    tau_exit: float,
    tau_recover: float,
    delta_rec: float,
    temperature: float,
    full_pass_stats: dict[str, Any],
    latency_ms: dict[str, float],
    mode_label: str,
    enable_recover: bool = True,
    enable_progressive_exit: bool = False,
    tau_mid: float = DEFAULT_TAU_MID,
) -> str:
    colors = {
        "Skip": ("#065F46", "#ECFDF5", "#10B981"),
        "Progressive-Verify (2x Exit)": ("#0F766E", "#F0FDFA", "#14B8A6"),
        "Verify": ("#92400E", "#FFFBEB", "#F59E0B"),
        "Recover": ("#5B21B6", "#F5F3FF", "#8B5CF6"),
        "Verify-Skip (Gate-2 disabled)": ("#334155", "#F1F5F9", "#64748B"),
        "Verify-Skip (Recover disabled)": ("#334155", "#F1F5F9", "#64748B"),
        "Verify-Skip (Recover rejected)": ("#991B1B", "#FEF2F2", "#EF4444"),
    }
    fg, bg, border = colors.get(branch, ("#1E293B", "#F8FAFC", "#64748B"))
    pt = selected["point"]
    prog_part = f", tau_mid={tau_mid:.2f}" if enable_progressive_exit else ""
    if enable_recover:
        thresh_text = (
            f"Thresholds: tau_exit={tau_exit:.2f}{prog_part}, "
            f"tau_recover={tau_recover:.2f}, delta_rec={delta_rec:.2f}"
        )
    else:
        thresh_text = (
            f"Thresholds: tau_exit={tau_exit:.2f}{prog_part}, "
            f"tau_gate2={tau_recover:.2f}, delta_rec={delta_rec:.2f} (Gate-2 disabled)"
        )
    total_ms = float(latency_ms.get("total_latency_ms", latency_ms.get("total", 0.0)))
    refine_ms = max(0.0, total_ms - float(latency_ms.get("mvp_full_ms", 0.0)) - float(latency_ms.get("preprocess_ms", 0.0)))
    return (
        f"<div style='border:2px solid {border};background:{bg};color:{fg};"
        f"padding:12px 16px;border-radius:10px;font-family:sans-serif;'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
        f"<span style='font-size:18px;font-weight:700;'>Decision Branch: {html.escape(branch)}</span>"
        f"<span style='font-size:13px;font-weight:600;'>Calls: {calls_8b}x 8B + {calls_2b}x 2B | "
        f"Total: {total_ms:.2f} ms (Refinement: +{refine_ms:.2f} ms, {html.escape(mode_label)})</span></div>"
        f"<div style='margin-top:8px;font-size:14px;'>"
        f"Final Point: <b>({pt[0]}, {pt[1]})</b> &nbsp;|&nbsp; "
        f"Calibrated Score <code>s = sigmoid(z / {temperature:.4f})</code>: "
        f"<b>{selected['score']:.4f}</b> (raw logit z={selected['logit']:.3f}) &nbsp;|&nbsp; "
        f"{thresh_text}"
        f"</div>"
        f"<div style='margin-top:6px;font-size:12px;opacity:0.9;'>"
        f"Call #1 Stats: mean_logprob={full_pass_stats['mean_logprob']:.3f}, "
        f"attn_entropy={full_pass_stats['attn_entropy']:.3f}, "
        f"attn_spread={full_pass_stats['attn_spread']:.3f}"
        f"</div></div>"
    )


# ---------------------------------------------------------------------------
# Inference Backends (Offline CPU Mock + Lazy GPU Live Engine)
# ---------------------------------------------------------------------------

class VSRBackend(Protocol):
    mode_name: str

    def run_full_pass(self, image: Image.Image, instruction: str, example_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        ...

    def run_crop_pass(
        self,
        image: Image.Image,
        crop_box: tuple[int, int, int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ...

    def score_candidate(
        self,
        image: Image.Image,
        point: tuple[int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> float:
        ...


def _build_synthetic_attention_grid(
    width: int,
    height: int,
    peaks_norm: list[tuple[float, float, float]],
) -> np.ndarray:
    h_grid = max(8, min(64, max(1, height // 32)))
    w_grid = max(8, min(128, max(1, width // 32)))
    ys, xs = np.mgrid[0:h_grid, 0:w_grid]
    grid = np.full((h_grid, w_grid), 0.01, dtype=np.float64)
    for nx, ny, amp in peaks_norm:
        gx = float(nx) * float(w_grid) - 0.5
        gy = float(ny) * float(h_grid) - 0.5
        dist_sq = (xs - gx) ** 2 + (ys - gy) ** 2
        grid += float(amp) * np.exp(-dist_sq / (2.0 * 2.2 * 2.2))
    grid /= float(np.sum(grid))
    return grid


class MockVSRBackend:
    """Deterministic CPU-only backend for local UI smoke testing without GPU weights."""

    mode_name = "offline_mock"

    def __init__(self, force_branch: str | None = None) -> None:
        self.force_branch = force_branch

    def _match_curated(self, instruction: str, example_meta: dict[str, Any] | None) -> dict[str, Any] | None:
        if example_meta is not None and "mock_preset" in example_meta:
            return example_meta
        norm = instruction.strip().lower()
        for ex in CURATED_EXAMPLES:
            if ex["instruction"].strip().lower() == norm:
                return ex
        return None

    def run_full_pass(
        self,
        image: Image.Image,
        instruction: str,
        example_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        w, h = image.size
        matched = self._match_curated(instruction, example_meta)
        if matched is not None:
            scaled = _scale_example_meta(matched, (w, h))
            preset = scaled["mock_preset"]
            full_cand = next(
                (c for c in scaled["candidates_raw"] if c["stage"] == "full_image"),
                scaled["candidates_raw"][0],
            )
            pt = (int(full_cand["point"][0]), int(full_cand["point"][1]))
            grid = _build_synthetic_attention_grid(w, h, preset["attn_peaks_norm"])
            mean_lp = float(preset["mean_logprob"])
            raw_out = str(full_cand.get("output", "(500, 500)"))
        else:
            digest = int(hashlib.sha256(f"{instruction}|{w}x{h}".encode("utf-8")).hexdigest()[:8], 16)
            nx = 0.25 + ((digest % 50) / 100.0)
            ny = 0.20 + (((digest // 50) % 55) / 100.0)
            pt = (max(0, min(w - 1, int(round(nx * w)))), max(0, min(h - 1, int(round(ny * h)))))
            nx2 = 0.82 if nx < 0.5 else 0.18
            ny2 = 0.72 if ny < 0.5 else 0.25
            grid = _build_synthetic_attention_grid(w, h, [(nx, ny, 1.0), (nx2, ny2, 0.45)])
            mean_lp = -0.25 if self.force_branch == "skip" else -1.10
            raw_out = f"({int(pt[0] * 1000 / max(1, w))}, {int(pt[1] * 1000 / max(1, h))})"

        metrics = compute_attention_metrics(grid)
        return {
            "point": pt,
            "raw_output": raw_out,
            "visual_attention_grid": grid,
            "mean_logprob": mean_lp,
            "num_generated_tokens": 7,
            "attn_entropy": metrics["attn_entropy"],
            "neg_entropy": metrics["neg_entropy"],
            "normalized_entropy": metrics["normalized_entropy"],
            "attn_spread": metrics["attn_spread"],
            "spatial_variance": metrics["spatial_variance"],
            "norm_spatial_spread": metrics["norm_spatial_spread"],
            "max_prob": metrics["max_prob"],
            "resized_size": (w, h),
            "captured_ok": True,
        }

    def run_crop_pass(
        self,
        image: Image.Image,
        crop_box: tuple[int, int, int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        w, h = image.size
        matched = self._match_curated(instruction, example_meta)
        if matched is not None:
            scaled = _scale_example_meta(matched, (w, h))
            if stage_label in {"subimage_1", "subimage_2"}:
                cand = next((c for c in scaled["candidates_raw"] if c["stage"] == stage_label), None)
                if cand is not None:
                    return {
                        "point": (int(cand["point"][0]), int(cand["point"][1])),
                        "raw_output": str(cand.get("output", "(500, 500)")),
                        "crop_box": crop_box,
                        "mean_logprob": -0.45,
                        "num_generated_tokens": 7,
                        "resized_size": (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]),
                    }
            if stage_label == "recover_crop" and "rec_point" in scaled.get("mock_preset", {}):
                rp = scaled["mock_preset"]["rec_point"]
                return {
                    "point": (int(rp[0]), int(rp[1])),
                    "raw_output": "(640, 480)",
                    "crop_box": crop_box,
                    "mean_logprob": -0.30,
                    "num_generated_tokens": 7,
                    "resized_size": (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]),
                }

        x1, y1, x2, y2 = [int(v) for v in crop_box]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        return {
            "point": (cx, cy),
            "raw_output": "(500, 500)",
            "crop_box": (x1, y1, x2, y2),
            "mean_logprob": -0.55,
            "num_generated_tokens": 7,
            "resized_size": (max(1, x2 - x1), max(1, y2 - y1)),
        }

    def score_candidate(
        self,
        image: Image.Image,
        point: tuple[int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> float:
        if self.force_branch == "skip":
            return 3.4
        if self.force_branch == "verify":
            return -1.6 if stage_label == "full_image" else 2.6
        if self.force_branch == "recover":
            return 2.4 if stage_label == "recover_crop" else -1.8
        if self.force_branch == "recover_rejected":
            return -1.4 if stage_label == "recover_crop" else -1.5

        matched = self._match_curated(instruction, example_meta)
        if matched is not None:
            logits = matched["mock_preset"]["logits"]
            key_map = {
                "full_image": "full",
                "subimage_1": "sub1",
                "subimage_2": "sub2",
                "recover_crop": "rec",
            }
            return float(logits.get(key_map.get(stage_label, "full"), 0.0))

        # Deterministic score for arbitrary uploaded screenshots
        digest = int(hashlib.sha256(f"{instruction}|{stage_label}".encode("utf-8")).hexdigest()[:6], 16)
        if stage_label == "full_image":
            return 2.6 if (digest % 3 == 0) else -0.8
        if stage_label in {"subimage_1", "subimage_2"}:
            return 1.8 if (digest % 2 == 0) else -0.9
        return 2.1


class LiveGPUVSRBackend:
    """Lazy-initialized GPU backend wrapping MVPMergedEngine (8B) and CriticScorer (2B)."""

    mode_name = "live_gpu"

    def __init__(
        self,
        grounder_model_path: str = DEFAULT_GROUNDER_MODEL,
        critic_model_path: str = DEFAULT_CRITIC_MODEL,
        critic_lora_path: str | None = None,
        critic_view_mode: str | None = None,
        max_pixels_8b: int = MAX_PIXELS_8B,
        max_pixels_2b: int = MAX_PIXELS_2B,
    ) -> None:
        self.grounder_model_path = grounder_model_path
        self.critic_model_path = critic_model_path
        self.critic_lora_path = critic_lora_path
        self.critic_view_mode = critic_view_mode
        self.max_pixels_8b = int(max_pixels_8b)
        self.max_pixels_2b = int(max_pixels_2b)
        self.grounder: Any = None
        self.critic: Any = None
        self.critic_swapped_for_headroom: bool = False
        self._lock = threading.Lock()
        self._warmed_up = False

    def load(self) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with self._lock:
            if self.grounder is None:
                from src.mvp_engine import MVPMergedEngine

                self.grounder = MVPMergedEngine.from_pretrained(
                    model_path=self.grounder_model_path,
                    attn_layer=24,
                    target_token_id=",",
                    min_pixels=MIN_PIXELS_8B,
                    max_pixels=self.max_pixels_8b,
                    attn_implementation="sdpa",
                )
            if self.critic is None:
                _, _, critic_cls = _load_critic_helpers()
                if critic_cls is None:
                    raise RuntimeError(
                        "src.critic (M4) is not available in this workspace yet. "
                        "Use MockVSRBackend (`use_mock=True`) for CPU demo or build M4 first."
                    )
                critic_kwargs: dict[str, Any] = {
                    "model_path": self.critic_model_path,
                    "adapter_path": self.critic_lora_path,
                    "max_pixels": self.max_pixels_2b,
                }
                if self.critic_view_mode is not None:
                    critic_kwargs["view_mode"] = self.critic_view_mode
                self.critic = critic_cls.from_pretrained(**critic_kwargs)

    def _park_critic_to_cpu(self) -> bool:
        import torch

        critic_model = getattr(self.critic, "model", None)
        if self.critic is None or critic_model is None or not hasattr(critic_model, "to"):
            return False
        try:
            from accelerate.hooks import remove_hook_from_submodules  # type: ignore

            remove_hook_from_submodules(critic_model)
        except Exception:
            pass
        for obj in (
            critic_model,
            getattr(critic_model, "base_model", None),
            getattr(getattr(critic_model, "base_model", None), "model", None),
        ):
            if obj is not None and hasattr(obj, "hf_device_map"):
                try:
                    delattr(obj, "hf_device_map")
                except Exception:
                    pass
        critic_model.to("cpu")
        self.critic_swapped_for_headroom = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def _ensure_8b_headroom(self, min_free_gib: float = 2.6) -> bool:
        import torch

        if not torch.cuda.is_available():
            return False
        torch.cuda.empty_cache()
        free_b, _total_b = torch.cuda.mem_get_info()
        if float(free_b) < float(min_free_gib) * float(1024 ** 3):
            return self._park_critic_to_cpu()
        return False

    def _ensure_critic_cuda(self) -> bool:
        import torch

        if not torch.cuda.is_available() or self.critic is None:
            return False
        critic_model = getattr(self.critic, "model", None)
        if critic_model is None or not hasattr(critic_model, "to"):
            return False
        dev_str = ""
        dev_fn = getattr(self.critic, "_device", None)
        if callable(dev_fn):
            dev_str = str(dev_fn()).lower()
        elif hasattr(critic_model, "parameters"):
            try:
                dev_str = str(next(critic_model.parameters()).device).lower()
            except StopIteration:
                dev_str = ""
        if dev_str.startswith("cpu"):
            torch.cuda.empty_cache()
            critic_model.to("cuda:0")
            return True
        return False

    def warmup(self) -> dict[str, Any]:
        import torch

        self.load()
        if not self._warmed_up:
            dummy = Image.new("RGB", (256, 256), color=(32, 40, 48))
            self._ensure_8b_headroom()
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
            try:
                _ = self.grounder.run_full_pass(dummy, "warmup target", max_new_tokens=8)
            except oom_cls:
                self._park_critic_to_cpu()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _ = self.grounder.run_full_pass(dummy, "warmup target", max_new_tokens=8)
            _ = self.score_candidate(dummy, (128, 128), "warmup target", "full_image")
            self._warmed_up = True
        return {
            "status": "warmed_up",
            "mode": self.mode_name,
            "critic_swapped_for_headroom": bool(self.critic_swapped_for_headroom),
            "max_pixels_8b": self.max_pixels_8b,
            "max_pixels_2b": self.max_pixels_2b,
        }

    def run_full_pass(
        self,
        image: Image.Image,
        instruction: str,
        example_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        self.load()
        self._ensure_8b_headroom()
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        try:
            return self.grounder.run_full_pass(image, instruction)
        except oom_cls:
            self._park_critic_to_cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return self.grounder.run_full_pass(image, instruction)

    def run_crop_pass(
        self,
        image: Image.Image,
        crop_box: tuple[int, int, int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import torch

        self.load()
        self._ensure_8b_headroom()
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
        try:
            return self.grounder.run_crop_pass(image, crop_box, instruction, resize=True)
        except oom_cls:
            self._park_critic_to_cpu()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return self.grounder.run_crop_pass(image, crop_box, instruction, resize=True)

    @staticmethod
    def _extract_critic_logit(res: Any) -> float:
        if isinstance(res, dict):
            for key in ("margin_all", "margin_official", "logit", "score"):
                if key in res and res[key] is not None:
                    return float(res[key])
            raise KeyError(
                f"Critic result dict missing margin/logit/score keys: {sorted(res.keys())}"
            )
        return float(res)

    def score_candidate(
        self,
        image: Image.Image,
        point: tuple[int, int],
        instruction: str,
        stage_label: str,
        example_meta: dict[str, Any] | None = None,
    ) -> float:
        self.load()
        self._ensure_critic_cuda()
        if hasattr(self.critic, "score_candidate"):
            res = self.critic.score_candidate(image, point, instruction)
            return self._extract_critic_logit(res)
        if hasattr(self.critic, "score_point"):
            res = self.critic.score_point(image, point, instruction)
            return self._extract_critic_logit(res)
        if hasattr(self.critic, "score"):
            res = self.critic.score(image, point, instruction)
            return self._extract_critic_logit(res)
        raise RuntimeError(
            "Loaded CriticScorer exposes none of `score_candidate`, `score_point`, or `score`."
        )


# ---------------------------------------------------------------------------
# Singleton Preload & Warmup Hooks
# ---------------------------------------------------------------------------

_BACKEND_LOCK = threading.Lock()
_CACHED_BACKENDS: dict[str, Any] = {}
_ACTIVE_GPU_KEY: str | None = None


def _build_gpu_backend_spec(
    grounder_model_path: str = DEFAULT_GROUNDER_MODEL,
    critic_model_path: str = DEFAULT_CRITIC_MODEL,
    critic_lora_path: str | None = None,
    critic_view_mode: str | None = None,
) -> tuple[str, str | None, str | None]:
    if critic_lora_path is None:
        eff_lora = _resolve_default_lora_path()
    elif str(critic_lora_path).strip().lower() in {"", "none", "zero_shot", "zeroshot", "off"}:
        eff_lora = None
    else:
        eff_lora = str(critic_lora_path)

    eff_view = critic_view_mode
    if eff_view is None and eff_lora is not None:
        eff_view = DEFAULT_CRITIC_VIEW_MODE

    key = (
        f"gpu:{grounder_model_path}:{critic_model_path}:{eff_lora}"
        if eff_view is None
        else f"gpu:{grounder_model_path}:{critic_model_path}:{eff_lora}:{eff_view}"
    )
    return key, eff_lora, eff_view


def preload_models(
    use_mock: bool = False,
    run_warmup: bool = True,
    grounder_model_path: str = DEFAULT_GROUNDER_MODEL,
    critic_model_path: str = DEFAULT_CRITIC_MODEL,
    critic_lora_path: str | None = None,
    critic_view_mode: str | None = None,
) -> dict[str, Any]:
    """Thread-safe lazy model loader & warm-up hook (never called on module import)."""
    global _ACTIVE_GPU_KEY
    with _BACKEND_LOCK:
        if use_mock:
            backend = _CACHED_BACKENDS.get("mock")
            if backend is None:
                backend = MockVSRBackend()
                _CACHED_BACKENDS["mock"] = backend
            return {
                "status": "ready",
                "mode": "offline_mock",
                "warmed_up": True,
                "critic_lora_path": None,
                "max_pixels_8b": MAX_PIXELS_8B,
                "max_pixels_2b": MAX_PIXELS_2B,
            }

        key, eff_lora, eff_view = _build_gpu_backend_spec(
            grounder_model_path=grounder_model_path,
            critic_model_path=critic_model_path,
            critic_lora_path=critic_lora_path,
            critic_view_mode=critic_view_mode,
        )
        backend = _CACHED_BACKENDS.get(key)
        if backend is None:
            backend = LiveGPUVSRBackend(
                grounder_model_path=grounder_model_path,
                critic_model_path=critic_model_path,
                critic_lora_path=eff_lora,
                critic_view_mode=eff_view,
            )
            _CACHED_BACKENDS[key] = backend
        _ACTIVE_GPU_KEY = key

    if run_warmup:
        res = dict(backend.warmup())
        res["critic_lora_path"] = eff_lora
        return res
    backend.load()
    return {
        "status": "loaded",
        "mode": "live_gpu",
        "warmed_up": False,
        "critic_lora_path": eff_lora,
        "max_pixels_8b": MAX_PIXELS_8B,
        "max_pixels_2b": MAX_PIXELS_2B,
    }


def warmup(use_mock: bool = False, **kwargs: Any) -> dict[str, Any]:
    """Alias for `preload_models(..., run_warmup=True)`."""
    return preload_models(use_mock=use_mock, run_warmup=True, **kwargs)


# ---------------------------------------------------------------------------
# VSR Pipeline & Single-Sample Inference Entrypoint
# ---------------------------------------------------------------------------

class VSRDemoPipeline:
    """Orchestrates VSR Call #1 -> Skip / Verify / Recover / Verify-Skip & visualizations."""

    def __init__(self, backend: VSRBackend | None = None, use_mock: bool = False) -> None:
        global _ACTIVE_GPU_KEY
        if backend is not None:
            self.backend: VSRBackend = backend
        elif use_mock:
            self.backend = MockVSRBackend()
        else:
            with _BACKEND_LOCK:
                if _ACTIVE_GPU_KEY and _ACTIVE_GPU_KEY in _CACHED_BACKENDS:
                    self.backend = _CACHED_BACKENDS[_ACTIVE_GPU_KEY]
                else:
                    key, eff_lora, eff_view = _build_gpu_backend_spec()
                    if key not in _CACHED_BACKENDS:
                        _CACHED_BACKENDS[key] = LiveGPUVSRBackend(
                            critic_lora_path=eff_lora,
                            critic_view_mode=eff_view,
                        )
                    _ACTIVE_GPU_KEY = key
                    self.backend = _CACHED_BACKENDS[key]

    def run(
        self,
        image: Image.Image | None,
        instruction: str,
        enable_recover: bool = False,
        tau_exit: float = DEFAULT_TAU_EXIT,
        tau_recover: float = DEFAULT_TAU_RECOVER,
        delta_rec: float = DEFAULT_DELTA_REC,
        temperature: float = DEFAULT_TEMPERATURE,
        lam: float = DEFAULT_LAM,
        sigma: float = DEFAULT_SIGMA,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        example_meta: dict[str, Any] | None = None,
        enable_progressive_exit: bool = False,
        tau_mid: float = DEFAULT_TAU_MID,
    ) -> dict[str, Any]:
        if image is None:
            raise ValueError("Screenshot image is required (received None).")
        instr = str(instruction or "").strip()
        if not instr:
            raise ValueError("Target instruction must be non-empty.")

        temp = max(1e-3, float(temperature))
        t_start = time.perf_counter()
        latency_ms: dict[str, float] = {
            "preprocess_ms": 0.0,
            "mvp_full_ms": 0.0,
            "mvp_crops_ms": 0.0,
            "critic_ms": 0.0,
            "recover_crop_ms": 0.0,
            "total_latency_ms": 0.0,
        }

        t0 = time.perf_counter()
        clamped_img, img_meta = clamp_image_with_meta(image, max_pixels=MAX_PIXELS_8B)
        w, h = clamped_img.size
        scaled_meta = _scale_example_meta(example_meta, (w, h)) if example_meta else None
        gt_bbox = scaled_meta.get("target_bbox") if scaled_meta else None
        latency_ms["preprocess_ms"] = (time.perf_counter() - t0) * 1000.0

        # Lazy M4 / M6 adapters
        dual_view_fn, native_crop_fn, _ = _load_critic_helpers()
        _ = _load_policy_module()

        # Stage 1: Call #1 (MVP-Merged full pass)
        t0 = time.perf_counter()
        full_out = self.backend.run_full_pass(clamped_img, instr, example_meta=scaled_meta)
        latency_ms["mvp_full_ms"] = (time.perf_counter() - t0) * 1000.0
        calls_8b = 1

        raw_grid = np.asarray(full_out["visual_attention_grid"], dtype=np.float64)
        p0 = (int(full_out["point"][0]), int(full_out["point"][1]))

        t0 = time.perf_counter()
        z0 = float(self.backend.score_candidate(clamped_img, p0, instr, "full_image", example_meta=scaled_meta))
        s0 = _sigmoid(z0 / temp)
        latency_ms["critic_ms"] += (time.perf_counter() - t0) * 1000.0
        calls_2b = 1

        candidates: list[dict[str, Any]] = [
            {
                "label": "p0 (full)",
                "stage": "full_image",
                "point": p0,
                "region": [0, 0, w, h],
                "logit": z0,
                "score": s0,
                "in_bbox": _point_in_bbox(p0, gt_bbox),
            }
        ]

        suppressed_grid: np.ndarray | None = None
        branch: str
        selected_idx = 0

        if s0 >= float(tau_exit):
            branch = "Skip"
            selected_idx = 0
        else:
            # Stage 2: Verify via 2 local attention crops (1288x728, resize=True 2x)
            ranked = rank_attention_regions(
                raw_grid,
                (w, h),
                top_k=100,
                crop_w=DEFAULT_CROP_W,
                crop_h=DEFAULT_CROP_H,
                max_regions=10,
            )
            sub_boxes: list[tuple[int, int, int, int]] = [
                tuple(int(v) for v in item["region"]) for item in ranked[:2]
            ]
            if not sub_boxes:
                sub_boxes = [(0, 0, w, h)]

            progressive_stopped = False
            for idx, box in enumerate(sub_boxes, start=1):
                stage_name = f"subimage_{idx}"
                t0 = time.perf_counter()
                sub_out = self.backend.run_crop_pass(
                    clamped_img, box, instr, stage_name, example_meta=scaled_meta
                )
                latency_ms["mvp_crops_ms"] += (time.perf_counter() - t0) * 1000.0
                calls_8b += 1

                pt = (int(sub_out["point"][0]), int(sub_out["point"][1]))
                t0 = time.perf_counter()
                z_sub = float(
                    self.backend.score_candidate(
                        clamped_img, pt, instr, stage_name, example_meta=scaled_meta
                    )
                )
                latency_ms["critic_ms"] += (time.perf_counter() - t0) * 1000.0
                calls_2b += 1

                candidates.append(
                    {
                        "label": f"p{idx} (sub{idx})",
                        "stage": stage_name,
                        "point": pt,
                        "region": list(box),
                        "logit": z_sub,
                        "score": _sigmoid(z_sub / temp),
                        "in_bbox": _point_in_bbox(pt, gt_bbox),
                    }
                )
                if (
                    idx == 1
                    and len(sub_boxes) >= 2
                    and bool(enable_progressive_exit)
                    and max(float(c["score"]) for c in candidates) >= float(tau_mid)
                ):
                    progressive_stopped = True
                    break

            selected_idx = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
            s_best = float(candidates[selected_idx]["score"])

            if progressive_stopped:
                branch = "Progressive-Verify (2x Exit)"
            elif s_best >= float(tau_recover):
                branch = "Verify"
            elif not enable_recover:
                branch = "Verify-Skip (Gate-2 disabled)"
            else:
                # Stage 3: Gate-2 Recover (+1x 8B crop via score-aware Gaussian soft suppression)
                centers_grid = [
                    pixel_to_grid(
                        float(c["point"][0]),
                        float(c["point"][1]),
                        (w, h),
                        raw_grid.shape,
                    )
                    for c in candidates
                ]
                scores_list = [float(c["score"]) for c in candidates]
                suppressed_grid = gaussian_soft_suppression(
                    raw_grid,
                    centers_grid=centers_grid,
                    scores=scores_list,
                    lam=float(lam),
                    sigma=float(sigma),
                )
                rec_box = select_recovery_crop(
                    raw_grid,
                    (w, h),
                    existing_crops=sub_boxes,
                    centers_grid=centers_grid,
                    scores=scores_list,
                    mode="gaussian_soft_suppression",
                    iou_threshold=float(iou_threshold),
                    crop_w=DEFAULT_CROP_W,
                    crop_h=DEFAULT_CROP_H,
                    lam=float(lam),
                    sigma=float(sigma),
                )
                t0 = time.perf_counter()
                rec_out = self.backend.run_crop_pass(
                    clamped_img, rec_box, instr, "recover_crop", example_meta=scaled_meta
                )
                latency_ms["recover_crop_ms"] = (time.perf_counter() - t0) * 1000.0
                calls_8b += 1

                pt_rec = (int(rec_out["point"][0]), int(rec_out["point"][1]))
                t0 = time.perf_counter()
                z_rec = float(
                    self.backend.score_candidate(
                        clamped_img, pt_rec, instr, "recover_crop", example_meta=scaled_meta
                    )
                )
                latency_ms["critic_ms"] += (time.perf_counter() - t0) * 1000.0
                calls_2b += 1

                s_rec = _sigmoid(z_rec / temp)
                candidates.append(
                    {
                        "label": "p_rec (recover)",
                        "stage": "recover_crop",
                        "point": pt_rec,
                        "region": list(rec_box),
                        "logit": z_rec,
                        "score": s_rec,
                        "in_bbox": _point_in_bbox(pt_rec, gt_bbox),
                    }
                )
                if s_rec > s_best + float(delta_rec):
                    branch = "Recover"
                    selected_idx = len(candidates) - 1
                else:
                    branch = "Verify-Skip (Recover rejected)"

        latency_ms["total_latency_ms"] = max((time.perf_counter() - t_start) * 1000.0, 1e-6)

        selected = candidates[selected_idx]
        sel_pt = tuple(selected["point"])

        # Render visualizations
        annotated_img = _render_annotated_overlay(
            clamped_img, candidates, selected_idx, target_bbox=gt_bbox
        )
        heatmap_img = _render_attention_heatmap(
            clamped_img, raw_grid, suppressed_grid=suppressed_grid
        )
        dual_local, dual_global = dual_view_fn(clamped_img, sel_pt)
        dual_view_panel = _compose_dual_view_panel(dual_local, dual_global)
        native_circle_img = native_crop_fn(clamped_img, sel_pt)

        table_rows = []
        for i, c in enumerate(candidates):
            gt_val = "-" if c["in_bbox"] is None else ("Yes" if c["in_bbox"] else "No")
            table_rows.append(
                [
                    c["label"],
                    c["stage"],
                    f"({c['point'][0]}, {c['point'][1]})",
                    str(c["region"]),
                    round(float(c["logit"]), 3),
                    round(float(c["score"]), 4),
                    "YES" if i == selected_idx else "",
                    gt_val,
                ]
            )

        decision_html = _format_decision_html(
            branch=branch,
            selected=selected,
            calls_8b=calls_8b,
            calls_2b=calls_2b,
            tau_exit=float(tau_exit),
            tau_recover=float(tau_recover),
            delta_rec=float(delta_rec),
            temperature=temp,
            full_pass_stats=full_out,
            latency_ms=latency_ms,
            mode_label=getattr(self.backend, "mode_name", "custom"),
            enable_recover=bool(enable_recover),
            enable_progressive_exit=bool(enable_progressive_exit),
            tau_mid=float(tau_mid),
        )

        rounded_latency = {k: round(float(v), 6) for k, v in latency_ms.items()}
        total_latency_ms = float(rounded_latency["total_latency_ms"])
        refinement_overhead_ms = round(
            max(0.0, total_latency_ms - float(rounded_latency["mvp_full_ms"]) - float(rounded_latency["preprocess_ms"])),
            6,
        )

        telemetry = {
            "branch": branch,
            "final_point": list(sel_pt),
            "final_score": round(float(selected["score"]), 4),
            "calls_8b": calls_8b,
            "calls_2b": calls_2b,
            "latency_ms": rounded_latency,
            "total_latency_ms": total_latency_ms,
            "refinement_overhead_ms": refinement_overhead_ms,
            "temperature": temp,
            "thresholds": {
                "tau_exit": float(tau_exit),
                "tau_mid": float(tau_mid),
                "tau_recover": float(tau_recover),
                "delta_rec": float(delta_rec),
                "enable_progressive_exit": bool(enable_progressive_exit),
            },
            "critic_lora_path": getattr(self.backend, "critic_lora_path", None),
            "critic_swapped_for_headroom": bool(
                getattr(self.backend, "critic_swapped_for_headroom", False)
            ),
            "original_size": img_meta["original_size"],
            "clamped_size": img_meta["clamped_size"],
            "max_pixels_8b": MAX_PIXELS_8B,
            "max_pixels_2b": MAX_PIXELS_2B,
            "mode": getattr(self.backend, "mode_name", "custom"),
            "full_pass_stats": {
                "mean_logprob": round(float(full_out["mean_logprob"]), 4),
                "attn_entropy": round(float(full_out["attn_entropy"]), 4),
                "attn_spread": round(float(full_out["attn_spread"]), 4),
                "captured_ok": bool(full_out.get("captured_ok", True)),
            },
        }

        return {
            "status": "ok",
            "branch": branch,
            "final_point": sel_pt,
            "candidates": candidates,
            "table_rows": table_rows,
            "calls_8b": calls_8b,
            "calls_2b": calls_2b,
            "latency_ms": telemetry["latency_ms"],
            "total_latency_ms": total_latency_ms,
            "refinement_overhead_ms": refinement_overhead_ms,
            "annotated_image": annotated_img,
            "heatmap_image": heatmap_img,
            "dual_view_image": dual_view_panel,
            "native_circle_image": native_circle_img,
            "decision_html": decision_html,
            "telemetry": telemetry,
        }


def run_inference(
    image: Image.Image | None,
    instruction: str,
    enable_recover: bool = False,
    tau_exit: float = DEFAULT_TAU_EXIT,
    tau_recover: float = DEFAULT_TAU_RECOVER,
    delta_rec: float = DEFAULT_DELTA_REC,
    temperature: float = DEFAULT_TEMPERATURE,
    lam: float = DEFAULT_LAM,
    sigma: float = DEFAULT_SIGMA,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    use_mock: bool = False,
    backend: VSRBackend | None = None,
    example_meta: dict[str, Any] | None = None,
    enable_progressive_exit: bool = False,
    tau_mid: float = DEFAULT_TAU_MID,
) -> dict[str, Any]:
    """Programmatic VSR inference entrypoint (also aliased as `predict`)."""
    pipeline = VSRDemoPipeline(backend=backend, use_mock=use_mock)
    return pipeline.run(
        image=image,
        instruction=instruction,
        enable_recover=enable_recover,
        tau_exit=tau_exit,
        tau_recover=tau_recover,
        delta_rec=delta_rec,
        temperature=temperature,
        lam=lam,
        sigma=sigma,
        iou_threshold=iou_threshold,
        example_meta=example_meta,
        enable_progressive_exit=enable_progressive_exit,
        tau_mid=tau_mid,
    )


predict = run_inference


# ---------------------------------------------------------------------------
# Gradio UI Construction (`VSR · GUI Grounding Lab`)
# ---------------------------------------------------------------------------

def _load_curated_example(idx: int) -> tuple[Image.Image, str, dict[str, Any], str]:
    ex = CURATED_EXAMPLES[idx]
    img, img_source = resolve_example_image(ex, max_pixels=MAX_PIXELS_8B)
    info = (
        f"**Loaded Dev Example**: `{ex['sample_id']}` (Fold `{ex['fold']}`, "
        f"`{ex['error_type']}`, orig `{ex['img_size'][0]}x{ex['img_size'][1]}` -> "
        f"clamped `{img.width}x{img.height}`, source: `{img_source}`)"
    )
    return img, ex["instruction"], ex, info


def build_demo(use_mock: bool = False) -> gr.Blocks:
    """Build the `VSR · GUI Grounding Lab` Gradio Blocks interface."""
    mode_desc = "Offline Mock CPU Mode" if use_mock else "Live GPU Mode (Lazy Preload)"

    def _ui_predict(
        image: Image.Image | None,
        instruction: str,
        enable_recover: bool,
        tau_exit: float,
        tau_recover: float,
        delta_rec: float,
        temperature: float,
        lam: float,
        sigma: float,
        iou_threshold: float,
        loaded_meta: dict[str, Any] | None,
        enable_progressive_exit: bool = False,
        tau_mid: float = DEFAULT_TAU_MID,
    ) -> tuple[Any, ...]:
        matched_meta = None
        if (
            loaded_meta is not None
            and str(instruction or "").strip().lower()
            == str(loaded_meta.get("instruction", "")).strip().lower()
        ):
            matched_meta = loaded_meta

        try:
            res = run_inference(
                image=image,
                instruction=instruction,
                enable_recover=enable_recover,
                tau_exit=tau_exit,
                tau_recover=tau_recover,
                delta_rec=delta_rec,
                temperature=temperature,
                lam=lam,
                sigma=sigma,
                iou_threshold=iou_threshold,
                use_mock=use_mock,
                example_meta=matched_meta,
                enable_progressive_exit=enable_progressive_exit,
                tau_mid=tau_mid,
            )
            return (
                res["decision_html"],
                res["annotated_image"],
                res["heatmap_image"],
                res["dual_view_image"],
                res["native_circle_image"],
                res["table_rows"],
                res["telemetry"],
            )
        except Exception as exc:
            err_html = (
                "<div style='border:2px solid #DC2626;background:#FEF2F2;color:#991B1B;"
                "padding:12px 16px;border-radius:10px;font-family:sans-serif;'>"
                f"<b>Validation / Runtime Notice ({html.escape(type(exc).__name__)}):</b> "
                f"{html.escape(str(exc))}</div>"
            )
            return (
                err_html,
                None,
                None,
                None,
                None,
                [],
                {"status": "error", "error_type": type(exc).__name__, "message": str(exc)},
            )

    def _ui_preload() -> str:
        try:
            st = preload_models(use_mock=use_mock, run_warmup=True)
            lora_tag = Path(st["critic_lora_path"]).name if st.get("critic_lora_path") else "none"
            return (
                f"**Engine Ready**: `{st['mode']}` | warmed_up=`{st['warmed_up']}` | "
                f"LoRA=`{lora_tag}` | `max_pixels_8b={MAX_PIXELS_8B:,}` | `max_pixels_2b={MAX_PIXELS_2B:,}`"
            )
        except Exception as exc:
            return f"**Preload Error**: `{exc}`"

    init_status_text = "**Engine Status:** Lazy-initialized on demand (0 GPU memory used at startup)."
    with _BACKEND_LOCK:
        if not use_mock and _ACTIVE_GPU_KEY and _ACTIVE_GPU_KEY in _CACHED_BACKENDS:
            active_be = _CACHED_BACKENDS[_ACTIVE_GPU_KEY]
            if getattr(active_be, "grounder", None) is not None and getattr(active_be, "critic", None) is not None:
                lora_name = (
                    Path(active_be.critic_lora_path).name
                    if getattr(active_be, "critic_lora_path", None)
                    else "zero_shot"
                )
                init_status_text = (
                    f"**Engine Ready (Preloaded)**: `live_gpu` | warmed_up=`{getattr(active_be, '_warmed_up', False)}` | "
                    f"`{active_be.grounder_model_path}` + `{active_be.critic_model_path}` (`{lora_name}`) | "
                    f"`max_pixels_8b={MAX_PIXELS_8B:,}` | `max_pixels_2b={MAX_PIXELS_2B:,}`"
                )

    with gr.Blocks(analytics_enabled=False, title="VSR · GUI Grounding Lab") as demo:
        loaded_meta_state = gr.State(value=None)

        gr.Markdown(
            "# VSR · GUI Grounding Lab\n"
            f"**Mode:** {mode_desc} | **OOM Caps:** `8B max_pixels = {MAX_PIXELS_8B:,}` (`4096x2160`), "
            f"`2B max_pixels = {MAX_PIXELS_2B:,}` | **Protocol:** Strictly Dev Pool (`Fold 0 / Fold 1`)"
        )
        engine_status_md = gr.Markdown(init_status_text)

        with gr.Row():
            with gr.Column(scale=5):
                input_image = gr.Image(type="pil", label="GUI Screenshot (Upload or Select Dev Example)")
                instruction_box = gr.Textbox(
                    label="Target Element Instruction",
                    placeholder="e.g., Add a Set Position Node",
                    lines=2,
                )
                with gr.Row():
                    run_btn = gr.Button("Run VSR", variant="primary")
                    preload_btn = gr.Button("Preload & Warmup")

                gr.Markdown("### Curated Dev Examples (Fold 0 / Fold 1)")
                with gr.Row():
                    ex0_btn = gr.Button("Case 1: PyCharm 5K (Skip)")
                    ex1_btn = gr.Button("Case 2: Word macOS (Verify)")
                    ex2_btn = gr.Button("Case 3: Blender (Recover / Verify-Skip)")
                example_info_md = gr.Markdown("_Select a curated Dev example or upload any screenshot._")

                with gr.Accordion("VSR Policy & Recovery Hyperparameters", open=True):
                    enable_progressive_cb = gr.Checkbox(
                        value=False,
                        label="Enable Progressive Exit (Allow 2x early exit after Crop #1)",
                    )
                    tau_exit_sl = gr.Slider(0.50, 0.99, value=DEFAULT_TAU_EXIT, step=0.01, label="tau_exit (1x Skip threshold)")
                    tau_mid_sl = gr.Slider(0.30, 0.95, value=DEFAULT_TAU_MID, step=0.01, label="tau_mid (2x Progressive Exit threshold)")
                    temp_sl = gr.Slider(0.20, 3.00, value=DEFAULT_TEMPERATURE, step=0.0001, label="Temperature T* (Calibration)")
                    enable_recover_cb = gr.Checkbox(
                        value=False,
                        label="Enable Gate-2 Recover (+1x 8B via Gaussian Soft Suppression)",
                    )
                    tau_recover_sl = gr.Slider(0.10, 0.95, value=DEFAULT_TAU_RECOVER, step=0.01, label="tau_recover (Recover trigger)")
                    delta_rec_sl = gr.Slider(0.0, 0.30, value=DEFAULT_DELTA_REC, step=0.01, label="delta_rec (Anti-regression margin)")
                    lam_sl = gr.Slider(0.0, 1.0, value=DEFAULT_LAM, step=0.05, label="Suppression lambda")
                    sigma_sl = gr.Slider(0.5, 6.0, value=DEFAULT_SIGMA, step=0.25, label="Suppression sigma (grid patches)")
                    iou_sl = gr.Slider(0.1, 0.95, value=DEFAULT_IOU_THRESHOLD, step=0.05, label="Recovery Crop Max IoU")

            with gr.Column(scale=7):
                decision_html = gr.HTML(
                    value="<div style='padding:12px;border:1px solid #CBD5E1;border-radius:8px;'>Click <b>Run VSR</b> to evaluate adaptive computation routing.</div>"
                )
                with gr.Tabs():
                    with gr.Tab("Annotated Grounding & Crops"):
                        annotated_out = gr.Image(type="pil", label="Initial p_full, Crops & Final Grounding")
                    with gr.Tab("Layer-24 Attention Heatmap"):
                        heatmap_out = gr.Image(type="pil", label="Layer-24 ',' Attention A(u) vs Suppressed A'(u)")
                    with gr.Tab("Critic Visual Prompts"):
                        dual_view_out = gr.Image(type="pil", label="Dual-View Clear-Center Crosshair (512x512 + 640x360)")
                        native_circle_out = gr.Image(type="pil", label="Native GUI-Actor Hollow Red Circle (500x500)")

                candidate_df = gr.Dataframe(
                    headers=[
                        "Candidate",
                        "Stage",
                        "Point (x, y)",
                        "Crop Region [x1,y1,x2,y2]",
                        "Raw Logit z",
                        "Calibrated Score s",
                        "Selected",
                        "In GT BBox",
                    ],
                    value=[],
                    interactive=False,
                    label="Candidate Comparison",
                )
                telemetry_json = gr.JSON(label="Per-Stage Latency (ms) & 8B/2B Call Counts")

        ex0_btn.click(
            fn=lambda: _load_curated_example(0),
            inputs=[],
            outputs=[input_image, instruction_box, loaded_meta_state, example_info_md],
        )
        ex1_btn.click(
            fn=lambda: _load_curated_example(1),
            inputs=[],
            outputs=[input_image, instruction_box, loaded_meta_state, example_info_md],
        )
        ex2_btn.click(
            fn=lambda: _load_curated_example(2),
            inputs=[],
            outputs=[input_image, instruction_box, loaded_meta_state, example_info_md],
        )

        preload_btn.click(fn=_ui_preload, inputs=[], outputs=[engine_status_md])
        run_btn.click(
            fn=_ui_predict,
            inputs=[
                input_image,
                instruction_box,
                enable_recover_cb,
                tau_exit_sl,
                tau_recover_sl,
                delta_rec_sl,
                temp_sl,
                lam_sl,
                sigma_sl,
                iou_sl,
                loaded_meta_state,
                enable_progressive_cb,
                tau_mid_sl,
            ],
            outputs=[
                decision_html,
                annotated_out,
                heatmap_out,
                dual_view_out,
                native_circle_out,
                candidate_df,
                telemetry_json,
            ],
        )

    return demo


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch VSR · GUI Grounding Lab")
    parser.add_argument("--mock", action="store_true", help="Use deterministic offline CPU mock backend")
    parser.add_argument("--preload", action="store_true", help="Preload and warm up models before serving")
    parser.add_argument(
        "--lora-path",
        type=str,
        default=None,
        help="Optional LoRA adapter path override (defaults to seed42 gui_actor_native_crop500 checkpoint)",
    )
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    if args.lora_path is not None:
        os.environ["VSR_CRITIC_LORA_PATH"] = args.lora_path

    if args.preload:
        preload_models(use_mock=args.mock, run_warmup=True, critic_lora_path=args.lora_path)

    app = build_demo(use_mock=args.mock)
    app.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())
