"""MVP-Merged engine and CPU-testable spatial suppression / recovery crop primitives.

Top-level imports are strictly restricted to the Python standard library and NumPy so
that CPU unit tests and offline scripts never import `torch`, `transformers`, or GPU
vendor modules. Heavy GPU/model dependencies are lazy-loaded inside `MVPMergedEngine`.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np


SYSTEM_PROMPT = (
    "You are an expert UI element locator. Given a GUI image and a user's element "
    "description, provide the coordinates of the specified element as a single (x,y) "
    "point. The image resolution is height {height} and width {width}. For elements "
    "with area, return the center point.\n\n"
    "Output the coordinate pair exactly:\n"
    "(x,y)"
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MVP_VENDOR_DIR = REPO_ROOT / "18794project" / "third_party" / "MVP"

VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
IM_END_TOKEN_ID = 151645
ENDOFTEXT_TOKEN_ID = 151643


def grid_to_pixel(
    gx: float,
    gy: float,
    img_size: tuple[int, int],
    grid_shape: tuple[int, int],
) -> tuple[float, float]:
    """Convert `(grid_x, grid_y)` center coordinates to `(pixel_x, pixel_y)` in original image.

    `grid_shape` is `(H_grid, W_grid)` matching `attn_grid.shape`; `img_size` is `(W, H)`.
    Matches `mvp_sspro_qwen3vl.py:131-132`: `(patch + 0.5) * (dim / num_patches)`.
    """
    width, height = int(img_size[0]), int(img_size[1])
    h_grid, w_grid = int(grid_shape[0]), int(grid_shape[1])
    if width <= 0 or height <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"Invalid img_size={img_size} or grid_shape={grid_shape}")
    px = (float(gx) + 0.5) * (float(width) / float(w_grid))
    py = (float(gy) + 0.5) * (float(height) / float(h_grid))
    return (px, py)


def pixel_to_grid(
    px: float,
    py: float,
    img_size: tuple[int, int],
    grid_shape: tuple[int, int],
) -> tuple[float, float]:
    """Inverse of `grid_to_pixel`: map `(pixel_x, pixel_y)` to continuous `(grid_x, grid_y)`."""
    width, height = int(img_size[0]), int(img_size[1])
    h_grid, w_grid = int(grid_shape[0]), int(grid_shape[1])
    if width <= 0 or height <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"Invalid img_size={img_size} or grid_shape={grid_shape}")
    gx = float(px) * (float(w_grid) / float(width)) - 0.5
    gy = float(py) * (float(h_grid) / float(height)) - 0.5
    return (gx, gy)


def extract_coordinates(raw_string: str) -> tuple[int, int]:
    """Extract first `(x, y)` integer coordinate pair from model output, returning `(0, 0)` on failure."""
    try:
        matches = re.findall(r"\((-?\d*\.?\d+),\s*(-?\d*\.?\d+)\)", str(raw_string))
        if not matches:
            return (0, 0)
        x_str, y_str = matches[0]
        return (int(float(x_str)), int(float(y_str)))
    except (ValueError, TypeError, IndexError):
        return (0, 0)


def rescale_crop_point(
    pred_x: int | float,
    pred_y: int | float,
    crop_box: tuple[int, int, int, int],
    resize_2x: bool = True,
    zoom_factor: float | None = None,
) -> tuple[int, int]:
    """Map 0..1000 normalized crop prediction back to original image pixel coordinates.

    When `zoom_factor is None`, preserves baseline MVP's exact `resize=True` 2x subimage
    integer-floor convention (`mvp_sspro_qwen3vl.py:277-278, 321-326`).
    When `zoom_factor` is provided (e.g., 1.0, 1.5, 2.0), maps Qwen3-VL's normalized
    `[0, 1000]` coordinates directly onto `[x1, x2] x [y1, y2]` without integer-halving loss.
    """
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    orig_w = x2 - x1
    orig_h = y2 - y1
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid crop_box={crop_box}")

    if zoom_factor is not None:
        if isinstance(zoom_factor, bool):
            raise ValueError(f"zoom_factor must be numeric (not bool), got {zoom_factor!r}")
        zf = float(zoom_factor)
        if not math.isfinite(zf) or zf <= 0.0:
            raise ValueError(f"zoom_factor must be finite and > 0, got {zoom_factor!r}")
        px_f = float(pred_x)
        py_f = float(pred_y)
        if not (math.isfinite(px_f) and math.isfinite(py_f)):
            raise ValueError(f"pred_x and pred_y must be finite, got ({pred_x!r}, {pred_y!r})")
        final_x = int(round(px_f / 1000.0 * orig_w + x1))
        final_y = int(round(py_f / 1000.0 * orig_h + y1))
        return (final_x, final_y)

    px = int(pred_x)
    py = int(pred_y)
    if resize_2x:
        px = px // 2
        py = py // 2
        sub_w = orig_w * 2
        sub_h = orig_h * 2
    else:
        sub_w = orig_w
        sub_h = orig_h

    final_x = int(px / 1000.0 * sub_w + x1)
    final_y = int(py / 1000.0 * sub_h + y1)
    return (final_x, final_y)


def gaussian_soft_suppression(
    attn_grid: np.ndarray,
    centers_grid: list[tuple[float, float]],
    scores: list[float],
    lam: float = 0.8,
    sigma: float = 2.0,
) -> np.ndarray:
    """Apply score-aware Gaussian soft suppression on a 2D attention grid.

    Formula:
        A'(u) = A(u) * prod_i [1 - lam * (1 - s_i) * exp(-||u - u_i||^2 / (2 * sigma^2))]

    Args:
        attn_grid: 2D array of shape `(H_grid, W_grid)`.
        centers_grid: List of `(grid_x, grid_y)` center coordinates (`col, row`).
        scores: List of confidence scores in `[0, 1]` corresponding to `centers_grid`.
        lam: Suppression strength in `[0, 1]`.
        sigma: Gaussian radius in grid patch units (`> 0`).
    """
    attn = np.asarray(attn_grid, dtype=np.float64)
    if attn.ndim != 2 or attn.size == 0:
        raise ValueError(f"attn_grid must be non-empty 2D array, got shape {attn.shape}")
    if not np.all(np.isfinite(attn)):
        raise ValueError("attn_grid must contain only finite values (no NaN or Inf)")
    sigma_f = float(sigma)
    if not math.isfinite(sigma_f) or sigma_f <= 0.0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    lam_f = float(lam)
    if not math.isfinite(lam_f):
        raise ValueError(f"lam must be finite, got {lam}")
    if len(centers_grid) != len(scores):
        raise ValueError(
            f"centers_grid length ({len(centers_grid)}) != scores length ({len(scores)})"
        )

    validated_pairs: list[tuple[float, float, float]] = []
    for (gx, gy), s_i in zip(centers_grid, scores):
        gx_f, gy_f, s_f = float(gx), float(gy), float(s_i)
        if not (math.isfinite(gx_f) and math.isfinite(gy_f) and math.isfinite(s_f)):
            raise ValueError(
                f"centers_grid and scores must contain finite values, got center={(gx, gy)}, score={s_i}"
            )
        validated_pairs.append((gx_f, gy_f, s_f))

    out = np.array(attn, dtype=np.float64, copy=True)
    if not validated_pairs:
        return out

    lam_c = float(np.clip(lam_f, 0.0, 1.0))
    if lam_c == 0.0:
        return out

    h_grid, w_grid = attn.shape
    ys, xs = np.mgrid[0:h_grid, 0:w_grid]
    denom = 2.0 * sigma_f * sigma_f

    for gx_f, gy_f, s_f in validated_pairs:
        s_c = float(np.clip(s_f, 0.0, 1.0))
        dist_sq = (xs - gx_f) ** 2 + (ys - gy_f) ** 2
        factor = 1.0 - lam_c * (1.0 - s_c) * np.exp(-dist_sq / denom)
        out *= np.clip(factor, 0.0, 1.0)

    return out


def compute_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute intersection-over-union between two `(x1, y1, x2, y2)` boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def _clamp_crop_box(
    cx: float,
    cy: float,
    width: int,
    height: int,
    crop_w: int,
    crop_h: int,
) -> tuple[int, int, int, int]:
    """Center a `sub_w x sub_h` box at `(cx, cy)` and shift inside `[0, width] x [0, height]`."""
    cx_f = float(cx)
    cy_f = float(cy)
    if not (math.isfinite(cx_f) and math.isfinite(cy_f)):
        raise ValueError(f"Center coordinates (cx, cy) must be finite, got ({cx!r}, {cy!r})")

    w, h = int(width), int(height)
    cw, ch = int(crop_w), int(crop_h)
    if w <= 0 or h <= 0 or cw <= 0 or ch <= 0:
        raise ValueError(
            f"width, height, crop_w, crop_h must be > 0, got {(width, height, crop_w, crop_h)}"
        )

    sub_w = min(cw, w)
    sub_h = min(ch, h)

    left = max(0.0, cx_f - sub_w / 2.0)
    top = max(0.0, cy_f - sub_h / 2.0)
    right = min(float(w), left + sub_w)
    bottom = min(float(h), top + sub_h)

    if right - left < sub_w:
        if left == 0.0:
            right = float(sub_w)
        else:
            left = right - sub_w
    if bottom - top < sub_h:
        if top == 0.0:
            bottom = float(sub_h)
        else:
            top = bottom - sub_h

    return (int(left), int(top), int(right), int(bottom))


def rank_attention_regions(
    attn_grid: np.ndarray,
    img_size: tuple[int, int],
    top_k: int = 100,
    crop_w: int = 1288,
    crop_h: int = 728,
    max_regions: int = 10,
) -> list[dict[str, Any]]:
    """Rank deduplicated crop boxes by number of top-k attention centers covered."""
    grid = np.asarray(attn_grid, dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError(f"attn_grid must be non-empty 2D array, got shape {grid.shape}")
    if not np.all(np.isfinite(grid)):
        raise ValueError("attn_grid must contain only finite values (no NaN or Inf)")
    width, height = int(img_size[0]), int(img_size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid img_size={img_size}")
    if int(crop_w) <= 0 or int(crop_h) <= 0:
        raise ValueError(f"crop_w and crop_h must be > 0, got ({crop_w}, {crop_h})")

    h_grid, w_grid = grid.shape
    flat = grid.ravel()
    k = min(int(top_k), int(flat.size))
    if k <= 0:
        return []

    top_idx = np.argsort(-flat, kind="stable")[:k]
    if np.any(flat > 0.0):
        pos_idx = top_idx[flat[top_idx] > 0.0]
        if pos_idx.size > 0:
            top_idx = pos_idx
    points: list[tuple[float, float]] = []
    peak_vals: list[float] = []
    for idx in top_idx:
        row = int(idx) // w_grid
        col = int(idx) % w_grid
        points.append(grid_to_pixel(float(col), float(row), (width, height), (h_grid, w_grid)))
        peak_vals.append(float(flat[idx]))

    candidates: list[tuple[tuple[int, int, int, int], int, float, tuple[float, float]]] = []
    for (px, py), peak_val in zip(points, peak_vals):
        box = _clamp_crop_box(px, py, width, height, crop_w, crop_h)
        left, top, right, bottom = box
        coverage = sum(1 for (x, y) in points if left <= x <= right and top <= y <= bottom)
        candidates.append((box, coverage, peak_val, (px, py)))

    # Sort descending by (coverage, peak_val); Python's Timsort preserves first-seen order on ties.
    candidates.sort(key=lambda item: (item[1], item[2]), reverse=True)

    selected: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for box, coverage, peak_val, center in candidates:
        if box not in seen:
            seen.add(box)
            selected.append(
                {
                    "region": box,
                    "coverage": coverage,
                    "peak_value": peak_val,
                    "center": center,
                }
            )
            if len(selected) >= max_regions:
                break
    return selected


_SUPPORTED_RECOVERY_MODES = (
    "unmodified_third",
    "gaussian_soft_suppression",
    "random_retry",
    "red_x",
)


def select_recovery_crop(
    attn_grid: np.ndarray,
    img_size: tuple[int, int],
    existing_crops: list[tuple[int, int, int, int]],
    centers_grid: list[tuple[float, float]],
    scores: list[float],
    mode: str = "gaussian_soft_suppression",
    iou_threshold: float = 0.6,
    crop_w: int = 1288,
    crop_h: int = 728,
    lam: float = 0.8,
    sigma: float = 2.0,
    seed: int = 42,
) -> tuple[int, int, int, int]:
    """Select an equal-budget (+1 8B crop) recovery crop under the requested strategy.

    Supported modes:
        - `"unmodified_third"`: 3rd ranked crop on the unsuppressed attention grid.
        - `"gaussian_soft_suppression"`: Score-aware Gaussian soft suppression + IoU <= threshold,
          with deterministic 7x7 + corners fallback and min-max_iou fallback if needed.
        - `"random_retry"`: Seeded uniform random crop centers respecting IoU <= threshold.
        - `"red_x"`: Primary attention crop (`ranked[0]`) for Red-X visual exclusion re-query.
    """
    grid = np.asarray(attn_grid, dtype=np.float64)
    if grid.ndim != 2 or grid.size == 0:
        raise ValueError(f"attn_grid must be non-empty 2D array, got shape {grid.shape}")
    if not np.all(np.isfinite(grid)):
        raise ValueError("attn_grid must contain only finite values (no NaN or Inf)")

    width, height = int(img_size[0]), int(img_size[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid img_size={img_size}")
    cw, ch = int(crop_w), int(crop_h)
    if cw <= 0 or ch <= 0:
        raise ValueError(f"Invalid crop dimensions crop_w={crop_w}, crop_h={crop_h}")

    if mode not in _SUPPORTED_RECOVERY_MODES:
        raise ValueError(
            f"Unsupported recovery crop mode: {mode!r}. Expected one of "
            "'unmodified_third', 'gaussian_soft_suppression', 'random_retry', 'red_x'."
        )
    sigma_f = float(sigma)
    if not math.isfinite(sigma_f) or sigma_f <= 0.0:
        raise ValueError(f"sigma must be finite and > 0, got {sigma}")
    lam_f = float(lam)
    iou_f = float(iou_threshold)
    if not (math.isfinite(lam_f) and math.isfinite(iou_f)):
        raise ValueError(
            f"lam and iou_threshold must be finite, got lam={lam}, iou_threshold={iou_threshold}"
        )
    if len(centers_grid) != len(scores):
        raise ValueError(
            f"centers_grid length ({len(centers_grid)}) != scores length ({len(scores)})"
        )
    for (gx, gy), s_i in zip(centers_grid, scores):
        if not (math.isfinite(float(gx)) and math.isfinite(float(gy)) and math.isfinite(float(s_i))):
            raise ValueError(
                f"centers_grid and scores must contain finite values, got center={(gx, gy)}, score={s_i}"
            )

    sub_w = min(cw, width)
    sub_h = min(ch, height)
    if sub_w == width and sub_h == height:
        return (0, 0, width, height)

    existing = [tuple(int(v) for v in box) for box in existing_crops]

    if mode == "unmodified_third":
        ranked = rank_attention_regions(
            grid, (width, height), top_k=100, crop_w=crop_w, crop_h=crop_h, max_regions=10
        )
        if not ranked:
            return (0, 0, sub_w, sub_h)
        if len(ranked) >= 3:
            return ranked[2]["region"]
        return ranked[-1]["region"]

    if mode == "red_x":
        ranked = rank_attention_regions(
            grid, (width, height), top_k=100, crop_w=crop_w, crop_h=crop_h, max_regions=10
        )
        return ranked[0]["region"] if ranked else (0, 0, sub_w, sub_h)

    if mode == "random_retry":
        rng = np.random.default_rng(seed)
        best_box: tuple[int, int, int, int] | None = None
        best_iou = float("inf")
        for _ in range(200):
            cx = float(rng.uniform(0.0, float(width)))
            cy = float(rng.uniform(0.0, float(height)))
            box = _clamp_crop_box(cx, cy, width, height, crop_w, crop_h)
            max_iou = max((compute_iou(box, ex) for ex in existing), default=0.0)
            if max_iou <= iou_threshold:
                return box
            if max_iou < best_iou:
                best_iou = max_iou
                best_box = box
        return best_box if best_box is not None else (0, 0, sub_w, sub_h)

    if mode == "gaussian_soft_suppression":
        suppressed = gaussian_soft_suppression(
            grid, centers_grid=centers_grid, scores=scores, lam=lam, sigma=sigma
        )
        ranked = rank_attention_regions(
            suppressed, (width, height), top_k=100, crop_w=crop_w, crop_h=crop_h, max_regions=100
        )
        for item in ranked:
            box = item["region"]
            max_iou = max((compute_iou(box, ex) for ex in existing), default=0.0)
            if max_iou <= iou_threshold:
                return box

        # Fallback 1: deterministic 7x7 uniform centers + 4 corners scored by suppressed mass inside box.
        h_grid, w_grid = suppressed.shape
        ys, xs = np.mgrid[0:h_grid, 0:w_grid]
        px_grid = (xs + 0.5) * (float(width) / float(w_grid))
        py_grid = (ys + 0.5) * (float(height) / float(h_grid))

        grid_centers: list[tuple[float, float]] = [
            (float(cx), float(cy))
            for cy in np.linspace(0.0, float(height), 7)
            for cx in np.linspace(0.0, float(width), 7)
        ] + [
            (0.0, 0.0),
            (float(width), 0.0),
            (0.0, float(height)),
            (float(width), float(height)),
        ]

        fallback_candidates: dict[tuple[int, int, int, int], tuple[float, float]] = {}
        for item in ranked:
            box = item["region"]
            if box not in fallback_candidates:
                l, t, r, b = box
                mask = (px_grid >= l) & (px_grid <= r) & (py_grid >= t) & (py_grid <= b)
                mass = float(np.sum(suppressed[mask]))
                max_iou = max((compute_iou(box, ex) for ex in existing), default=0.0)
                fallback_candidates[box] = (mass, max_iou)

        for cx, cy in grid_centers:
            box = _clamp_crop_box(cx, cy, width, height, crop_w, crop_h)
            if box not in fallback_candidates:
                l, t, r, b = box
                mask = (px_grid >= l) & (px_grid <= r) & (py_grid >= t) & (py_grid <= b)
                mass = float(np.sum(suppressed[mask]))
                max_iou = max((compute_iou(box, ex) for ex in existing), default=0.0)
                fallback_candidates[box] = (mass, max_iou)

        feasible = [
            (box, mass, max_iou)
            for box, (mass, max_iou) in fallback_candidates.items()
            if max_iou <= iou_threshold
        ]
        if feasible:
            feasible.sort(key=lambda item: (item[1], -item[2]), reverse=True)
            return feasible[0][0]

        # Fallback 2: infeasible IoU threshold -> pick candidate minimizing max_iou (tie-break mass).
        all_items = [(box, mass, max_iou) for box, (mass, max_iou) in fallback_candidates.items()]
        all_items.sort(key=lambda item: (item[2], -item[1]))
        return all_items[0][0]

    raise ValueError(
        f"Unsupported recovery crop mode: {mode!r}. Expected one of "
        "'unmodified_third', 'gaussian_soft_suppression', 'random_retry', 'red_x'."
    )


def compute_attention_metrics(attn_grid: np.ndarray) -> dict[str, float]:
    """Compute Shannon entropy, negative entropy, and spatial spread over a 2D attention grid."""
    arr = np.asarray(attn_grid, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"attn_grid must be non-empty 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("attn_grid must contain only finite values (no NaN or Inf)")

    clipped = np.clip(arr, 0.0, None)
    total = float(clipped.sum())
    if total <= 1e-12:
        p = np.full_like(clipped, 1.0 / float(clipped.size), dtype=np.float64)
    else:
        p = clipped / total

    nonzero = p > 0.0
    entropy = float(-np.sum(p[nonzero] * np.log(p[nonzero])))
    neg_entropy = -entropy
    normalized_entropy = entropy / math.log(float(clipped.size)) if clipped.size > 1 else 0.0

    h_grid, w_grid = clipped.shape
    ys, xs = np.mgrid[0:h_grid, 0:w_grid]
    mean_x = float(np.sum(p * xs))
    mean_y = float(np.sum(p * ys))
    var_x = float(np.sum(p * (xs - mean_x) ** 2))
    var_y = float(np.sum(p * (ys - mean_y) ** 2))
    spatial_variance = var_x + var_y
    attn_spread = float(math.sqrt(spatial_variance))
    norm_spatial_spread = float(
        math.sqrt(var_x / float(max(1, w_grid * w_grid)) + var_y / float(max(1, h_grid * h_grid)))
    )

    return {
        "attn_entropy": entropy,
        "neg_entropy": neg_entropy,
        "normalized_entropy": normalized_entropy,
        "attn_spread": attn_spread,
        "spatial_variance": spatial_variance,
        "norm_spatial_spread": norm_spatial_spread,
        "max_prob": float(np.max(p)),
    }


def draw_red_x_markers(
    image: Any,
    points_px: list[tuple[float, float]],
    radius: int = 18,
    width: int = 4,
) -> Any:
    """Draw red X markers on a copy of a PIL image at failed candidate pixel coordinates."""
    from PIL import ImageDraw  # lazy import to keep top-level stdlib+NumPy only

    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    r = int(radius)
    w = int(width)
    for px, py in points_px:
        cx, cy = int(round(float(px))), int(round(float(py)))
        draw.line([(cx - r, cy - r), (cx + r, cy + r)], fill=(255, 0, 0), width=w)
        draw.line([(cx - r, cy + r), (cx + r, cy - r)], fill=(255, 0, 0), width=w)
    return out


class MVPMergedEngine:
    """Losslessly merged MVP Call #1 + Call #2 inference wrapper around Qwen3-VL-8B-Instruct."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        attn_layer: int = 24,
        target_token_id: str = ",",
        min_pixels: int = 3136,
        max_pixels: int = 4096 * 2160,
    ) -> None:
        self.model = model
        self.processor = processor
        self.attn_layer = int(attn_layer)
        self.target_token_id = str(target_token_id)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str = "Qwen/Qwen3-VL-8B-Instruct",
        attn_layer: int = 24,
        target_token_id: str = ",",
        min_pixels: int = 3136,
        max_pixels: int = 4096 * 2160,
        attn_implementation: str = "sdpa",
        device_map: str = "auto",
        torch_dtype: str = "bfloat16",
    ) -> "MVPMergedEngine":
        """Lazy-load vendored MVP Qwen3-VL model and AutoProcessor."""
        import torch
        from transformers import AutoProcessor

        vendor_str = str(MVP_VENDOR_DIR)
        if vendor_str not in sys.path:
            sys.path.insert(0, vendor_str)
        from qwen3_vl import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
        config = Qwen3VLConfig.from_pretrained(model_path)
        config.target_token_id = target_token_id
        config.target_layer_idx = int(attn_layer)

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
            device_map=device_map,
        )
        model.eval()

        processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=int(min_pixels), max_pixels=int(max_pixels)
        )
        processor.image_processor.min_pixels = int(min_pixels)
        processor.image_processor.max_pixels = int(max_pixels)

        return cls(
            model=model,
            processor=processor,
            attn_layer=attn_layer,
            target_token_id=target_token_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    def _original_model(self) -> Any:
        return self.model.module if hasattr(self.model, "module") else self.model

    def _device(self) -> Any:
        orig = self._original_model()
        return next(orig.parameters()).device

    def _extract_mean_logprob(self, gen_outputs: Any, prompt_len: int) -> tuple[float, int]:
        import torch

        eos_ids = {IM_END_TOKEN_ID, ENDOFTEXT_TOKEN_ID}
        tok_eos = getattr(self.processor.tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            eos_ids.add(int(tok_eos))

        seq = gen_outputs.sequences[0, prompt_len:]
        scores = getattr(gen_outputs, "scores", None) or ()
        step_logprobs: list[float] = []
        for idx, step_logits in enumerate(scores):
            if idx >= len(seq):
                break
            tok = int(seq[idx].item())
            if tok in eos_ids:
                break
            lp = torch.log_softmax(step_logits[0].float(), dim=-1)
            step_logprobs.append(float(lp[tok].item()))

        if not step_logprobs:
            return (-100.0, 0)
        return (sum(step_logprobs) / float(len(step_logprobs)), len(step_logprobs))

    def _prepare_inputs(self, pil_image: Any, instruction: str) -> tuple[dict[str, Any], tuple[int, int]]:
        from qwen_vl_utils import process_vision_info, smart_resize

        width, height = pil_image.size
        factor = (
            self.processor.image_processor.patch_size
            * self.processor.image_processor.merge_size
        )
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=factor,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        resized_image = pil_image.resize((resized_width, resized_height))

        system_message = {
            "role": "system",
            "content": SYSTEM_PROMPT.format(height=resized_height, width=resized_width),
        }
        user_message = {
            "role": "user",
            "content": [
                {"type": "image", "image": resized_image},
                {"type": "text", "text": instruction},
            ],
        }

        image_inputs, video_inputs = process_vision_info([system_message, user_message])
        text = self.processor.apply_chat_template(
            [system_message, user_message], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._device())
        return inputs, (int(resized_width), int(resized_height))

    def run_full_pass(
        self,
        image: Any,
        instruction: str,
        max_new_tokens: int = 32,
    ) -> dict[str, Any]:
        """Run merged Call #1: coordinate prediction + Layer-24 `,` attention + mean_logprob."""
        import torch
        import torch.nn.functional as F

        orig_model = self._original_model()
        orig_model.clear_captured_states()

        width, height = image.size
        inputs, (resized_width, resized_height) = self._prepare_inputs(image, instruction)
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.no_grad():
            gen = orig_model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=0.0,
                use_cache=True,
                pad_token_id=IM_END_TOKEN_ID,
                return_dict_in_generate=True,
                output_scores=True,
            )
            captured = orig_model.get_captured_states()

        generated_ids = [gen.sequences[0, prompt_len:]]
        raw_output = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]
        pred_x, pred_y = extract_coordinates(raw_output)
        final_point = (
            int(pred_x / 1000.0 * width),
            int(pred_y / 1000.0 * height),
        )

        mean_logprob, num_generated_tokens = self._extract_mean_logprob(gen, prompt_len)

        patch_factor = (
            self.processor.image_processor.patch_size
            * self.processor.image_processor.merge_size
        )
        h_grid = max(1, resized_height // patch_factor)
        w_grid = max(1, resized_width // patch_factor)

        captured_ok = False
        visual_attention_grid: np.ndarray | None = None

        query_states = captured.get("query_states")
        key_states = captured.get("key_states")
        if query_states is not None and key_states is not None:
            input_ids = inputs["input_ids"][0]
            img_starts = torch.where(input_ids.eq(VISION_START_TOKEN_ID))[0]
            img_ends = torch.where(input_ids.eq(VISION_END_TOKEN_ID))[0]
            if len(img_starts) > 0 and len(img_ends) > 0:
                img_start = int(img_starts[0].item())
                img_end = int(img_ends[0].item())
                head_dim = query_states.shape[-1]
                attn_scores = torch.matmul(query_states, key_states.transpose(-2, -1)) / math.sqrt(head_dim)
                attn_scores = attn_scores.squeeze(2)
                attn_weights = F.softmax(attn_scores, dim=-1).max(dim=1)[0]
                vis_attn = attn_weights[0, img_start + 1 : img_end]
                if int(vis_attn.numel()) == h_grid * w_grid:
                    visual_attention_grid = (
                        vis_attn.detach().float().cpu().numpy().reshape(h_grid, w_grid).astype(np.float64)
                    )
                    captured_ok = True

        if visual_attention_grid is None:
            visual_attention_grid = np.full(
                (h_grid, w_grid), 1.0 / float(h_grid * w_grid), dtype=np.float64
            )

        attn_metrics = compute_attention_metrics(visual_attention_grid)
        return {
            "point": final_point,
            "raw_output": raw_output,
            "visual_attention_grid": visual_attention_grid,
            "mean_logprob": mean_logprob,
            "num_generated_tokens": num_generated_tokens,
            "attn_entropy": attn_metrics["attn_entropy"],
            "neg_entropy": attn_metrics["neg_entropy"],
            "normalized_entropy": attn_metrics["normalized_entropy"],
            "attn_spread": attn_metrics["attn_spread"],
            "spatial_variance": attn_metrics["spatial_variance"],
            "norm_spatial_spread": attn_metrics["norm_spatial_spread"],
            "max_prob": attn_metrics["max_prob"],
            "resized_size": (resized_width, resized_height),
            "visual_tokens": int(h_grid * w_grid),
            "captured_ok": captured_ok,
        }

    def run_crop_pass(
        self,
        image: Any,
        crop_box: tuple[int, int, int, int],
        instruction: str,
        max_new_tokens: int = 32,
        resize: bool = True,
        zoom_factor: float | None = None,
    ) -> dict[str, Any]:
        """Run local crop inference, supporting both baseline `resize=True` (2x) and arbitrary `zoom_factor`."""
        import torch

        orig_model = self._original_model()
        box = tuple(int(v) for v in crop_box)
        subimage = image.crop(box)
        if zoom_factor is not None:
            if isinstance(zoom_factor, bool):
                raise ValueError(f"zoom_factor must be numeric (not bool), got {zoom_factor!r}")
            zf = float(zoom_factor)
            if not math.isfinite(zf) or zf <= 0.0:
                raise ValueError(f"zoom_factor must be finite and > 0, got {zoom_factor!r}")
            if abs(zf - 1.0) > 1e-9:
                subimage = subimage.resize(
                    (max(1, int(round(subimage.width * zf))), max(1, int(round(subimage.height * zf))))
                )
        elif resize:
            subimage = subimage.resize((subimage.width * 2, subimage.height * 2))

        inputs, (resized_width, resized_height) = self._prepare_inputs(subimage, instruction)
        prompt_len = int(inputs["input_ids"].shape[1])
        patch_factor = (
            self.processor.image_processor.patch_size
            * self.processor.image_processor.merge_size
        )
        visual_tokens = int(max(1, resized_width // patch_factor) * max(1, resized_height // patch_factor))

        with torch.no_grad():
            gen = orig_model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                temperature=0.0,
                use_cache=True,
                pad_token_id=IM_END_TOKEN_ID,
                return_dict_in_generate=True,
                output_scores=True,
            )

        generated_ids = [gen.sequences[0, prompt_len:]]
        raw_output = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]
        pred_x, pred_y = extract_coordinates(raw_output)
        final_point = rescale_crop_point(pred_x, pred_y, box, resize_2x=resize, zoom_factor=zoom_factor)
        mean_logprob, num_generated_tokens = self._extract_mean_logprob(gen, prompt_len)

        return {
            "point": final_point,
            "raw_output": raw_output,
            "pred_norm": (pred_x, pred_y),
            "crop_box": box,
            "zoom_factor": float(zoom_factor) if zoom_factor is not None else (2.0 if resize else 1.0),
            "mean_logprob": mean_logprob,
            "num_generated_tokens": num_generated_tokens,
            "resized_size": (resized_width, resized_height),
            "visual_tokens": visual_tokens,
        }
