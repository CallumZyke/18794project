"""CPU-only unit tests for `src/mvp_engine.py` math, suppression, IoU, and crop selection."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src.mvp_engine import (  # noqa: E402
    _clamp_crop_box,
    compute_attention_metrics,
    compute_iou,
    draw_red_x_markers,
    extract_coordinates,
    gaussian_soft_suppression,
    grid_to_pixel,
    pixel_to_grid,
    rank_attention_regions,
    rescale_crop_point,
    select_recovery_crop,
)


def test_cpu_import_isolation_in_subprocess() -> None:
    """Importing `src.mvp_engine` must never import `torch` or `transformers`."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(VSR_ROOT)!r}); "
        "import src.mvp_engine; "
        "assert 'torch' not in sys.modules, 'torch imported on CPU'; "
        "assert 'transformers' not in sys.modules, 'transformers imported on CPU'; "
        "print('CPU_IMPORT_CLEAN')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CPU_IMPORT_CLEAN" in proc.stdout


def test_gaussian_soft_suppression_behavior_and_orientation() -> None:
    # Asymmetric grid (H=6, W=10) to verify (grid_x=col, grid_y=row) orientation.
    attn = np.ones((6, 10), dtype=np.float64) * 0.5
    attn[2, 7] = 10.0  # grid_x = 7, grid_y = 2
    attn_before = attn.copy()

    # Empty centers -> exact copy
    out_empty = gaussian_soft_suppression(attn, [], [], lam=0.8, sigma=2.0)
    assert np.allclose(out_empty, attn)
    assert out_empty is not attn

    # lam=0 -> identity
    out_zero_lam = gaussian_soft_suppression(attn, [(7.0, 2.0)], [0.0], lam=0.0, sigma=2.0)
    assert np.allclose(out_zero_lam, attn)

    # s_i = 1.0 (confident) -> zero suppression
    out_high_score = gaussian_soft_suppression(attn, [(7.0, 2.0)], [1.0], lam=0.8, sigma=2.0)
    assert np.allclose(out_high_score, attn)

    # s_i = 0.0 (failed) -> exact factor (1 - lam) at center (7, 2)
    out_low_score = gaussian_soft_suppression(attn, [(7.0, 2.0)], [0.0], lam=0.8, sigma=2.0)
    assert math.isclose(out_low_score[2, 7], 10.0 * (1.0 - 0.8), rel_tol=1e-9)
    # Far cell (0, 0) should be less suppressed than (2, 7)
    assert out_low_score[0, 0] > out_low_score[2, 7] * 0.1
    assert np.array_equal(attn, attn_before)  # non-mutating

    # All-zero grid stays all-zero
    zeros = np.zeros((4, 5), dtype=np.float64)
    assert np.allclose(gaussian_soft_suppression(zeros, [(2.0, 1.0)], [0.1]), zeros)


def test_compute_iou_cases() -> None:
    assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == 1.0
    assert compute_iou((0, 0, 50, 50), (100, 100, 150, 150)) == 0.0
    assert compute_iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0  # touching edge only
    # Overlap 50x100 = 5000, union = 10000 + 10000 - 5000 = 15000 -> 1/3
    assert math.isclose(compute_iou((0, 0, 100, 100), (50, 0, 150, 100)), 1.0 / 3.0, rel_tol=1e-9)
    # Degenerate zero-area box
    assert compute_iou((10, 10, 10, 20), (0, 0, 50, 50)) == 0.0


def test_select_recovery_crop_modes_and_fallbacks() -> None:
    img_size = (2560, 1440)
    grid_shape = (45, 80)  # 2560/32=80, 1440/32=45
    attn = np.zeros(grid_shape, dtype=np.float64)

    # Primary cluster at interior top-left (px~750, py~450) -> un-clamped distinct boxes
    gx1, gy1 = pixel_to_grid(750, 450, img_size, grid_shape)
    c1, r1 = int(round(gx1)), int(round(gy1))
    attn[r1 - 1 : r1 + 2, c1 - 1 : c1 + 2] = 10.0

    # Secondary cluster far away at interior bottom-right (px~1850, py~980)
    gx2, gy2 = pixel_to_grid(1850, 980, img_size, grid_shape)
    c2, r2 = int(round(gx2)), int(round(gy2))
    attn[r2 - 1 : r2 + 2, c2 - 1 : c2 + 2] = 4.0

    ranked = rank_attention_regions(attn, img_size, top_k=100, crop_w=1288, crop_h=728, max_regions=10)
    assert len(ranked) >= 3
    existing_crops = [ranked[0]["region"], ranked[1]["region"]]

    # unmodified_third returns exact 3rd ranked crop
    third = select_recovery_crop(
        attn, img_size, existing_crops, [], [], mode="unmodified_third", crop_w=1288, crop_h=728
    )
    assert third == ranked[2]["region"]

    # When primary cluster is suppressed with low score, recovery crop shifts to secondary cluster
    # and respects IoU <= 0.6 against existing_crops.
    suppressed_crop = select_recovery_crop(
        attn,
        img_size,
        existing_crops=[ranked[0]["region"]],
        centers_grid=[(float(c1), float(r1))],
        scores=[0.05],
        mode="gaussian_soft_suppression",
        iou_threshold=0.6,
        crop_w=1288,
        crop_h=728,
        lam=0.95,
        sigma=3.0,
    )
    assert compute_iou(suppressed_crop, ranked[0]["region"]) <= 0.6
    # Center of suppressed_crop should be near bottom-right secondary cluster
    scx = (suppressed_crop[0] + suppressed_crop[2]) / 2.0
    scy = (suppressed_crop[1] + suppressed_crop[3]) / 2.0
    assert scx > 1280 and scy > 720

    # Fallback 1: all top_k points sit tightly at (0, 0) overlapping existing crop
    tight_attn = np.zeros(grid_shape, dtype=np.float64)
    tight_attn[0:5, 0:5] = 5.0
    tight_box = (0, 0, 1288, 728)
    fallback_crop = select_recovery_crop(
        tight_attn,
        img_size,
        existing_crops=[tight_box],
        centers_grid=[(2.0, 2.0)],
        scores=[0.0],
        mode="gaussian_soft_suppression",
        iou_threshold=0.6,
        crop_w=1288,
        crop_h=728,
    )
    assert compute_iou(fallback_crop, tight_box) <= 0.6

    # Fallback 2: infeasible iou_threshold=0.0 across 4 quadrants -> returns valid box minimizing max_iou
    infeasible_crop = select_recovery_crop(
        tight_attn,
        img_size,
        existing_crops=[
            (0, 0, 1288, 728),
            (1272, 0, 2560, 728),
            (0, 712, 1288, 1440),
            (1272, 712, 2560, 1440),
        ],
        centers_grid=[(2.0, 2.0)],
        scores=[0.0],
        mode="gaussian_soft_suppression",
        iou_threshold=0.0,
        crop_w=1288,
        crop_h=728,
    )
    assert infeasible_crop[2] - infeasible_crop[0] == 1288
    assert infeasible_crop[3] - infeasible_crop[1] == 728

    # random_retry reproducibility
    rand_a = select_recovery_crop(attn, img_size, [ranked[0]["region"]], [], [], mode="random_retry", seed=123)
    rand_b = select_recovery_crop(attn, img_size, [ranked[0]["region"]], [], [], mode="random_retry", seed=123)
    assert rand_a == rand_b
    assert compute_iou(rand_a, ranked[0]["region"]) <= 0.6

    # red_x returns valid primary crop + draw_red_x_markers draws without mutating source
    red_box = select_recovery_crop(attn, img_size, existing_crops, [], [], mode="red_x")
    assert red_box == ranked[0]["region"]
    img = Image.new("RGB", (200, 150), (255, 255, 255))
    marked = draw_red_x_markers(img, [(100.0, 75.0)])
    assert marked.getpixel((100, 75)) == (255, 0, 0)
    assert img.getpixel((100, 75)) == (255, 255, 255)

    # Small image clamping: W < crop_w and H < crop_h -> full image box
    small = select_recovery_crop(
        np.ones((10, 10)), (800, 600), [(0, 0, 800, 600)], [(5.0, 5.0)], [0.1]
    )
    assert small == (0, 0, 800, 600)


def test_compute_attention_metrics() -> None:
    delta = np.zeros((8, 12), dtype=np.float64)
    delta[3, 4] = 1.0
    m_delta = compute_attention_metrics(delta)
    assert math.isclose(m_delta["attn_entropy"], 0.0, abs_tol=1e-12)
    assert math.isclose(m_delta["attn_spread"], 0.0, abs_tol=1e-12)
    assert math.isclose(m_delta["max_prob"], 1.0, rel_tol=1e-12)

    uniform = np.ones((8, 12), dtype=np.float64)
    m_uni = compute_attention_metrics(uniform)
    assert math.isclose(m_uni["attn_entropy"], math.log(96), rel_tol=1e-9)
    assert math.isclose(m_uni["normalized_entropy"], 1.0, rel_tol=1e-9)
    assert m_uni["attn_spread"] > 0.0

    # Zero grid falls back cleanly to uniform finite metrics
    m_zero = compute_attention_metrics(np.zeros((8, 12), dtype=np.float64))
    assert math.isfinite(m_zero["attn_entropy"])
    assert math.isclose(m_zero["attn_entropy"], math.log(96), rel_tol=1e-9)


def test_extract_coordinates_and_vivado_windows_0_2x_crop_math() -> None:
    assert extract_coordinates("(485, 74)") == (485, 74)
    assert extract_coordinates("Click at (312, 117) please") == (312, 117)
    assert extract_coordinates("I cannot locate this element.") == (0, 0)

    # Exact verification against vivado_windows.json item 0 (`vivado_windows_0`)
    pred_x, pred_y = extract_coordinates("(485, 74)")
    crop_box = (428, 356, 1716, 1084)
    assert rescale_crop_point(pred_x, pred_y, crop_box, resize_2x=True) == (1051, 409)

    pred_x2, pred_y2 = extract_coordinates("(312, 117)")
    crop_box2 = (652, 324, 1940, 1052)
    assert rescale_crop_point(pred_x2, pred_y2, crop_box2, resize_2x=True) == (1053, 408)

    # Round-trip grid <-> pixel check
    px, py = grid_to_pixel(7.0, 2.0, (2560, 1440), (45, 80))
    gx, gy = pixel_to_grid(px, py, (2560, 1440), (45, 80))
    assert math.isclose(gx, 7.0, abs_tol=1e-9)
    assert math.isclose(gy, 2.0, abs_tol=1e-9)


def test_select_recovery_crop_validates_before_small_image_early_return() -> None:
    """Validation of mode, sigma, centers/scores length, and finite grid must run before early return."""
    valid_grid = np.ones((10, 12), dtype=np.float64)
    for small_size in ((1280, 720), (1288, 728), (800, 600)):
        with pytest.raises(ValueError, match="Unsupported recovery crop mode"):
            select_recovery_crop(
                valid_grid, small_size, [], [], [], mode="invalid_mode"
            )

        for bad_sigma in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="sigma"):
                select_recovery_crop(
                    valid_grid, small_size, [], [], [], mode="gaussian_soft_suppression", sigma=bad_sigma
                )

        with pytest.raises(ValueError, match="centers_grid length"):
            select_recovery_crop(
                valid_grid,
                small_size,
                [],
                centers_grid=[(2.0, 3.0)],
                scores=[],
                mode="gaussian_soft_suppression",
            )

        with pytest.raises(ValueError, match="finite"):
            select_recovery_crop(
                np.full((10, 12), np.nan),
                small_size,
                [],
                centers_grid=[],
                scores=[],
                mode="gaussian_soft_suppression",
            )

        # Valid small-image calls still return full-image crop across all supported modes
        for mode in ("gaussian_soft_suppression", "unmodified_third", "random_retry", "red_x"):
            assert select_recovery_crop(
                valid_grid,
                small_size,
                [(0, 0, small_size[0], small_size[1])],
                [(5.0, 5.0)],
                [0.2],
                mode=mode,
            ) == (0, 0, small_size[0], small_size[1])


def test_nonfinite_guards_across_attention_and_crop_primitives() -> None:
    """All-NaN, partial-NaN, and Inf inputs must fail explicitly with ValueError."""
    all_nan = np.full((6, 8), np.nan, dtype=np.float64)
    partial_nan = np.ones((6, 8), dtype=np.float64)
    partial_nan[2, 3] = np.nan
    has_inf = np.ones((6, 8), dtype=np.float64)
    has_inf[1, 1] = np.inf

    for bad_grid in (all_nan, partial_nan, has_inf):
        with pytest.raises(ValueError, match="finite"):
            compute_attention_metrics(bad_grid)
        with pytest.raises(ValueError, match="finite"):
            rank_attention_regions(bad_grid, (2560, 1440))
        with pytest.raises(ValueError, match="finite"):
            gaussian_soft_suppression(bad_grid, [(1.0, 1.0)], [0.5])

    with pytest.raises(ValueError, match="sigma"):
        gaussian_soft_suppression(np.ones((6, 8)), [(1.0, 1.0)], [0.5], sigma=float("nan"))
    with pytest.raises(ValueError, match="sigma"):
        gaussian_soft_suppression(np.ones((6, 8)), [(1.0, 1.0)], [0.5], sigma=float("inf"))

    for bad_cx, bad_cy in (
        (float("nan"), 100.0),
        (100.0, float("nan")),
        (float("inf"), 100.0),
        (100.0, float("-inf")),
    ):
        with pytest.raises(ValueError, match="finite"):
            _clamp_crop_box(bad_cx, bad_cy, 2560, 1440, 1288, 728)

    # Confirm valid edge clamping remains intact
    assert _clamp_crop_box(0.0, 0.0, 2560, 1440, 1288, 728) == (0, 0, 1288, 728)
    assert _clamp_crop_box(2560.0, 1440.0, 2560, 1440, 1288, 728) == (1272, 712, 2560, 1440)
