"""VSR (Verify-Skip-Recover) source package."""

from .mvp_engine import (
    MVPMergedEngine,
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

__all__ = [
    "MVPMergedEngine",
    "compute_attention_metrics",
    "compute_iou",
    "draw_red_x_markers",
    "extract_coordinates",
    "gaussian_soft_suppression",
    "grid_to_pixel",
    "pixel_to_grid",
    "rank_attention_regions",
    "rescale_crop_point",
    "select_recovery_crop",
]
