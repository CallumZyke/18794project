"""VSR · GUI Grounding Lab demo package (Milestone M3).

Top-level package exports avoid loading heavy GPU dependencies (`torch`, `transformers`,
`qwen_vl_utils`) or launching network servers on import.
"""

from __future__ import annotations

from demo.app import (
    CURATED_EXAMPLES,
    MAX_PIXELS_2B,
    MAX_PIXELS_8B,
    MIN_PIXELS_8B,
    LiveGPUVSRBackend,
    MockVSRBackend,
    VSRDemoPipeline,
    build_demo,
    clamp_image_max_pixels,
    clamp_image_with_meta,
    predict,
    preload_models,
    render_synthetic_gui_screenshot,
    resolve_example_image,
    run_inference,
    warmup,
)

__all__ = [
    "CURATED_EXAMPLES",
    "LiveGPUVSRBackend",
    "MAX_PIXELS_2B",
    "MAX_PIXELS_8B",
    "MIN_PIXELS_8B",
    "MockVSRBackend",
    "VSRDemoPipeline",
    "build_demo",
    "clamp_image_max_pixels",
    "clamp_image_with_meta",
    "predict",
    "preload_models",
    "render_synthetic_gui_screenshot",
    "resolve_example_image",
    "run_inference",
    "warmup",
]
