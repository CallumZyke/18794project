"""Unit tests for VSR 1.5 demo & engine extensions (CPU-only, zero GPU weights required)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types
from typing import Any

from PIL import Image
import pytest

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

import demo.app as app_mod  # noqa: E402
from demo.app import (  # noqa: E402
    CURATED_EXAMPLES,
    DEFAULT_CRITIC_VIEW_MODE,
    DEFAULT_TAU_EXIT,
    DEFAULT_TAU_MID,
    DEFAULT_TAU_RECOVER,
    DEFAULT_TEMPERATURE,
    VSRDemoPipeline,
    _build_gpu_backend_spec,
    build_demo,
    preload_models,
    render_synthetic_gui_screenshot,
    run_inference,
)
from src.mvp_engine import MVPMergedEngine, rescale_crop_point  # noqa: E402


def test_v15_aligned_defaults_and_ui_slider_precision() -> None:
    """Verify frozen calibration temperature, threshold defaults, and 0.0001 slider step."""
    assert DEFAULT_TAU_EXIT == 0.77
    assert DEFAULT_TAU_MID == 0.57
    assert DEFAULT_TAU_RECOVER == 0.70
    assert DEFAULT_TEMPERATURE == 1.3920

    demo = build_demo(use_mock=True)
    sliders_by_label: dict[str, Any] = {}
    checkboxes_by_label: dict[str, Any] = {}
    for block in demo.blocks.values():
        label = str(getattr(block, "label", "") or "")
        if hasattr(block, "step") and label:
            sliders_by_label[label] = block
        elif block.__class__.__name__ == "Checkbox" and label:
            checkboxes_by_label[label] = block

    temp_slider = next(v for k, v in sliders_by_label.items() if "Temperature T*" in k)
    assert temp_slider.step == 0.0001
    assert math.isclose(float(temp_slider.value), 1.3920, rel_tol=0.0, abs_tol=1e-9)

    tau_exit_slider = next(v for k, v in sliders_by_label.items() if "tau_exit" in k)
    assert math.isclose(float(tau_exit_slider.value), 0.77, rel_tol=0.0, abs_tol=1e-9)

    tau_mid_slider = next(v for k, v in sliders_by_label.items() if "tau_mid" in k)
    assert math.isclose(float(tau_mid_slider.value), 0.57, rel_tol=0.0, abs_tol=1e-9)

    tau_rec_slider = next(v for k, v in sliders_by_label.items() if "tau_recover" in k)
    assert math.isclose(float(tau_rec_slider.value), 0.70, rel_tol=0.0, abs_tol=1e-9)

    prog_cb = next(v for k, v in checkboxes_by_label.items() if "Progressive Exit" in k)
    assert prog_cb.value is False


def test_gpu_backend_spec_autoresolves_seed42_and_shares_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify seed42 LoRA auto-resolution and exact singleton sharing across preload & pipeline."""
    monkeypatch.delenv("VSR_CRITIC_LORA_PATH", raising=False)
    expected_ckpt = VSR_ROOT / "artifacts" / "checkpoints" / "gui_actor_native_crop500_seed42"
    assert (expected_ckpt / "adapter_config.json").is_file()
    assert (expected_ckpt / "adapter_model.safetensors").is_file()

    key, eff_lora, eff_view = _build_gpu_backend_spec()
    assert eff_lora is not None
    assert Path(eff_lora).resolve() == expected_ckpt.resolve()
    assert eff_view == DEFAULT_CRITIC_VIEW_MODE
    assert "gui_actor_native_crop500_seed42" in key

    # Explicit zero-shot overrides disable LoRA cleanly
    for disabled_val in ("none", "zero_shot", "zeroshot", "off"):
        _, lora_off, view_off = _build_gpu_backend_spec(critic_lora_path=disabled_val)
        assert lora_off is None
        assert view_off is None

    monkeypatch.setenv("VSR_CRITIC_LORA_PATH", "off")
    _, env_lora_off, _ = _build_gpu_backend_spec()
    assert env_lora_off is None
    monkeypatch.delenv("VSR_CRITIC_LORA_PATH", raising=False)

    # Verify preload_models() + VSRDemoPipeline() share exact singleton without double-loading
    import src.critic as critic_mod
    import src.mvp_engine as mvp_mod

    load_counts = {"grounder": 0, "critic": 0}
    captured_critic_kwargs: dict[str, Any] = {}

    class _FakeGrounder:
        def run_full_pass(self, image: Image.Image, instruction: str, **kwargs: Any) -> dict[str, Any]:
            import numpy as np

            w, h = image.size
            grid = np.ones((8, 8), dtype=np.float64) / 64.0
            return {
                "point": (w // 2, h // 2),
                "raw_output": "(500, 500)",
                "visual_attention_grid": grid,
                "mean_logprob": -0.1,
                "num_generated_tokens": 6,
                "attn_entropy": 2.0,
                "attn_spread": 1.0,
                "resized_size": (w, h),
                "captured_ok": True,
            }

    class _FakeCritic:
        def score_candidate(
            self, image: Image.Image, point: tuple[int, int], instruction: str
        ) -> dict[str, float]:
            return {"margin_all": 3.5}

    @classmethod  # type: ignore[misc]
    def _fake_grounder_from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> _FakeGrounder:
        load_counts["grounder"] += 1
        return _FakeGrounder()

    @classmethod  # type: ignore[misc]
    def _fake_critic_from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> _FakeCritic:
        load_counts["critic"] += 1
        captured_critic_kwargs.update(kwargs)
        return _FakeCritic()

    monkeypatch.setattr(mvp_mod.MVPMergedEngine, "from_pretrained", _fake_grounder_from_pretrained)
    monkeypatch.setattr(critic_mod.CriticScorer, "from_pretrained", _fake_critic_from_pretrained)
    monkeypatch.setattr(app_mod, "_CACHED_BACKENDS", {})
    monkeypatch.setattr(app_mod, "_ACTIVE_GPU_KEY", None)

    # Direction 1: preload_models() first, then VSRDemoPipeline() + run_inference()
    status = preload_models(use_mock=False, run_warmup=True)
    assert status["status"] == "warmed_up"
    assert Path(status["critic_lora_path"]).resolve() == expected_ckpt.resolve()
    assert load_counts == {"grounder": 1, "critic": 1}
    assert Path(str(captured_critic_kwargs["adapter_path"])).resolve() == expected_ckpt.resolve()
    assert captured_critic_kwargs["view_mode"] == DEFAULT_CRITIC_VIEW_MODE

    pipeline = VSRDemoPipeline(use_mock=False)
    assert pipeline.backend is app_mod._CACHED_BACKENDS[app_mod._ACTIVE_GPU_KEY]
    res = run_inference(
        Image.new("RGB", (320, 240), color=(30, 40, 50)),
        "click run icon",
        use_mock=False,
    )
    assert res["branch"] == "Skip"
    assert load_counts == {"grounder": 1, "critic": 1}

    # Direction 2: VSRDemoPipeline() first, then preload_models() — still 1 load total
    monkeypatch.setattr(app_mod, "_CACHED_BACKENDS", {})
    monkeypatch.setattr(app_mod, "_ACTIVE_GPU_KEY", None)
    p_first = VSRDemoPipeline(use_mock=False)
    st_second = preload_models(use_mock=False, run_warmup=False)
    assert st_second["status"] == "loaded"
    assert p_first.backend is app_mod._CACHED_BACKENDS[app_mod._ACTIVE_GPU_KEY]
    assert load_counts == {"grounder": 2, "critic": 2}


def test_case2_word_macos_57_verify_vs_progressive_2x_exit() -> None:
    """Verify Case 2 (word_macos_57) runs 3x Verify by default and 2x Progressive Exit at (1200, 205)."""
    ex_case2 = CURATED_EXAMPLES[1]
    assert ex_case2["sample_id"] == "word_macos_57"
    img = render_synthetic_gui_screenshot(ex_case2)

    res_std = run_inference(
        img,
        ex_case2["instruction"],
        enable_recover=False,
        enable_progressive_exit=False,
        tau_mid=0.57,
        use_mock=True,
        example_meta=ex_case2,
    )
    assert res_std["branch"] == "Verify"
    assert res_std["calls_8b"] == 3
    assert res_std["calls_2b"] == 3
    assert len(res_std["table_rows"]) == 3
    assert tuple(res_std["final_point"]) == (1200, 205)
    assert res_std["refinement_overhead_ms"] >= 0.0
    assert res_std["telemetry"]["refinement_overhead_ms"] >= 0.0

    res_prog = run_inference(
        img,
        ex_case2["instruction"],
        enable_recover=False,
        enable_progressive_exit=True,
        tau_mid=0.57,
        use_mock=True,
        example_meta=ex_case2,
    )
    assert res_prog["branch"] == "Progressive-Verify (2x Exit)"
    assert res_prog["calls_8b"] == 2
    assert res_prog["calls_2b"] == 2
    assert len(res_prog["table_rows"]) == 2
    assert tuple(res_prog["final_point"]) == (1200, 205)
    assert res_prog["candidates"][1]["in_bbox"] is True
    assert "tau_mid=0.57" in res_prog["decision_html"]
    assert res_prog["telemetry"]["thresholds"]["enable_progressive_exit"] is True
    assert math.isclose(res_prog["telemetry"]["thresholds"]["tau_mid"], 0.57, abs_tol=1e-9)

    # When tau_mid exceeds Crop #1 score (~0.8893), Progressive VSR continues to Crop #2 (3x Verify)
    res_high_mid = run_inference(
        img,
        ex_case2["instruction"],
        enable_recover=False,
        enable_progressive_exit=True,
        tau_mid=0.95,
        use_mock=True,
        example_meta=ex_case2,
    )
    assert res_high_mid["branch"] == "Verify"
    assert res_high_mid["calls_8b"] == 3
    assert res_high_mid["calls_2b"] == 3


def test_rescale_crop_point_zoom_factors_and_legacy_compatibility() -> None:
    """Verify [0, 1000] crop coordinate rescaling across zoom_factor=1.0/1.5/2.0 vs legacy None."""
    crop_box = (428, 356, 1716, 1084)  # width=1288, height=728

    for zf in (1.0, 1.5, 2.0):
        assert rescale_crop_point(0, 0, crop_box, zoom_factor=zf) == (428, 356)
        assert rescale_crop_point(1000, 1000, crop_box, zoom_factor=zf) == (1716, 1084)
        assert rescale_crop_point(500, 500, crop_box, zoom_factor=zf) == (1072, 720)
        # Odd normalized coordinate (485, 74): exact 0.485*1288+428 = 1052.68 -> 1053; 0.074*728+356 = 409.872 -> 410
        assert rescale_crop_point(485, 74, crop_box, zoom_factor=zf) == (1053, 410)

    # Legacy zoom_factor=None preserves exact integer-floor convention (px // 2 then int floor)
    assert rescale_crop_point(485, 74, crop_box, resize_2x=True, zoom_factor=None) == (1051, 409)
    assert rescale_crop_point(485, 74, crop_box, resize_2x=False, zoom_factor=None) == (1052, 409)

    for bad_zf in (0.0, -1.5, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            rescale_crop_point(500, 500, crop_box, zoom_factor=bad_zf)  # type: ignore[arg-type]

    for bad_coord in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            rescale_crop_point(bad_coord, 500, crop_box, zoom_factor=1.5)


def test_mvp_engine_run_crop_pass_zoom_factor_and_visual_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MVPMergedEngine.run_crop_pass reports visual_tokens & zoom_factor across 1.0x/1.5x/2.0x."""
    import torch

    class _FakeModel:
        def parameters(self):
            return iter([torch.zeros(1)])

        def generate(self, **kwargs: Any) -> Any:
            input_ids = kwargs["input_ids"]
            prompt_len = input_ids.shape[1]
            gen_tok = torch.tensor([[10, 11, 151645]], dtype=torch.long)
            sequences = torch.cat([input_ids, gen_tok], dim=1)
            step_logits = torch.zeros((1, 152000), dtype=torch.float32)
            step_logits[0, 10] = 4.0
            step_logits[0, 11] = 4.0
            assert sequences.shape[1] == prompt_len + 3
            return types.SimpleNamespace(sequences=sequences, scores=(step_logits, step_logits))

    class _FakeBatch(dict):
        def to(self, _device: Any) -> "_FakeBatch":
            return self

    class _FakeProcessor:
        image_processor = types.SimpleNamespace(patch_size=16, merge_size=2)
        tokenizer = types.SimpleNamespace(eos_token_id=151645)

        def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
            return "<chat>"

        def __call__(self, **kwargs: Any) -> _FakeBatch:
            return _FakeBatch({"input_ids": torch.zeros((1, 6), dtype=torch.long)})

        def batch_decode(self, *args: Any, **kwargs: Any) -> list[str]:
            return ["(485, 74)"]

    def _fake_smart_resize(
        height: int, width: int, factor: int = 32, min_pixels: int = 3136, max_pixels: int = 8_847_360
    ) -> tuple[int, int]:
        rh = max(factor, (int(height) // factor) * factor)
        rw = max(factor, (int(width) // factor) * factor)
        return (rh, rw)

    fake_qwen_utils = types.ModuleType("qwen_vl_utils")
    fake_qwen_utils.smart_resize = _fake_smart_resize  # type: ignore[attr-defined]
    fake_qwen_utils.process_vision_info = lambda msgs: ([msgs[1]["content"][0]["image"]], None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen_utils)

    engine = MVPMergedEngine(model=_FakeModel(), processor=_FakeProcessor())
    canvas = Image.new("RGB", (2560, 1440), color=(20, 30, 40))
    box = (428, 356, 1716, 1084)

    out_10 = engine.run_crop_pass(canvas, box, "click toolbar icon", zoom_factor=1.0)
    out_15 = engine.run_crop_pass(canvas, box, "click toolbar icon", zoom_factor=1.5)
    out_20 = engine.run_crop_pass(canvas, box, "click toolbar icon", zoom_factor=2.0)
    out_legacy = engine.run_crop_pass(canvas, box, "click toolbar icon", resize=True, zoom_factor=None)

    assert out_10["zoom_factor"] == 1.0
    assert out_15["zoom_factor"] == 1.5
    assert out_20["zoom_factor"] == 2.0
    assert out_legacy["zoom_factor"] == 2.0

    assert 0 < out_10["visual_tokens"] < out_15["visual_tokens"] < out_20["visual_tokens"]
    assert out_20["visual_tokens"] == out_legacy["visual_tokens"]

    assert out_10["point"] == (1053, 410)
    assert out_15["point"] == (1053, 410)
    assert out_20["point"] == (1053, 410)
    assert out_legacy["point"] == (1051, 409)


def test_live_gpu_vram_headroom_guard_swap_cycle_and_oom_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify L4 low-VRAM park-to-CPU -> 8B pass -> restore-to-CUDA -> 2B score & OOM retry."""
    import os
    import numpy as np
    import torch
    import src.critic as critic_mod
    import src.mvp_engine as mvp_mod
    from demo.app import LiveGPUVSRBackend

    events: list[str] = []
    critic_device = {"dev": "cuda:0"}
    mem_state = {"free": 1_200_000_000, "total": 23_655_000_000}
    raise_oom_once = {"armed": False}

    class _FakeCriticModel:
        def __init__(self) -> None:
            self.hf_device_map = {"": 0}

        def to(self, target_dev: str) -> "_FakeCriticModel":
            critic_device["dev"] = str(target_dev)
            events.append(f"critic_to:{target_dev}")
            # Simulate freeing/consuming 4.3 GiB on device transitions
            if str(target_dev).startswith("cpu"):
                mem_state["free"] = 5_800_000_000
            else:
                mem_state["free"] = 1_200_000_000
            return self

    class _FakeCriticWrapper:
        def __init__(self) -> None:
            self.model = _FakeCriticModel()

        def _device(self) -> str:
            return critic_device["dev"]

        def score_candidate(
            self, image: Image.Image, point: tuple[int, int], instruction: str
        ) -> dict[str, float]:
            # Must always execute on CUDA when CUDA is available
            assert self._device() == "cuda:0"
            events.append(f"critic_score_on:{self._device()}")
            # Return low full-pass logit (-1.8) then high crop logit (2.9) to exercise crop pass too
            z = -1.8 if point == (200, 120) else 2.9
            return {"margin_all": z}

    class _FakeGrounderEngine:
        def run_full_pass(self, image: Image.Image, instruction: str, **kwargs: Any) -> dict[str, Any]:
            if raise_oom_once["armed"]:
                raise_oom_once["armed"] = False
                oom_exc = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
                raise oom_exc("Simulated CUDA OOM during vision rotary upcast")
            # Critic must already be parked on CPU whenever free VRAM was < 2.6 GiB
            assert critic_device["dev"] == "cpu"
            events.append(f"8b_full_with_critic_on:{critic_device['dev']}")
            grid = np.zeros((10, 10), dtype=np.float64)
            grid[2, 2] = 0.7
            grid[7, 7] = 0.3
            return {
                "point": (200, 120),
                "raw_output": "(312, 333)",
                "visual_attention_grid": grid,
                "mean_logprob": -1.1,
                "num_generated_tokens": 7,
                "attn_entropy": 0.6,
                "attn_spread": 1.2,
                "resized_size": image.size,
                "captured_ok": True,
            }

        def run_crop_pass(
            self,
            image: Image.Image,
            crop_box: tuple[int, int, int, int],
            instruction: str,
            resize: bool = True,
        ) -> dict[str, Any]:
            assert critic_device["dev"] == "cpu"
            events.append(f"8b_crop_with_critic_on:{critic_device['dev']}")
            return {
                "point": (320, 180),
                "raw_output": "(500, 500)",
                "crop_box": crop_box,
                "mean_logprob": -0.3,
                "num_generated_tokens": 7,
                "resized_size": (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]),
            }

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty_cache"))
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda: (mem_state["free"], mem_state["total"])
    )
    monkeypatch.setattr(
        mvp_mod.MVPMergedEngine,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _FakeGrounderEngine()),
    )
    monkeypatch.setattr(
        critic_mod.CriticScorer,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _FakeCriticWrapper()),
    )

    backend = LiveGPUVSRBackend()
    res = run_inference(
        Image.new("RGB", (2560, 1440), color=(25, 35, 45)),
        "click formatting marks icon",
        enable_progressive_exit=True,
        tau_mid=0.57,
        backend=backend,
    )
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
    assert backend.critic_swapped_for_headroom is True
    assert res["telemetry"]["critic_swapped_for_headroom"] is True
    assert res["branch"] == "Progressive-Verify (2x Exit)"
    assert res["calls_8b"] == 2
    assert res["calls_2b"] == 2
    assert not hasattr(backend.critic.model, "hf_device_map")

    # Verify exact swap sequence: park -> 8B full -> restore -> 2B score -> park -> 8B crop -> restore -> 2B score
    op_events = [e for e in events if e != "empty_cache"]
    assert op_events == [
        "critic_to:cpu",
        "8b_full_with_critic_on:cpu",
        "critic_to:cuda:0",
        "critic_score_on:cuda:0",
        "critic_to:cpu",
        "8b_crop_with_critic_on:cpu",
        "critic_to:cuda:0",
        "critic_score_on:cuda:0",
    ]

    # Verify OOM fallback retry when reported free VRAM initially looks >= 2.6 GiB
    events.clear()
    critic_device["dev"] = "cuda:0"
    mem_state["free"] = 4_000_000_000  # >= 2.6 GiB, so proactive check won't swap before attempt #1
    raise_oom_once["armed"] = True
    backend_oom = LiveGPUVSRBackend()
    out_full = backend_oom.run_full_pass(
        Image.new("RGB", (640, 360), color=(10, 20, 30)),
        "retry after fragmented oom",
    )
    assert out_full["point"] == (200, 120)
    assert backend_oom.critic_swapped_for_headroom is True
    assert "critic_to:cpu" in events
    assert "8b_full_with_critic_on:cpu" in events

