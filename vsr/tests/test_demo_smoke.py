"""CPU-only / no-GPU smoke tests for `demo/app.py` (VSR · GUI Grounding Lab)."""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import gradio as gr
from PIL import Image
import pytest

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from demo.app import (  # noqa: E402
    CURATED_EXAMPLES,
    MAX_PIXELS_2B,
    MAX_PIXELS_8B,
    LiveGPUVSRBackend,
    MockVSRBackend,
    _render_dual_view_crosshair_fallback,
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


def test_import_isolation_no_gpu_no_network_no_launch() -> None:
    """Importing `demo.app` must not import torch/transformers, open sockets, or launch."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    code = (
        "import socket, sys; "
        f"sys.path.insert(0, {str(VSR_ROOT)!r}); "
        "socket.create_connection = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('No network')); "
        "import demo.app; "
        "assert 'torch' not in sys.modules, 'torch imported at module import'; "
        "assert 'transformers' not in sys.modules, 'transformers imported at module import'; "
        "assert 'qwen_vl_utils' not in sys.modules, 'qwen_vl_utils imported at module import'; "
        "print('DEMO_IMPORT_CLEAN')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(VSR_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Subprocess import failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DEMO_IMPORT_CLEAN" in proc.stdout


def test_build_demo_real_gradio_blocks_and_preload() -> None:
    assert not str(gr.__version__).endswith("-stub"), f"Expected real gradio, got {gr.__version__}"
    status = preload_models(use_mock=True, run_warmup=True)
    assert status["status"] == "ready"
    assert status["mode"] == "offline_mock"
    assert status["max_pixels_8b"] == MAX_PIXELS_8B
    assert status["max_pixels_2b"] == MAX_PIXELS_2B

    status_warm = warmup(use_mock=True)
    assert status_warm["warmed_up"] is True

    demo = build_demo(use_mock=True)
    assert isinstance(demo, gr.Blocks)


def test_max_pixels_clamping_8k_5k_and_tiny() -> None:
    img_8k = Image.new("RGB", (7680, 4320), color=(25, 35, 45))
    clamped_8k = clamp_image_max_pixels(img_8k)
    assert isinstance(clamped_8k, Image.Image)
    assert clamped_8k.width * clamped_8k.height <= MAX_PIXELS_8B
    assert clamped_8k.width > 0 and clamped_8k.height > 0

    img_5k, meta_5k = clamp_image_with_meta(Image.new("RGB", (5000, 3000), color=(10, 20, 30)))
    assert meta_5k["clamped"] is True
    assert img_5k.width * img_5k.height <= MAX_PIXELS_8B
    assert 0.0 < meta_5k["scale_x"] < 1.0

    tiny = Image.new("RGB", (64, 64), color=(120, 130, 140))
    clamped_tiny, meta_tiny = clamp_image_with_meta(tiny)
    assert meta_tiny["clamped"] is False
    assert clamped_tiny.size == (64, 64)


def test_curated_examples_end_to_end_skip_verify_recover_and_downgrade() -> None:
    assert len(CURATED_EXAMPLES) == 3

    # Case 1: Skip (1x 8B, 1x 2B) + 5K image clamped <= MAX_PIXELS_8B
    ex_skip = CURATED_EXAMPLES[0]
    img_skip, src_skip = resolve_example_image(ex_skip)
    assert src_skip
    assert img_skip.width * img_skip.height <= MAX_PIXELS_8B
    res_skip = run_inference(
        img_skip,
        ex_skip["instruction"],
        enable_recover=False,
        use_mock=True,
        example_meta=ex_skip,
    )
    assert res_skip["branch"] == "Skip"
    assert res_skip["calls_8b"] == 1
    assert res_skip["calls_2b"] == 1
    assert len(res_skip["table_rows"]) == 1
    assert res_skip["latency_ms"]["total_latency_ms"] > 0.0
    assert res_skip["total_latency_ms"] > 0.0
    assert isinstance(res_skip["annotated_image"], Image.Image)
    assert isinstance(res_skip["heatmap_image"], Image.Image)
    assert isinstance(res_skip["dual_view_image"], Image.Image)
    assert isinstance(res_skip["native_circle_image"], Image.Image)

    # Case 2: Verify rescue (3x 8B, 3x 2B)
    ex_verify = CURATED_EXAMPLES[1]
    img_verify = render_synthetic_gui_screenshot(ex_verify)
    res_verify = predict(
        img_verify,
        ex_verify["instruction"],
        enable_recover=False,
        use_mock=True,
        example_meta=ex_verify,
    )
    assert res_verify["branch"] == "Verify"
    assert res_verify["calls_8b"] == 3
    assert res_verify["calls_2b"] == 3
    assert len(res_verify["table_rows"]) == 3

    # Case 3a: Default enable_recover=False -> graceful Verify-Skip downgrade (<= 3x 8B)
    ex_rec = CURATED_EXAMPLES[2]
    img_rec = render_synthetic_gui_screenshot(ex_rec)
    res_disabled = run_inference(
        img_rec,
        ex_rec["instruction"],
        use_mock=True,
        example_meta=ex_rec,
    )
    assert res_disabled["branch"] == "Verify-Skip (Gate-2 disabled)"
    assert "recover" not in res_disabled["branch"].lower()
    assert "recover" not in res_disabled["decision_html"].lower()
    assert res_disabled["calls_8b"] == 3
    assert res_disabled["calls_2b"] == 3

    # Case 3b: enable_recover=True -> Gaussian soft suppression Recover (4x 8B, 4x 2B)
    res_rec = run_inference(
        img_rec,
        ex_rec["instruction"],
        enable_recover=True,
        use_mock=True,
        example_meta=ex_rec,
    )
    assert res_rec["branch"] == "Recover"
    assert res_rec["calls_8b"] == 4
    assert res_rec["calls_2b"] == 4
    assert len(res_rec["table_rows"]) == 4
    # Side-by-side raw vs suppressed heatmap widens image beyond single width
    assert res_rec["heatmap_image"].width > 1200

    # Case 3c: Anti-regression guard rejects recovery when improvement <= delta_rec
    res_rej = run_inference(
        img_rec,
        ex_rec["instruction"],
        enable_recover=True,
        delta_rec=0.85,
        use_mock=True,
        example_meta=ex_rec,
    )
    assert res_rej["branch"] == "Verify-Skip (Recover rejected)"
    assert res_rej["calls_8b"] == 4


def test_custom_upload_and_dual_view_clear_center() -> None:
    # Distinct center color patch to verify clear-center crosshair leaves center unoccluded
    custom = Image.new("RGB", (1920, 1080), color=(40, 80, 140))
    for y in range(525, 555):
        for x in range(945, 975):
            custom.putpixel((x, y), (30, 210, 95))

    res = run_inference(
        custom,
        "click center action button",
        enable_recover=True,
        backend=MockVSRBackend(force_branch="skip"),
    )
    assert res["branch"] == "Skip"
    assert res["telemetry"]["original_size"] == [1920, 1080]
    assert res["telemetry"]["clamped_size"] == [1920, 1080]
    assert res["native_circle_image"].size == (500, 500)


def test_invalid_inputs_handled_gracefully() -> None:
    with pytest.raises(ValueError):
        run_inference(None, "click save", use_mock=True)

    blank_img = Image.new("RGB", (800, 600), color=(20, 20, 20))
    with pytest.raises(ValueError):
        run_inference(blank_img, "   ", use_mock=True)


def test_curated_examples_and_demo_source_strictly_dev_only() -> None:
    splits = json.loads((VSR_ROOT / "configs" / "splits.json").read_text(encoding="utf-8"))
    dev_groups = set(splits["dev_groups"])
    holdout_groups = set(splits["holdout_groups"])

    for ex in CURATED_EXAMPLES:
        assert ex["fold"] in (0, 1)
        assert ex["split_role"] == "dev"
        assert ex["app_group"] in dev_groups
        assert ex["app_group"] not in holdout_groups

    demo_dir = VSR_ROOT / "demo"
    for py_file in demo_dir.glob("*.py"):
        src_text = py_file.read_text(encoding="utf-8")
        for grp in holdout_groups:
            assert grp not in src_text, f"Holdout group {grp!r} found in {py_file.name}"


def test_live_gpu_backend_load_and_score_candidate_with_critic_scorer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch
    import src.critic as critic_mod
    import src.mvp_engine as mvp_mod

    sig = inspect.signature(critic_mod.CriticScorer.from_pretrained)
    assert "adapter_path" in sig.parameters
    assert "view_mode" in sig.parameters
    assert "lora_path" not in sig.parameters

    captured_critic_kwargs: dict[str, object] = {}

    class _DummyEngine:
        pass

    @classmethod  # type: ignore[misc]
    def _fake_mvp_from_pretrained(cls, *args, **kwargs):
        return _DummyEngine()

    @classmethod  # type: ignore[misc]
    def _fake_critic_from_pretrained(cls, *args, **kwargs):
        captured_critic_kwargs.update(kwargs)
        return "FAKE_CRITIC_INSTANCE"

    monkeypatch.setattr(mvp_mod.MVPMergedEngine, "from_pretrained", _fake_mvp_from_pretrained)
    monkeypatch.setattr(critic_mod.CriticScorer, "from_pretrained", _fake_critic_from_pretrained)

    lora_dir = str(tmp_path / "fake_lora")
    backend = LiveGPUVSRBackend(
        critic_lora_path=lora_dir,
        critic_view_mode="dual_view_crosshair",
    )
    backend.load()
    assert captured_critic_kwargs["adapter_path"] == lora_dir
    assert captured_critic_kwargs["view_mode"] == "dual_view_crosshair"
    assert "lora_path" not in captured_critic_kwargs

    # Now verify score_candidate against a real CriticScorer instance with lightweight mock model/processor
    class _DummyModel:
        def parameters(self):
            return iter([torch.zeros(1)])

        def __call__(self, **kwargs):
            logits = torch.full((1, 1, 35000), -5.0, dtype=torch.float32)
            logits[0, 0, critic_mod.GUI_ACTOR_TRUE_IDS[0]] = 3.2
            logits[0, 0, critic_mod.GUI_ACTOR_FALSE_IDS[0]] = 0.4
            return types.SimpleNamespace(logits=logits)

    class _DummyTokenizer:
        padding_side = "right"

        def encode(self, txt: str, add_special_tokens: bool = False):
            mapping = {
                "True": [critic_mod.GUI_ACTOR_TRUE_IDS[0]],
                "False": [critic_mod.GUI_ACTOR_FALSE_IDS[0]],
            }
            return mapping.get(txt, [])

    class _DummyProcessor:
        tokenizer = _DummyTokenizer()

        def apply_chat_template(self, conv, tokenize: bool = False, add_generation_prompt: bool = True):
            return "<prompt>"

        def __call__(self, **kwargs):
            return {"input_ids": torch.zeros((1, 4), dtype=torch.long)}

    fake_qwen_utils = types.ModuleType("qwen_vl_utils")
    fake_qwen_utils.process_vision_info = lambda conv: (  # type: ignore[attr-defined]
        [item["image"] for item in conv[0]["content"] if item.get("type") == "image"],
        None,
    )
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen_utils)

    scorer = critic_mod.CriticScorer(
        model=_DummyModel(),
        processor=_DummyProcessor(),
        view_mode="dual_view_crosshair",
    )
    backend.critic = scorer
    score_val = backend.score_candidate(
        Image.new("RGB", (64, 64), color=(10, 20, 30)),
        (32, 32),
        "click save",
        "full_image",
    )
    assert isinstance(score_val, float)
    assert score_val > 2.0


def test_tiny_images_and_oob_dual_view_fallback_no_crash() -> None:
    for size, branch in [((1, 1), "recover"), ((15, 15), "skip")]:
        res = run_inference(
            Image.new("RGB", size, color=(50, 60, 70)),
            "click ok",
            enable_recover=(branch == "recover"),
            backend=MockVSRBackend(force_branch=branch),
        )
        assert res["status"] == "ok"
        assert isinstance(res["heatmap_image"], Image.Image)
        assert isinstance(res["annotated_image"], Image.Image)

    local_img, global_img = _render_dual_view_crosshair_fallback(
        Image.new("RGB", (64, 64), color=(30, 40, 50)),
        (1000, 1000),
    )
    assert local_img.size == (512, 512)
    assert global_img.size == (640, 360)


def test_ui_predict_catches_typeerror_and_runtimeerror_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import demo.app as app_mod

    demo = build_demo(use_mock=False)
    ui_predict_fn = None
    for dep in demo.fns.values():
        fn = getattr(dep, "fn", None)
        if getattr(fn, "__name__", "") == "_ui_predict":
            ui_predict_fn = fn
            break
    assert ui_predict_fn is not None, "Expected _ui_predict handler in build_demo()"

    dummy_img = Image.new("RGB", (64, 64), color=(10, 10, 10))
    for exc in (TypeError("unexpected kwarg"), RuntimeError("missing weights")):
        monkeypatch.setattr(app_mod, "run_inference", lambda *a, _e=exc, **kw: (_ for _ in ()).throw(_e))
        out = ui_predict_fn(
            dummy_img,
            "click ok",
            False,
            0.90,
            0.50,
            0.05,
            1.0,
            0.8,
            2.0,
            0.6,
            None,
        )
        err_html, img1, img2, img3, img4, rows, telemetry = out
        assert "Notice" in err_html
        assert str(exc) in err_html
        assert (img1, img2, img3, img4) == (None, None, None, None)
        assert rows == []
        assert telemetry["status"] == "error"
        assert telemetry["error_type"] == type(exc).__name__
