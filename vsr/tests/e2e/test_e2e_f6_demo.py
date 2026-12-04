"""E2E Tests for F6 (Live Gradio Demo & Local CPU Smoke Suite)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from .conftest import (
    DEV_GROUPS,
    DEV_SAMPLE_IDS,
    FOLD_2_GROUPS,
    FOLD_2_SAMPLE_IDS,
    VSR_ROOT,
    is_allow_pending,
    require_artifact,
    require_module,
    scan_fold2_leakage_in_obj,
)


def _find_callable(mod: Any, candidates: tuple[str, ...]):
    for name in candidates:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    return None


def _get_curated_examples(mod: Any) -> Any:
    for name in ("CURATED_EXAMPLES", "DEV_EXAMPLES", "BUILTIN_EXAMPLES", "SAMPLE_EXAMPLES", "EXAMPLES"):
        val = getattr(mod, name, None)
        if val is not None:
            return val() if callable(val) else val
    for fn_name in ("get_curated_examples", "load_curated_examples", "build_curated_examples"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn()
    return None


def _patch_demo_runtime(
    monkeypatch: pytest.MonkeyPatch,
    mod: Any,
    *,
    force_branch: str = "verify",
    force_point: tuple[int, int] | None = None,
) -> dict[str, int]:
    """Monkeypatch MVPMergedEngine, CriticScorer, and cached singletons in demo/app.py for CPU execution."""
    tracker = {"full": 0, "crop": 0, "critic": 0}

    class _FakeMVPEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.device = "cpu"

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakeMVPEngine":
            return cls()

        def run_full_pass(self, image: Image.Image, instruction: str, **kwargs: Any) -> dict[str, Any]:
            tracker["full"] += 1
            w, h = image.size
            pt = force_point if force_point is not None else (w // 2, h // 2)
            time.sleep(0.002)
            grid = np.zeros((16, 16), dtype=np.float32)
            grid[4:7, 4:7] = 5.0
            grid[11:14, 11:14] = 3.0
            return {
                "point": pt,
                "raw_output": f"({int(pt[0])}, {int(pt[1])})",
                "visual_attention_grid": grid,
                "mean_logprob": -0.15 if force_branch == "skip" else -1.4,
                "num_generated_tokens": 7,
                "attn_entropy": 0.45,
                "attn_spread": 0.12,
                "resized_size": (min(w, 1280), min(h, 720)),
                "captured_ok": True,
            }

        def run_crop_pass(
            self,
            image: Image.Image,
            crop_box: tuple[int, int, int, int],
            instruction: str,
            **kwargs: Any,
        ) -> dict[str, Any]:
            tracker["crop"] += 1
            x1, y1, x2, y2 = crop_box
            pt = force_point if force_point is not None else ((x1 + x2) // 2, (y1 + y2) // 2)
            time.sleep(0.002)
            return {
                "point": pt,
                "raw_output": f"({int(pt[0])}, {int(pt[1])})",
                "region": tuple(crop_box),
                "mean_logprob": -0.40,
                "num_generated_tokens": 7,
            }

    class _FakeCriticScorer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.device = "cpu"

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakeCriticScorer":
            return cls()

        def _score_val(self) -> float:
            if force_branch == "skip":
                return 0.96
            if force_branch == "verify":
                return 0.78
            return 0.22

        def score(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            tracker["critic"] += 1
            s = self._score_val()
            logit = math.log(s / (1.0 - s))
            return {"margin_all": logit, "prob_all": s, "margin_official": logit, "prob_official": s, "score": s, "prob": s, "logit": logit}

        def score_candidate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            tracker["critic"] += 1
            s = self._score_val()
            logit = math.log(s / (1.0 - s))
            return {"margin_all": logit, "prob_all": s, "margin_official": logit, "prob_official": s, "score": s, "prob": s, "logit": logit}

        def predict_score(self, *args: Any, **kwargs: Any) -> float:
            tracker["critic"] += 1
            return self._score_val()

        def __call__(self, *args: Any, **kwargs: Any) -> float:
            tracker["critic"] += 1
            return self._score_val()

    import src.mvp_engine as mvp_mod

    monkeypatch.setattr(mvp_mod, "MVPMergedEngine", _FakeMVPEngine, raising=False)
    if hasattr(mod, "MVPMergedEngine"):
        monkeypatch.setattr(mod, "MVPMergedEngine", _FakeMVPEngine, raising=False)

    if importlib.util.find_spec("src.critic") is not None:
        critic_mod = importlib.import_module("src.critic")
        monkeypatch.setattr(critic_mod, "CriticScorer", _FakeCriticScorer, raising=False)
    if hasattr(mod, "CriticScorer"):
        monkeypatch.setattr(mod, "CriticScorer", _FakeCriticScorer, raising=False)
    if hasattr(mod, "_CACHED_BACKENDS"):
        monkeypatch.setattr(mod, "_CACHED_BACKENDS", {}, raising=False)

    fake_engine = _FakeMVPEngine()
    fake_critic = _FakeCriticScorer()
    for attr in ("_ENGINE", "ENGINE", "mvp_engine", "_MVP_ENGINE"):
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, fake_engine, raising=False)
    for attr in ("_CRITIC", "CRITIC", "critic_scorer", "_CRITIC_SCORER"):
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, fake_critic, raising=False)
    return tracker


def _invoke_demo_predict(
    mod: Any,
    image: Image.Image | None,
    instruction: str,
    enable_recover: bool = True,
    monkeypatch: pytest.MonkeyPatch | None = None,
    force_branch: str = "verify",
    force_point: tuple[int, int] | None = None,
    use_mock: bool = True,
):
    if monkeypatch is not None:
        _patch_demo_runtime(monkeypatch, mod, force_branch=force_branch, force_point=force_point)

    fn = _find_callable(
        mod,
        ("predict", "run_inference", "infer", "run_demo_inference", "handle_predict", "vsr_predict"),
    )
    assert fn is not None, "demo/app.py must expose a callable prediction entrypoint"
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    for pname in sig.parameters:
        low = pname.lower()
        if low in ("image", "img", "screenshot"):
            kwargs[pname] = image
        elif low in ("instruction", "query", "prompt", "text"):
            kwargs[pname] = instruction
        elif "recover" in low or "gate2" in low or "gate_2" in low:
            kwargs[pname] = enable_recover
        elif "mock" in low or "use_mock" in low:
            kwargs[pname] = use_mock
        elif low == "backend":
            if use_mock and hasattr(mod, "MockVSRBackend"):
                kwargs[pname] = mod.MockVSRBackend(force_branch=force_branch)
            else:
                kwargs[pname] = None
    return fn(**kwargs) if kwargs else fn(image, instruction)


def _assert_structured_demo_output(
    res: Any,
    img_size: tuple[int, int],
    *,
    expect_no_recover: bool = False,
    expected_point: tuple[float, float] | None = None,
) -> None:
    """Reject dummy string/empty responses and validate real structured VSR demo outputs."""
    assert isinstance(res, (tuple, list, dict)), (
        f"Demo predict must return structured tuple/list/dict output, got {type(res).__name__}: {res!r}"
    )
    if isinstance(res, (tuple, list)):
        assert len(res) >= 3, f"Expected >= 3 structured output components, got {len(res)}"

    w, h = img_size
    images: list[Any] = []
    coords: list[tuple[float, float]] = []
    latencies: list[float] = []
    calls_8b: list[int] = []
    calls_2b: list[int] = []
    branch_values: list[str] = []
    text_blobs: list[str] = []

    def _walk(val: Any, key_hint: str = "") -> None:
        kh = key_hint.lower()
        if isinstance(val, Image.Image):
            assert val.width > 0 and val.height > 0
            images.append(val)
            return
        if isinstance(val, np.ndarray):
            assert val.ndim in (2, 3) and val.size > 0
            images.append(val)
            return
        if isinstance(val, dict):
            for k, v in val.items():
                next_hint = f"{key_hint}.{k}" if key_hint else str(k)
                _walk(v, next_hint)
            return
        if isinstance(val, (list, tuple)):
            if (
                len(val) == 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
                and any(tok in kh for tok in ("point", "coord", "xy", "pred", "click", "target", ""))
            ):
                coords.append((float(val[0]), float(val[1])))
            for item in val:
                _walk(item, kh)
            return
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            assert math.isfinite(fval), f"Non-finite numeric output at {key_hint}: {val}"
            if any(tok in kh for tok in ("latency", "elapsed", "duration", "time_ms", "time_s")):
                latencies.append(fval)
            if ("8b" in kh or "grounder" in kh) and "call" in kh:
                calls_8b.append(int(val))
            if ("2b" in kh or "critic" in kh) and "call" in kh:
                calls_2b.append(int(val))
            return
        if isinstance(val, str):
            text_blobs.append(val)
            leaf_key = kh.split(".")[-1]
            if leaf_key in ("branch", "decision", "action", "route"):
                branch_values.append(val.strip().lower())
            for m in re.finditer(r"\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)", val):
                coords.append((float(m.group(1)), float(m.group(2))))
            for m in re.finditer(r"(?i)(?:latency|elapsed|time|total)\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:ms|s)\b", val):
                latencies.append(float(m.group(1)))
            for m in re.finditer(r"(?i)(?:8b[_ ]*calls?\s*[:=]\s*(\d+)|(\d+)\s*[×x]?\s*8b)", val):
                calls_8b.append(int(m.group(1) or m.group(2)))
            for m in re.finditer(r"(?i)(?:2b[_ ]*calls?\s*[:=]\s*(\d+)|(\d+)\s*[×x]?\s*2b)", val):
                calls_2b.append(int(m.group(1) or m.group(2)))

    _walk(res)

    assert len(images) >= 1, "Demo output must include at least one visual image/heatmap/dual-view panel"
    valid_coords = [(x, y) for (x, y) in coords if 0.0 <= x <= float(w) and 0.0 <= y <= float(h)]
    assert valid_coords, f"Expected valid predicted coordinates inside [0, {w}] x [0, {h}], got {coords}"
    if expected_point is not None:
        ex_x, ex_y = float(expected_point[0]), float(expected_point[1])
        assert any(abs(cx - ex_x) <= 1.0 and abs(cy - ex_y) <= 1.0 for cx, cy in valid_coords), (
            f"Expected propagated point {(ex_x, ex_y)} in demo output coords, got {valid_coords}"
        )

    combined_text = " ".join(text_blobs).lower()
    assert any(tok in combined_text for tok in ("skip", "verify", "recover", "abstain")), (
        f"Demo output missing decision branch label: {combined_text[:300]!r}"
    )
    if expect_no_recover:
        assert branch_values, "Expected explicit branch/decision field in demo output"
        for bv in branch_values:
            assert bv != "recover" and not bv.startswith("recover "), (
                f"Gate-2 disabled mode entered RECOVER branch: {bv!r}"
            )

    assert latencies and any(lt > 0.0 for lt in latencies), (
        f"Demo output must report positive latency > 0, found {latencies} in {combined_text[:300]!r}"
    )
    assert calls_8b and all(c >= 1 for c in calls_8b), (
        f"Demo output must report 8B call count >= 1, found {calls_8b} in {combined_text[:300]!r}"
    )
    if expect_no_recover:
        assert max(calls_8b) <= 3, f"Verify-Skip fallback must use <= 3 8B calls, got {calls_8b}"
    assert calls_2b and all(c >= 0 for c in calls_2b), (
        f"Demo output must report 2B call count >= 0, found {calls_2b} in {combined_text[:300]!r}"
    )


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier1
def test_f6_t1_demo_and_smoke_suite_pass(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3", "demo/app.py")
    smoke = require_artifact(request, VSR_ROOT / "tests" / "test_demo_smoke.py", "M3", "tests/test_demo_smoke.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(smoke), "-v", "-o", f"cache_dir={tmp_path / 'c'}"],
        cwd=str(VSR_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"test_demo_smoke.py failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_f6_t1_builds_gradio_ui_and_has_warmup_hook(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    builder = _find_callable(mod, ("build_demo", "create_demo", "build_ui", "make_demo", "create_app"))
    assert builder is not None or hasattr(mod, "demo") or hasattr(mod, "app"), (
        "demo/app.py must provide a Gradio builder (build_demo/create_demo) or demo object"
    )
    if builder is not None:
        sig = inspect.signature(builder)
        kwargs = {k: True for k in sig.parameters if "mock" in k.lower()}
        ui = builder(**kwargs) if kwargs else builder()
        assert ui is not None

    warmup = _find_callable(mod, ("warmup", "warm_up", "preload_and_warmup", "preload_models"))
    assert warmup is not None, "demo/app.py must expose a callable warmup/preload_and_warmup function"
    _patch_demo_runtime(monkeypatch, mod, force_branch="skip")
    wsig = inspect.signature(warmup)
    wkw = {k: True for k in wsig.parameters if "mock" in k.lower()}
    warmup(**wkw) if wkw else warmup()


@pytest.mark.tier1
def test_f6_t1_max_pixels_cap_enforced_on_large_upload(request: pytest.FixtureRequest, gradio_or_stub) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    src_text = Path(mod.__file__).read_text(encoding="utf-8")
    assert "max_pixels" in src_text, "demo/app.py must explicitly enforce max_pixels to prevent OOM"
    cap_fn = _find_callable(
        mod,
        ("clamp_image_max_pixels", "resize_to_max_pixels", "enforce_max_pixels", "prepare_image", "preprocess_image", "cap_image_pixels"),
    )
    assert cap_fn is not None, "demo/app.py must expose a callable max_pixels image clamping helper"
    big = Image.new("RGB", (5000, 3000), color=(20, 30, 40))
    out = cap_fn(big)
    out_img = out[0] if isinstance(out, tuple) else out
    assert isinstance(out_img, Image.Image)
    assert out_img.width > 0 and out_img.height > 0
    assert out_img.width * out_img.height <= 4096 * 2160


@pytest.mark.tier1
def test_f6_t1_curated_dev_examples_ge3_no_fold2(request: pytest.FixtureRequest, gradio_or_stub) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    examples = _get_curated_examples(mod)
    assert examples is not None and isinstance(examples, (list, tuple)), (
        "demo/app.py must define structured CURATED_EXAMPLES (or callable provider)"
    )
    assert len(examples) >= 3, f"Expected >= 3 structured curated Dev examples, got {len(examples)}"
    assert not scan_fold2_leakage_in_obj(list(examples), "CURATED_EXAMPLES"), (
        "Curated examples leaked Fold 2 identifier"
    )
    for idx, ex in enumerate(examples):
        assert isinstance(ex, (dict, list, tuple)) and len(ex) >= 2, (
            f"Curated example #{idx} must be a structured dict/tuple/list, got {ex!r}"
        )
        ex_blob = repr(ex).lower()
        assert any(g in ex_blob for g in DEV_GROUPS) or any(sid in ex_blob for sid in DEV_SAMPLE_IDS), (
            f"Curated example #{idx} must reference a real Dev Pool (Fold 0/1) sample_id/app_group: {ex!r}"
        )
        for grp in FOLD_2_GROUPS:
            assert grp not in ex_blob, f"Curated example leaked Fold 2 group {grp!r}"
        for sid in FOLD_2_SAMPLE_IDS:
            assert sid not in ex_blob, f"Curated example leaked Fold 2 sample {sid!r}"


@pytest.mark.tier1
def test_f6_t1_mocked_inference_returns_structured_outputs(
    request: pytest.FixtureRequest,
    gradio_or_stub,
    synthetic_image_4k: Image.Image,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    res = _invoke_demo_predict(
        mod,
        synthetic_image_4k,
        "click save icon",
        enable_recover=True,
        monkeypatch=monkeypatch,
        force_branch="verify",
        force_point=(123, 234),
        use_mock=True,
    )
    _assert_structured_demo_output(res, synthetic_image_4k.size)

    # Non-mock runtime wiring check: ensure demo/app.py actually invokes MVPMergedEngine & propagates force_point
    fn = _find_callable(
        mod,
        ("predict", "run_inference", "infer", "run_demo_inference", "handle_predict", "vsr_predict"),
    )
    assert fn is not None
    sig = inspect.signature(fn)
    accepts_mock_switch = any("mock" in p.lower() or p.lower() == "backend" for p in sig.parameters)
    has_critic = importlib.util.find_spec("src.critic") is not None
    if not accepts_mock_switch or has_critic or not is_allow_pending(request):
        tracker = _patch_demo_runtime(monkeypatch, mod, force_branch="verify", force_point=(123, 234))
        res_live = _invoke_demo_predict(
            mod,
            synthetic_image_4k,
            "click save icon",
            enable_recover=True,
            monkeypatch=None,
            force_branch="verify",
            force_point=(123, 234),
            use_mock=False,
        )
        assert tracker["full"] >= 1, (
            f"demo/app.py bypassed MVPMergedEngine in non-mock path (tracker={tracker})"
        )
        if has_critic:
            assert tracker["critic"] >= 1, (
                f"demo/app.py bypassed CriticScorer in non-mock path (tracker={tracker})"
            )
        _assert_structured_demo_output(
            res_live, synthetic_image_4k.size, expected_point=(123, 234)
        )


@pytest.mark.tier1
def test_f6_t1_custom_upload_end_to_end_valid_coords(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    custom_img = Image.new("RGB", (5000, 3000), color=(80, 90, 100))
    res = _invoke_demo_predict(
        mod,
        custom_img,
        "click arbitrary toolbar button",
        enable_recover=True,
        monkeypatch=monkeypatch,
        force_branch="skip",
    )
    _assert_structured_demo_output(res, custom_img.size)


# ---------------------------------------------------------------------------
# Tier 2 — Boundary / Negative (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier2
def test_f6_t2_none_image_and_blank_instruction_graceful(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    try:
        res_none = _invoke_demo_predict(mod, None, "click save", monkeypatch=monkeypatch)
        assert res_none is not None
    except ValueError:
        pass  # Explicit ValueError validation is acceptable (never AttributeError/ZeroDivisionError/TypeError)

    img = Image.new("RGB", (640, 480), color=(0, 0, 0))
    try:
        res_blank = _invoke_demo_predict(mod, img, "   ", monkeypatch=monkeypatch)
        assert res_blank is not None
    except ValueError:
        pass


@pytest.mark.tier2
def test_f6_t2_huge_8k_image_max_pixels_clamping(request: pytest.FixtureRequest, gradio_or_stub) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    cap_fn = _find_callable(
        mod,
        ("clamp_image_max_pixels", "resize_to_max_pixels", "enforce_max_pixels", "prepare_image", "preprocess_image", "cap_image_pixels"),
    )
    assert cap_fn is not None, "demo/app.py must expose a callable max_pixels clamping helper"
    img_8k = Image.new("RGB", (7680, 4320), color=(15, 25, 35))
    out = cap_fn(img_8k)
    out_img = out[0] if isinstance(out, tuple) else out
    assert isinstance(out_img, Image.Image)
    assert out_img.width > 0 and out_img.height > 0
    assert out_img.width * out_img.height <= 4096 * 2160


@pytest.mark.tier2
def test_f6_t2_tiny_64x64_screenshot_no_crash(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    cap_fn = _find_callable(
        mod,
        ("clamp_image_max_pixels", "resize_to_max_pixels", "enforce_max_pixels", "prepare_image", "preprocess_image", "cap_image_pixels"),
    )
    assert cap_fn is not None, "demo/app.py must expose a callable max_pixels clamping helper"
    tiny = Image.new("RGB", (64, 64), color=(100, 100, 100))
    out = cap_fn(tiny)
    out_img = out[0] if isinstance(out, tuple) else out
    assert isinstance(out_img, Image.Image)
    assert out_img.width >= 1 and out_img.height >= 1

    # Also invoke prediction end-to-end on tiny 64x64 screenshot with corner (0, 0) prediction
    res = _invoke_demo_predict(
        mod,
        tiny,
        "click top-left corner",
        enable_recover=True,
        monkeypatch=monkeypatch,
        force_branch="verify",
        force_point=(0, 0),
        use_mock=True,
    )
    _assert_structured_demo_output(res, (64, 64))

    fn = _find_callable(
        mod,
        ("predict", "run_inference", "infer", "run_demo_inference", "handle_predict", "vsr_predict"),
    )
    assert fn is not None
    sig = inspect.signature(fn)
    accepts_mock_switch = any("mock" in p.lower() or p.lower() == "backend" for p in sig.parameters)
    has_critic = importlib.util.find_spec("src.critic") is not None
    if not accepts_mock_switch or has_critic or not is_allow_pending(request):
        tracker = _patch_demo_runtime(monkeypatch, mod, force_branch="verify", force_point=(0, 0))
        res_live = _invoke_demo_predict(
            mod,
            tiny,
            "click top-left corner",
            enable_recover=True,
            monkeypatch=None,
            force_branch="verify",
            force_point=(0, 0),
            use_mock=False,
        )
        assert tracker["full"] >= 1, f"demo/app.py bypassed MVPMergedEngine on 64x64 non-mock path: {tracker}"
        _assert_structured_demo_output(res_live, (64, 64), expected_point=(0, 0))


@pytest.mark.tier2
def test_f6_t2_gate2_disabled_graceful_verify_skip_fallback(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    img = Image.new("RGB", (1920, 1080), color=(40, 50, 60))
    res = _invoke_demo_predict(
        mod,
        img,
        "click hard ambiguous icon",
        enable_recover=False,
        monkeypatch=monkeypatch,
        force_branch="recover",  # low score (0.22) would trigger Recover if Gate-2 were enabled
    )
    _assert_structured_demo_output(res, img.size, expect_no_recover=True)


@pytest.mark.tier2
def test_f6_t2_zero_fold2_in_curated_examples_and_source(request: pytest.FixtureRequest, gradio_or_stub) -> None:
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")
    txt = Path(mod.__file__).read_text(encoding="utf-8")
    from .conftest import FOLD2_IDENTIFIER_RE

    m = FOLD2_IDENTIFIER_RE.search(txt)
    assert not m, f"Fold 2 identifier {m.group(1)!r} found in demo/app.py"
    for grp in FOLD_2_GROUPS:
        assert grp not in txt.lower(), f"Fold 2 group {grp!r} found in demo/app.py"
    for sid in FOLD_2_SAMPLE_IDS:
        assert sid not in txt.lower(), f"Fold 2 sample ID {sid!r} found in demo/app.py"


@pytest.mark.tier2
def test_f6_t2_no_autolaunch_or_network_on_import(
    request: pytest.FixtureRequest, gradio_or_stub, tmp_path: Path
) -> None:
    app_path = require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    runner = tmp_path / "import_check.py"
    runner.write_text(
        f"import importlib.util, socket, sys\n"
        f"sys.path.insert(0, r'{VSR_ROOT}')\n"
        f"def _block(*a, **kw):\n"
        f"    raise RuntimeError('No network connection allowed on import')\n"
        f"socket.create_connection = _block\n"
        f"if importlib.util.find_spec('gradio') is None:\n"
        f"    from tests.e2e.conftest import _build_gradio_stub\n"
        f"    sys.modules['gradio'] = _build_gradio_stub()\n"
        f"import demo.app\n"
        f"print('IMPORT_OK')\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(runner)], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0 and "IMPORT_OK" in proc.stdout, f"demo.app import failed or hung: {proc.stderr}"
    assert "__main__" in app_path.read_text(encoding="utf-8"), "demo.launch() should be guarded under if __name__ == '__main__':"
