"""Local CPU unit tests for `src.critic` renderers, logit math, and mocked CriticScorer."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image


VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src import critic  # noqa: E402


def _make_patterned_image(width: int = 3840, height: int = 2160) -> Image.Image:
    ys, xs = np.mgrid[0:height, 0:width]
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 0] = (xs * 7) % 256
    arr[..., 1] = (ys * 11) % 256
    arr[..., 2] = ((xs + ys) * 3) % 256
    # Distinct solid block near center so center pixel verification is unambiguous.
    arr[1070:1090, 1910:1930] = [33, 211, 99]
    return Image.fromarray(arr, mode="RGB")


def test_cpu_import_isolation_in_subprocess() -> None:
    code = (
        "import sys; sys.path.insert(0, r'" + str(VSR_ROOT) + "'); "
        "import src.critic as c; "
        "assert 'torch' not in sys.modules, 'torch imported at top level'; "
        "assert 'transformers' not in sys.modules, 'transformers imported at top level'; "
        "assert 'peft' not in sys.modules, 'peft imported at top level'; "
        "assert 'qwen_vl_utils' not in sys.modules, 'qwen_vl_utils imported at top level'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_all_five_renderers_shapes_modes_and_immutability() -> None:
    img = _make_patterned_image(1920, 1080)
    before_bytes = img.tobytes()
    pt = (960, 540)

    im_c500 = critic.render_gui_actor_native_crop500(img, pt)
    im_full = critic.render_gui_actor_native_full(img, pt)
    im_local, im_global = critic.render_dual_view_crosshair(img, pt)
    im_nomark = critic.render_no_mark_centered(img, pt)
    im_solid = critic.render_solid_circle(img, pt)

    assert im_c500.size == (500, 500) and im_c500.mode == "RGB"
    assert im_full.size == (1920, 1080) and im_full.mode == "RGB"
    assert im_local.size == (512, 512) and im_local.mode == "RGB"
    assert im_global.size == (640, 360) and im_global.mode == "RGB"
    assert im_nomark.size == (512, 512) and im_nomark.mode == "RGB"
    assert im_solid.size == (512, 512) and im_solid.mode == "RGB"
    assert img.tobytes() == before_bytes, "Input PIL image was mutated by renderers"


def test_dual_view_crosshair_clear_center_and_global_highlight() -> None:
    img = _make_patterned_image(3840, 2160)
    pt = (1920, 1080)
    im_local, im_global = critic.render_dual_view_crosshair(img, pt)
    im_nomark = critic.render_no_mark_centered(img, pt)

    # Exact center and inner disk r <= 12 must match unannotated centered crop bit-for-bit.
    assert im_local.getpixel((256, 256)) == img.getpixel(pt)
    arr_local = np.asarray(im_local)
    arr_nomark = np.asarray(im_nomark)
    yy, xx = np.mgrid[0:512, 0:512]
    inner_mask = (xx - 256) ** 2 + (yy - 256) ** 2 <= 12**2
    assert np.array_equal(arr_local[inner_mask], arr_nomark[inner_mask])

    # Crosshair outward arms should appear outside the clear zone in pure red.
    assert im_local.getpixel((256 + 28, 256)) == (255, 0, 0)
    assert im_local.getpixel((256 - 28, 256)) == (255, 0, 0)

    # Global thumbnail must show a highlighted crop box relative to plain resize.
    plain = np.asarray(img.resize((640, 360)), dtype=np.int16)
    diff = np.abs(np.asarray(im_global, dtype=np.int16) - plain).sum()
    assert diff > 0


def test_symmetric_padding_edges_and_tiny_image() -> None:
    img = _make_patterned_image(3840, 2160)
    for edge_pt in ((0, 0), (3839, 2159), (0, 2159), (3839, 0)):
        c500 = critic.render_gui_actor_native_crop500(img, edge_pt)
        loc, glob = critic.render_dual_view_crosshair(img, edge_pt)
        nomark = critic.render_no_mark_centered(img, edge_pt)
        solid = critic.render_solid_circle(img, edge_pt)
        assert c500.size == (500, 500)
        assert loc.size == (512, 512) and glob.size == (640, 360)
        assert nomark.size == (512, 512) and solid.size == (512, 512)
        assert nomark.getpixel((256, 256)) == img.getpixel(edge_pt)
        assert loc.getpixel((256, 256)) == img.getpixel(edge_pt)

    tiny = _make_patterned_image(128, 128)
    pt = (10, 110)
    assert critic.render_gui_actor_native_crop500(tiny, pt).size == (500, 500)
    assert critic.render_gui_actor_native_full(tiny, pt).size == (128, 128)
    loc_t, glob_t = critic.render_dual_view_crosshair(tiny, pt)
    assert loc_t.size == (512, 512) and glob_t.size == (640, 360)
    assert loc_t.getpixel((256, 256)) == tiny.getpixel(pt)
    assert critic.render_no_mark_centered(tiny, pt).getpixel((256, 256)) == tiny.getpixel(pt)
    assert critic.render_solid_circle(tiny, pt).getpixel((256, 256)) == (255, 0, 0)


def test_solid_circle_vs_no_mark_and_native_full_scaling() -> None:
    img = _make_patterned_image(1000, 1000)
    pt = (500, 500)
    im_nomark = critic.render_no_mark_centered(img, pt)
    im_solid = critic.render_solid_circle(img, pt, radius=10)
    assert im_nomark.getpixel((256, 256)) == img.getpixel(pt)
    assert im_solid.getpixel((256, 256)) == (255, 0, 0)
    assert im_solid.getpixel((261, 256)) == (255, 0, 0)

    # Native full scaling: larger H should draw a larger ring radius than small H.
    small = Image.new("RGB", (400, 300), (10, 20, 30))
    large = Image.new("RGB", (3840, 2160), (10, 20, 30))
    small_full = critic.render_gui_actor_native_full(small, (200, 150))
    large_full = critic.render_gui_actor_native_full(large, (1920, 1080))
    red_small = np.sum((np.asarray(small_full)[..., 0] > 200) & (np.asarray(small_full)[..., 1] < 50))
    red_large = np.sum((np.asarray(large_full)[..., 0] > 200) & (np.asarray(large_full)[..., 1] < 50))
    assert red_large > red_small > 0


def test_compute_true_false_margin_exact_and_extreme_stability() -> None:
    logits = np.array([1.2, -0.4, 3.1, 2.5, -1.0, 0.3], dtype=np.float32)
    pos_ids = [0, 2, 5]
    neg_ids = [1, 3, 4]
    got = critic.compute_true_false_margin(logits, pos_ids, neg_ids)
    expected = math.log(math.exp(1.2) + math.exp(3.1) + math.exp(0.3)) - math.log(
        math.exp(-0.4) + math.exp(2.5) + math.exp(-1.0)
    )
    assert got == pytest.approx(expected, abs=1e-5)

    # Shift invariance: adding constant +500.0 to all logits must not change margin.
    shifted = logits.astype(np.float64) + 500.0
    assert critic.compute_true_false_margin(shifted, pos_ids, neg_ids) == pytest.approx(expected, abs=1e-5)

    # Extreme +/-1000 stability.
    extreme = np.array([1000.0, 999.0, -1000.0, -999.0], dtype=np.float64)
    val = critic.compute_true_false_margin(extreme, [0, 1], [2, 3])
    assert math.isfinite(val) and val > 1900.0

    with pytest.raises(ValueError):
        critic.compute_true_false_margin(logits, [], neg_ids)


def test_critic_scorer_mocked_single_and_left_padded_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    from types import ModuleType

    import torch

    if importlib.util.find_spec("qwen_vl_utils") is None:
        qvu = ModuleType("qwen_vl_utils")

        def _process_vision_info(conversations: list[dict[str, Any]]) -> tuple[list[Any], None]:
            imgs: list[Any] = []
            for msg in conversations:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image":
                            imgs.append(item.get("image"))
            return imgs, None

        qvu.process_vision_info = _process_vision_info
        monkeypatch.setitem(sys.modules, "qwen_vl_utils", qvu)

    vocab_size = 32000

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.padding_side = "right"
            self._map = {
                "True": [2514],
                " True": [3007],
                "true": [1866],
                " true": [830],
                "TRUE": [20611],
                "False": [4049],
                " False": [3557],
                "false": [3849],
                " false": [895],
                "FALSE": [30351],
            }

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return list(self._map[text])

    class _FakeInputs(dict):
        def to(self, device: Any) -> "_FakeInputs":
            return self

    class _FakeProcessor:
        def __init__(self) -> None:
            self.tokenizer = _FakeTokenizer()
            self.seen_padding_sides: list[str] = []
            self.seen_image_counts: list[int] = []

        def apply_chat_template(self, conv: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return f"prompt({len(conv[0]['content'])})"

        def __call__(self, text: list[str], images: list[Any] | None = None, padding: bool = True, return_tensors: str = "pt") -> _FakeInputs:
            self.seen_padding_sides.append(self.tokenizer.padding_side)
            self.seen_image_counts.append(len(images or []))
            return _FakeInputs({"input_ids": torch.zeros((len(text), 4), dtype=torch.long)})

    class _FakeModel:
        def __init__(self) -> None:
            self._param = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._param])

        def __call__(self, **kwargs: Any) -> SimpleNamespace:
            bs = int(kwargs["input_ids"].shape[0])
            logits = torch.full((bs, 4, vocab_size), -10.0, dtype=torch.float32)
            # Item 0: positive margin; Item 1 (if present): negative margin.
            logits[0, -1, 2514] = 4.0
            logits[0, -1, 3007] = 2.0
            logits[0, -1, 4049] = -1.0
            if bs > 1:
                logits[1, -1, 2514] = -2.0
                logits[1, -1, 4049] = 3.5
                logits[1, -1, 3557] = 1.5
            return SimpleNamespace(logits=logits)

    proc = _FakeProcessor()
    model = _FakeModel()
    scorer = critic.CriticScorer(model=model, processor=proc, view_mode="gui_actor_native_crop500")
    assert proc.tokenizer.padding_side == "left"

    img = _make_patterned_image(640, 480)
    # Reset padding_side externally to verify score_batch forces left-padding before tokenizing.
    proc.tokenizer.padding_side = "right"
    batch_res = scorer.score_batch(
        [
            (img, (100, 100), "click OK"),
            (img, (200, 200), "click Cancel"),
        ],
        batch_size=8,
    )
    assert len(batch_res) == 2
    assert proc.seen_padding_sides[-1] == "left"
    assert proc.seen_image_counts[-1] == 2
    assert batch_res[0]["margin_official"] == pytest.approx(5.0, abs=1e-4)
    assert batch_res[0]["margin_all"] > 4.0 and batch_res[0]["prob_all"] > 0.98
    assert batch_res[1]["margin_official"] == pytest.approx(-5.5, abs=1e-4)
    assert batch_res[1]["margin_all"] < -4.0 and batch_res[1]["prob_all"] < 0.02

    # Dual-view passes 2 images per candidate.
    single_dual = scorer.score_candidate(img, (100, 100), "click OK", view_mode="dual_view_crosshair")
    assert proc.seen_image_counts[-1] == 2
    assert single_dual["margin_official"] == pytest.approx(5.0, abs=1e-4)
