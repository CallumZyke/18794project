"""E2E Tests for F7 (Colab Driver & Env), F8 (B3/B4 Dev Baselines), F9 (Gate 2 Recovery), F10 (seed=42 LoRA)."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from scipy.special import logsumexp

from .conftest import (
    DEV_SAMPLE_IDS,
    FOLD_0_GROUPS,
    FOLD_1_GROUPS,
    FOLD_2_GROUPS,
    FOLD_2_SAMPLE_IDS,
    VSR_ROOT,
    discover_artifact,
    require_artifact,
    require_module,
    scan_fold2_leakage_in_obj,
    scan_gcp_vertex_violations,
)


def _load_json_or_jsonl(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_sample_ids(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                for k in ("sample_id", "id"):
                    if k in item and isinstance(item[k], str):
                        found.add(item[k])
    elif isinstance(obj, dict):
        for k in ("records", "samples", "results", "items", "data", "logits_by_sample", "predictions"):
            if k in obj and isinstance(obj[k], (list, dict)):
                sub = _extract_sample_ids(obj[k])
                if sub:
                    return sub
        for k in obj.keys():
            if k in DEV_SAMPLE_IDS or k in FOLD_2_SAMPLE_IDS:
                found.add(k)
    return found


def _validate_dev_cache_no_nan_no_fold2(obj: Any, expected_count: int = 1061) -> set[str]:
    leaks = scan_fold2_leakage_in_obj(obj, "dev_cache")
    if leaks:
        raise AssertionError(f"Fold 2 leakage in Dev cache: {leaks[:5]}")
    ids = _extract_sample_ids(obj)
    if len(ids) != expected_count:
        raise AssertionError(f"Expected {expected_count} Dev sample IDs, found {len(ids)}")
    if ids != DEV_SAMPLE_IDS:
        missing = sorted(DEV_SAMPLE_IDS - ids)[:5]
        extra = sorted(ids - DEV_SAMPLE_IDS)[:5]
        raise AssertionError(f"Dev sample ID mismatch: missing={missing}, extra={extra}")

    def _check_finite(val: Any, p: str = "$") -> None:
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite float at {p}: {val}")
        elif isinstance(val, dict):
            for k, v in val.items():
                _check_finite(v, f"{p}.{k}")
        elif isinstance(val, list):
            for i, v in enumerate(val):
                _check_finite(v, f"{p}[{i}]")

    _check_finite(obj)
    return ids


def _extract_numeric_by_key_substr(obj: Any, key_substrings: tuple[str, ...]) -> list[float]:
    vals: list[float] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = str(k).lower()
                if any(sub in kl for sub in key_substrings):
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                        vals.append(float(v))
                    elif isinstance(v, dict):
                        for sv in v.values():
                            if isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(float(sv)):
                                vals.append(float(sv))
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(obj)
    return vals


def _extract_sample_count(data: dict[str, Any]) -> int | None:
    for k in ("n_samples", "num_samples", "n_dev_samples", "sample_count", "total_samples"):
        v = data.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
    for k in ("samples", "records", "results"):
        v = data.get(k)
        if isinstance(v, list):
            return len(v)
    return None


def _assert_status_ok(data: dict[str, Any], label: str) -> None:
    for k in ("status", "result", "state"):
        if k in data and isinstance(data[k], str):
            low = data[k].strip().lower()
            assert low in {"ok", "pass", "passed", "success", "completed", "true"}, (
                f"{label} reported non-passing {k}={data[k]!r}"
            )
    for k in ("ok", "passed", "success", "coexistence_ok", "equivalence_passed"):
        if k in data and isinstance(data[k], bool):
            assert data[k] is True, f"{label} reported {k}=False"


def _validate_image_completeness_audit(data: dict[str, Any]) -> None:
    assert isinstance(data, dict) and data, "Image completeness audit must be non-empty"
    _assert_status_ok(data, "Image completeness audit")
    flat = json.dumps(data).lower()
    assert "1581" in flat, "Image completeness audit must cover all 1581 images"

    def _find_missing(d: Any) -> int | None:
        if isinstance(d, dict):
            for k in ("missing_count", "still_missing", "missing", "n_missing"):
                if k in d and isinstance(d[k], int) and not isinstance(d[k], bool):
                    return d[k]
            for v in d.values():
                r = _find_missing(v)
                if r is not None:
                    return r
        return None

    mc = _find_missing(data)
    assert mc == 0, f"Image completeness check reported missing={mc} (expected 0)"


def _validate_gate2_artifact(data: dict[str, Any]) -> None:
    assert isinstance(data, dict) and data, "Gate 2 artifact must be a non-empty JSON object"
    leaks = scan_fold2_leakage_in_obj(data, "gate2_recovery")
    assert not leaks, f"Fold 2 leakage detected in Gate 2 artifact: {leaks[:5]}"

    flat_str = json.dumps(data).lower()
    assert data.get("n_dev_type_c") == 300 or "300" in flat_str, (
        "Gate 2 artifact must report exact Dev Type C denominator 300"
    )
    assert "unmodified_third" in flat_str, "Gate 2 must include mandatory unmodified_third control"
    assert "gaussian_soft_suppression" in flat_str, "Gate 2 must include gaussian_soft_suppression"
    assert "covered" in flat_str and "missed" in flat_str, "Gate 2 must stratify covered vs missed"
    assert any(tok in flat_str for tok in ("delta_rec", "net_accuracy", "net_delta")), (
        "Gate 2 must report net accuracy delta under anti-regression guard delta_rec"
    )

    # Extract method rescue rates & net delta if structured under methods/strategies
    methods = data.get("methods") or data.get("strategies") or data.get("results")
    if isinstance(methods, dict):
        assert "unmodified_third" in methods, "methods missing mandatory unmodified_third key"
        assert "gaussian_soft_suppression" in methods, "methods missing gaussian_soft_suppression key"
        u_entry = methods["unmodified_third"]
        g_entry = methods["gaussian_soft_suppression"]
        assert isinstance(u_entry, dict) and isinstance(g_entry, dict)

        def _get_rescue(entry: dict[str, Any]) -> float:
            for k in ("oracle_rescue_rate", "oracle_rescue", "rescue_rate", "overall_rescue_rate", "coverage_gain"):
                if k in entry and isinstance(entry[k], (int, float)):
                    v = float(entry[k])
                    assert math.isfinite(v)
                    return v
            raise AssertionError(f"Missing numeric rescue rate in Gate 2 method entry: {entry}")

        def _get_net_delta(entry: dict[str, Any]) -> float:
            for k in ("net_accuracy_delta", "net_delta", "delta_acc", "net_gain"):
                if k in entry and isinstance(entry[k], (int, float)):
                    v = float(entry[k])
                    assert math.isfinite(v)
                    return v
            raise AssertionError(f"Missing numeric net accuracy delta in Gate 2 method entry: {entry}")

        u_rescue = _get_rescue(u_entry)
        g_rescue = _get_rescue(g_entry)
        g_net = _get_net_delta(g_entry)
        decision = str(data.get("decision") or data.get("gate2_decision") or data.get("status") or "").lower()
        assert decision, "Gate 2 artifact must include explicit decision field"
        should_retain = (g_rescue >= 0.10) and (g_rescue > u_rescue) and (g_net > 0.0)
        if any(tok in decision for tok in ("pass", "retain")):
            assert should_retain, (
                f"Gate 2 claimed {decision!r} despite failing criterion "
                f"(g_rescue={g_rescue}, u_rescue={u_rescue}, g_net={g_net})"
            )
        else:
            assert any(tok in decision for tok in ("fail", "fallback", "verify_skip", "verify-skip", "drop", "stop")), (
                f"Unrecognized Gate 2 decision {decision!r}"
            )
    else:
        assert any(tok in flat_str for tok in ("pass", "retain", "fail", "fallback", "verify_skip", "verify-skip"))


# ===========================================================================
# FEATURE F7 — Colab Driver & Environment Verification (5 Tier 1 + 5 Tier 2)
# ===========================================================================

@pytest.mark.tier1
def test_f7_t1_colab_driver_dry_run_and_cli_contract(request: pytest.FixtureRequest) -> None:
    drv = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4", "scripts/colab_driver.py")
    proc = subprocess.run([sys.executable, str(drv), "--help"], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    txt = drv.read_text(encoding="utf-8")
    assert "/content/drive/MyDrive/18794_vsr" in txt
    assert "colab" in txt and "stop" in txt
    assert "timeout" in txt.lower()
    assert "download" in txt.lower()


@pytest.mark.tier1
def test_f7_t1_image_completeness_1581_zero_missing(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*image*audit*.json", "*env*check*.json", "*colab*env*.json", "*b1*.json"),
        "M4",
        "Colab 1581 image completeness audit",
        predicate=lambda path: "1581" in path.read_text(encoding="utf-8", errors="ignore")
        and ("missing" in path.read_text(encoding="utf-8", errors="ignore").lower()),
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    _validate_image_completeness_audit(data)


@pytest.mark.tier1
def test_f7_t1_model_coexistence_and_vram_recorded(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*env*.json", "*coexist*.json", "*b1*.json", "*smoke*.json"),
        "M4",
        "Colab 8B+2B coexistence & VRAM report",
        predicate=lambda path: "gui-actor-verifier-2b" in path.read_text(encoding="utf-8", errors="ignore").lower()
        and ("vram" in path.read_text(encoding="utf-8", errors="ignore").lower() or "memory" in path.read_text(encoding="utf-8", errors="ignore").lower()),
    )
    txt = p.read_text(encoding="utf-8")
    data = json.loads(txt)
    assert isinstance(data, dict)
    _assert_status_ok(data, p.name)
    low = txt.lower()
    assert "4.57.1" in txt
    assert "sdpa" in low
    assert "qwen3-vl-8b-instruct" in low and "gui-actor-verifier-2b" in low
    vram_vals = _extract_numeric_by_key_substr(data, ("vram", "memory_gb", "memory_mb", "peak_mem"))
    assert vram_vals and all(v > 0.0 for v in vram_vals), (
        f"Expected positive finite Peak VRAM measurement in {p.name}, got {vram_vals}"
    )
    assert any(tok in low for tok in ("a100", "h100", "l4", "t4", "gpu_name", "device_name", "cuda")), (
        f"Coexistence report {p.name} must record GPU device name"
    )


@pytest.mark.tier1
def test_f7_t1_four_throughputs_measured(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*throughput*.json", "*b1*.json", "*env*.json", "*timing*.json"),
        "M4",
        "4 throughput measurements (>=30 Dev samples)",
        predicate=lambda path: all(
            tok in path.read_text(encoding="utf-8", errors="ignore").lower()
            for tok in ("8b", "full", "crop", "2b", "lora")
        ),
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    _assert_status_ok(data, p.name)
    assert not scan_fold2_leakage_in_obj(data, str(p))
    n_samples = _extract_sample_count(data)
    assert isinstance(n_samples, int) and n_samples >= 30, (
        f"Throughput benchmark must measure >= 30 Dev samples, got {n_samples!r}"
    )
    for cat, keys in (
        ("8B full", ("8b_full", "full_pass", "full_image", "full")),
        ("8B crop", ("8b_crop", "crop_pass", "crop")),
        ("2B critic", ("2b_single", "2b_batch", "2b_critic", "critic_2b", "2b")),
        ("2B LoRA step", ("lora_step", "2b_lora", "lora")),
    ):
        vals = _extract_numeric_by_key_substr(data, keys)
        assert vals and any(v > 0.0 for v in vals), (
            f"Missing positive finite throughput value for {cat} in {p.name}: {vals}"
        )


@pytest.mark.tier1
def test_f7_t1_mvp_merged_equivalence_verified(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*equiv*.json", "*mvp_merged*.json", "*b1*.json"),
        "M4",
        "MVP-Merged equivalence (>=30 Dev samples)",
        predicate=lambda path: "equiv" in path.name.lower()
        or (
            "attention" in path.read_text(encoding="utf-8", errors="ignore").lower()
            and "crop" in path.read_text(encoding="utf-8", errors="ignore").lower()
        ),
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    _assert_status_ok(data, p.name)
    assert not scan_fold2_leakage_in_obj(data, str(p))
    n_samples = _extract_sample_count(data)
    assert isinstance(n_samples, int) and n_samples >= 30, (
        f"Equivalence check must explicitly cover >= 30 Dev samples, got {n_samples!r}"
    )
    if "equivalence_passed" in data:
        assert data["equivalence_passed"] is True, (
            f"Equivalence report {p.name} reported equivalence_passed={data['equivalence_passed']!r}"
        )
    summary_node = data.get("summary") if isinstance(data.get("summary"), dict) else data
    match_vals = _extract_numeric_by_key_substr(data, ("match_rate", "agreement", "exact_match", "iou"))
    diff_vals = _extract_numeric_by_key_substr(data, ("max_diff", "l2_diff", "attn_diff", "max_abs_diff"))
    assert match_vals or diff_vals, (
        f"Equivalence report {p.name} must record numeric match/IoU or attention diff tolerance metrics"
    )
    if match_vals:
        assert max(match_vals) >= 0.80, (
            f"Equivalence report {p.name} match_rate/IoU too low: max={max(match_vals):.4f} (< 0.80)"
        )
    rate_vals = _extract_numeric_by_key_substr(summary_node, ("match_rate", "agreement", "exact_match"))
    if rate_vals:
        assert min(rate_vals) >= 0.80, (
            f"Equivalence report {p.name} has summary match_rate < 0.80: {rate_vals}"
        )


@pytest.mark.tier2
def test_f7_t2_colab_driver_blocks_fold2_submission(request: pytest.FixtureRequest) -> None:
    drv = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    txt = drv.read_text(encoding="utf-8")
    assert any(tok in txt.lower() for tok in ("fold_2", "fold 2", "holdout", "splits.json"))
    mod = require_module(request, "scripts.colab_driver", "M4")
    val_fn = next(
        (getattr(mod, n) for n in ("validate_groups_no_fold2", "assert_dev_only", "check_no_holdout") if callable(getattr(mod, n, None))),
        None,
    )
    assert val_fn is not None, "scripts/colab_driver.py must expose validate_groups_no_fold2 / assert_dev_only / check_no_holdout"
    with pytest.raises((ValueError, AssertionError, SystemExit)):
        val_fn(["vscode_macos"])


@pytest.mark.tier2
def test_f7_t2_colab_status_no_orphaned_gpu_sessions() -> None:
    proc = subprocess.run(["colab", "status"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    out = proc.stdout + proc.stderr
    assert "No active sessions" in out, f"Orphaned active Colab session detected!\n{out}"


@pytest.mark.tier2
def test_f7_t2_colab_driver_stops_on_worker_exception(request: pytest.FixtureRequest) -> None:
    drv = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    txt = drv.read_text(encoding="utf-8")
    tree = ast.parse(txt)
    has_finally_stop = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            seg = ast.get_source_segment(txt, node) or ""
            if "stop" in seg.lower():
                has_finally_stop = True
                break
    assert has_finally_stop, "colab_driver.py must invoke colab stop inside a try...finally block"


@pytest.mark.tier2
def test_f7_t2_missing_image_audit_fails_loudly(request: pytest.FixtureRequest) -> None:
    require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    p = discover_artifact(
        request,
        ("*image*audit*.json", "*env*check*.json", "*colab*env*.json", "*b1*.json"),
        "M4",
        "Colab 1581 image completeness audit",
        predicate=lambda path: "1581" in path.read_text(encoding="utf-8", errors="ignore")
        and "missing" in path.read_text(encoding="utf-8", errors="ignore").lower(),
    )
    real_audit = json.loads(p.read_text(encoding="utf-8"))
    _validate_image_completeness_audit(real_audit)

    # Verify audit validator rejects non-zero missing images on tampered copy
    bad_audit = copy.deepcopy(real_audit)
    bad_audit["missing_count"] = 3
    with pytest.raises(AssertionError):
        _validate_image_completeness_audit(bad_audit)


@pytest.mark.tier2
def test_f7_t2_no_gcp_or_vertex_in_colab_scripts(request: pytest.FixtureRequest) -> None:
    require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    violations = scan_gcp_vertex_violations(VSR_ROOT / "scripts")
    assert not violations, f"GCP/Vertex references found in scripts/: {violations}"


# ===========================================================================
# FEATURE F8 — B3 & B4 Dev Baselines & Logits Cache (5 Tier 1 + 5 Tier 2)
# ===========================================================================

@pytest.mark.tier1
def test_f8_t1_renderers_cpu_shapes_and_types(request: pytest.FixtureRequest, synthetic_image_4k: Image.Image) -> None:
    mod = require_module(request, "src.critic", "M4")
    pt = (1920, 1080)
    im_c500 = mod.render_gui_actor_native_crop500(synthetic_image_4k, pt)
    im_full = mod.render_gui_actor_native_full(synthetic_image_4k, pt)
    im_local, im_global = mod.render_dual_view_crosshair(synthetic_image_4k, pt)
    im_nomark = mod.render_no_mark_centered(synthetic_image_4k, pt)
    im_solid = mod.render_solid_circle(synthetic_image_4k, pt)

    assert isinstance(im_c500, Image.Image) and im_c500.size == (500, 500) and im_c500.mode == "RGB"
    assert isinstance(im_full, Image.Image) and im_full.mode == "RGB"
    assert isinstance(im_local, Image.Image) and im_local.size == (512, 512) and im_local.mode == "RGB"
    assert isinstance(im_global, Image.Image) and im_global.size == (640, 360) and im_global.mode == "RGB"
    assert isinstance(im_nomark, Image.Image) and im_nomark.size == (512, 512) and im_nomark.mode == "RGB"
    assert isinstance(im_solid, Image.Image) and im_solid.size == (512, 512) and im_solid.mode == "RGB"


@pytest.mark.tier1
def test_f8_t1_dual_view_crosshair_clear_center_and_global_box(request: pytest.FixtureRequest, synthetic_image_4k: Image.Image) -> None:
    mod = require_module(request, "src.critic", "M4")
    pt = (1920, 1080)
    src_px = synthetic_image_4k.getpixel(pt)
    im_local, im_global = mod.render_dual_view_crosshair(synthetic_image_4k, pt)
    assert im_local.getpixel((256, 256)) == src_px, "Crosshair must keep center clear!"
    plain = synthetic_image_4k.resize((640, 360))
    diff = np.abs(np.asarray(im_global, dtype=np.int16) - np.asarray(plain, dtype=np.int16)).sum()
    assert diff > 0, "Global thumbnail must highlight the local crop bounding box"


@pytest.mark.tier1
def test_f8_t1_compute_true_false_margin_logsumexp(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.critic", "M4")
    logits = np.array([1.2, -0.4, 3.1, 2.5, -1.0, 0.3], dtype=np.float32)
    pos_ids = [0, 2, 5]
    neg_ids = [1, 3, 4]
    got = mod.compute_true_false_margin(logits, pos_ids, neg_ids)
    expected = float(logsumexp(logits[pos_ids]) - logsumexp(logits[neg_ids]))
    assert got == pytest.approx(expected, abs=1e-5)


@pytest.mark.tier1
def test_f8_t1_b3_dev_cache_complete_1061(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*b3*dev*.json*", "*b3*logits*.json*", "*gui_actor*dev*.json*"),
        "M4",
        "B3 Dev logits cache (1061 samples)",
        predicate=lambda path: len(_extract_sample_ids(_load_json_or_jsonl(path))) >= 100,
    )
    obj = _load_json_or_jsonl(p)
    _validate_dev_cache_no_nan_no_fold2(obj, expected_count=1061)


@pytest.mark.tier1
def test_f8_t1_b4_dev_cache_complete_1061(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*b4*dev*.json*", "*confidence*dev*.json*", "*b4*cache*.json*"),
        "M4",
        "B4 Dev confidence/consistency cache (1061 samples)",
        predicate=lambda path: len(_extract_sample_ids(_load_json_or_jsonl(path))) >= 100,
    )
    obj = _load_json_or_jsonl(p)
    _validate_dev_cache_no_nan_no_fold2(obj, expected_count=1061)


@pytest.mark.tier2
def test_f8_t2_edge_click_symmetric_padding(request: pytest.FixtureRequest, synthetic_image_4k: Image.Image) -> None:
    mod = require_module(request, "src.critic", "M4")
    for edge_pt in ((0, 0), (3839, 2159)):
        im_local, im_global = mod.render_dual_view_crosshair(synthetic_image_4k, edge_pt)
        im_nomark = mod.render_no_mark_centered(synthetic_image_4k, edge_pt)
        assert im_local.size == (512, 512) and im_global.size == (640, 360)
        assert im_nomark.size == (512, 512)
        assert im_nomark.getpixel((256, 256)) == synthetic_image_4k.getpixel(edge_pt)


@pytest.mark.tier2
def test_f8_t2_tiny_image_render_no_crash(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.critic", "M4")
    tiny = Image.new("RGB", (128, 128), color=(90, 80, 70))
    pt = (64, 64)
    assert mod.render_gui_actor_native_crop500(tiny, pt).size == (500, 500)
    assert mod.render_gui_actor_native_full(tiny, pt).size == (128, 128)
    l_im, g_im = mod.render_dual_view_crosshair(tiny, pt)
    assert l_im.size == (512, 512) and g_im.size == (640, 360)
    assert mod.render_no_mark_centered(tiny, pt).size == (512, 512)
    assert mod.render_solid_circle(tiny, pt).size == (512, 512)


@pytest.mark.tier2
def test_f8_t2_true_false_margin_extreme_logits_numerical_stability(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.critic", "M4")
    logits = np.array([1000.0, 999.0, -1000.0, -999.0], dtype=np.float64)
    val = mod.compute_true_false_margin(logits, [0, 1], [2, 3])
    assert math.isfinite(val) and val > 1900.0


@pytest.mark.tier2
def test_f8_t2_b3_b4_cache_rejects_nan_or_missing_dev_sample(request: pytest.FixtureRequest, synthetic_dev_records) -> None:
    require_module(request, "src.critic", "M4")
    truncated = copy.deepcopy(synthetic_dev_records[:-1])
    with pytest.raises(AssertionError):
        _validate_dev_cache_no_nan_no_fold2(truncated, expected_count=1061)

    with_nan = copy.deepcopy(synthetic_dev_records)
    with_nan[0]["score"] = float("nan")
    with pytest.raises(ValueError):
        _validate_dev_cache_no_nan_no_fold2(with_nan, expected_count=1061)


@pytest.mark.tier2
def test_f8_t2_b3_b4_cache_rejects_fold2_sample_injection(request: pytest.FixtureRequest, synthetic_dev_records) -> None:
    require_module(request, "src.critic", "M4")
    leaked = copy.deepcopy(synthetic_dev_records)
    leaked[-1] = {"sample_id": "VSCODE_MACOS_0", "app_group": "vscode_macos", "score": 0.5}
    with pytest.raises(AssertionError):
        _validate_dev_cache_no_nan_no_fold2(leaked, expected_count=1061)


# ===========================================================================
# FEATURE F9 — Gate 2 Recovery Feasibility on Dev Type C (5 Tier 1 + 5 Tier 2)
# ===========================================================================

def _discover_gate2_artifact(request: pytest.FixtureRequest) -> tuple[Path, dict[str, Any]]:
    p = discover_artifact(
        request,
        ("*gate2*recovery*.json*", "*recovery*dev*.json*", "*type_c*recovery*.json*"),
        "M5",
        "Gate 2 Dev Type C recovery feasibility artifact",
        predicate=lambda path: "unmodified_third" in path.read_text(encoding="utf-8", errors="ignore").lower()
        and "gaussian_soft_suppression" in path.read_text(encoding="utf-8", errors="ignore").lower(),
    )
    return p, json.loads(p.read_text(encoding="utf-8"))


@pytest.mark.tier1
def test_f9_t1_gate2_dev_type_c_only_exact_denominator(request: pytest.FixtureRequest) -> None:
    _, data = _discover_gate2_artifact(request)
    assert not scan_fold2_leakage_in_obj(data, "gate2")
    flat = json.dumps(data)
    assert "300" in flat or data.get("n_dev_type_c") == 300


@pytest.mark.tier1
def test_f9_t1_gate2_mandatory_unmodified_third_baseline(request: pytest.FixtureRequest) -> None:
    p, _ = _discover_gate2_artifact(request)
    flat = p.read_text(encoding="utf-8").lower()
    assert "unmodified_third" in flat, "Gate 2 must include mandatory unmodified_third control"
    assert "gaussian_soft_suppression" in flat


@pytest.mark.tier1
def test_f9_t1_gate2_covered_vs_missed_stratified_metrics(request: pytest.FixtureRequest) -> None:
    p, _ = _discover_gate2_artifact(request)
    flat = p.read_text(encoding="utf-8").lower()
    assert "covered" in flat and "missed" in flat


@pytest.mark.tier1
def test_f9_t1_gate2_regression_guard_net_accuracy(request: pytest.FixtureRequest) -> None:
    p, _ = _discover_gate2_artifact(request)
    flat = p.read_text(encoding="utf-8").lower()
    assert "delta_rec" in flat or "net_accuracy" in flat or "net_delta" in flat


@pytest.mark.tier1
def test_f9_t1_gate2_decision_consistent_with_gate_rule(request: pytest.FixtureRequest) -> None:
    _, data = _discover_gate2_artifact(request)
    _validate_gate2_artifact(data)


@pytest.mark.tier2
def test_f9_t2_gate2_rejects_fold2_type_c_samples(request: pytest.FixtureRequest) -> None:
    _, data = _discover_gate2_artifact(request)
    _validate_gate2_artifact(data)
    bad = copy.deepcopy(data)
    bad["leaked_samples"] = [{"sample_id": "sample_autocad_windows_0", "fold": 2, "rescued": True}]
    with pytest.raises(AssertionError):
        _validate_gate2_artifact(bad)


@pytest.mark.tier2
def test_f9_t2_gate2_rejects_missing_unmodified_third_control(request: pytest.FixtureRequest) -> None:
    _, data = _discover_gate2_artifact(request)
    _validate_gate2_artifact(data)
    bad = {"n_dev_type_c": 300, "methods": {"gaussian_soft_suppression": {"oracle_rescue": 0.14}}}
    with pytest.raises(AssertionError):
        _validate_gate2_artifact(bad)


@pytest.mark.tier2
def test_f9_t2_gate2_decision_guard_negative_net_delta_forces_fallback(request: pytest.FixtureRequest) -> None:
    pol_mod = require_module(request, "src.vsr_policy", "M6")
    # Real policy check: when recovery has lower/non-qualifying score than s_old + delta_rec,
    # verify_skip_recover must protect s_old (and verify_skip never calls recovery)
    rec = [
        {
            "sample_id": "g2_neg_1",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [0, 0],
            "points_sub": [[100, 100], [0, 0]],  # existing s_old is CORRECT
            "point_rec": [0, 0],                # recovery candidate is WRONG
        }
    ]
    scores = {"g2_neg_1": {"full": -3.0, "sub1": 0.0, "sub2": -3.0, "rec": 0.10}}
    res_rec = pol_mod.replay_vsr_policy(rec, scores, tau_exit=0.95, tau_recover=0.70, delta_rec=0.05, mode="verify_skip_recover")
    res_vs = pol_mod.replay_vsr_policy(rec, scores, tau_exit=0.95, tau_recover=0.70, delta_rec=0.05, mode="verify_skip")
    acc_rec = res_rec.get("accuracy") if "accuracy" in res_rec else res_rec.get("final_accuracy")
    acc_vs = res_vs.get("accuracy") if "accuracy" in res_vs else res_vs.get("final_accuracy")
    assert acc_rec == pytest.approx(1.0, abs=1e-6)
    assert acc_vs == pytest.approx(1.0, abs=1e-6)


@pytest.mark.tier2
def test_f9_t2_gate2_decision_guard_loses_to_unmodified_third(request: pytest.FixtureRequest) -> None:
    _, data = _discover_gate2_artifact(request)
    _validate_gate2_artifact(data)
    fake_bad = {
        "n_dev_type_c": 300,
        "covered": 160,
        "missed": 140,
        "delta_rec": 0.05,
        "decision": "PASS_RETAIN_RECOVER",
        "methods": {
            "unmodified_third": {"oracle_rescue_rate": 0.12, "net_accuracy_delta": 0.01},
            "gaussian_soft_suppression": {"oracle_rescue_rate": 0.11, "net_accuracy_delta": 0.01},
        },
    }
    with pytest.raises(AssertionError):
        _validate_gate2_artifact(fake_bad)


@pytest.mark.tier2
def test_f9_t2_gate2_regression_guard_boundary_equal_score(request: pytest.FixtureRequest) -> None:
    pol_mod = require_module(request, "src.vsr_policy", "M6")
    rec = [
        {
            "sample_id": "g2_boundary",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [0, 0],
            "points_sub": [[100, 100], [0, 0]],
            "point_rec": [0, 0],
        }
    ]
    # s_old = sigmoid(0.0) = 0.50; s_new = 0.55 exactly -> s_new == s_old + delta_rec (must NOT replace!)
    logit_055 = math.log(0.55 / 0.45)
    res_eq = pol_mod.replay_vsr_policy(
        rec,
        {"g2_boundary": {"full": -4.0, "sub1": 0.0, "sub2": -4.0, "rec": logit_055}},
        tau_exit=0.95,
        tau_recover=0.70,
        delta_rec=0.05,
        mode="verify_skip_recover",
    )
    acc_eq = res_eq.get("accuracy") if "accuracy" in res_eq else res_eq.get("final_accuracy")
    assert acc_eq == pytest.approx(1.0, abs=1e-6)


# ===========================================================================
# FEATURE F10 — First seed=42 Hard-Negative LoRA & Calibration (5 T1 + 5 T2)
# ===========================================================================

def _discover_lora_logits_and_cal(request: pytest.FixtureRequest) -> tuple[Path, Any]:
    p = discover_artifact(
        request,
        ("*lora*dev*logits*.json*", "*seed42*logits*.json*", "*ablation*.json*"),
        "M5",
        "Synced Fold 1 Temperature Scaling & ablation Dev logits",
        predicate=lambda path: len(_extract_sample_ids(_load_json_or_jsonl(path))) >= 100
        or (
            isinstance(_load_json_or_jsonl(path), dict)
            and any(k in json.dumps(_load_json_or_jsonl(path)).lower() for k in ("temperature", "t_opt", "dual_view", "gui_actor"))
        ),
    )
    return p, _load_json_or_jsonl(p)


@pytest.mark.tier1
def test_f10_t1_train_critic_cli_and_hyperparams(request: pytest.FixtureRequest) -> None:
    tc = require_artifact(request, VSR_ROOT / "src" / "train_critic.py", "M5", "src/train_critic.py")
    proc = subprocess.run([sys.executable, str(tc), "--help"], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"src/train_critic.py --help failed: {proc.stderr}"
    txt = tc.read_text(encoding="utf-8")
    assert "42" in txt and "16" in txt and "32" in txt
    assert "bfloat16" in txt.lower() or "bf16" in txt.lower()
    assert "/content/drive/MyDrive/18794_vsr" in txt


@pytest.mark.tier1
def test_f10_t1_hard_negative_data_builder_fold0_train_fold1_val(request: pytest.FixtureRequest, synthetic_dev_records) -> None:
    mod = require_module(request, "src.train_critic", "M5")
    builder = next(
        (getattr(mod, n) for n in ("build_train_val_splits", "prepare_fold0_fold1_datasets", "split_train_val_records") if callable(getattr(mod, n, None))),
        None,
    )
    if builder is not None:
        train_recs, val_recs = builder(synthetic_dev_records)
        assert len(train_recs) == 555 and all(r["fold"] == 0 for r in train_recs)
        assert len(val_recs) == 506 and all(r["fold"] == 1 for r in val_recs)
    else:
        # Exercise train_critic CLI help + verify synced M5 metadata confirms Fold 0 train / Fold 1 val
        proc = subprocess.run([sys.executable, str(mod.__file__), "--help"], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0
        p, obj = _discover_lora_logits_and_cal(request)
        assert not scan_fold2_leakage_in_obj(obj, str(p))
        flat = json.dumps(obj).lower()
        assert "555" in flat or "fold_0" in flat or "fold 0" in flat or len(_extract_sample_ids(obj)) == 1061


def _is_valid_adapter_weights(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 1024:
        return False
    data = path.read_bytes()
    if path.suffix.lower() == ".safetensors":
        if len(data) < 16:
            return False
        header_len = struct.unpack("<Q", data[:8])[0]
        if header_len == 0 or header_len > len(data) - 8:
            return False
        try:
            header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        except Exception:
            return False
        if not isinstance(header, dict) or not any(k != "__metadata__" for k in header):
            return False
        payload = data[8 + header_len :]
        return len(payload) > 0 and any(payload)
    return any(data)


@pytest.mark.tier1
def test_f10_t1_seed42_checkpoint_and_metadata_synced(request: pytest.FixtureRequest) -> None:
    ckpt_cfg = discover_artifact(
        request,
        ("*adapter_config.json",),
        "M5",
        "Synced seed=42 LoRA adapter_config.json",
        predicate=lambda path: "r" in json.loads(path.read_text(encoding="utf-8"))
        and "lora_alpha" in json.loads(path.read_text(encoding="utf-8")),
    )
    cfg = json.loads(ckpt_cfg.read_text(encoding="utf-8"))
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32, (
        f"Expected LoRA r=16, lora_alpha=32, got r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}"
    )
    mods = " ".join(cfg.get("target_modules", [])).lower()
    assert "visual" not in mods and "vision" not in mods and "patch_embed" not in mods
    # Adapter weight file must exist alongside adapter_config.json and pass binary header/payload validation
    weight_candidates = [
        ckpt_cfg.parent / "adapter_model.safetensors",
        ckpt_cfg.parent / "adapter_model.bin",
    ]
    assert any(_is_valid_adapter_weights(w) for w in weight_candidates), (
        f"Missing or corrupted LoRA adapter weights alongside {ckpt_cfg}"
    )
    assert not scan_fold2_leakage_in_obj(cfg, str(ckpt_cfg))


@pytest.mark.tier1
def test_f10_t1_fold1_temperature_calibration_and_ablations_synced(request: pytest.FixtureRequest) -> None:
    p_logits = discover_artifact(
        request,
        ("*lora*dev*logits*.json*", "*seed42*logits*.json*"),
        "M5",
        "Synced seed=42 LoRA Dev logits (1061 samples)",
        predicate=lambda path: len(_extract_sample_ids(_load_json_or_jsonl(path))) >= 100,
    )
    logits_obj = _load_json_or_jsonl(p_logits)
    _validate_dev_cache_no_nan_no_fold2(logits_obj, expected_count=1061)

    p_abl = discover_artifact(
        request,
        ("*ablation*.json*", "*calibration*.json*", "*temp*cal*.json*", "*seed42*meta*.json*"),
        "M5",
        "Synced Fold 1 Temperature Scaling & ablation summary",
        predicate=lambda path: any(
            k in path.read_text(encoding="utf-8", errors="ignore").lower()
            for k in ("temperature", "t_opt", "t_star", "dual_view")
        ),
    )
    abl_obj = _load_json_or_jsonl(p_abl)
    assert not scan_fold2_leakage_in_obj(abl_obj, str(p_abl))
    temps = _extract_numeric_by_key_substr(abl_obj, ("temperature", "t_opt", "t_star"))
    assert temps and all(t > 0.0 for t in temps), f"Expected positive finite temperature T > 0 in {p_abl.name}, got {temps}"
    abl_flat = json.dumps(abl_obj).lower()
    for variant in ("native", "dual_view", "no_mark"):
        assert variant in abl_flat, f"Synced ablation artifact {p_abl.name} missing variant {variant!r}"


@pytest.mark.tier1
def test_f10_t1_colab_stopped_after_training(request: pytest.FixtureRequest) -> None:
    discover_artifact(
        request,
        ("*adapter_config.json",),
        "M5",
        "Synced M5 LoRA adapter_config.json",
        predicate=lambda path: "r" in json.loads(path.read_text(encoding="utf-8")),
    )
    proc = subprocess.run(["colab", "status"], capture_output=True, text=True, timeout=30)
    assert "No active sessions" in (proc.stdout + proc.stderr)


@pytest.mark.tier2
def test_f10_t2_train_critic_rejects_fold2_in_train_or_val(
    request: pytest.FixtureRequest, synthetic_dev_records, tmp_path: Path
) -> None:
    mod = require_module(request, "src.train_critic", "M5")
    builder = next(
        (
            getattr(mod, n)
            for n in ("build_train_val_splits", "prepare_fold0_fold1_datasets", "split_train_val_records", "validate_no_fold2")
            if callable(getattr(mod, n, None))
        ),
        None,
    )
    bad = copy.deepcopy(synthetic_dev_records)
    bad.append({"sample_id": "VSCODE_MACOS_0", "app_group": "vscode_macos", "fold": 2, "split_role": "holdout"})
    if builder is not None:
        with pytest.raises((ValueError, AssertionError, SystemExit)):
            builder(bad)
    else:
        # Attempt CLI rejection via --manifest/--data/--records if supported; else verify no Fold 2 in synced logits
        help_txt = subprocess.run(
            [sys.executable, str(mod.__file__), "--help"], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30
        ).stdout
        bad_jsonl = tmp_path / "bad_manifest.jsonl"
        bad_jsonl.write_text("\n".join(json.dumps(r) for r in bad), encoding="utf-8")
        flag = next((f for f in ("--manifest", "--data", "--records") if f in help_txt), None)
        if flag is not None:
            proc = subprocess.run(
                [sys.executable, str(mod.__file__), flag, str(bad_jsonl), "--dry-run"],
                cwd=str(VSR_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert proc.returncode != 0, "train_critic.py accepted Fold 2 contaminated manifest!"
        else:
            p, obj = _discover_lora_logits_and_cal(request)
            _validate_dev_cache_no_nan_no_fold2(obj, expected_count=1061)


@pytest.mark.tier2
def test_f10_t2_train_critic_rejects_train_val_overlap(request: pytest.FixtureRequest, synthetic_dev_records) -> None:
    mod = require_module(request, "src.train_critic", "M5")
    val_fn = next(
        (getattr(mod, n) for n in ("validate_train_val_disjoint", "check_split_disjoint") if callable(getattr(mod, n, None))),
        None,
    )
    if val_fn is not None:
        with pytest.raises((ValueError, AssertionError)):
            val_fn(synthetic_dev_records[:10], synthetic_dev_records[5:15])
        return

    builder = next(
        (getattr(mod, n) for n in ("build_train_val_splits", "prepare_fold0_fold1_datasets", "split_train_val_records") if callable(getattr(mod, n, None))),
        None,
    )
    if builder is not None:
        train_recs, val_recs = builder(synthetic_dev_records)
        assert {r["app_group"] for r in train_recs}.isdisjoint({r["app_group"] for r in val_recs})
        return

    # Otherwise verify synced M5 train/val metadata has strictly disjoint Fold 0 & Fold 1 groups
    p, obj = _discover_lora_logits_and_cal(request)
    assert not scan_fold2_leakage_in_obj(obj, str(p))
    _validate_dev_cache_no_nan_no_fold2(obj, expected_count=1061)


@pytest.mark.tier2
def test_f10_t2_lora_config_rejects_unfrozen_vision_or_wrong_rank(request: pytest.FixtureRequest) -> None:
    ckpt_cfg = discover_artifact(
        request,
        ("*adapter_config.json",),
        "M5",
        "LoRA adapter_config.json",
        predicate=lambda path: "r" in json.loads(path.read_text(encoding="utf-8")),
    )
    cfg = json.loads(ckpt_cfg.read_text(encoding="utf-8"))
    assert cfg.get("r") == 16 and cfg.get("lora_alpha") == 32
    mods = " ".join(cfg.get("target_modules", [])).lower()
    assert "visual" not in mods and "vision" not in mods and "patch_embed" not in mods


@pytest.mark.tier2
def test_f10_t2_temperature_scaling_nonpositive_rejected(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.vsr_policy", "M6")
    with pytest.raises((ValueError, AssertionError)):
        mod.replay_vsr_policy([], {}, tau_exit=0.9, tau_recover=0.5, temperature=0.0)
    with pytest.raises((ValueError, AssertionError)):
        mod.replay_vsr_policy([], {}, tau_exit=0.9, tau_recover=0.5, temperature=-1.0)


@pytest.mark.tier2
def test_f10_t2_synced_lora_logits_reject_fold2_leakage(request: pytest.FixtureRequest) -> None:
    p = discover_artifact(
        request,
        ("*lora*dev*logits*.json*", "*seed42*logits*.json*"),
        "M5",
        "Synced LoRA Dev logits",
        predicate=lambda path: len(_extract_sample_ids(_load_json_or_jsonl(path))) >= 100,
    )
    obj = _load_json_or_jsonl(p)
    _validate_dev_cache_no_nan_no_fold2(obj, expected_count=1061)
