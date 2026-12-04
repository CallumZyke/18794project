"""E2E Tests for F11 (Offline Policy Replay, Statistical Evaluation, Plots & Morning Gate Report)."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from scipy.stats import binomtest

from .conftest import (
    DEV_EXPECTED_DENOMINATORS,
    FOLD2_IDENTIFIER_RE,
    FOLD_0_COUNTS,
    FOLD_1_COUNTS,
    FOLD_2_GROUPS,
    VSR_ROOT,
    _FOLD2_METRIC_RE,
    discover_artifact,
    require_artifact,
    require_module,
    scan_fold2_leakage_in_obj,
)


def _validate_morning_gate_report_text(text: str) -> None:
    assert re.search(r"[\u4e00-\u9fff]", text), "morning_gate_report.md must be written in Chinese"
    norm = text.replace(",", "")
    for denom, label in (("1061", "Dev total"), ("124", "Dev rescued_by_mvp"), ("300", "Dev Type C")):
        assert denom in norm, f"morning_gate_report.md must cite exact {label} denominator {denom}"

    m1 = re.search(r"(?mi)^(#{1,4})\s*[^\n]*Gate\s*1(?![0-9A-Za-z_])", text)
    m2 = re.search(r"(?mi)^(#{1,4})\s*[^\n]*Gate\s*2(?![0-9A-Za-z_])", text)
    assert m1 and m2, "morning_gate_report.md must have explicit markdown section headings for Gate 1 and Gate 2"
    g1_idx = m1.start()
    g2_idx = m2.start()
    assert g1_idx != g2_idx, "Gate 1 and Gate 2 must have separate section headings"

    def _section_slice(heading_match: re.Match[str], other_idx: int) -> str:
        start = heading_match.start()
        level = len(heading_match.group(1))
        end = other_idx if other_idx > start else len(text)
        # Also stop at the next heading of same or higher markdown level
        after_header = text.find("\n", start)
        if after_header != -1:
            next_h = re.search(rf"(?m)^#{{1,{level}}}\s+\S", text[after_header + 1 :])
            if next_h:
                end = min(end, after_header + 1 + next_h.start())
        return text[start:end].lower()

    decision_kw = ("pass", "fail", "推荐", "保留", "降级", "止损", "verify–skip", "verify-skip", "verify_skip", "recover")
    g1_slice = _section_slice(m1, g2_idx)
    g2_slice = _section_slice(m2, g1_idx)
    assert any(kw in g1_slice for kw in decision_kw), "Gate 1 section missing explicit recommendation/decision keyword"
    assert any(kw in g2_slice for kw in decision_kw), "Gate 2 section missing explicit retain/fallback decision keyword"

    low = text.lower()
    assert "unmodified_third" in low or "unmodified third" in low, (
        "morning_gate_report.md must reference mandatory Unmodified Third Crop baseline"
    )

    # Zero Fold 2 leakage (case-insensitive, delimiter-aware, plus English & Chinese Fold 2/Holdout metric patterns)
    m_id = FOLD2_IDENTIFIER_RE.search(text)
    assert not m_id, f"Fold 2 identifier {m_id.group(1)!r} leaked into morning_gate_report.md"
    m_met = _FOLD2_METRIC_RE.search(text)
    assert not m_met, f"Fold 2 metric leaked into morning_gate_report.md: {m_met.group(0)!r}"
    m_zh_met = re.search(
        r"(?i)(?:fold(?:[\s~_-]*2)|holdout)[^\n]{0,80}(?:准确率|精度|召回|得分|分数|胜率|调用)\s*(?:[:：=≈]|为|达|约)?\s*\d+(?:\.\d+)?\s*%?",
        text,
    )
    assert not m_zh_met, f"Chinese Fold 2/Holdout metric leaked into morning_gate_report.md: {m_zh_met.group(0)!r}"
    for grp in FOLD_2_GROUPS:
        assert grp not in low, f"Fold 2 holdout group {grp!r} leaked into morning_gate_report.md"


def _validate_dev_comparison_coverage(combined_low: str) -> None:
    required_tokens = (
        ("b0",),
        ("b1",),
        ("b3",),
        ("b4",),
        ("vsr",),
        ("mcnemar",),
        ("bootstrap", "ci"),
        ("auroc",),
        ("auprc",),
        ("ece",),
        ("brier",),
        ("8b",),
        ("2b",),
        ("token",),
        ("mean",),
        ("median",),
        ("p95",),
        ("vram",),
        ("95%", "0.95"),
    )
    for alts in required_tokens:
        assert any(tok in combined_low for tok in alts), (
            f"Dev comparison summary/report missing required metric/baseline {alts}"
        )


def _validate_figure_set(fig_dir: Path) -> list[Path]:
    figs = [p for p in fig_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".pdf"}]
    assert len(figs) >= 3, f"Expected >= 3 independent figure files in artifacts/figures/, found {[f.name for f in figs]}"
    for f in figs:
        assert f.stat().st_size > 5000, f"Figure {f.name} looks suspiciously empty ({f.stat().st_size} bytes)"
        if f.suffix.lower() == ".png":
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im:
                w, h = im.size
                im.load()
            assert w > 0 and h > 0, f"PNG figure {f.name} has non-positive dimensions {(w, h)}"
        elif f.suffix.lower() == ".pdf":
            raw = f.read_bytes()
            assert raw.startswith(b"%PDF-") and b"%%EOF" in raw, (
                f"PDF figure {f.name} is corrupted (missing %PDF- header or %%EOF trailer)"
            )
    stems = {f.stem.lower() for f in figs}
    assert len(stems) >= 3, f"Pareto/Risk-Coverage plots must be >=3 distinct figure stems, found {sorted(stems)}"
    assert any("risk" in s or "coverage" in s or "early_exit" in s for s in stems), (
        f"Missing Risk-Coverage figure in {sorted(stems)}"
    )
    assert any("latency" in s for s in stems), f"Missing Accuracy vs Latency Pareto figure in {sorted(stems)}"
    assert any("call" in s or "8b" in s for s in stems), f"Missing Accuracy vs 8B Calls Pareto figure in {sorted(stems)}"
    return figs


# ---------------------------------------------------------------------------
# Tier 1 — Happy Path (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier1
def test_f11_t1_offline_policy_unit_suite_passes(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_pol = require_artifact(request, VSR_ROOT / "tests" / "test_vsr_policy_offline.py", "M6", "tests/test_vsr_policy_offline.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(f_pol), "-v", "-o", f"cache_dir={tmp_path / 'c'}"],
        cwd=str(VSR_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"test_vsr_policy_offline.py failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_f11_t1_replay_vsr_policy_deterministic_three_branches(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.vsr_policy", "M6")
    records = [
        {
            "sample_id": "s_skip",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [100, 100],
            "points_sub": [[10, 10], [10, 10]],
            "point_rec": [10, 10],
        },
        {
            "sample_id": "s_verify",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [190, 190, 210, 210],
            "point_full": [10, 10],
            "points_sub": [[200, 200], [10, 10]],
            "point_rec": [10, 10],
        },
        {
            "sample_id": "s_recover",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [290, 290, 310, 310],
            "point_full": [10, 10],
            "points_sub": [[20, 20], [30, 30]],
            "point_rec": [300, 300],
        },
    ]
    scores = {
        "s_skip": {"full": 3.0, "sub1": -1.0, "sub2": -1.0, "rec": -1.0},
        "s_verify": {"full": -1.0, "sub1": 1.5, "sub2": -0.5, "rec": -1.0},
        "s_recover": {"full": -2.0, "sub1": -1.5, "sub2": -1.8, "rec": 2.0},
    }
    res_full = mod.replay_vsr_policy(
        records, scores, tau_exit=0.90, tau_recover=0.50, delta_rec=0.05, mode="verify_skip_recover", temperature=1.0
    )
    res_vs = mod.replay_vsr_policy(
        records, scores, tau_exit=0.90, tau_recover=0.50, delta_rec=0.05, mode="verify_skip", temperature=1.0
    )
    acc_full = res_full.get("accuracy") if "accuracy" in res_full else res_full.get("final_accuracy")
    acc_vs = res_vs.get("accuracy") if "accuracy" in res_vs else res_vs.get("final_accuracy")
    assert acc_full == pytest.approx(1.0, abs=1e-6)
    assert acc_vs == pytest.approx(2.0 / 3.0, abs=1e-6)


@pytest.mark.tier1
def test_f11_t1_temperature_scaling_reduces_nll(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.evaluate", "M6")
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, size=400)
    # Overconfident miscalibration: for N(±3.0, 3.0^2), true Bayes log-odds scale is 2*3/9 = 2/3 < 1 (T* ≈ 1.5 > 1.0)
    logits = np.where(labels == 1, 3.0, -3.0) + rng.normal(0.0, 3.0, size=400)
    t_opt = mod.fit_temperature_scaling(logits, labels)
    assert isinstance(t_opt, float) and math.isfinite(t_opt) and t_opt > 1.0

    def _nll(z, y, t):
        p = 1.0 / (1.0 + np.exp(-np.clip(z / t, -50, 50)))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    assert _nll(logits, labels, t_opt) < _nll(logits, labels, 1.0)


@pytest.mark.tier1
def test_f11_t1_stats_exact_mcnemar_bootstrap_calibration(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.evaluate", "M6")
    a = np.array([1] * 50 + [1] * 20 + [0] * 5 + [0] * 25, dtype=int)
    b = np.array([1] * 50 + [0] * 20 + [1] * 5 + [0] * 25, dtype=int)
    mc = mod.exact_mcnemar(a, b)
    expected_p = binomtest(min(20, 5), 25, 0.5, alternative="two-sided").pvalue
    p_key = next(k for k in mc if "p" in k.lower())
    assert mc[p_key] == pytest.approx(expected_p, abs=1e-6)

    recs = [{"app_group": g} for g in list(FOLD_0_COUNTS.keys()) + list(FOLD_1_COUNTS.keys()) for _ in range(10)]
    ca = np.array([1 if i % 3 else 0 for i in range(len(recs))])
    cb = np.array([1 if i % 2 else 0 for i in range(len(recs))])
    bs = mod.app_clustered_bootstrap(recs, ca, cb, n_boot=500, seed=42)
    assert bs["ci_low"] <= bs["ci_high"]

    probs = np.array([0.9, 0.8, 0.2, 0.1, 0.75, 0.25])
    labels = np.array([1, 1, 0, 0, 1, 0])
    cal = mod.calibration_metrics(probs, labels, n_bins=5)
    for k in ("auroc", "auprc", "ece", "brier"):
        matched_key = next(ck for ck in cal if ck.lower() == k)
        assert 0.0 <= cal[matched_key] <= 1.0


@pytest.mark.tier1
def test_f11_t1_independent_figures_generated(request: pytest.FixtureRequest) -> None:
    fig_dir = require_artifact(request, VSR_ROOT / "artifacts" / "figures", "M6", "artifacts/figures/")
    _validate_figure_set(fig_dir)


@pytest.mark.tier1
def test_f11_t1_morning_gate_report_chinese_and_complete(request: pytest.FixtureRequest) -> None:
    rep = require_artifact(request, VSR_ROOT / "artifacts" / "morning_gate_report.md", "M6", "morning_gate_report.md")
    text = rep.read_text(encoding="utf-8")
    _validate_morning_gate_report_text(text)

    # Verify full Dev comparison metrics across morning_gate_report.md + any M6 eval summary artifact
    combined = [text]
    arts_dir = VSR_ROOT / "artifacts"
    for pat in ("*dev*comparison*", "*dev*eval*", "*eval*summary*", "*dev*table*", "*dev*metrics*"):
        for p in sorted(arts_dir.rglob(pat)):
            if p.is_file() and p.suffix.lower() in {".json", ".csv", ".md"}:
                p_txt = p.read_text(encoding="utf-8", errors="ignore")
                if p.suffix.lower() == ".json":
                    assert not scan_fold2_leakage_in_obj(json.loads(p_txt), str(p))
                combined.append(p_txt)
    _validate_dev_comparison_coverage("\n".join(combined).lower())


# ---------------------------------------------------------------------------
# Tier 2 — Boundary / Negative (6 tests)
# ---------------------------------------------------------------------------

@pytest.mark.tier2
def test_f11_t2_invalid_threshold_ordering_raises(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.vsr_policy", "M6")
    with pytest.raises(ValueError):
        mod.replay_vsr_policy([], {}, tau_exit=0.5, tau_recover=0.8, delta_rec=0.05)
    with pytest.raises(ValueError):
        mod.replay_vsr_policy([], {}, tau_exit=0.8, tau_recover=0.5, delta_rec=-0.01)


@pytest.mark.tier2
def test_f11_t2_regression_guard_strict_inequality_boundary(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.vsr_policy", "M6")
    rec_base = {
        "sample_id": "boundary_1",
        "app_group": "vivado_windows",
        "fold": 1,
        "target_bbox": [90, 90, 110, 110],
        "point_full": [0, 0],
        "points_sub": [[100, 100], [0, 0]],
        "point_rec": [0, 0],
    }
    logit_055 = math.log(0.55 / 0.45)
    scores_eq = {"boundary_1": {"full": -5.0, "sub1": 0.0, "sub2": -5.0, "rec": logit_055}}
    res_eq = mod.replay_vsr_policy([rec_base], scores_eq, tau_exit=0.95, tau_recover=0.70, delta_rec=0.05)
    acc_eq = res_eq.get("accuracy") if "accuracy" in res_eq else res_eq.get("final_accuracy")
    assert acc_eq == pytest.approx(1.0, abs=1e-6), "Equal boundary s_new == s_old + delta_rec must NOT replace s_old"

    scores_gt = {"boundary_1": {"full": -5.0, "sub1": 0.0, "sub2": -5.0, "rec": logit_055 + 0.01}}
    res_gt = mod.replay_vsr_policy([rec_base], scores_gt, tau_exit=0.95, tau_recover=0.70, delta_rec=0.05)
    acc_gt = res_gt.get("accuracy") if "accuracy" in res_gt else res_gt.get("final_accuracy")
    assert acc_gt == pytest.approx(0.0, abs=1e-6), "Strictly greater s_new > s_old + delta_rec must replace s_old"


@pytest.mark.tier2
def test_f11_t2_stats_degenerate_inputs_no_nan(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.evaluate", "M6")
    same = np.array([1, 0, 1, 1, 0], dtype=int)
    mc = mod.exact_mcnemar(same, same)
    p_key = next(k for k in mc if "p" in k.lower())
    assert mc[p_key] == pytest.approx(1.0, abs=1e-9)

    t_eq = mod.fit_temperature_scaling(np.zeros(20), np.array([0, 1] * 10))
    assert math.isfinite(t_eq) and t_eq > 0.0

    cal = mod.calibration_metrics(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 1, 0, 0]), n_bins=5)
    assert all(math.isfinite(v) for v in cal.values() if isinstance(v, (int, float)))


@pytest.mark.tier2
def test_f11_t2_app_clustered_bootstrap_reflects_cluster_correlation(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.evaluate", "M6")
    groups = sorted(list(FOLD_0_COUNTS.keys()) + list(FOLD_1_COUNTS.keys()))
    recs, ca, cb = [], [], []
    for idx, g in enumerate(groups):
        win = 1 if idx < 8 else 0
        for _ in range(40):
            recs.append({"app_group": g})
            ca.append(0)
            cb.append(win)
    ca_arr, cb_arr = np.array(ca), np.array(cb)
    bs1 = mod.app_clustered_bootstrap(recs, ca_arr, cb_arr, n_boot=1000, seed=42)
    bs2 = mod.app_clustered_bootstrap(recs, ca_arr, cb_arr, n_boot=1000, seed=42)
    assert bs1["ci_low"] == pytest.approx(bs2["ci_low"], abs=1e-9)
    assert bs1["ci_high"] == pytest.approx(bs2["ci_high"], abs=1e-9)
    assert (bs1["ci_high"] - bs1["ci_low"]) > 0.25


@pytest.mark.tier2
def test_f11_t2_evaluate_rejects_truncated_or_fold2_dev_records(
    request: pytest.FixtureRequest, synthetic_dev_records, tmp_path: Path
) -> None:
    mod = require_module(request, "src.evaluate", "M6")
    guard = next(
        (getattr(mod, n) for n in ("validate_dev_records", "assert_dev_pool_exact", "check_dev_records", "load_dev_records") if callable(getattr(mod, n, None))),
        None,
    )
    if guard is not None and guard.__name__ != "load_dev_records":
        with pytest.raises((ValueError, AssertionError)):
            guard(synthetic_dev_records[:-1])
        leaked = copy.deepcopy(synthetic_dev_records)
        leaked[-1]["app_group"] = "vscode_macos"
        leaked[-1]["sample_id"] = "VSCODE_MACOS_0"
        leaked[-1]["fold"] = 2
        with pytest.raises((ValueError, AssertionError)):
            guard(leaked)
        return

    # Otherwise test load_dev_records / evaluate CLI against a Fold-2-leaked JSONL in tmp_path
    leaked = copy.deepcopy(synthetic_dev_records)
    leaked[-1]["app_group"] = "vscode_macos"
    leaked[-1]["sample_id"] = "vscode_macos_0"
    leaked[-1]["fold"] = 2
    leaked_path = tmp_path / "leaked_dev.jsonl"
    leaked_path.write_text("\n".join(json.dumps(r) for r in leaked), encoding="utf-8")

    if guard is not None and guard.__name__ == "load_dev_records":
        res = guard(leaked_path)
        assert all(r["fold"] in (0, 1) and r["app_group"] not in FOLD_2_GROUPS for r in res)
        return

    help_txt = subprocess.run(
        [sys.executable, str(mod.__file__), "--help"], cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30
    ).stdout
    flag = next((f for f in ("--manifest", "--records", "--input") if f in help_txt), None)
    if flag is not None:
        proc = subprocess.run(
            [sys.executable, str(mod.__file__), flag, str(leaked_path), "--out-dir", str(tmp_path / "out")],
            cwd=str(VSR_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            # If evaluate filtered to Dev only, ensure zero Fold 2 in outputs
            for out_f in (tmp_path / "out").rglob("*.json"):
                assert not scan_fold2_leakage_in_obj(json.loads(out_f.read_text(encoding="utf-8")), out_f.name)
    else:
        # Must at least validate the synced M6 Dev eval summary / report has 1061 and zero Fold 2
        rep = require_artifact(request, VSR_ROOT / "artifacts" / "morning_gate_report.md", "M6")
        _validate_morning_gate_report_text(rep.read_text(encoding="utf-8"))


@pytest.mark.tier2
def test_f11_t2_separate_figures_and_gate1_gate2_mandatory(request: pytest.FixtureRequest) -> None:
    fig_dir = require_artifact(request, VSR_ROOT / "artifacts" / "figures", "M6")
    _validate_figure_set(fig_dir)

    rep = require_artifact(request, VSR_ROOT / "artifacts" / "morning_gate_report.md", "M6")
    text = rep.read_text(encoding="utf-8")
    _validate_morning_gate_report_text(text)
