"""CPU offline unit tests for `src.vsr_policy` and `src.evaluate` (zero GPU / network)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binomtest

from src.evaluate import (
    _compute_visual_tokens,
    app_clustered_bootstrap,
    calibration_metrics,
    exact_mcnemar,
    fit_temperature_scaling,
    validate_dev_records,
)
from src.vsr_policy import (
    assert_no_holdout_records,
    compute_risk_coverage_curve,
    replay_b4_confidence_gating,
    replay_vsr_policy,
    select_operating_point_at_precision,
)

VSR_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"


def _load_splits() -> dict:
    return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))


def _make_1061_dev_records() -> list[dict]:
    splits = _load_splits()
    f0_groups = splits["folds"]["0"]
    f1_groups = splits["folds"]["1"]
    recs: list[dict] = []
    # Distribute 555 across 8 Fold 0 groups and 506 across 8 Fold 1 groups
    f0_counts = [70, 70, 70, 70, 70, 70, 70, 65]  # sum = 555
    f1_counts = [64, 64, 64, 64, 64, 62, 62, 62]  # sum = 506
    for grp, cnt in zip(f0_groups, f0_counts):
        for i in range(cnt):
            recs.append({"sample_id": f"{grp}_{i}", "app_group": grp, "fold": 0, "split_role": "dev"})
    for grp, cnt in zip(f1_groups, f1_counts):
        for i in range(cnt):
            recs.append({"sample_id": f"{grp}_{i}", "app_group": grp, "fold": 1, "split_role": "dev"})
    return recs


def test_replay_vsr_policy_three_branches_and_modes() -> None:
    records = [
        {
            "sample_id": "s_skip",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [100, 100],
            "points_sub": [[0, 0], [0, 0]],
            "point_rec": [0, 0],
            "error_type": "both_correct",
        },
        {
            "sample_id": "s_verify",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [190, 190, 210, 210],
            "point_full": [0, 0],
            "points_sub": [[200, 200], [0, 0]],
            "point_rec": [0, 0],
            "error_type": "rescued_by_mvp",
            "full_ok": False,
            "final_ok": True,
        },
        {
            "sample_id": "s_recover",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [290, 290, 310, 310],
            "point_full": [0, 0],
            "points_sub": [[10, 10], [20, 20]],
            "point_rec": [300, 300],
            "error_type": "both_wrong",
        },
    ]
    scores = {
        "s_skip": {"full": 3.0, "sub1": -1.0, "sub2": -1.0, "rec": -1.0},
        "s_verify": {"full": -1.0, "sub1": 1.5, "sub2": -0.5, "rec": -1.0},
        "s_recover": {"full": -2.0, "sub1": -1.5, "sub2": -1.8, "rec": 2.0},
    }

    res_full = replay_vsr_policy(
        records, scores, tau_exit=0.90, tau_recover=0.50, delta_rec=0.05, mode="verify_skip_recover", temperature=1.0
    )
    assert res_full["accuracy"] == pytest.approx(1.0)
    assert res_full["final_accuracy"] == pytest.approx(1.0)
    assert res_full["branch_counts"] == {"skip": 1, "verify": 1, "recover": 1}
    assert res_full["mean_calls_8b"] == pytest.approx((1 + 3 + 4) / 3.0)
    assert res_full["early_exit_precision"] == pytest.approx(1.0)
    assert res_full["false_exit_rate_rescued"] == pytest.approx(0.0)

    # Gate-2 fallback overrides verify_skip_recover -> verify_skip
    res_g2 = replay_vsr_policy(
        records,
        scores,
        tau_exit=0.90,
        tau_recover=0.50,
        delta_rec=0.05,
        mode="verify_skip_recover",
        temperature=1.0,
        gate2_decision="FALLBACK_VERIFY_SKIP",
    )
    assert res_g2["effective_mode"] == "verify_skip"
    assert res_g2["branch_counts"] == {"skip": 1, "verify": 2, "recover": 0}
    assert res_g2["accuracy"] == pytest.approx(2.0 / 3.0)

    # Verify-only mode never early-exits
    res_v = replay_vsr_policy(
        records, scores, tau_exit=0.90, tau_recover=0.50, delta_rec=0.05, mode="verify", temperature=1.0
    )
    assert res_v["branch_counts"] == {"skip": 0, "verify": 3, "recover": 0}
    assert res_v["mean_calls_8b"] == pytest.approx(3.0)


def test_replay_vsr_policy_strict_regression_guard_and_validation() -> None:
    rec = [
        {
            "sample_id": "b1",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [0, 0],
            "points_sub": [[100, 100], [0, 0]],
            "point_rec": [0, 0],
        }
    ]
    logit_055 = math.log(0.55 / 0.45)
    # s_old = 0.50, s_new = 0.55 == s_old + 0.05 -> must NOT replace
    res_eq = replay_vsr_policy(
        rec,
        {"b1": {"full": -4.0, "sub1": 0.0, "sub2": -4.0, "rec": logit_055}},
        tau_exit=0.95,
        tau_recover=0.70,
        delta_rec=0.05,
        mode="verify_skip_recover",
    )
    assert res_eq["accuracy"] == pytest.approx(1.0)
    assert res_eq["branch_counts"]["recover"] == 0

    # Strictly greater -> replaces
    res_gt = replay_vsr_policy(
        rec,
        {"b1": {"full": -4.0, "sub1": 0.0, "sub2": -4.0, "rec": logit_055 + 0.02}},
        tau_exit=0.95,
        tau_recover=0.70,
        delta_rec=0.05,
        mode="verify_skip_recover",
    )
    assert res_gt["accuracy"] == pytest.approx(0.0)
    assert res_gt["branch_counts"]["recover"] == 1

    # Parameter validation
    for bad_kw in (
        {"temperature": 0.0},
        {"temperature": -1.5},
        {"temperature": float("nan")},
        {"tau_exit": 0.4, "tau_recover": 0.6},
        {"tau_exit": 1.1, "tau_recover": 0.5},
        {"tau_exit": 0.8, "tau_recover": -0.1},
        {"delta_rec": -0.01},
        {"mode": "invalid_mode"},
    ):
        with pytest.raises(ValueError):
            replay_vsr_policy([], {}, **bad_kw)

    # Empty records succeeds
    empty_res = replay_vsr_policy([], {}, tau_exit=0.8, tau_recover=0.5)
    assert empty_res["n_total"] == 0 and empty_res["accuracy"] == 0.0


def test_replay_vsr_policy_real_jsonl_schema_centroid_and_holdout_guard() -> None:
    splits = _load_splits()
    holdout_grp = splits["holdout_groups"][0]

    with pytest.raises(ValueError):
        replay_vsr_policy([{"sample_id": "x", "app_group": holdout_grp, "fold": 2}], {})

    # NumPy scalar holdout fold=2 (np.int64 / np.float64) must also be rejected even with dev app_group
    for np_fold in (np.int64(2), np.float64(2.0)):
        np_rec = [{"sample_id": "x_0", "app_group": "vivado_windows", "fold": np_fold}]
        with pytest.raises(ValueError):
            assert_no_holdout_records(np_rec)
        with pytest.raises(ValueError):
            replay_vsr_policy(np_rec, {})
    # NaN fold must not crash int() conversion
    assert_no_holdout_records([{"sample_id": "x_0", "app_group": "vivado_windows", "fold": float("nan")}])

    # Real manifest + slots schema + inclusive boundary + use_centroid
    rec = [
        {
            "sample_id": "vivado_windows_test",
            "app_group": "vivado_windows",
            "fold": 0,
            "split_role": "dev",
            "target_bbox": [100, 100, 110, 110],
            "candidates_raw": [
                {"stage": "full_image", "point": [10, 10], "in_bbox": False},
                {"stage": "subimage_1", "point": [20, 20], "in_bbox": False},
                {"stage": "subimage_2", "point": [30, 30], "in_bbox": False},
            ],
            "mvp_centroid_candidate": {"point": [100.0, 110.0], "in_bbox": True},
        }
    ]
    slots_score = {
        "vivado_windows_test": {
            "slots": {
                "full": {"point": [10.0, 10.0], "logit_margin": -2.0},
                "sub1": {"point": [20.0, 20.0], "logit_margin": -1.0},
                "sub2": {"point": [30.0, 30.0], "logit_margin": -1.5},
                "centroid": {"point": [100.0, 110.0], "logit_margin": 2.5},
            }
        }
    }
    res_raw = replay_vsr_policy(rec, slots_score, tau_exit=0.9, tau_recover=0.5, mode="verify_skip", use_centroid=False)
    res_aug = replay_vsr_policy(rec, slots_score, tau_exit=0.9, tau_recover=0.5, mode="verify_skip", use_centroid=True)
    assert res_raw["accuracy"] == pytest.approx(0.0)
    assert res_aug["accuracy"] == pytest.approx(1.0)


def test_b4_gating_and_risk_coverage_curve() -> None:
    recs = [
        {"sample_id": "a", "app_group": "vivado_windows", "fold": 1, "full_ok": True, "final_ok": True, "error_type": "both_correct", "target_bbox": [0, 0, 10, 10], "point_full": [5, 5], "points_sub": [[5, 5], [5, 5]]},
        {"sample_id": "b", "app_group": "vivado_windows", "fold": 1, "full_ok": False, "final_ok": True, "error_type": "rescued_by_mvp", "target_bbox": [0, 0, 10, 10], "point_full": [50, 50], "points_sub": [[5, 5], [5, 5]]},
    ]
    b4 = {
        "a": {"mean_logprob": -0.1, "neg_entropy": -3.0, "mean_pair_l2": 1.0},
        "b": {"mean_logprob": -0.8, "neg_entropy": -6.0, "mean_pair_l2": 20.0},
    }
    res_lp = replay_b4_confidence_gating(recs, b4, signal="mean_logprob", threshold=-0.3)
    assert res_lp["accuracy"] == pytest.approx(1.0)
    assert res_lp["skip_rate"] == pytest.approx(0.5)
    assert res_lp["mean_calls_8b"] == pytest.approx(2.0)

    # Post-crop signal cannot skip crops (3x 8B always)
    res_l2 = replay_b4_confidence_gating(recs, b4, signal="neg_mean_pair_l2", threshold=-5.0)
    assert res_l2["mean_calls_8b"] == pytest.approx(3.0)

    scores = {
        "a": {"full": 3.0, "sub1": 2.0, "sub2": 2.0},
        "b": {"full": -2.0, "sub1": 2.0, "sub2": 2.0},
    }
    curve = compute_risk_coverage_curve(recs, scores, [0.5, 0.9], temperature=1.0)
    assert len(curve) == 2
    op = select_operating_point_at_precision(curve, min_precision=0.95)
    assert op is not None and op["early_exit_precision"] >= 0.95


def test_evaluate_stats_and_dev_record_guards() -> None:
    rng = np.random.default_rng(19)
    y = rng.integers(0, 2, size=300)
    logits = np.where(y == 1, 2.5, -2.5) + rng.normal(0.0, 1.0, size=300)
    t_opt = fit_temperature_scaling(logits, y)
    assert isinstance(t_opt, float) and math.isfinite(t_opt) and t_opt > 0.0

    # McNemar exact + sole 'p' key + zero discordant
    a = np.array([1, 1, 0, 0, 1, 0])
    b = np.array([1, 0, 1, 1, 1, 0])
    mc = exact_mcnemar(a, b)
    p_keys = [k for k in mc if "p" in k.lower()]
    assert p_keys == ["p_value"]
    assert mc["p_value"] == pytest.approx(binomtest(1, 3, 0.5).pvalue)
    assert exact_mcnemar(a, a)["p_value"] == pytest.approx(1.0)

    # Clustered bootstrap determinism & clustering
    dev_recs = _make_1061_dev_records()
    validate_dev_records(dev_recs)
    with pytest.raises(ValueError):
        validate_dev_records(dev_recs[:-1])

    splits = _load_splits()
    leaked = [dict(r) for r in dev_recs]
    leaked[-1]["app_group"] = splits["holdout_groups"][0]
    leaked[-1]["fold"] = 2
    leaked[-1]["split_role"] = "holdout"
    with pytest.raises(ValueError):
        validate_dev_records(leaked)

    ca = np.zeros(len(dev_recs), dtype=int)
    cb = np.array([1 if r["fold"] == 0 else 0 for r in dev_recs], dtype=int)
    bs1 = app_clustered_bootstrap(dev_recs, ca, cb, n_boot=300, seed=42)
    bs2 = app_clustered_bootstrap(dev_recs, ca, cb, n_boot=300, seed=42)
    assert bs1["ci_low"] == pytest.approx(bs2["ci_low"])
    assert bs1["n_clusters"] == 16 and (bs1["ci_high"] - bs1["ci_low"]) > 0.25

    # Degenerate calibration metrics (all identical / perfect) produce no NaNs
    for probs, labels in (
        (np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 1, 0, 0])),
        (np.array([0.5, 0.5, 0.5]), np.array([1, 1, 1])),
    ):
        cal = calibration_metrics(probs, labels, n_bins=5)
        assert all(math.isfinite(v) for v in cal.values() if isinstance(v, (int, float)))
        assert 0.0 <= cal["auroc"] <= 1.0
        assert 0.0 <= cal["ece"] <= 1.0

    # Visual token accounting: crop500 vs native_full (smart_resize) vs dual_view (28 & 32)
    tok_recs = [{"sample_id": "s1", "img_size": [1920, 1080]}]
    tok_b4 = {"s1": {"resized_size": [1920, 1088]}}
    tok_env = {"throughput": {"8b_crop": {"mean_visual_tokens": 3680.0}}}
    calls = [(3, 2)]
    t_crop = _compute_visual_tokens(calls, tok_recs, tok_b4, tok_env)
    t_full = _compute_visual_tokens(calls, tok_recs, tok_b4, tok_env, is_native_full_2b=True)
    t_dual28 = _compute_visual_tokens(calls, tok_recs, tok_b4, tok_env, is_dual_view_2b=True, dual_view_factor=28)
    t_dual32 = _compute_visual_tokens(calls, tok_recs, tok_b4, tok_env, is_dual_view_2b=True, dual_view_factor=32)
    assert t_crop["mean_tokens_2b_analytical"] == pytest.approx(2 * 324.0)
    # 1920x1080 smart_resize(factor=28, max_pixels=2116800) -> 1092x1932 -> 39*69 = 2691 per call
    assert t_full["mean_tokens_2b_analytical"] == pytest.approx(2 * 2691.0)
    assert t_dual28["mean_tokens_2b_analytical"] == pytest.approx(2 * 623.0)
    assert t_dual32["mean_tokens_2b_analytical"] == pytest.approx(2 * 476.0)
