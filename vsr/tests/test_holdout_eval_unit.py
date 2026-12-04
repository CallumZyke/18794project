"""Unit tests for Phase 2 single-shot Holdout evaluator (synthetic fixtures, zero Fold 2 leakage)."""

from __future__ import annotations

import math

from src.evaluate_holdout import (
    compute_holdout_calibration,
    mean_std,
    replay_holdout_b4,
    replay_holdout_vsr,
)


def _synth_records() -> list[dict]:
    return [
        {
            "sample_id": "app_a_0",
            "app_group": "app_a",
            "fold": 2,
            "split_role": "holdout",
            "target_bbox": [10, 10, 50, 50],
            "full_ok": True,
            "final_ok": True,
            "any_ok": True,
            "error_type": "both_correct",
        },
        {
            "sample_id": "app_a_1",
            "app_group": "app_a",
            "fold": 2,
            "split_role": "holdout",
            "target_bbox": [10, 10, 50, 50],
            "full_ok": False,
            "final_ok": True,
            "any_ok": True,
            "error_type": "rescued_by_mvp",
        },
        {
            "sample_id": "app_b_0",
            "app_group": "app_b",
            "fold": 2,
            "split_role": "holdout",
            "target_bbox": [10, 10, 50, 50],
            "full_ok": True,
            "final_ok": False,
            "any_ok": True,
            "error_type": "broken_by_mvp",
        },
    ]


def _synth_logits() -> dict[str, dict]:
    return {
        "app_a_0": {
            "sample_id": "app_a_0",
            "slots": {
                "full": {"point": [25, 25], "rounded_point": [25, 25], "in_bbox": True, "logit_margin": 3.0},
                "sub1": {"point": [25, 25], "rounded_point": [25, 25], "in_bbox": True, "logit_margin": 3.0},
                "sub2": {"point": [80, 80], "rounded_point": [80, 80], "in_bbox": False, "logit_margin": -2.0},
                "centroid": {"point": [25, 25], "rounded_point": [25, 25], "in_bbox": True, "logit_margin": 3.0},
            },
        },
        "app_a_1": {
            "sample_id": "app_a_1",
            "slots": {
                "full": {"point": [90, 90], "rounded_point": [90, 90], "in_bbox": False, "logit_margin": -1.5},
                "sub1": {"point": [30, 30], "rounded_point": [30, 30], "in_bbox": True, "logit_margin": 2.5},
                "sub2": {"point": [85, 85], "rounded_point": [85, 85], "in_bbox": False, "logit_margin": -1.0},
                "centroid": {"point": [30, 30], "rounded_point": [30, 30], "in_bbox": True, "logit_margin": 2.5},
            },
        },
        "app_b_0": {
            "sample_id": "app_b_0",
            "slots": {
                "full": {"point": [20, 20], "rounded_point": [20, 20], "in_bbox": True, "logit_margin": 2.2},
                "sub1": {"point": [80, 80], "rounded_point": [80, 80], "in_bbox": False, "logit_margin": -1.0},
                "sub2": {"point": [82, 82], "rounded_point": [82, 82], "in_bbox": False, "logit_margin": -1.2},
                "centroid": {"point": [81, 81], "rounded_point": [81, 81], "in_bbox": False, "logit_margin": -1.1},
            },
        },
    }


def test_replay_holdout_vsr_skip_and_verify() -> None:
    recs = _synth_records()
    logits = _synth_logits()
    res = replay_holdout_vsr(recs, logits, temperature=1.0, tau_exit=0.80, mode="verify_skip")
    assert res["n"] == 3
    assert res["correct_count"] == 3
    assert res["skip_count"] == 2
    assert math.isclose(res["early_exit_precision"], 1.0)
    assert res["rescued_killed_by_skip"] == 0
    assert res["type_a_fixed"] == 1
    assert math.isclose(res["calls_8b_mean"], (1 + 3 + 1) / 3.0)


def test_replay_holdout_b4_and_calibration() -> None:
    recs = _synth_records()
    logits = _synth_logits()
    b4 = {
        "app_a_0": {"mean_logprob": -0.10},
        "app_a_1": {"mean_logprob": -0.50},
        "app_b_0": {"mean_logprob": -0.15},
    }
    res_b4 = replay_holdout_b4(recs, b4, signal="mean_logprob", threshold=-0.20)
    assert res_b4["correct_count"] == 3
    assert res_b4["skip_count"] == 2
    cal = compute_holdout_calibration(recs, logits, temperature=1.0)
    assert math.isclose(cal["auroc"], 1.0)
    ms = mean_std([0.60, 0.62, 0.64])
    assert math.isclose(ms["mean"], 0.62)
    assert math.isclose(ms["std"], 0.02)
