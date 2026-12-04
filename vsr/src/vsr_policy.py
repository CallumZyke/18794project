"""Offline Verify-Skip-Recover (VSR) policy replay & confidence-gating simulator.

Pure CPU module (stdlib + NumPy only; no torch/transformers imports).
Supports both E2E synthetic dict schemas and real `all_candidates.jsonl` +
logit-cache `slots` schemas while enforcing strict anti-leakage and Gate-2 guards.
"""

from __future__ import annotations

import json
import math
import numbers
from pathlib import Path
from typing import Any, Iterable, Sequence

VSR_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"

VALID_MODES = frozenset({"verify", "verify_skip", "verify_skip_recover"})

_CACHED_HOLDOUT_GROUPS: frozenset[str] | None = None


def _get_holdout_groups(splits_path: Path | None = None) -> frozenset[str]:
    global _CACHED_HOLDOUT_GROUPS
    if splits_path is None and _CACHED_HOLDOUT_GROUPS is not None:
        return _CACHED_HOLDOUT_GROUPS
    path = splits_path or DEFAULT_SPLITS_PATH
    groups: set[str] = set()
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        for g in data.get("holdout_groups", []):
            groups.add(str(g).strip().lower())
        for g in data.get("folds", {}).get("2", []):
            groups.add(str(g).strip().lower())
    res = frozenset(groups)
    if splits_path is None:
        _CACHED_HOLDOUT_GROUPS = res
    return res


def assert_no_holdout_records(
    records: Sequence[dict[str, Any]],
    *,
    splits_path: Path | None = None,
) -> None:
    """Raise ValueError if any record belongs to the sealed holdout fold."""
    holdout_groups = _get_holdout_groups(splits_path)
    for idx, rec in enumerate(records):
        fold_val = rec.get("fold")
        if fold_val is not None:
            if (
                isinstance(fold_val, (int, float, numbers.Integral, numbers.Real))
                and not isinstance(fold_val, bool)
                and float(fold_val) == 2.0
                and int(fold_val) == 2
            ) or (
                isinstance(fold_val, str) and fold_val.strip().lower() in {"2", "2.0", "fold2", "fold_2", "fold-2", "holdout"}
            ):
                raise ValueError(f"Holdout fold=2 record forbidden in replay (index={idx}, sample_id={rec.get('sample_id')!r})")
        role_val = rec.get("split_role", rec.get("split"))
        if isinstance(role_val, str) and role_val.strip().lower() in {"holdout", "fold2", "fold_2", "fold-2"}:
            raise ValueError(f"Holdout split_role forbidden in replay (index={idx}, sample_id={rec.get('sample_id')!r})")
        grp = str(rec.get("app_group", "")).strip().lower().replace("-", "_")
        if grp and grp in holdout_groups:
            raise ValueError(f"Holdout app_group {grp!r} forbidden in replay (index={idx})")
        sid = str(rec.get("sample_id", "")).strip().lower().replace("-", "_")
        if sid and any(sid == hg or sid.startswith(f"{hg}_") for hg in holdout_groups):
            raise ValueError(f"Holdout sample_id {rec.get('sample_id')!r} forbidden in replay (index={idx})")


def is_point_in_bbox(point: Iterable[float], bbox: Iterable[float]) -> bool:
    """Inclusive pixel hit check `x1 <= x <= x2 and y1 <= y <= y2`."""
    px, py = (float(v) for v in point)
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return x1 <= px <= x2 and y1 <= py <= y2


def sigmoid_temp(logit: float, temperature: float = 1.0) -> float:
    """Numerically stable `sigmoid(logit / temperature)`."""
    z = max(-60.0, min(60.0, float(logit) / float(temperature)))
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _resolve_effective_mode(mode: str, gate2_decision: str | None) -> str:
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {sorted(VALID_MODES)}")
    if gate2_decision is None or mode != "verify_skip_recover":
        return mode
    dec = str(gate2_decision).strip().upper()
    if any(tok in dec for tok in ("FALLBACK", "FAIL", "REJECT", "STOP", "DISABLE", "VERIFY_SKIP")):
        if "PASS" not in dec and "RETAIN" not in dec:
            return "verify_skip"
    return mode


def _extract_candidate_points(
    rec: dict[str, Any],
    score_entry: dict[str, Any] | None,
) -> dict[str, tuple[float, float]]:
    """Extract available candidate coordinates from synthetic or manifest record."""
    points: dict[str, tuple[float, float]] = {}

    if "point_full" in rec and rec["point_full"] is not None:
        pt = rec["point_full"]
        points["full"] = (float(pt[0]), float(pt[1]))
    if "points_sub" in rec and rec["points_sub"]:
        subs = rec["points_sub"]
        if len(subs) >= 1 and subs[0] is not None:
            points["sub1"] = (float(subs[0][0]), float(subs[0][1]))
        if len(subs) >= 2 and subs[1] is not None:
            points["sub2"] = (float(subs[1][0]), float(subs[1][1]))
    if "point_centroid" in rec and rec["point_centroid"] is not None:
        pt = rec["point_centroid"]
        points["centroid"] = (float(pt[0]), float(pt[1]))
    if "point_rec" in rec and rec["point_rec"] is not None:
        pt = rec["point_rec"]
        points["rec"] = (float(pt[0]), float(pt[1]))

    if "candidates_raw" in rec and isinstance(rec["candidates_raw"], list):
        stage_map = {
            "full_image": "full",
            "subimage_1": "sub1",
            "subimage_2": "sub2",
        }
        for cand in rec["candidates_raw"]:
            slot = stage_map.get(str(cand.get("stage", "")))
            if slot and slot not in points and cand.get("point") is not None:
                pt = cand["point"]
                points[slot] = (float(pt[0]), float(pt[1]))

    if "centroid" not in points and isinstance(rec.get("mvp_centroid_candidate"), dict):
        cpt = rec["mvp_centroid_candidate"].get("point")
        if cpt is not None:
            points["centroid"] = (float(cpt[0]), float(cpt[1]))

    # Fall back to slot points inside score_entry if not already extracted
    if score_entry is not None:
        slots = score_entry.get("slots", score_entry)
        if isinstance(slots, dict):
            for slot_name in ("full", "sub1", "sub2", "centroid", "rec"):
                if slot_name not in points and isinstance(slots.get(slot_name), dict):
                    spt = slots[slot_name].get("point")
                    if spt is not None:
                        points[slot_name] = (float(spt[0]), float(spt[1]))

    return points


def _extract_slot_logit(score_entry: dict[str, Any], slot_name: str) -> float | None:
    slots = score_entry.get("slots", score_entry) if isinstance(score_entry, dict) else None
    if not isinstance(slots, dict) or slot_name not in slots:
        return None
    val = slots[slot_name]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite logit in slot {slot_name!r}: {val}")
        return fval
    if isinstance(val, dict):
        if "logit_margin" in val and val["logit_margin"] is not None:
            fval = float(val["logit_margin"])
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite logit_margin in slot {slot_name!r}: {fval}")
            return fval
        if "margin_all" in val and val["margin_all"] is not None:
            fval = float(val["margin_all"])
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite margin_all in slot {slot_name!r}: {fval}")
            return fval
        if "calibrated_prob" in val and val["calibrated_prob"] is not None:
            p = min(1.0 - 1e-12, max(1e-12, float(val["calibrated_prob"])))
            return math.log(p / (1.0 - p))
    return None


def _is_slot_correct(
    rec: dict[str, Any],
    points: dict[str, tuple[float, float]],
    score_entry: dict[str, Any],
    slot_name: str,
) -> bool:
    if "target_bbox" in rec and rec["target_bbox"] is not None and slot_name in points:
        return is_point_in_bbox(points[slot_name], rec["target_bbox"])
    slots = score_entry.get("slots", score_entry)
    if isinstance(slots, dict) and isinstance(slots.get(slot_name), dict) and "in_bbox" in slots[slot_name]:
        return bool(slots[slot_name]["in_bbox"])
    if slot_name == "full" and "full_ok" in rec:
        return bool(rec["full_ok"])
    raise ValueError(f"Cannot determine ground-truth hit for slot {slot_name!r} in sample {rec.get('sample_id')!r}")


def _is_rescued_by_mvp(rec: dict[str, Any]) -> bool:
    if rec.get("error_type") == "rescued_by_mvp":
        return True
    if "full_ok" in rec and "final_ok" in rec:
        return (not bool(rec["full_ok"])) and bool(rec["final_ok"])
    return False


def replay_vsr_policy(
    records: Sequence[dict[str, Any]],
    critic_scores: dict[str, dict[str, Any]],
    tau_exit: float = 0.75,
    tau_recover: float = 0.70,
    delta_rec: float = 0.05,
    mode: str = "verify_skip_recover",
    temperature: float = 1.0,
    gate2_decision: str | None = None,
    use_centroid: bool = False,
) -> dict[str, Any]:
    """Deterministically replay VSR policy over cached candidates and critic logits."""
    temp_f = float(temperature)
    if not math.isfinite(temp_f) or temp_f <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    tau_e = float(tau_exit)
    tau_r = float(tau_recover)
    d_rec = float(delta_rec)
    if not (math.isfinite(tau_e) and math.isfinite(tau_r) and math.isfinite(d_rec)):
        raise ValueError("Thresholds tau_exit, tau_recover, delta_rec must be finite")
    if tau_r < 0.0 or tau_e > 1.0 or tau_e < tau_r:
        raise ValueError(
            f"Invalid threshold ordering: require 0.0 <= tau_recover <= tau_exit <= 1.0, "
            f"got tau_recover={tau_r}, tau_exit={tau_e}"
        )
    if d_rec < 0.0:
        raise ValueError(f"delta_rec must be >= 0.0, got {d_rec}")

    effective_mode = _resolve_effective_mode(mode, gate2_decision)
    assert_no_holdout_records(records)

    n_total = len(records)
    if n_total == 0:
        return {
            "accuracy": 0.0,
            "final_accuracy": 0.0,
            "n_total": 0,
            "n_correct": 0,
            "correct_vec": [],
            "branch_counts": {"skip": 0, "verify": 0, "recover": 0},
            "recover_attempted_count": 0,
            "recover_accepted_count": 0,
            "skip_rate": 0.0,
            "coverage": 0.0,
            "early_exit_precision": 1.0,
            "early_exit_correct": 0,
            "early_exit_total": 0,
            "rescued_by_mvp_total": 0,
            "false_exit_count_rescued": 0,
            "false_exit_rate_rescued": 0.0,
            "mean_calls_8b": 0.0,
            "mean_calls_2b": 0.0,
            "requested_mode": mode,
            "effective_mode": effective_mode,
            "tau_exit": tau_e,
            "tau_recover": tau_r,
            "delta_rec": d_rec,
            "temperature": temp_f,
            "use_centroid": bool(use_centroid),
            "per_sample": [],
        }

    correct_vec: list[int] = []
    branch_counts = {"skip": 0, "verify": 0, "recover": 0}
    recover_attempted = 0
    recover_accepted = 0
    early_exit_correct = 0
    early_exit_total = 0
    rescued_total = 0
    false_exit_rescued = 0
    total_calls_8b = 0
    total_calls_2b = 0
    per_sample: list[dict[str, Any]] = []

    for rec in records:
        sid = str(rec["sample_id"])
        if sid not in critic_scores:
            raise KeyError(f"Missing critic_scores entry for sample_id={sid!r}")
        score_entry = critic_scores[sid]
        points = _extract_candidate_points(rec, score_entry)

        z_full = _extract_slot_logit(score_entry, "full")
        if z_full is None:
            raise ValueError(f"Missing 'full' critic logit for sample_id={sid!r}")
        s_full = sigmoid_temp(z_full, temp_f)

        is_rescued = _is_rescued_by_mvp(rec)
        if is_rescued:
            rescued_total += 1

        # Branch 1: Skip (early exit after 1x 8B + 1x 2B)
        if effective_mode in {"verify_skip", "verify_skip_recover"} and s_full >= tau_e:
            selected_slot = "full"
            correct = _is_slot_correct(rec, points, score_entry, "full")
            branch = "skip"
            calls_8b = 1
            calls_2b = 1
            s_chosen = s_full
            branch_counts["skip"] += 1
            early_exit_total += 1
            if correct:
                early_exit_correct += 1
            elif is_rescued:
                false_exit_rescued += 1
        else:
            # Branch 2: Verify (+2x 8B crops)
            pool_slots: list[str] = ["full"]
            for cand_slot in ("sub1", "sub2"):
                if _extract_slot_logit(score_entry, cand_slot) is not None and cand_slot in points:
                    pool_slots.append(cand_slot)
            if use_centroid and _extract_slot_logit(score_entry, "centroid") is not None and "centroid" in points:
                pool_slots.append("centroid")

            slot_probs: dict[str, float] = {}
            for sl in pool_slots:
                z_sl = _extract_slot_logit(score_entry, sl)
                assert z_sl is not None
                slot_probs[sl] = sigmoid_temp(z_sl, temp_f)

            best_slot = max(pool_slots, key=lambda sl: slot_probs[sl])
            s_old = slot_probs[best_slot]
            calls_8b = 1 + sum(1 for sname in ("sub1", "sub2") if sname in points)

            seen_pts = {
                (round(points[sl][0]), round(points[sl][1]))
                for sl in pool_slots
                if sl in points
            }
            calls_2b = max(1, len(seen_pts))

            # Branch 3: Conditional Recover (+1x 8B crop)
            z_rec = _extract_slot_logit(score_entry, "rec")
            if (
                effective_mode == "verify_skip_recover"
                and s_old < tau_r
                and z_rec is not None
                and "rec" in points
            ):
                recover_attempted += 1
                calls_8b += 1
                rec_pt_round = (round(points["rec"][0]), round(points["rec"][1]))
                if rec_pt_round not in seen_pts:
                    calls_2b += 1
                s_new = sigmoid_temp(z_rec, temp_f)
                # Strict anti-regression guard: s_new > s_old + delta_rec
                if s_new > s_old + d_rec:
                    selected_slot = "rec"
                    s_chosen = s_new
                    branch = "recover"
                    recover_accepted += 1
                    branch_counts["recover"] += 1
                else:
                    selected_slot = best_slot
                    s_chosen = s_old
                    branch = "verify"
                    branch_counts["verify"] += 1
            else:
                selected_slot = best_slot
                s_chosen = s_old
                branch = "verify"
                branch_counts["verify"] += 1

            correct = _is_slot_correct(rec, points, score_entry, selected_slot)

        c_int = int(bool(correct))
        correct_vec.append(c_int)
        total_calls_8b += calls_8b
        total_calls_2b += calls_2b
        per_sample.append(
            {
                "sample_id": sid,
                "branch": branch,
                "selected_slot": selected_slot,
                "correct": c_int,
                "calls_8b": calls_8b,
                "calls_2b": calls_2b,
                "s_full": s_full,
                "s_chosen": s_chosen,
            }
        )

    n_correct = sum(correct_vec)
    acc = float(n_correct / n_total)
    skip_rate = float(branch_counts["skip"] / n_total)
    ee_prec = float(early_exit_correct / early_exit_total) if early_exit_total > 0 else 1.0
    fe_rate = float(false_exit_rescued / rescued_total) if rescued_total > 0 else 0.0

    return {
        "accuracy": acc,
        "final_accuracy": acc,
        "n_total": n_total,
        "n_correct": n_correct,
        "correct_vec": correct_vec,
        "branch_counts": branch_counts,
        "recover_attempted_count": recover_attempted,
        "recover_accepted_count": recover_accepted,
        "skip_rate": skip_rate,
        "coverage": skip_rate,
        "early_exit_precision": ee_prec,
        "early_exit_correct": early_exit_correct,
        "early_exit_total": early_exit_total,
        "rescued_by_mvp_total": rescued_total,
        "false_exit_count_rescued": false_exit_rescued,
        "false_exit_rate_rescued": fe_rate,
        "mean_calls_8b": float(total_calls_8b / n_total),
        "mean_calls_2b": float(total_calls_2b / n_total),
        "requested_mode": mode,
        "effective_mode": effective_mode,
        "tau_exit": tau_e,
        "tau_recover": tau_r,
        "delta_rec": d_rec,
        "temperature": temp_f,
        "use_centroid": bool(use_centroid),
        "per_sample": per_sample,
    }


def replay_b4_confidence_gating(
    records: Sequence[dict[str, Any]],
    b4_confidence: dict[str, dict[str, Any]] | Sequence[dict[str, Any]],
    *,
    signal: str = "mean_logprob",
    threshold: float = -0.30,
    fallback: str = "b1",
) -> dict[str, Any]:
    """Replay B4 grounder intrinsic confidence gating (falling back to B1 MVP or B0)."""
    assert_no_holdout_records(records)
    if isinstance(b4_confidence, dict):
        b4_by_id = b4_confidence
    else:
        b4_by_id = {str(r["sample_id"]): r for r in b4_confidence}

    if fallback not in {"b1", "b0"}:
        raise ValueError(f"Unsupported fallback {fallback!r}; expected 'b1' or 'b0'")

    n_total = len(records)
    if n_total == 0:
        return {
            "accuracy": 0.0,
            "final_accuracy": 0.0,
            "n_total": 0,
            "n_correct": 0,
            "correct_vec": [],
            "branch_counts": {"skip": 0, "verify": 0, "recover": 0},
            "skip_rate": 0.0,
            "coverage": 0.0,
            "early_exit_precision": 1.0,
            "false_exit_count_rescued": 0,
            "false_exit_rate_rescued": 0.0,
            "mean_calls_8b": 0.0,
            "mean_calls_2b": 0.0,
            "signal": signal,
            "threshold": float(threshold),
        }

    def _get_signal_value(row: dict[str, Any], sig: str) -> float:
        if sig == "neg_attn_spread":
            return -float(row["attn_spread"])
        if sig == "neg_mean_pair_l2":
            return -float(row["mean_pair_l2"])
        if sig == "neg_min_pair_l2":
            return -float(row["min_pair_l2"])
        if sig == "neg_entropy" and "neg_entropy" not in row and "attn_entropy" in row:
            return -float(row["attn_entropy"])
        return float(row[sig])

    post_crop_signals = {"neg_mean_pair_l2", "neg_min_pair_l2", "mean_pair_l2", "min_pair_l2"}
    is_post_crop = signal in post_crop_signals

    correct_vec: list[int] = []
    branch_counts = {"skip": 0, "verify": 0, "recover": 0}
    early_exit_correct = 0
    early_exit_total = 0
    rescued_total = 0
    false_exit_rescued = 0
    total_calls_8b = 0

    for rec in records:
        sid = str(rec["sample_id"])
        row = b4_by_id[sid]
        val = _get_signal_value(row, signal)
        is_rescued = _is_rescued_by_mvp(rec)
        if is_rescued:
            rescued_total += 1

        full_hit = bool(rec["full_ok"])
        final_hit = bool(rec["final_ok"]) if fallback == "b1" else full_hit

        if val >= float(threshold):
            branch_counts["skip"] += 1
            early_exit_total += 1
            hit = full_hit
            if hit:
                early_exit_correct += 1
            elif is_rescued:
                false_exit_rescued += 1
            calls_8b = 3 if is_post_crop else 1
        else:
            branch_counts["verify"] += 1
            hit = final_hit
            calls_8b = 3 if fallback == "b1" else 1

        correct_vec.append(int(hit))
        total_calls_8b += calls_8b

    n_correct = sum(correct_vec)
    acc = float(n_correct / n_total)
    skip_rate = float(branch_counts["skip"] / n_total)
    ee_prec = float(early_exit_correct / early_exit_total) if early_exit_total > 0 else 1.0
    fe_rate = float(false_exit_rescued / rescued_total) if rescued_total > 0 else 0.0

    return {
        "accuracy": acc,
        "final_accuracy": acc,
        "n_total": n_total,
        "n_correct": n_correct,
        "correct_vec": correct_vec,
        "branch_counts": branch_counts,
        "skip_rate": skip_rate,
        "coverage": skip_rate,
        "early_exit_precision": ee_prec,
        "early_exit_correct": early_exit_correct,
        "early_exit_total": early_exit_total,
        "rescued_by_mvp_total": rescued_total,
        "false_exit_count_rescued": false_exit_rescued,
        "false_exit_rate_rescued": fe_rate,
        "mean_calls_8b": float(total_calls_8b / n_total),
        "mean_calls_2b": 0.0,
        "signal": signal,
        "threshold": float(threshold),
    }


def compute_risk_coverage_curve(
    records: Sequence[dict[str, Any]],
    critic_scores: dict[str, dict[str, Any]],
    thresholds: Sequence[float] | None = None,
    *,
    temperature: float = 1.0,
    mode: str = "verify_skip",
    tau_recover: float = 0.0,
    delta_rec: float = 0.05,
    use_centroid: bool = False,
) -> list[dict[str, Any]]:
    """Sweep `tau_exit` thresholds and record coverage, precision, false-exit, accuracy, and 8B calls."""
    if thresholds is None:
        thresholds = [round(0.30 + 0.025 * i, 4) for i in range(29)]  # 0.30 .. 1.00
    curve: list[dict[str, Any]] = []
    for tau in thresholds:
        tau_f = float(tau)
        tau_r = min(float(tau_recover), tau_f)
        res = replay_vsr_policy(
            records,
            critic_scores,
            tau_exit=tau_f,
            tau_recover=tau_r,
            delta_rec=delta_rec,
            mode=mode,
            temperature=temperature,
            use_centroid=use_centroid,
        )
        curve.append(
            {
                "tau_exit": tau_f,
                "coverage": res["coverage"],
                "skip_rate": res["skip_rate"],
                "early_exit_total": res["early_exit_total"],
                "early_exit_correct": res["early_exit_correct"],
                "early_exit_precision": res["early_exit_precision"],
                "false_exit_count_rescued": res["false_exit_count_rescued"],
                "false_exit_rate_rescued": res["false_exit_rate_rescued"],
                "accuracy": res["accuracy"],
                "n_correct": res["n_correct"],
                "mean_calls_8b": res["mean_calls_8b"],
                "mean_calls_2b": res["mean_calls_2b"],
            }
        )
    return curve


def select_operating_point_at_precision(
    curve: Sequence[dict[str, Any]],
    min_precision: float = 0.95,
    min_exits: int = 1,
) -> dict[str, Any] | None:
    """Return highest-coverage curve point achieving `early_exit_precision >= min_precision`."""
    candidates = [
        pt
        for pt in curve
        if pt.get("early_exit_total", 0) >= min_exits and float(pt.get("early_exit_precision", 0.0)) >= min_precision
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda pt: (float(pt["coverage"]), float(pt["accuracy"]), -float(pt["tau_exit"])))
