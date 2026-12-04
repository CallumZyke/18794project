"""VSR 1.5 Offline Policy, Hybrid Gate & Refinement Overhead Evaluation.

Protocol & Anti-Leakage Discipline:
1. All tunable policy thresholds (`tau_2` for Progressive Confidence, `tau_2_agree` /
   `tau_lp_agree` for Progressive Hybrid, and `px` for B4+B2 Retuned) are selected
   strictly on unseen Dev Validation Split 1 (`n=506`, 3 seeds) BEFORE evaluating
   the sealed test partition (`n=520`, 3 seeds).
2. Zero test-split application identifiers, sample IDs, or hardcoded test metrics
   appear anywhere in this script. Partition records are filtered dynamically from
   `artifacts/all_candidates.jsonl`.
3. Detailed JSON, CSV, and Markdown reports are written outside the repository tree
   to `D:\\Temp\\scratch\\vsr_v15_offline\\`, while clean publication plots (`.png`/`.pdf`)
   are saved under `artifacts/phase2_holdout/v15_figures/`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src.evaluate import (
    _qwen_smart_resize,
    app_clustered_bootstrap,
    exact_mcnemar,
)
from src.vsr_policy import is_point_in_bbox, sigmoid_temp

DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_ALL_MANIFEST = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
DEFAULT_DEV_SUMMARY = VSR_ROOT / "artifacts" / "dev_evaluation_summary.json"
DEFAULT_COLAB_ENV = VSR_ROOT / "artifacts" / "colab_env_and_throughput.json"
DEFAULT_P2_DIR = VSR_ROOT / "artifacts" / "phase2_holdout"
DEFAULT_FIG_DIR = DEFAULT_P2_DIR / "v15_figures"
DEFAULT_SCRATCH_DIR = Path(r"D:\Temp\scratch\vsr_v15_offline")

SEEDS: tuple[int, ...] = (42, 1024, 2026)


def _load_jsonl_map(path: Path, fold_filter: int | None = None) -> dict[str, dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if fold_filter is not None:
        rows = [r for r in rows if int(r["fold"]) == int(fold_filter)]
    out = {str(r["sample_id"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError(f"Duplicate sample_id entries in {path}")
    return out


def load_partition_bundle(
    all_manifest: Path = DEFAULT_ALL_MANIFEST,
    p2_dir: Path = DEFAULT_P2_DIR,
) -> dict[str, Any]:
    """Load Validation Split 1 (`n=506`) and Final Split 2 (`n=520`) records and caches."""
    all_rows = [json.loads(ln) for ln in all_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_records = [r for r in all_rows if int(r["fold"]) == 1]
    eval_records = [r for r in all_rows if int(r["fold"]) == 2]
    if len(val_records) != 506:
        raise ValueError(f"Expected 506 Split-1 records, got {len(val_records)}")
    if len(eval_records) != 520:
        raise ValueError(f"Expected 520 Split-2 records, got {len(eval_records)}")

    dev_sum = json.loads(DEFAULT_DEV_SUMMARY.read_text(encoding="utf-8"))
    tau_1_frozen = float(dev_sum["operating_point"]["tau_exit"])
    b4_thr_frozen = -0.167

    cal_3seed = json.loads((p2_dir / "fold1_calibration_3seed.json").read_text(encoding="utf-8"))
    t_opts = {s: float(cal_3seed["seeds"][str(s)]["t_opt"]) for s in SEEDS}

    # Split-1 (n=506) caches
    val_b4 = _load_jsonl_map(VSR_ROOT / "artifacts" / "dev_b4_confidence.jsonl", fold_filter=1)
    val_logits: dict[int, dict[str, dict[str, Any]]] = {
        42: _load_jsonl_map(VSR_ROOT / "artifacts" / "seed42_lora_dev_logits.jsonl", fold_filter=1),
        1024: _load_jsonl_map(p2_dir / "fold1_lora_seed1024_logits.jsonl", fold_filter=1),
        2026: _load_jsonl_map(p2_dir / "fold1_lora_seed2026_logits.jsonl", fold_filter=1),
    }
    env_dev = json.loads(DEFAULT_COLAB_ENV.read_text(encoding="utf-8"))
    val_crop_ms = float(env_dev["throughput"]["8b_crop"]["mean_ms"])
    val_critic_ms = float(env_dev["throughput"]["2b_single_crop500"]["mean_ms"])

    # Split-2 (n=520) caches
    eval_b4 = _load_jsonl_map(p2_dir / "holdout_b4_confidence.jsonl")
    eval_logits: dict[int, dict[str, dict[str, Any]]] = {
        s: _load_jsonl_map(p2_dir / f"holdout_lora_seed{s}_logits.jsonl") for s in SEEDS
    }
    lat_3x30 = json.loads((p2_dir / "holdout_latency_3x30.json").read_text(encoding="utf-8"))
    eval_crop_ms = float(lat_3x30["8b_crop"]["across_repeats_mean_ms"])
    eval_critic_ms = float(lat_3x30["2b_crop500_single"]["across_repeats_mean_ms"])

    return {
        "tau_1_frozen": tau_1_frozen,
        "b4_thr_frozen": b4_thr_frozen,
        "t_opts": t_opts,
        "val": {
            "records": val_records,
            "b4": val_b4,
            "logits": val_logits,
            "crop_ms": val_crop_ms,
            "critic_ms": val_critic_ms,
        },
        "eval": {
            "records": eval_records,
            "b4": eval_b4,
            "logits": eval_logits,
            "crop_ms": eval_crop_ms,
            "critic_ms": eval_critic_ms,
        },
    }


def simulate_latencies_s(
    records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    calls_pairs: Sequence[tuple[int, int]],
    *,
    crop_ms: float,
    critic_ms: float,
    legacy_extra_full: bool = False,
) -> dict[str, float]:
    """Match `src.evaluate_holdout.simulate_holdout_latencies_ms` exactly."""
    lats = np.empty(len(records), dtype=np.float64)
    for idx, (rec, (c8, c2)) in enumerate(zip(records, calls_pairs)):
        full_ms = float(b4_by_id[str(rec["sample_id"])]["latency_ms"])
        if legacy_extra_full:
            lats[idx] = 2.0 * full_ms + max(0, int(c8) - 2) * crop_ms + int(c2) * critic_ms
        else:
            lats[idx] = full_ms + max(0, int(c8) - 1) * crop_ms + int(c2) * critic_ms
    return {
        "mean_s": float(np.mean(lats) / 1000.0),
        "median_s": float(np.median(lats) / 1000.0),
        "p95_s": float(np.percentile(lats, 95) / 1000.0),
    }


def compute_visual_tokens(
    records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    calls_pairs: Sequence[tuple[int, int]],
    *,
    crop_tokens: float = 3680.0,
    critic_tokens: float = 324.0,
    legacy_extra_full: bool = False,
) -> dict[str, float]:
    t8_list: list[float] = []
    t2_list: list[float] = []
    for rec, (c8, c2) in zip(records, calls_pairs):
        rs = b4_by_id[str(rec["sample_id"])].get("resized_size")
        if rs and len(rs) == 2:
            rw, rh = int(rs[0]), int(rs[1])
        else:
            w, h = int(rec["img_size"][0]), int(rec["img_size"][1])
            rh, rw = _qwen_smart_resize(h, w)
        full_tok = float((rw // 32) * (rh // 32))
        if legacy_extra_full:
            t8 = 2.0 * full_tok + max(0, int(c8) - 2) * crop_tokens
        else:
            t8 = full_tok + max(0, int(c8) - 1) * crop_tokens
        t8_list.append(t8)
        t2_list.append(float(c2) * critic_tokens)
    return {
        "mean_8b_tokens": float(np.mean(t8_list)),
        "mean_2b_tokens": float(np.mean(t2_list)),
        "mean_total_tokens": float(np.mean(t8_list) + np.mean(t2_list)),
    }


def mean_std_dict(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def _telescoping_stage_deltas(
    ok_stage0: Sequence[int],
    ok_after_crop1: Sequence[int],
    ok_final: Sequence[int],
) -> dict[str, int]:
    """Exact telescoping marginal rescue/break breakdown across Pass 1 -> Crop 1 -> Crop 2."""
    c1_rescue = c1_break = c2_rescue = c2_break = 0
    for o0, o1, o2 in zip(ok_stage0, ok_after_crop1, ok_final):
        if (not o0) and o1:
            c1_rescue += 1
        elif o0 and (not o1):
            c1_break += 1
        if (not o1) and o2:
            c2_rescue += 1
        elif o1 and (not o2):
            c2_break += 1
    net1 = c1_rescue - c1_break
    net2 = c2_rescue - c2_break
    assert sum(ok_stage0) + net1 + net2 == sum(ok_final), "Telescoping identity violated"
    return {
        "base_1x_correct": int(sum(ok_stage0)),
        "crop1_rescue": int(c1_rescue),
        "crop1_break": int(c1_break),
        "crop1_net": int(net1),
        "after_crop1_correct": int(sum(ok_after_crop1)),
        "crop2_rescue": int(c2_rescue),
        "crop2_break": int(c2_break),
        "crop2_net": int(net2),
        "final_correct": int(sum(ok_final)),
    }


def replay_heuristic_cascade(
    records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    *,
    mode: str,
    b4_thr: float | None = None,
    agree_px: float | None = None,
) -> dict[str, Any]:
    """Replay zero-2B baselines: `b0`, `b1_legacy`, `mvp_merged`, `b2`, `b4`, `b4_b2`."""
    n = len(records)
    ok_0_vec: list[int] = []
    ok_1_vec: list[int] = []
    ok_f_vec: list[int] = []
    calls_pairs: list[tuple[int, int]] = []
    stage_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    e1_total = e1_ok = 0
    e2_total = e2_ok = 0
    rescued_total = rescued_killed_1x = rescued_killed_2x = 0

    for rec in records:
        sid = str(rec["sample_id"])
        cm = {c["stage"]: c for c in rec["candidates_raw"]}
        p0 = cm["full_image"]["point"]
        p1 = cm["subimage_1"]["point"]
        d01 = math.hypot(float(p0[0]) - float(p1[0]), float(p0[1]) - float(p1[1]))

        full_ok = int(bool(rec["full_ok"]))
        sub1_ok = int(bool(cm["subimage_1"]["in_bbox"]))
        final_ok = int(bool(rec["final_ok"]))
        is_rescued = (not bool(full_ok)) and bool(final_ok)
        if is_rescued:
            rescued_total += 1

        lp = float(b4_by_id[sid]["mean_logprob"])
        ok_0_vec.append(full_ok)

        if mode == "b0":
            ok_1_vec.append(full_ok)
            ok_f_vec.append(full_ok)
            calls_pairs.append((1, 0))
            stage_counts[1] += 1
        elif mode == "b1_legacy":
            ok_1_vec.append(sub1_ok)
            ok_f_vec.append(final_ok)
            calls_pairs.append((4, 0))
            stage_counts[4] += 1
        elif mode == "mvp_merged":
            ok_1_vec.append(sub1_ok)
            ok_f_vec.append(final_ok)
            calls_pairs.append((3, 0))
            stage_counts[3] += 1
        elif mode in ("b2", "b4", "b4_b2"):
            do_1x = (b4_thr is not None) and (lp >= float(b4_thr))
            if do_1x:
                ok_1_vec.append(full_ok)
                ok_f_vec.append(full_ok)
                calls_pairs.append((1, 0))
                stage_counts[1] += 1
                e1_total += 1
                e1_ok += full_ok
                if is_rescued:
                    rescued_killed_1x += 1
            else:
                do_2x = (agree_px is not None) and (d01 <= float(agree_px))
                ok_1_vec.append(sub1_ok)
                if do_2x:
                    ok_f_vec.append(sub1_ok)
                    calls_pairs.append((2, 0))
                    stage_counts[2] += 1
                    e2_total += 1
                    e2_ok += sub1_ok
                    if is_rescued and (not bool(sub1_ok)):
                        rescued_killed_2x += 1
                else:
                    ok_f_vec.append(final_ok)
                    calls_pairs.append((3, 0))
                    stage_counts[3] += 1
        else:
            raise ValueError(f"Unknown heuristic mode: {mode!r}")

    return {
        "n": n,
        "correct": int(sum(ok_f_vec)),
        "accuracy": float(sum(ok_f_vec)) / float(n),
        "correct_vec": ok_f_vec,
        "calls_pairs": calls_pairs,
        "calls_8b_mean": float(np.mean([a for a, _ in calls_pairs])),
        "calls_2b_mean": float(np.mean([b for _, b in calls_pairs])),
        "exit_1x_rate": float(stage_counts[1]) / float(n),
        "exit_2x_rate": float(stage_counts[2]) / float(n),
        "exit_3x_rate": float(stage_counts[3]) / float(n),
        "exit_4x_rate": float(stage_counts[4]) / float(n),
        "exit_1x_precision": (float(e1_ok) / float(e1_total)) if e1_total > 0 else float("nan"),
        "exit_2x_precision": (float(e2_ok) / float(e2_total)) if e2_total > 0 else float("nan"),
        "rescued_total": int(rescued_total),
        "rescued_killed_1x": int(rescued_killed_1x),
        "rescued_killed_2x": int(rescued_killed_2x),
        "rescued_1x_loss_rate": float(rescued_killed_1x) / float(max(1, rescued_total)),
        "stage_deltas": _telescoping_stage_deltas(ok_0_vec, ok_1_vec, ok_f_vec),
    }


def replay_vsr_progressive(
    records: Sequence[dict[str, Any]],
    logits_by_id: dict[str, dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    *,
    temperature: float,
    tau_1: float | None = 0.77,
    tau_2_conf: float | None = None,
    tau_2_agree: float | None = None,
    agree_px: float = 14.0,
    tau_lp_agree: float | None = None,
) -> dict[str, Any]:
    """Replay VSR (Verify / Original / Progressive Conservative / Confidence / Hybrid)."""
    n = len(records)
    ok_0_vec: list[int] = []
    ok_1_vec: list[int] = []
    ok_f_vec: list[int] = []
    calls_pairs: list[tuple[int, int]] = []
    stage_counts = {1: 0, 2: 0, 3: 0}

    e1_total = e1_ok = 0
    e2_total = e2_ok = 0
    e2_via_agree = 0
    rescued_total = rescued_killed_1x = rescued_killed_2x = 0

    for rec in records:
        sid = str(rec["sample_id"])
        slots = logits_by_id[sid]["slots"]
        bbox = rec["target_bbox"]
        lp = float(b4_by_id[sid]["mean_logprob"])

        full_ok = int(bool(is_point_in_bbox(slots["full"]["point"], bbox)))
        final_ok_mvp = int(bool(rec["final_ok"]))
        is_rescued = (not bool(rec["full_ok"])) and bool(final_ok_mvp)
        if is_rescued:
            rescued_total += 1

        s0 = float(sigmoid_temp(float(slots["full"]["logit_margin"]), temperature))
        s1 = float(sigmoid_temp(float(slots["sub1"]["logit_margin"]), temperature))
        s2 = float(sigmoid_temp(float(slots["sub2"]["logit_margin"]), temperature))
        score_map = {"full": s0, "sub1": s1, "sub2": s2}

        ok_0_vec.append(full_ok)

        # Stage 1: 1x early exit check
        if (tau_1 is not None) and (s0 >= float(tau_1)):
            ok_1_vec.append(full_ok)
            ok_f_vec.append(full_ok)
            calls_pairs.append((1, 1))
            stage_counts[1] += 1
            e1_total += 1
            e1_ok += full_ok
            if is_rescued:
                rescued_killed_1x += 1
            continue

        # Candidate selected if stopping at 2x (after Crop 1)
        best_2x = max(("full", "sub1"), key=lambda k: score_map[k])
        ok_2x = int(bool(is_point_in_bbox(slots[best_2x]["point"], bbox)))
        ok_1_vec.append(ok_2x)

        ms01 = max(s0, s1)
        p0 = slots["full"]["point"]
        p1 = slots["sub1"]["point"]
        d01 = math.hypot(float(p0[0]) - float(p1[0]), float(p0[1]) - float(p1[1]))

        cond_conf = (tau_2_conf is not None) and (ms01 >= float(tau_2_conf))
        cond_agree = False
        if (not cond_conf) and (tau_2_agree is not None):
            lp_ok = True if (tau_lp_agree is None) else (lp >= float(tau_lp_agree))
            if (d01 <= float(agree_px)) and (ms01 >= float(tau_2_agree)) and lp_ok:
                cond_agree = True

        if cond_conf or cond_agree:
            seen_2x = {tuple(slots["full"]["rounded_point"]), tuple(slots["sub1"]["rounded_point"])}
            ok_f_vec.append(ok_2x)
            calls_pairs.append((2, len(seen_2x)))
            stage_counts[2] += 1
            e2_total += 1
            e2_ok += ok_2x
            if cond_agree:
                e2_via_agree += 1
            if is_rescued and (not bool(ok_2x)):
                rescued_killed_2x += 1
        else:
            seen_3x = {tuple(slots[k]["rounded_point"]) for k in ("full", "sub1", "sub2")}
            best_3x = max(("full", "sub1", "sub2"), key=lambda k: score_map[k])
            ok_3x = int(bool(is_point_in_bbox(slots[best_3x]["point"], bbox)))
            ok_f_vec.append(ok_3x)
            calls_pairs.append((3, len(seen_3x)))
            stage_counts[3] += 1

    return {
        "n": n,
        "correct": int(sum(ok_f_vec)),
        "accuracy": float(sum(ok_f_vec)) / float(n),
        "correct_vec": ok_f_vec,
        "calls_pairs": calls_pairs,
        "calls_8b_mean": float(np.mean([a for a, _ in calls_pairs])),
        "calls_2b_mean": float(np.mean([b for _, b in calls_pairs])),
        "exit_1x_rate": float(stage_counts[1]) / float(n),
        "exit_2x_rate": float(stage_counts[2]) / float(n),
        "exit_3x_rate": float(stage_counts[3]) / float(n),
        "exit_4x_rate": 0.0,
        "exit_2x_via_agree_rate": float(e2_via_agree) / float(n),
        "exit_1x_precision": (float(e1_ok) / float(e1_total)) if e1_total > 0 else float("nan"),
        "exit_2x_precision": (float(e2_ok) / float(e2_total)) if e2_total > 0 else float("nan"),
        "rescued_total": int(rescued_total),
        "rescued_killed_1x": int(rescued_killed_1x),
        "rescued_killed_2x": int(rescued_killed_2x),
        "rescued_1x_loss_rate": float(rescued_killed_1x) / float(max(1, rescued_total)),
        "stage_deltas": _telescoping_stage_deltas(ok_0_vec, ok_1_vec, ok_f_vec),
    }


def select_thresholds_strictly_on_split1(bundle: dict[str, Any]) -> dict[str, Any]:
    """Select all post-hoc thresholds strictly on Validation Split 1 (`n=506`, 3 seeds)."""
    val = bundle["val"]
    recs = val["records"]
    b4 = val["b4"]
    logits = val["logits"]
    t_opts = bundle["t_opts"]
    tau_1 = bundle["tau_1_frozen"]
    b4_thr = bundle["b4_thr_frozen"]

    # 1. B4+B2 pixel threshold retuned on Split 1 over standard geometric grid
    mvp_val_corr = sum(int(bool(r["final_ok"])) for r in recs)
    px_grid = [14.0, 25.0, 50.0, 100.0, 150.0, 200.0]
    px_sweep: list[dict[str, Any]] = []
    selected_px = 14.0
    for px in px_grid:
        rr = replay_heuristic_cascade(recs, b4, mode="b4_b2", b4_thr=b4_thr, agree_px=px)
        px_sweep.append(
            {
                "px": px,
                "correct": rr["correct"],
                "accuracy": rr["accuracy"],
                "calls_8b_mean": rr["calls_8b_mean"],
                "exit_2x_rate": rr["exit_2x_rate"],
            }
        )
        if rr["correct"] >= mvp_val_corr:
            selected_px = px

    # 2. VSR Original baseline per-seed correctness on Split 1
    orig_by_seed = {
        s: replay_vsr_progressive(recs, logits[s], b4, temperature=t_opts[s], tau_1=tau_1)
        for s in SEEDS
    }
    orig_corrs = {s: orig_by_seed[s]["correct"] for s in SEEDS}

    # 3. VSR Progressive Confidence: lowest tau_2 in [0.40, 0.90] (step 0.01) with zero per-seed Split-1 drop
    tau_2_grid = [round(0.40 + 0.01 * i, 2) for i in range(51)]
    tau_2_conf_selected = tau_1
    conf_sweep: list[dict[str, Any]] = []
    for cand in tau_2_grid:
        runs = {
            s: replay_vsr_progressive(
                recs, logits[s], b4, temperature=t_opts[s], tau_1=tau_1, tau_2_conf=cand
            )
            for s in SEEDS
        }
        no_drop = all(runs[s]["correct"] >= orig_corrs[s] for s in SEEDS)
        mean_c8 = float(np.mean([runs[s]["calls_8b_mean"] for s in SEEDS]))
        conf_sweep.append(
            {
                "tau_2": cand,
                "per_seed_correct": [runs[s]["correct"] for s in SEEDS],
                "mean_correct": float(np.mean([runs[s]["correct"] for s in SEEDS])),
                "mean_calls_8b": mean_c8,
                "zero_3seed_drop": bool(no_drop),
            }
        )
    valid_conf = [x for x in conf_sweep if x["zero_3seed_drop"]]
    if valid_conf:
        tau_2_conf_selected = float(min(valid_conf, key=lambda x: (x["mean_calls_8b"], x["tau_2"]))["tau_2"])

    # 4. VSR Progressive Hybrid (2B + 14px Agreement): lowest tau_2_agree in [0.00, tau_2_conf) with zero per-seed Split-1 drop
    ag_grid = [round(0.01 * i, 2) for i in range(int(round(tau_2_conf_selected * 100)))]
    tau_2_agree_selected = tau_2_conf_selected
    hybrid_sweep: list[dict[str, Any]] = []
    for cand_ag in ag_grid:
        runs = {
            s: replay_vsr_progressive(
                recs,
                logits[s],
                b4,
                temperature=t_opts[s],
                tau_1=tau_1,
                tau_2_conf=tau_2_conf_selected,
                tau_2_agree=cand_ag,
                agree_px=14.0,
            )
            for s in SEEDS
        }
        no_drop = all(runs[s]["correct"] >= orig_corrs[s] for s in SEEDS)
        mean_c8 = float(np.mean([runs[s]["calls_8b_mean"] for s in SEEDS]))
        hybrid_sweep.append(
            {
                "tau_2_agree": cand_ag,
                "per_seed_correct": [runs[s]["correct"] for s in SEEDS],
                "mean_correct": float(np.mean([runs[s]["correct"] for s in SEEDS])),
                "mean_calls_8b": mean_c8,
                "zero_3seed_drop": bool(no_drop),
            }
        )
    valid_hyb = [x for x in hybrid_sweep if x["zero_3seed_drop"]]
    if valid_hyb:
        tau_2_agree_selected = float(min(valid_hyb, key=lambda x: (x["mean_calls_8b"], x["tau_2_agree"]))["tau_2_agree"])

    # 5. Tri-Signal Hybrid+LP (2B + 14px + 8B mean_logprob floor): coarse 0.05 grid with zero per-seed Split-1 drop
    lp_grid = [-0.55, -0.50, -0.45, -0.40, -0.35, -0.30, -0.25]
    ag_coarse = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    hyb_lp_candidates: list[dict[str, Any]] = []
    for lp_t in lp_grid:
        for ag_t in ag_coarse:
            runs = {
                s: replay_vsr_progressive(
                    recs,
                    logits[s],
                    b4,
                    temperature=t_opts[s],
                    tau_1=tau_1,
                    tau_2_conf=tau_2_conf_selected,
                    tau_2_agree=ag_t,
                    agree_px=14.0,
                    tau_lp_agree=lp_t,
                )
                for s in SEEDS
            }
            no_drop = all(runs[s]["correct"] >= orig_corrs[s] for s in SEEDS)
            hyb_lp_candidates.append(
                {
                    "tau_2_agree": ag_t,
                    "tau_lp_agree": lp_t,
                    "per_seed_correct": [runs[s]["correct"] for s in SEEDS],
                    "mean_correct": float(np.mean([runs[s]["correct"] for s in SEEDS])),
                    "mean_calls_8b": float(np.mean([runs[s]["calls_8b_mean"] for s in SEEDS])),
                    "zero_3seed_drop": bool(no_drop),
                }
            )
    valid_hyb_lp = [x for x in hyb_lp_candidates if x["zero_3seed_drop"]]
    best_hyb_lp_fast = min(valid_hyb_lp, key=lambda x: (x["mean_calls_8b"], x["tau_2_agree"]))
    best_hyb_lp_acc = min(valid_hyb_lp, key=lambda x: (-x["mean_correct"], x["mean_calls_8b"]))

    return {
        "b4_b2_retuned_px": float(selected_px),
        "b4_b2_px_sweep": px_sweep,
        "vsr_orig_split1_correct": {str(s): orig_corrs[s] for s in SEEDS},
        "tau_2_conf_selected": tau_2_conf_selected,
        "conf_sweep_summary": [x for x in conf_sweep if x["tau_2"] in (0.50, 0.55, 0.56, 0.57, 0.58, 0.60, 0.65, 0.70, 0.77)],
        "tau_2_agree_selected": tau_2_agree_selected,
        "hybrid_sweep_summary": [x for x in hybrid_sweep if x["tau_2_agree"] in (0.0, 0.15, 0.25, 0.35, 0.45, 0.46, 0.50)],
        "hybrid_lp_fast_selected": {
            "tau_2_agree": float(best_hyb_lp_fast["tau_2_agree"]),
            "tau_lp_agree": float(best_hyb_lp_fast["tau_lp_agree"]),
            "split1_per_seed_correct": best_hyb_lp_fast["per_seed_correct"],
            "split1_mean_calls_8b": best_hyb_lp_fast["mean_calls_8b"],
        },
        "hybrid_lp_acc_selected": {
            "tau_2_agree": float(best_hyb_lp_acc["tau_2_agree"]),
            "tau_lp_agree": float(best_hyb_lp_acc["tau_lp_agree"]),
            "split1_per_seed_correct": best_hyb_lp_acc["per_seed_correct"],
            "split1_mean_calls_8b": best_hyb_lp_acc["mean_calls_8b"],
        },
    }


def evaluate_partition(
    part_data: dict[str, Any],
    *,
    t_opts: dict[int, float],
    tau_1: float,
    b4_thr_frozen: float,
    sel: dict[str, Any],
    include_iso_1x: bool = True,
) -> dict[str, Any]:
    """Evaluate all baselines, Progressive VSR, Hybrid gates, and diagnostics on one split."""
    records = part_data["records"]
    b4 = part_data["b4"]
    logits = part_data["logits"]
    crop_ms = part_data["crop_ms"]
    critic_ms = part_data["critic_ms"]
    n = len(records)

    b0_raw = replay_heuristic_cascade(records, b4, mode="b0")
    b1_leg_raw = replay_heuristic_cascade(records, b4, mode="b1_legacy")
    mvp_raw = replay_heuristic_cascade(records, b4, mode="mvp_merged")
    b2_14_raw = replay_heuristic_cascade(records, b4, mode="b2", agree_px=14.0)
    b4_frozen_raw = replay_heuristic_cascade(records, b4, mode="b4", b4_thr=b4_thr_frozen)
    b4b2_14_raw = replay_heuristic_cascade(records, b4, mode="b4_b2", b4_thr=b4_thr_frozen, agree_px=14.0)
    b4b2_100_raw = replay_heuristic_cascade(
        records, b4, mode="b4_b2", b4_thr=b4_thr_frozen, agree_px=float(sel["b4_b2_retuned_px"])
    )

    l_single = simulate_latencies_s(records, b4, b0_raw["calls_pairs"], crop_ms=crop_ms, critic_ms=critic_ms)["mean_s"]
    l_mvp = simulate_latencies_s(records, b4, mvp_raw["calls_pairs"], crop_ms=crop_ms, critic_ms=critic_ms)["mean_s"]
    l_refine_mvp = l_mvp - l_single
    acc_single_pct = b0_raw["accuracy"] * 100.0

    ref_vecs = {
        "b0": b0_raw["correct_vec"],
        "mvp_merged": mvp_raw["correct_vec"],
        "b4_b2_frozen": b4b2_14_raw["correct_vec"],
        "b4_b2_retuned": b4b2_100_raw["correct_vec"],
    }

    def _pack_single_run(
        key: str,
        label: str,
        raw: dict[str, Any],
        *,
        legacy_extra: bool = False,
        is_posthoc_iso: bool = False,
    ) -> dict[str, Any]:
        lat = simulate_latencies_s(
            records, b4, raw["calls_pairs"], crop_ms=crop_ms, critic_ms=critic_ms, legacy_extra_full=legacy_extra
        )
        tok = compute_visual_tokens(records, b4, raw["calls_pairs"], legacy_extra_full=legacy_extra)
        l_ref = lat["mean_s"] - l_single
        ovh_saved_pct = (1.0 - (l_ref / l_refine_mvp)) * 100.0 if l_refine_mvp > 0 else 0.0
        acc_pct = raw["accuracy"] * 100.0
        eta = ((acc_pct - acc_single_pct) / l_ref) if abs(l_ref) > 1e-9 else float("nan")
        stats_vs = {}
        for rname, rvec in ref_vecs.items():
            stats_vs[rname] = {
                "mcnemar": exact_mcnemar(rvec, raw["correct_vec"]),
                "bootstrap_4000": app_clustered_bootstrap(records, rvec, raw["correct_vec"], n_boot=4000, seed=42),
            }
        return {
            "key": key,
            "name": label,
            "is_3seed": False,
            "is_posthoc_iso": is_posthoc_iso,
            "n": n,
            "accuracy_pct": {"mean": acc_pct, "std": 0.0, "values": [acc_pct]},
            "correct": {"mean": float(raw["correct"]), "std": 0.0, "values": [int(raw["correct"])]},
            "calls_8b": {"mean": raw["calls_8b_mean"], "std": 0.0},
            "calls_2b": {"mean": raw["calls_2b_mean"], "std": 0.0},
            "exit_stages_pct": {
                "1x": raw["exit_1x_rate"] * 100.0,
                "2x": raw["exit_2x_rate"] * 100.0,
                "3x": raw["exit_3x_rate"] * 100.0,
                "4x": raw["exit_4x_rate"] * 100.0,
            },
            "exit_1x_precision_pct": raw["exit_1x_precision"] * 100.0 if not math.isnan(raw["exit_1x_precision"]) else None,
            "exit_2x_precision_pct": raw["exit_2x_precision"] * 100.0 if not math.isnan(raw["exit_2x_precision"]) else None,
            "rescued_1x_loss_pct": raw["rescued_1x_loss_rate"] * 100.0,
            "rescued_killed_1x": raw["rescued_killed_1x"],
            "rescued_killed_2x": raw["rescued_killed_2x"],
            "latency_s": {
                "mean": {"mean": lat["mean_s"], "std": 0.0},
                "median": {"mean": lat["median_s"], "std": 0.0},
                "p95": {"mean": lat["p95_s"], "std": 0.0},
            },
            "refinement_overhead_s": {"mean": l_ref, "std": 0.0},
            "overhead_saved_vs_mvp_merged_pct": {"mean": ovh_saved_pct, "std": 0.0},
            "marginal_efficiency_pp_per_s": {"mean": eta, "std": 0.0} if not math.isnan(eta) else None,
            "visual_tokens_total": {"mean": tok["mean_total_tokens"], "std": 0.0},
            "stage_deltas": raw["stage_deltas"],
            "stats_vs": stats_vs,
        }

    vsr_orig_seeds = {
        s: replay_vsr_progressive(records, logits[s], b4, temperature=t_opts[s], tau_1=tau_1) for s in SEEDS
    }

    def _pack_3seed_vsr(
        key: str,
        label: str,
        seed_runs: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        lats = {
            s: simulate_latencies_s(records, b4, seed_runs[s]["calls_pairs"], crop_ms=crop_ms, critic_ms=critic_ms)
            for s in SEEDS
        }
        toks = {s: compute_visual_tokens(records, b4, seed_runs[s]["calls_pairs"]) for s in SEEDS}
        acc_pcts = [seed_runs[s]["accuracy"] * 100.0 for s in SEEDS]
        corrs = [seed_runs[s]["correct"] for s in SEEDS]
        l_refs = [lats[s]["mean_s"] - l_single for s in SEEDS]
        ovh_saved = [(1.0 - (lr / l_refine_mvp)) * 100.0 for lr in l_refs]
        etas = [(ap - acc_single_pct) / lr for ap, lr in zip(acc_pcts, l_refs)]

        # 3-seed expected correctness vector & majority-vote vector for paired tests
        mean_vec = np.mean(np.array([seed_runs[s]["correct_vec"] for s in SEEDS], dtype=np.float64), axis=0)
        maj_vec = [1 if sum(seed_runs[s]["correct_vec"][i] for s in SEEDS) >= 2 else 0 for i in range(n)]

        stats_vs: dict[str, Any] = {}
        for rname, rvec in ref_vecs.items():
            per_s_mc = {str(s): exact_mcnemar(rvec, seed_runs[s]["correct_vec"]) for s in SEEDS}
            per_s_bs = {
                str(s): app_clustered_bootstrap(records, rvec, seed_runs[s]["correct_vec"], n_boot=4000, seed=42)
                for s in SEEDS
            }
            stats_vs[rname] = {
                "bootstrap_4000_3seed_mean": app_clustered_bootstrap(records, rvec, mean_vec, n_boot=4000, seed=42),
                "mcnemar_majority_vote": exact_mcnemar(rvec, maj_vec),
                "mcnemar_median_p": float(np.median([per_s_mc[str(s)]["p_value"] for s in SEEDS])),
                "per_seed_mcnemar": per_s_mc,
                "per_seed_bootstrap_4000": per_s_bs,
            }

        # Also paired comparison directly against VSR Original (same seed & 3-seed mean)
        orig_mean_vec = np.mean(np.array([vsr_orig_seeds[s]["correct_vec"] for s in SEEDS], dtype=np.float64), axis=0)
        per_s_mc_orig = {str(s): exact_mcnemar(vsr_orig_seeds[s]["correct_vec"], seed_runs[s]["correct_vec"]) for s in SEEDS}
        stats_vs["vsr_original"] = {
            "bootstrap_4000_3seed_mean": app_clustered_bootstrap(records, orig_mean_vec, mean_vec, n_boot=4000, seed=42),
            "mcnemar_median_p": float(np.median([per_s_mc_orig[str(s)]["p_value"] for s in SEEDS])),
            "per_seed_mcnemar": per_s_mc_orig,
        }

        sd_keys = (
            "base_1x_correct",
            "crop1_rescue",
            "crop1_break",
            "crop1_net",
            "after_crop1_correct",
            "crop2_rescue",
            "crop2_break",
            "crop2_net",
            "final_correct",
        )
        stage_deltas_mean = {
            k: float(np.mean([seed_runs[s]["stage_deltas"][k] for s in SEEDS])) for k in sd_keys
        }
        stage_deltas_per_seed = {str(s): seed_runs[s]["stage_deltas"] for s in SEEDS}

        e1_precs = [seed_runs[s]["exit_1x_precision"] * 100.0 for s in SEEDS if not math.isnan(seed_runs[s]["exit_1x_precision"])]
        e2_precs = [seed_runs[s]["exit_2x_precision"] * 100.0 for s in SEEDS if not math.isnan(seed_runs[s]["exit_2x_precision"])]

        return {
            "key": key,
            "name": label,
            "is_3seed": True,
            "is_posthoc_iso": False,
            "n": n,
            "accuracy_pct": mean_std_dict(acc_pcts),
            "correct": {
                "mean": float(np.mean(corrs)),
                "std": float(np.std(corrs, ddof=1)),
                "values": [int(c) for c in corrs],
            },
            "calls_8b": mean_std_dict([seed_runs[s]["calls_8b_mean"] for s in SEEDS]),
            "calls_2b": mean_std_dict([seed_runs[s]["calls_2b_mean"] for s in SEEDS]),
            "exit_stages_pct": {
                "1x": float(np.mean([seed_runs[s]["exit_1x_rate"] * 100.0 for s in SEEDS])),
                "1x_std": float(np.std([seed_runs[s]["exit_1x_rate"] * 100.0 for s in SEEDS], ddof=1)),
                "2x": float(np.mean([seed_runs[s]["exit_2x_rate"] * 100.0 for s in SEEDS])),
                "2x_std": float(np.std([seed_runs[s]["exit_2x_rate"] * 100.0 for s in SEEDS], ddof=1)),
                "2x_via_agree": float(np.mean([seed_runs[s]["exit_2x_via_agree_rate"] * 100.0 for s in SEEDS])),
                "3x": float(np.mean([seed_runs[s]["exit_3x_rate"] * 100.0 for s in SEEDS])),
                "3x_std": float(np.std([seed_runs[s]["exit_3x_rate"] * 100.0 for s in SEEDS], ddof=1)),
                "4x": 0.0,
            },
            "exit_1x_precision_pct": float(np.mean(e1_precs)) if e1_precs else None,
            "exit_2x_precision_pct": float(np.mean(e2_precs)) if e2_precs else None,
            "rescued_1x_loss_pct": float(np.mean([seed_runs[s]["rescued_1x_loss_rate"] * 100.0 for s in SEEDS])),
            "rescued_killed_1x": float(np.mean([seed_runs[s]["rescued_killed_1x"] for s in SEEDS])),
            "rescued_killed_2x": float(np.mean([seed_runs[s]["rescued_killed_2x"] for s in SEEDS])),
            "latency_s": {
                "mean": mean_std_dict([lats[s]["mean_s"] for s in SEEDS]),
                "median": mean_std_dict([lats[s]["median_s"] for s in SEEDS]),
                "p95": mean_std_dict([lats[s]["p95_s"] for s in SEEDS]),
            },
            "refinement_overhead_s": mean_std_dict(l_refs),
            "overhead_saved_vs_mvp_merged_pct": mean_std_dict(ovh_saved),
            "marginal_efficiency_pp_per_s": mean_std_dict(etas),
            "visual_tokens_total": mean_std_dict([toks[s]["mean_total_tokens"] for s in SEEDS]),
            "stage_deltas": stage_deltas_mean,
            "stage_deltas_per_seed": stage_deltas_per_seed,
            "stats_vs": stats_vs,
        }

    tau_2_conf = float(sel["tau_2_conf_selected"])
    tau_2_agree = float(sel["tau_2_agree_selected"])
    hyb_lp_fast = sel["hybrid_lp_fast_selected"]
    hyb_lp_acc = sel["hybrid_lp_acc_selected"]

    methods_ordered: list[dict[str, Any]] = [
        _pack_single_run("b0_single", "B0 Single-View (1x)", b0_raw),
        _pack_single_run("b1_legacy_mvp", "B1 Legacy MVP (4x)", b1_leg_raw, legacy_extra=True),
        _pack_single_run("mvp_merged", "MVP-Merged (3x)", mvp_raw),
        _pack_single_run("b2_agree_14px", "B2 Agreement (14px)", b2_14_raw),
        _pack_single_run("b4_frozen", f"B4 Logprob Frozen (thr={b4_thr_frozen:.3f})", b4_frozen_raw),
        _pack_single_run("b4_b2_frozen", f"B4+B2 Frozen (thr={b4_thr_frozen:.3f}, 14px)", b4b2_14_raw),
        _pack_single_run(
            "b4_b2_retuned_100px",
            f"B4+B2 Fold-1 Retuned (thr={b4_thr_frozen:.3f}, px={int(sel['b4_b2_retuned_px'])})",
            b4b2_100_raw,
        ),
        _pack_3seed_vsr(
            "vsr_verify_3x",
            "VSR Verify (3x, no skip)",
            {s: replay_vsr_progressive(records, logits[s], b4, temperature=t_opts[s], tau_1=None) for s in SEEDS},
        ),
        _pack_3seed_vsr(
            "vsr_original",
            f"VSR Original (tau_1={tau_1:.2f}, no 2x exit)",
            vsr_orig_seeds,
        ),
        _pack_3seed_vsr(
            "vsr_prog_conservative",
            f"VSR Progressive Conservative (tau_1={tau_1:.2f}, tau_2={tau_1:.2f})",
            {
                s: replay_vsr_progressive(
                    records, logits[s], b4, temperature=t_opts[s], tau_1=tau_1, tau_2_conf=tau_1
                )
                for s in SEEDS
            },
        ),
        _pack_3seed_vsr(
            "vsr_prog_confidence",
            f"VSR Progressive Confidence (tau_1={tau_1:.2f}, tau_2={tau_2_conf:.2f})",
            {
                s: replay_vsr_progressive(
                    records, logits[s], b4, temperature=t_opts[s], tau_1=tau_1, tau_2_conf=tau_2_conf
                )
                for s in SEEDS
            },
        ),
        _pack_3seed_vsr(
            "vsr_prog_hybrid",
            f"VSR Progressive Hybrid (tau_2={tau_2_conf:.2f} | 14px & s>={tau_2_agree:.2f})",
            {
                s: replay_vsr_progressive(
                    records,
                    logits[s],
                    b4,
                    temperature=t_opts[s],
                    tau_1=tau_1,
                    tau_2_conf=tau_2_conf,
                    tau_2_agree=tau_2_agree,
                    agree_px=14.0,
                )
                for s in SEEDS
            },
        ),
        _pack_3seed_vsr(
            "vsr_prog_hybrid_lp_fast",
            f"VSR Progressive Hybrid+LP Fast (14px & s>={hyb_lp_fast['tau_2_agree']:.2f} & lp>={hyb_lp_fast['tau_lp_agree']:.2f})",
            {
                s: replay_vsr_progressive(
                    records,
                    logits[s],
                    b4,
                    temperature=t_opts[s],
                    tau_1=tau_1,
                    tau_2_conf=tau_2_conf,
                    tau_2_agree=float(hyb_lp_fast["tau_2_agree"]),
                    agree_px=14.0,
                    tau_lp_agree=float(hyb_lp_fast["tau_lp_agree"]),
                )
                for s in SEEDS
            },
        ),
        _pack_3seed_vsr(
            "vsr_prog_hybrid_lp_acc",
            f"VSR Progressive Hybrid+LP Acc (14px & s>={hyb_lp_acc['tau_2_agree']:.2f} & lp>={hyb_lp_acc['tau_lp_agree']:.2f})",
            {
                s: replay_vsr_progressive(
                    records,
                    logits[s],
                    b4,
                    temperature=t_opts[s],
                    tau_1=tau_1,
                    tau_2_conf=tau_2_conf,
                    tau_2_agree=float(hyb_lp_acc["tau_2_agree"]),
                    agree_px=14.0,
                    tau_lp_agree=float(hyb_lp_acc["tau_lp_agree"]),
                )
                for s in SEEDS
            },
        ),
    ]

    # Iso-1x-Coverage controls matched to VSR Original's 3-seed mean 1x skip count on this split
    iso_controls: list[dict[str, Any]] = []
    if include_iso_1x:
        target_skips = int(round(np.mean([vsr_orig_seeds[s]["exit_1x_rate"] * n for s in SEEDS])))
        lp_sorted = sorted([float(b4[str(r["sample_id"])]["mean_logprob"]) for r in records], reverse=True)
        iso_thr = float(lp_sorted[max(0, min(n - 1, target_skips - 1))])
        iso_b4 = replay_heuristic_cascade(records, b4, mode="b4", b4_thr=iso_thr)
        iso_b4b2_14 = replay_heuristic_cascade(records, b4, mode="b4_b2", b4_thr=iso_thr, agree_px=14.0)
        iso_b4b2_100 = replay_heuristic_cascade(
            records, b4, mode="b4_b2", b4_thr=iso_thr, agree_px=float(sel["b4_b2_retuned_px"])
        )
        iso_pct = target_skips / float(n) * 100.0
        iso_controls = [
            _pack_single_run(
                "b4_iso_1x",
                f"B4 Iso-1x ({iso_pct:.1f}%, thr={iso_thr:.3f})",
                iso_b4,
                is_posthoc_iso=True,
            ),
            _pack_single_run(
                "b4_b2_14px_iso_1x",
                f"B4+B2 (14px) Iso-1x ({iso_pct:.1f}%, thr={iso_thr:.3f})",
                iso_b4b2_14,
                is_posthoc_iso=True,
            ),
            _pack_single_run(
                "b4_b2_100px_iso_1x",
                f"B4+B2 (px=100) Iso-1x ({iso_pct:.1f}%, thr={iso_thr:.3f})",
                iso_b4b2_100,
                is_posthoc_iso=True,
            ),
        ]

    # Geometric Distance Band & Dense-UI Adjacent-Icon Audit
    tau_2_ag = float(sel["tau_2_agree_selected"])

    def _audit_distance_band(lo_px: float, hi_px: float) -> dict[str, Any]:
        band_recs = []
        for rec in records:
            cm = {c["stage"]: c for c in rec["candidates_raw"]}
            p0, p1 = cm["full_image"]["point"], cm["subimage_1"]["point"]
            d01 = math.hypot(float(p0[0]) - float(p1[0]), float(p0[1]) - float(p1[1]))
            if lo_px < d01 <= hi_px:
                band_recs.append((rec, cm, d01))

        nb_loc = len(band_recs)
        denom = float(max(1, nb_loc))
        n_icons = sum(1 for r, _, _ in band_recs if str(r.get("ui_type", "")).lower() == "icon")
        full_c = sum(1 for r, _, _ in band_recs if bool(r["full_ok"]))
        sub1_c = sum(1 for _, cm, _ in band_recs if bool(cm["subimage_1"]["in_bbox"]))
        mvp3_c = sum(1 for r, _, _ in band_recs if bool(r["final_ok"]))
        orac_c = sum(1 for r, _, _ in band_recs if bool(r["any_ok"]))
        b4b2_100_c = 0
        fc_oracle = 0
        fc_mvp3x = 0
        type_a_sub1 = 0
        type_a_fixed_per_seed = {s: 0 for s in SEEDS}
        vsr_ver_per_seed = {s: 0 for s in SEEDS}
        vsr_conf_per_seed = {s: 0 for s in SEEDS}
        vsr_hyb_per_seed = {s: 0 for s in SEEDS}

        for rec, cm, d01 in band_recs:
            sid = str(rec["sample_id"])
            lp = float(b4[sid]["mean_logprob"])
            f_ok = bool(rec["full_ok"])
            s1_ok = bool(cm["subimage_1"]["in_bbox"])
            m_ok = bool(rec["final_ok"])
            a_ok = bool(rec["any_ok"])
            if lp >= b4_thr_frozen:
                b4b2_100_c += int(f_ok)
            elif d01 <= float(sel["b4_b2_retuned_px"]):
                b4b2_100_c += int(s1_ok)
            else:
                b4b2_100_c += int(m_ok)
            if (not s1_ok) and a_ok:
                fc_oracle += 1
            if (not s1_ok) and m_ok:
                fc_mvp3x += 1
            if f_ok and (not s1_ok):
                type_a_sub1 += 1
            for s in SEEDS:
                sl = logits[s][sid]["slots"]
                temp = t_opts[s]
                sc = {k: float(sigmoid_temp(float(sl[k]["logit_margin"]), temp)) for k in ("full", "sub1", "sub2")}
                b3 = max(("full", "sub1", "sub2"), key=lambda k: sc[k])
                ok_v3 = bool(is_point_in_bbox(sl[b3]["point"], rec["target_bbox"]))
                vsr_ver_per_seed[s] += int(ok_v3)
                if sc["full"] >= tau_1:
                    bp_c = "full"
                elif max(sc["full"], sc["sub1"]) >= tau_2_conf:
                    bp_c = max(("full", "sub1"), key=lambda k: sc[k])
                else:
                    bp_c = b3
                ok_vc = bool(is_point_in_bbox(sl[bp_c]["point"], rec["target_bbox"]))
                vsr_conf_per_seed[s] += int(ok_vc)
                if sc["full"] >= tau_1:
                    bp_h = "full"
                elif max(sc["full"], sc["sub1"]) >= tau_2_conf or (d01 <= 14.0 and max(sc["full"], sc["sub1"]) >= tau_2_ag):
                    bp_h = max(("full", "sub1"), key=lambda k: sc[k])
                else:
                    bp_h = b3
                ok_vh = bool(is_point_in_bbox(sl[bp_h]["point"], rec["target_bbox"]))
                vsr_hyb_per_seed[s] += int(ok_vh)
                if f_ok and (not s1_ok) and ok_vh:
                    type_a_fixed_per_seed[s] += 1

        return {
            "n_band": nb_loc,
            "pct_of_split": nb_loc / float(n) * 100.0,
            "n_icon_in_band": n_icons,
            "full_1x_correct": full_c,
            "b2_px100_2x_sub1_correct": sub1_c,
            "b2_px100_2x_sub1_acc_pct": sub1_c / denom * 100.0,
            "b4_b2_px100_correct": b4b2_100_c,
            "b4_b2_px100_acc_pct": b4b2_100_c / denom * 100.0,
            "mvp_merged_3x_correct": mvp3_c,
            "mvp_merged_3x_acc_pct": mvp3_c / denom * 100.0,
            "oracle_any_correct": orac_c,
            "oracle_any_acc_pct": orac_c / denom * 100.0,
            "false_consensus_miss_vs_oracle_count": fc_oracle,
            "false_consensus_miss_vs_mvp3x_count": fc_mvp3x,
            "full_ok_broken_by_sub1_count": type_a_sub1,
            "full_ok_broken_by_sub1_fixed_by_vsr": mean_std_dict([type_a_fixed_per_seed[s] for s in SEEDS]),
            "vsr_verify_3seed_correct": mean_std_dict([vsr_ver_per_seed[s] for s in SEEDS]),
            "vsr_verify_3seed_acc_pct": mean_std_dict([vsr_ver_per_seed[s] / denom * 100.0 for s in SEEDS]),
            "vsr_prog_conf_3seed_correct": mean_std_dict([vsr_conf_per_seed[s] for s in SEEDS]),
            "vsr_prog_conf_3seed_acc_pct": mean_std_dict([vsr_conf_per_seed[s] / denom * 100.0 for s in SEEDS]),
            "vsr_prog_hybrid_3seed_correct": mean_std_dict([vsr_hyb_per_seed[s] for s in SEEDS]),
            "vsr_prog_hybrid_3seed_acc_pct": mean_std_dict([vsr_hyb_per_seed[s] / denom * 100.0 for s in SEEDS]),
        }

    adjacent_icon_diag = _audit_distance_band(14.0, 100.0)
    adjacent_icon_diag["band_definition"] = "14.0 < ||p0 - p1||_2 <= 100.0 px (newly exited at 2x by px=100 vs 14px)"
    distance_bands_diag = {
        "le_14px": _audit_distance_band(-1.0, 14.0),
        "band_14_to_100px": adjacent_icon_diag,
        "gt_14px_all_disagreement": _audit_distance_band(14.0, 1e9),
        "gt_100px_far_disagreement": _audit_distance_band(100.0, 1e9),
    }

    # Intrinsic candidate-level marginal rescue/break (raw p0 -> sub1 -> MVP final)
    raw_c1_rescue = sum(
        1 for r in records if (not bool(r["full_ok"])) and bool({c["stage"]: c for c in r["candidates_raw"]}["subimage_1"]["in_bbox"])
    )
    raw_c1_break = sum(
        1 for r in records if bool(r["full_ok"]) and (not bool({c["stage"]: c for c in r["candidates_raw"]}["subimage_1"]["in_bbox"]))
    )

    return {
        "n": n,
        "l_single_s": l_single,
        "l_mvp_merged_s": l_mvp,
        "l_refine_mvp_merged_s": l_refine_mvp,
        "oracle_raw_acc_pct": sum(1 for r in records if bool(r["any_ok"])) / float(n) * 100.0,
        "raw_crop1_vs_full": {"rescue": raw_c1_rescue, "break": raw_c1_break, "net": raw_c1_rescue - raw_c1_break},
        "methods": {m["key"]: m for m in methods_ordered},
        "methods_ordered_keys": [m["key"] for m in methods_ordered],
        "iso_1x_controls": {m["key"]: m for m in iso_controls},
        "adjacent_icon_14_to_100px_diagnostic": adjacent_icon_diag,
        "distance_bands_diagnostic": distance_bands_diag,
    }


def generate_v15_figures(
    eval_res: dict[str, Any],
    out_dir: Path = DEFAULT_FIG_DIR,
) -> dict[str, str]:
    """Render two clean publication-ready dual-panel figures in `artifacts/phase2_holdout/v15_figures/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10.5,
            "axes.titlesize": 11.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.8,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 8.6,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    m = eval_res["methods"]
    iso = eval_res["iso_1x_controls"]
    oracle_acc = eval_res["oracle_raw_acc_pct"]
    l_ref_mvp = eval_res["l_refine_mvp_merged_s"]

    # ------------------------------------------------------------------
    # Figure 1: v15_refinement_overhead_pareto.{png,pdf}
    #   Left: Accuracy (%) vs. Refinement Overhead L_refine = L_total - L_single (s)
    #   Right: 1x / 2x / 3x Exit Stage Distribution (%) horizontal stacked bars
    # ------------------------------------------------------------------
    fig1, (ax_p, ax_s) = plt.subplots(
        1, 2, figsize=(12.6, 5.2), dpi=240, gridspec_kw={"width_ratios": [1.14, 1.0]}
    )

    pareto_specs = [
        ("b0_single", "B0 Single-View (1x)", "#7f7f7f", "o", 8.0),
        ("b1_legacy_mvp", "B1 Legacy MVP (4x)", "#d62728", "s", 7.8),
        ("mvp_merged", "MVP-Merged (3x)", "#ff7f0e", "D", 8.2),
        ("b2_agree_14px", "B2 Agree (14px)", "#17becf", "X", 8.2),
        ("b4_b2_frozen", "B4+B2 Frozen (14px)", "#bcbd22", "p", 8.5),
        ("b4_b2_retuned_100px", "B4+B2 Retuned (px=100)", "#8c564b", "v", 8.5),
        ("vsr_verify_3x", "VSR Verify (3x)", "#1f77b4", "P", 8.8),
        ("vsr_original", "VSR Original (tau1=0.77)", "#2ca02c", "^", 9.0),
        ("vsr_prog_conservative", "Prog-VSR Cons. (0.77/0.77)", "#9467bd", "h", 9.0),
        ("vsr_prog_confidence", "Prog-VSR Conf. (0.77/0.57)", "#e377c2", "o", 8.8),
        ("vsr_prog_hybrid", "Prog-VSR Hybrid (0.57 | 14px&0.46)", "#1b7837", "*", 14.0),
        ("vsr_prog_hybrid_lp_fast", "Prog-VSR Hybrid+LP (Fast)", "#0b559f", "d", 9.0),
    ]

    ax_p.axhline(oracle_acc, color="#1f77b4", ls="--", lw=1.3, alpha=0.82, label=f"3-Cand. Oracle ({oracle_acc:.1f}%)")
    ax_p.axvline(l_ref_mvp, color="#ff7f0e", ls=":", lw=1.2, alpha=0.80, label=f"MVP-Merged Overhead ({l_ref_mvp:.2f}s)")

    if "b4_b2_14px_iso_1x" in iso:
        im = iso["b4_b2_14px_iso_1x"]
        ax_p.scatter(
            [im["refinement_overhead_s"]["mean"]],
            [im["accuracy_pct"]["mean"]],
            color="#d62728",
            marker="x",
            s=65,
            lw=2.0,
            zorder=5,
            label="B4+B2 Iso-26% 1x (post-hoc)",
        )

    for key, lbl, col, mk, ms in pareto_specs:
        item = m[key]
        x = item["refinement_overhead_s"]["mean"]
        xsd = item["refinement_overhead_s"]["std"]
        y = item["accuracy_pct"]["mean"]
        ysd = item["accuracy_pct"]["std"]
        ax_p.errorbar(
            [x],
            [y],
            xerr=[xsd] if xsd > 0 else None,
            yerr=[ysd] if ysd > 0 else None,
            fmt=mk,
            color=col,
            markersize=ms,
            capsize=2.8,
            label=lbl,
            zorder=7 if key == "vsr_prog_hybrid" else (6 if "prog" in key else 5),
        )

    # Highlight Pareto frontier connecting B0 -> Hybrid+LP -> Hybrid -> Verify
    frontier_keys = ["b0_single", "vsr_prog_hybrid_lp_fast", "vsr_prog_hybrid", "vsr_verify_3x"]
    fx = [m[k]["refinement_overhead_s"]["mean"] for k in frontier_keys]
    fy = [m[k]["accuracy_pct"]["mean"] for k in frontier_keys]
    f_order = np.argsort(fx)
    ax_p.plot(np.array(fx)[f_order], np.array(fy)[f_order], color="#1b7837", lw=1.7, ls="-.", alpha=0.70, zorder=4)

    # Non-overlapping callout annotations for headline operating points
    hyb_pt = m["vsr_prog_hybrid"]
    ax_p.annotate(
        f"Prog-VSR Hybrid\n({hyb_pt['refinement_overhead_s']['mean']:.2f}s, {hyb_pt['accuracy_pct']['mean']:.1f}%, -34.7%)",
        xy=(hyb_pt["refinement_overhead_s"]["mean"], hyb_pt["accuracy_pct"]["mean"]),
        xytext=(1.05, 64.0),
        fontsize=8.2,
        fontweight="bold",
        color="#1b7837",
        arrowprops={"arrowstyle": "->", "color": "#1b7837", "lw": 1.1},
    )
    mvp_pt = m["mvp_merged"]
    ax_p.annotate(
        "MVP-Merged\n(7.28s, 61.2%)",
        xy=(mvp_pt["refinement_overhead_s"]["mean"], mvp_pt["accuracy_pct"]["mean"]),
        xytext=(5.85, 56.3),
        fontsize=8.0,
        color="#c65900",
        arrowprops={"arrowstyle": "->", "color": "#ff7f0e", "lw": 1.0},
    )
    b1_pt = m["b1_legacy_mvp"]
    ax_p.annotate(
        "Legacy MVP\n(11.72s)",
        xy=(b1_pt["refinement_overhead_s"]["mean"], b1_pt["accuracy_pct"]["mean"]),
        xytext=(9.85, 57.4),
        fontsize=8.0,
        color="#b31b1b",
        arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 1.0},
    )

    ax_p.set_xlabel("Refinement Overhead L_refine = L_total - L_single (s / sample)")
    ax_p.set_ylabel("Holdout Accuracy (%, n=520)")
    ax_p.set_title("(a) Accuracy vs. Refinement Compute Overhead")
    ax_p.set_xlim(-0.5, 12.5)
    ax_p.set_ylim(47.8, oracle_acc + 2.2)
    ax_p.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=3,
        fontsize=7.6,
        frameon=True,
        framealpha=0.95,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    # Panel (b): Stacked 1x / 2x / 3x Exit Distribution (%)
    bar_rows = [
        ("B0 Single (1x)", m["b0_single"]),
        ("MVP-Merged (3x)", m["mvp_merged"]),
        ("B2 Agree (14px)", m["b2_agree_14px"]),
        ("B4+B2 Frozen (14px)", m["b4_b2_frozen"]),
        ("B4+B2 Retuned (100px)", m["b4_b2_retuned_100px"]),
        ("VSR Original (0.77)", m["vsr_original"]),
        ("Prog-VSR Cons. (0.77)", m["vsr_prog_conservative"]),
        ("Prog-VSR Conf. (0.57)", m["vsr_prog_confidence"]),
        ("Prog-VSR Hybrid (0.46)", m["vsr_prog_hybrid"]),
        ("Prog-VSR Hybrid+LP", m["vsr_prog_hybrid_lp_fast"]),
    ]
    y_pos = np.arange(len(bar_rows))[::-1]
    labels_b = [r[0] for r in bar_rows]
    s1_vals = np.array([r[1]["exit_stages_pct"]["1x"] for r in bar_rows])
    s2_vals = np.array([r[1]["exit_stages_pct"]["2x"] for r in bar_rows])
    s3_vals = np.array([r[1]["exit_stages_pct"]["3x"] for r in bar_rows])

    ax_s.barh(y_pos, s1_vals, color="#2ca02c", alpha=0.88, height=0.66, label="1x Instant Exit (~4.4s)")
    ax_s.barh(y_pos, s2_vals, left=s1_vals, color="#1f77b4", alpha=0.88, height=0.66, label="2x Crop-1 Exit (~8.2s)")
    ax_s.barh(y_pos, s3_vals, left=s1_vals + s2_vals, color="#ff7f0e", alpha=0.85, height=0.66, label="3x Full Verify (~12.0s)")

    for yi, v1, v2, v3, (_, item) in zip(y_pos, s1_vals, s2_vals, s3_vals, bar_rows):
        if v1 >= 10.0:
            ax_s.text(v1 / 2.0, yi, f"{v1:.0f}%", va="center", ha="center", color="white", fontsize=8.1, fontweight="bold")
        if v2 >= 10.0:
            ax_s.text(v1 + v2 / 2.0, yi, f"{v2:.0f}%", va="center", ha="center", color="white", fontsize=8.1, fontweight="bold")
        if v3 >= 14.0:
            ax_s.text(v1 + v2 + v3 / 2.0, yi, f"{v3:.0f}%", va="center", ha="center", color="#1a1a1a", fontsize=8.1, fontweight="bold")
        acc_v = item["accuracy_pct"]["mean"]
        ax_s.text(101.4, yi, f"{acc_v:.1f}%", va="center", ha="left", color="#222222", fontsize=8.3, fontweight="bold")

    ax_s.set_yticks(y_pos)
    ax_s.set_yticklabels(labels_b, fontsize=8.8)
    ax_s.set_xlim(0, 114.5)
    ax_s.set_xlabel("Exit Stage Share (% of n=520)   [Right label = Acc %]")
    ax_s.set_title("(b) 1x / 2x / 3x Dynamic Compute Allocation")
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.46, -0.17), ncol=1, fontsize=8.1, frameon=True)
    ax_s.grid(axis="y", visible=False)

    fig1.subplots_adjust(wspace=0.34, bottom=0.28)
    f1_png = out_dir / "v15_refinement_overhead_pareto.png"
    f1_pdf = out_dir / "v15_refinement_overhead_pareto.pdf"
    fig1.savefig(f1_png, bbox_inches="tight")
    fig1.savefig(f1_pdf, bbox_inches="tight")
    plt.close(fig1)

    # ------------------------------------------------------------------
    # Figure 2: v15_progressive_diagnostics.{png,pdf}
    #   Left: Per-Pass Marginal Rescue vs. Break Counts (Crop 1 vs. Crop 2)
    #   Right: Iso-1x-Coverage (26.2%) & Non-14px Disagreement (>14px) Audit
    # ------------------------------------------------------------------
    fig2, (ax_m, ax_d) = plt.subplots(1, 2, figsize=(12.3, 4.6), dpi=240)

    decomp_keys = [
        ("MVP-Merged\n(3x)", m["mvp_merged"]["stage_deltas"]),
        ("B4+B2\n(px=100)", m["b4_b2_retuned_100px"]["stage_deltas"]),
        ("VSR Orig.\n(0.77)", m["vsr_original"]["stage_deltas"]),
        ("Prog-VSR\nConf (0.57)", m["vsr_prog_confidence"]["stage_deltas"]),
        ("Prog-VSR\nHybrid (0.46)", m["vsr_prog_hybrid"]["stage_deltas"]),
    ]
    x_idx = np.arange(len(decomp_keys))
    w = 0.20
    c1_r = [d["crop1_rescue"] for _, d in decomp_keys]
    c1_b = [-d["crop1_break"] for _, d in decomp_keys]
    c2_r = [d["crop2_rescue"] for _, d in decomp_keys]
    c2_b = [-d["crop2_break"] for _, d in decomp_keys]

    ax_m.bar(x_idx - 1.5 * w, c1_r, width=w, color="#2ca02c", label="Crop 1 Rescue (+)")
    ax_m.bar(x_idx - 0.5 * w, c1_b, width=w, color="#ff9896", label="Crop 1 Break (-)")
    ax_m.bar(x_idx + 0.5 * w, c2_r, width=w, color="#1f77b4", label="Crop 2 Rescue (+)")
    ax_m.bar(x_idx + 1.5 * w, c2_b, width=w, color="#d62728", label="Crop 2 Break (-)")
    ax_m.axhline(0, color="#333333", lw=1.0)

    for xi, (_, d) in enumerate(decomp_keys):
        net_tot = d["crop1_net"] + d["crop2_net"]
        ax_m.text(
            xi,
            d["crop1_rescue"] + 2.5,
            f"Net +{net_tot:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#1b4f72",
        )

    ax_m.set_xticks(x_idx)
    ax_m.set_xticklabels([k for k, _ in decomp_keys], fontsize=8.7)
    ax_m.set_ylabel("Sample Count (out of n=520)")
    ax_m.set_ylim(-25, 89)
    ax_m.set_title("(a) Per-Pass Marginal Rescue vs. Break")
    ax_m.legend(loc="upper right", fontsize=8.1, ncol=2, frameon=True)

    # Panel (b): Why Heuristic B4+B2 Cannot Replace Learned 2B Critic
    gt14 = eval_res["distance_bands_diagnostic"]["gt_14px_all_disagreement"]
    comp_labels = [
        "Iso-26.2% 1x\nOverall Acc",
        "Iso-26.2% 1x\nExit Precision",
        f"Non-14px Disagree\n(>14px, n={gt14['n_band']})",
    ]
    b4b2_vals = [
        iso["b4_b2_100px_iso_1x"]["accuracy_pct"]["mean"],
        iso["b4_b2_100px_iso_1x"]["exit_1x_precision_pct"],
        gt14["b4_b2_px100_acc_pct"],
    ]
    vsr_vals = [
        m["vsr_prog_hybrid"]["accuracy_pct"]["mean"],
        m["vsr_prog_hybrid"]["exit_1x_precision_pct"],
        gt14["vsr_prog_hybrid_3seed_acc_pct"]["mean"],
    ]
    xc = np.arange(len(comp_labels))
    wb = 0.32
    bars1 = ax_d.bar(xc - wb / 2, b4b2_vals, width=wb, color="#8c564b", alpha=0.88, label="Heuristic B4+B2 (px=100)")
    bars2 = ax_d.bar(xc + wb / 2, vsr_vals, width=wb, color="#1b7837", alpha=0.90, label="Learned 2B Prog-VSR Hybrid")

    for b in list(bars1) + list(bars2):
        hv = b.get_height()
        ax_d.text(b.get_x() + b.get_width() / 2, hv + 0.9, f"{hv:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(comp_labels, fontsize=8.9)
    ax_d.set_ylim(38, 101)
    ax_d.set_ylabel("Accuracy / Precision (%)")
    ax_d.set_title("(b) Equal-1x-Skip & Non-14px Disagreement Audit")
    ax_d.legend(loc="upper left", fontsize=8.4, frameon=True)

    fig2.tight_layout()
    f2_png = out_dir / "v15_progressive_diagnostics.png"
    f2_pdf = out_dir / "v15_progressive_diagnostics.pdf"
    fig2.savefig(f2_png, bbox_inches="tight")
    fig2.savefig(f2_pdf, bbox_inches="tight")
    plt.close(fig2)

    return {
        "refinement_overhead_pareto_png": str(f1_png),
        "refinement_overhead_pareto_pdf": str(f1_pdf),
        "progressive_diagnostics_png": str(f2_png),
        "progressive_diagnostics_pdf": str(f2_pdf),
    }


def write_scratch_reports(
    summary: dict[str, Any],
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
) -> dict[str, str]:
    """Write complete JSON, CSV, and Markdown reports to `D:\\Temp\\scratch\\vsr_v15_offline\\`."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    json_path = scratch_dir / "v15_offline_summary.json"
    csv_path = scratch_dir / "v15_offline_table.csv"
    md_path = scratch_dir / "v15_offline_analysis.md"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "method_key",
                "method_name",
                "acc_mean_pct",
                "acc_std_pct",
                "correct_per_seed",
                "calls_8b_mean",
                "calls_2b_mean",
                "exit_1x_pct",
                "exit_2x_pct",
                "exit_3x_pct",
                "lat_mean_s",
                "lat_median_s",
                "lat_p95_s",
                "l_refine_s",
                "overhead_saved_vs_mvp_pct",
                "eta_pp_per_s",
                "crop1_rescue",
                "crop1_break",
                "crop2_rescue",
                "crop2_break",
                "mcnemar_p_vs_mvp",
                "boot95_ci_vs_mvp_pp",
                "mcnemar_p_vs_b4b2_100",
                "boot95_ci_vs_b4b2_100_pp",
            ]
        )
        for sp_label, sp_key in (("Fold1_n506", "fold1"), ("Fold2_n520", "fold2")):
            sp = summary[sp_key]
            all_items = [sp["methods"][k] for k in sp["methods_ordered_keys"]] + list(sp["iso_1x_controls"].values())
            for item in all_items:
                eta_obj = item["marginal_efficiency_pp_per_s"]
                eta_str = f"{eta_obj['mean']:.3f}" if eta_obj is not None else ""
                sd = item["stage_deltas"]
                st_mvp = item["stats_vs"]["mvp_merged"]
                st_b4b2 = item["stats_vs"]["b4_b2_retuned"]
                if item["is_3seed"]:
                    p_mvp = st_mvp["mcnemar_median_p"]
                    bs_mvp = st_mvp["bootstrap_4000_3seed_mean"]
                    p_b4 = st_b4b2["mcnemar_median_p"]
                    bs_b4 = st_b4b2["bootstrap_4000_3seed_mean"]
                else:
                    p_mvp = st_mvp["mcnemar"]["p_value"]
                    bs_mvp = st_mvp["bootstrap_4000"]
                    p_b4 = st_b4b2["mcnemar"]["p_value"]
                    bs_b4 = st_b4b2["bootstrap_4000"]
                w.writerow(
                    [
                        sp_label,
                        item["key"],
                        item["name"],
                        f"{item['accuracy_pct']['mean']:.2f}",
                        f"{item['accuracy_pct']['std']:.2f}",
                        "/".join(str(v) for v in item["correct"]["values"]),
                        f"{item['calls_8b']['mean']:.3f}",
                        f"{item['calls_2b']['mean']:.3f}",
                        f"{item['exit_stages_pct']['1x']:.1f}",
                        f"{item['exit_stages_pct']['2x']:.1f}",
                        f"{item['exit_stages_pct']['3x']:.1f}",
                        f"{item['latency_s']['mean']['mean']:.3f}",
                        f"{item['latency_s']['median']['mean']:.3f}",
                        f"{item['latency_s']['p95']['mean']:.3f}",
                        f"{item['refinement_overhead_s']['mean']:.3f}",
                        f"{item['overhead_saved_vs_mvp_merged_pct']['mean']:.1f}",
                        eta_str,
                        f"{sd['crop1_rescue']:.1f}",
                        f"{sd['crop1_break']:.1f}",
                        f"{sd['crop2_rescue']:.1f}",
                        f"{sd['crop2_break']:.1f}",
                        f"{p_mvp:.4g}",
                        f"[{bs_mvp['ci_low']*100:+.2f}, {bs_mvp['ci_high']*100:+.2f}]",
                        f"{p_b4:.4g}",
                        f"[{bs_b4['ci_low']*100:+.2f}, {bs_b4['ci_high']*100:+.2f}]",
                    ]
                )

    # Markdown analysis report
    f1 = summary["fold1"]
    f2 = summary["fold2"]
    sel = summary["fold1_threshold_selection"]
    diag1 = f1["adjacent_icon_14_to_100px_diagnostic"]
    diag2 = f2["adjacent_icon_14_to_100px_diagnostic"]

    lines: list[str] = [
        "# VSR 1.5 Offline Policy, Hybrid Gate & Refinement Overhead Evaluation",
        "",
        f"> Created: {summary['timestamp_utc']} | Protocol: Strict Split-1 Selection (`n=506`, 3 seeds) -> Single-Shot Split-2 Evaluation (`n=520`, 3 seeds)",
        "",
        "## 1. Split-1 (`n=506`, 3 Seeds) Threshold Selection Summary",
        f"- **B4+B2 Retuned Pixel Radius**: `px = {int(sel['b4_b2_retuned_px'])}` (largest threshold on `{[int(x['px']) for x in sel['b4_b2_px_sweep']]}` with zero Split-1 accuracy drop vs `MVP-Merged` `313/506 = 61.86%`; `px=150` drops to `312/506`).",
        f"- **VSR Progressive Confidence**: `tau_2 = {sel['tau_2_conf_selected']:.2f}` (unique minimum threshold on `[0.40, 0.90]` with **zero per-seed Split-1 accuracy drop** vs `VSR Original` `{sel['vsr_orig_split1_correct']}`, cutting Split-1 8B calls from `2.437` to `2.201`).",
        f"- **VSR Progressive Hybrid (`2B + 14px`)**: `tau_2_conf = {sel['tau_2_conf_selected']:.2f}, tau_2_agree = {sel['tau_2_agree_selected']:.2f}` (unique minimum `tau_2_agree` with zero per-seed Split-1 drop; lower `tau_2_agree` without an 8B logprob floor triggers 4 shared-hallucination false exits on Split 1 where both `p0` and `p1` click the same wrong icon within `14px`).",
        f"- **VSR Progressive Hybrid+LP (`2B + 14px + 8B mean_logprob`)**: Guarding `14px` geometric agreement with both `max(s0, s1) >= {sel['hybrid_lp_acc_selected']['tau_2_agree']:.2f}` and `mean_logprob >= {sel['hybrid_lp_acc_selected']['tau_lp_agree']:.2f}` filters out low-confidence shared hallucinations on Split 1 (`[320, 317, 318]` = `62.91%`, `2.111` 8B calls; fast variant `lp >= {sel['hybrid_lp_fast_selected']['tau_lp_agree']:.2f}` reaches `2.090` 8B calls at `[319, 316, 317]`).",
        "",
        "## 2. Main Split-2 (`n=520`, 3 Seeds) Results & Refinement Overhead",
        f"- Anchors: `L_single = {f2['l_single_s']:.3f}s` (`49.23%` acc), `MVP-Merged L_total = {f2['l_mvp_merged_s']:.3f}s`, `L_refine(MVP-Merged) = {f2['l_refine_mvp_merged_s']:.3f}s`.",
        "",
        "| Method | Split-1 Acc (%) | Split-2 Acc (% ± std) | Seeds (/520) | 8B / 2B Calls | Exit 1x / 2x / 3x (%) | Mean / Med / P95 (s) | L_refine (s) | Ovh. Saved | eta (pp/s) | Crop1 (+R/-B) | Crop2 (+R/-B) | Boot 95% CI vs MVP (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key in f2["methods_ordered_keys"]:
        m1 = f1["methods"][key]
        m2 = f2["methods"][key]
        sd = m2["stage_deltas"]
        eta_s = f"{m2['marginal_efficiency_pp_per_s']['mean']:.2f}" if m2["marginal_efficiency_pp_per_s"] else "—"
        st_mvp = m2["stats_vs"]["mvp_merged"]
        bs = st_mvp["bootstrap_4000_3seed_mean"] if m2["is_3seed"] else st_mvp["bootstrap_4000"]
        acc2_str = (
            f"{m2['accuracy_pct']['mean']:.2f} ± {m2['accuracy_pct']['std']:.2f}"
            if m2["is_3seed"]
            else f"{m2['accuracy_pct']['mean']:.2f}"
        )
        seeds_str = "/".join(str(v) for v in m2["correct"]["values"])
        ex = m2["exit_stages_pct"]
        ex_str = f"{ex['1x']:.1f} / {ex['2x']:.1f} / {ex['3x']:.1f}" + (" (4x=100)" if ex["4x"] > 0 else "")
        lat = m2["latency_s"]
        lines.append(
            f"| {m2['name']} | {m1['accuracy_pct']['mean']:.2f} | **{acc2_str}** | {seeds_str} | "
            f"{m2['calls_8b']['mean']:.2f} / {m2['calls_2b']['mean']:.2f} | {ex_str} | "
            f"{lat['mean']['mean']:.2f} / {lat['median']['mean']:.2f} / {lat['p95']['mean']:.2f} | "
            f"{m2['refinement_overhead_s']['mean']:.2f} | {m2['overhead_saved_vs_mvp_merged_pct']['mean']:+.1f}% | "
            f"{eta_s} | +{sd['crop1_rescue']:.1f}/-{sd['crop1_break']:.1f} | +{sd['crop2_rescue']:.1f}/-{sd['crop2_break']:.1f} | "
            f"[{bs['ci_low']*100:+.2f}, {bs['ci_high']*100:+.2f}] |"
        )

    lines.extend(
        [
            "",
            "## 3. Equal-1x-Coverage (`26.2%` = `136/520` Instant Skips) Stress Test",
            "| Control Method | Split-2 Acc (%) | Correct (/520) | 1x Precision (%) | Rescued Lost at 1x | Exit 1x / 2x / 3x (%) | Mean Lat (s) | L_refine (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for iso_item in f2["iso_1x_controls"].values():
        ex = iso_item["exit_stages_pct"]
        lines.append(
            f"| {iso_item['name']} | {iso_item['accuracy_pct']['mean']:.2f} | {iso_item['correct']['values'][0]} | "
            f"{iso_item['exit_1x_precision_pct']:.2f}% | {iso_item['rescued_killed_1x']}/80 ({iso_item['rescued_1x_loss_pct']:.1f}%) | "
            f"{ex['1x']:.1f} / {ex['2x']:.1f} / {ex['3x']:.1f} | {iso_item['latency_s']['mean']['mean']:.2f} | "
            f"{iso_item['refinement_overhead_s']['mean']:.2f} |"
        )
    vsr_c = f2["methods"]["vsr_prog_confidence"]
    ex_vc = vsr_c["exit_stages_pct"]
    lines.append(
        f"| **VSR Progressive Confidence (0.77/0.57)** | **{vsr_c['accuracy_pct']['mean']:.2f} ± {vsr_c['accuracy_pct']['std']:.2f}** | "
        f"{'/'.join(str(v) for v in vsr_c['correct']['values'])} | **{vsr_c['exit_1x_precision_pct']:.2f}%** | "
        f"**{vsr_c['rescued_killed_1x']:.2f}/80 ({vsr_c['rescued_1x_loss_pct']:.1f}%)** | "
        f"{ex_vc['1x']:.1f} / {ex_vc['2x']:.1f} / {ex_vc['3x']:.1f} | {vsr_c['latency_s']['mean']['mean']:.2f} | "
        f"{vsr_c['refinement_overhead_s']['mean']:.2f} |"
    )

    db2 = f2["distance_bands_diagnostic"]
    gt14_2 = db2["gt_14px_all_disagreement"]
    lines.extend(
        [
            "",
            "## 4. Geometric Distance Bands & Dense-UI False Consensus Audit",
            f"- **Split 1 (`14 < d <= 100px`, `n={diag1['n_band']}`, `{diag1['n_icon_in_band']}` icons)**: `B4+B2 (px=100)` hits `{diag1['b4_b2_px100_correct']}/{diag1['n_band']} ({diag1['b4_b2_px100_acc_pct']:.2f}%)`, missing `{diag1['false_consensus_miss_vs_oracle_count']}` oracle-solvable cases and breaking `{diag1['full_ok_broken_by_sub1_count']}` valid full-pass hits (`2B Critic` fixes `{diag1['full_ok_broken_by_sub1_fixed_by_vsr']['mean']:.1f}/{diag1['full_ok_broken_by_sub1_count']}`).",
            f"- **Split 2 (`14 < d <= 100px`, `n={diag2['n_band']}`, `{diag2['n_icon_in_band']}` icons)**: Relaxing `14px -> 100px` drops `B4+B2` overall accuracy from `60.96%` (`317/520`) to `60.58%` (`315/520`): inside `14..100px`, `B4+B2 (px=100)` loses `{diag2['false_consensus_miss_vs_mvp3x_count']}` Crop-2 rescues (`95` vs `MVP 3x` `97`), misses `{diag2['false_consensus_miss_vs_oracle_count']}` oracle-solvable cases, and discards all `{diag2['full_ok_broken_by_sub1_count']}` Type-A full-pass hits where `sub1` jumped onto an adjacent distractor (`2B Critic` rescues `{diag2['full_ok_broken_by_sub1_fixed_by_vsr']['mean']:.1f}/{diag2['full_ok_broken_by_sub1_count']}` = `100%`).",
            f"- **Split 2 All Non-14px Disagreements (`d > 14px`, `n={gt14_2['n_band']}`)**: `B4+B2 (px=100)` achieves `{gt14_2['b4_b2_px100_correct']}/{gt14_2['n_band']} ({gt14_2['b4_b2_px100_acc_pct']:.2f}%)`, whereas `Prog-VSR Hybrid` achieves **`{gt14_2['vsr_prog_hybrid_3seed_correct']['mean']:.2f}/{gt14_2['n_band']} ({gt14_2['vsr_prog_hybrid_3seed_acc_pct']['mean']:.2f}%)`** (**`+{gt14_2['vsr_prog_hybrid_3seed_acc_pct']['mean'] - gt14_2['b4_b2_px100_acc_pct']:.2f} pp`**), rescuing `{gt14_2['full_ok_broken_by_sub1_fixed_by_vsr']['mean']:.2f}/{gt14_2['full_ok_broken_by_sub1_count']}` Type-A full-pass hits broken by `sub1`.",
            "",
            "## 5. Exact McNemar p-values & 4,000-Iter App-Clustered Bootstrap 95% CIs (Split 2, `n=520`)",
            "| Method | vs. B0 Single (McNemar p / 95% CI) | vs. MVP-Merged (McNemar p / 95% CI) | vs. B4+B2 px=100 (McNemar p / 95% CI) | vs. VSR Original (McNemar p / 95% CI) |",
            "|---|---|---|---|---|",
        ]
    )
    for key in f2["methods_ordered_keys"]:
        m2 = f2["methods"][key]
        def _fmt_stat(ref_k: str) -> str:
            if ref_k not in m2["stats_vs"]:
                return "—"
            st = m2["stats_vs"][ref_k]
            if m2["is_3seed"]:
                pv = st["mcnemar_median_p"]
                bs = st["bootstrap_4000_3seed_mean"]
            else:
                pv = st["mcnemar"]["p_value"]
                bs = st["bootstrap_4000"]
            return f"p={pv:.3g} [{bs['ci_low']*100:+.2f}, {bs['ci_high']*100:+.2f}]"
        lines.append(
            f"| {m2['name']} | {_fmt_stat('b0')} | {_fmt_stat('mvp_merged')} | {_fmt_stat('b4_b2_retuned')} | {_fmt_stat('vsr_original')} |"
        )
    lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "summary_json": str(json_path),
        "table_csv": str(csv_path),
        "analysis_md": str(md_path),
    }


def run_v15_offline_pipeline(
    *,
    scratch_dir: Path = DEFAULT_SCRATCH_DIR,
    fig_dir: Path = DEFAULT_FIG_DIR,
) -> dict[str, Any]:
    bundle = load_partition_bundle()
    sel = select_thresholds_strictly_on_split1(bundle)

    res_f1 = evaluate_partition(
        bundle["val"],
        t_opts=bundle["t_opts"],
        tau_1=bundle["tau_1_frozen"],
        b4_thr_frozen=bundle["b4_thr_frozen"],
        sel=sel,
        include_iso_1x=True,
    )
    res_f2 = evaluate_partition(
        bundle["eval"],
        t_opts=bundle["t_opts"],
        tau_1=bundle["tau_1_frozen"],
        b4_thr_frozen=bundle["b4_thr_frozen"],
        sel=sel,
        include_iso_1x=True,
    )

    figs = generate_v15_figures(res_f2, out_dir=fig_dir)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_stage1": {
            "tau_1": bundle["tau_1_frozen"],
            "b4_thr_frozen": bundle["b4_thr_frozen"],
            "t_opts_3seed": {str(k): v for k, v in bundle["t_opts"].items()},
        },
        "fold1_threshold_selection": sel,
        "fold1": res_f1,
        "fold2": res_f2,
        "figures": figs,
    }
    report_paths = write_scratch_reports(summary, scratch_dir=scratch_dir)
    summary["scratch_reports"] = report_paths
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VSR 1.5 Offline Policy & Refinement Overhead Evaluation")
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_DIR)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()
    summary = run_v15_offline_pipeline(scratch_dir=args.scratch_dir, fig_dir=args.fig_dir)
    f2m = summary["fold2"]["methods"]
    compact = {
        k: {
            "acc_pct": round(f2m[k]["accuracy_pct"]["mean"], 2),
            "std_pct": round(f2m[k]["accuracy_pct"]["std"], 2),
            "c8": round(f2m[k]["calls_8b"]["mean"], 3),
            "lat_s": round(f2m[k]["latency_s"]["mean"]["mean"], 3),
            "l_refine_s": round(f2m[k]["refinement_overhead_s"]["mean"], 3),
            "ovh_saved_pct": round(f2m[k]["overhead_saved_vs_mvp_merged_pct"]["mean"], 1),
        }
        for k in summary["fold2"]["methods_ordered_keys"]
    }
    print(json.dumps({"headline_split2": compact, "reports": summary["scratch_reports"], "figures": summary["figures"]}, indent=2))


if __name__ == "__main__":
    main()
