"""Phase 2 Final Holdout (Fold 2, n=520) Evaluator: 3-Seed Metrics, Statistics & Publication Figures.

Protocol & Post-Hoc Boundary:
- VSR's operating thresholds (`tau_exit=0.77`, per-seed Fold-1 `T_opt`), `B4` Fold-1 threshold (`-0.167`),
  and calibrated `B3` (`T*=2.35`, `tau=0.89`) are frozen strictly on Fold 1 without touching Fold 2.
- Two additional diagnostic controls (`b4_iso_coverage_26pct` matched to 136 Holdout skips and
  `escalation_3seed` lowest-25% Holdout cut) are explicitly post-hoc Holdout analyses added after the
  initial Holdout evaluation to provide equal-coverage and failure-detection diagnostics.
- Never mutates Phase 1 Dev artifacts (`dev_*.jsonl`, `dev_evaluation_summary.json`).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

VSR_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_ALL_MANIFEST = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
DEFAULT_DEV_SUMMARY = VSR_ROOT / "artifacts" / "dev_evaluation_summary.json"
DEFAULT_P2_DIR = VSR_ROOT / "artifacts" / "phase2_holdout"

from src.evaluate import (
    _compute_b2_agreement_baseline,
    _qwen_smart_resize,
    app_clustered_bootstrap,
    calibration_metrics,
    exact_mcnemar,
)
from src.vsr_policy import is_point_in_bbox, sigmoid_temp


def load_holdout_records(
    all_manifest: Path = DEFAULT_ALL_MANIFEST,
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> list[dict[str, Any]]:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    holdout_groups = set(splits["holdout_groups"])
    all_rows = [json.loads(ln) for ln in all_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    recs = [r for r in all_rows if int(r["fold"]) == 2]
    assert len(recs) == 520, f"Expected 520 Fold 2 records, got {len(recs)}"
    for r in recs:
        assert r["split_role"] == "holdout"
        assert r["app_group"] in holdout_groups
    return recs


def _load_jsonl_by_id(path: Path, expected_n: int = 520) -> dict[str, dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == expected_n, f"Expected {expected_n} rows in {path}, got {len(rows)}"
    by_id = {str(r["sample_id"]): r for r in rows}
    assert len(by_id) == expected_n, f"Duplicate sample_ids in {path}"
    return by_id


def replay_holdout_vsr(
    records: Sequence[dict[str, Any]],
    logits_by_id: dict[str, dict[str, Any]],
    *,
    temperature: float,
    tau_exit: float,
    mode: str = "verify_skip",
    use_centroid: bool = False,
) -> dict[str, Any]:
    """Replay Verify or Verify+Skip strictly on Holdout Fold 2 using frozen Fold 1 T* and tau_exit."""
    assert mode in ("verify", "verify_skip"), f"Unsupported holdout mode: {mode}"
    n = len(records)
    correct_vec: list[int] = []
    calls_8b_vec: list[int] = []
    calls_2b_vec: list[int] = []
    skip_flags: list[int] = []
    skip_correct: list[int] = []
    rescued_total = 0
    rescued_killed_by_skip = 0
    rescued_kept = 0
    type_a_total = 0
    type_a_fixed = 0
    per_sample: list[dict[str, Any]] = []

    slots_verify = ("full", "sub1", "sub2", "centroid") if use_centroid else ("full", "sub1", "sub2")

    for rec in records:
        sid = str(rec["sample_id"])
        row = logits_by_id[sid]
        slots = row["slots"]
        bbox = rec["target_bbox"]

        full_ok = bool(rec["full_ok"])
        final_ok = bool(rec["final_ok"])
        is_rescued = (not full_ok) and final_ok
        is_type_a = full_ok and (not final_ok)
        if is_rescued:
            rescued_total += 1
        if is_type_a:
            type_a_total += 1

        s_full = float(sigmoid_temp(float(slots["full"]["logit_margin"]), temperature))
        did_skip = (mode == "verify_skip") and (s_full >= tau_exit)

        if did_skip:
            chosen_slot = "full"
            chosen_pt = slots["full"]["point"]
            ok = bool(is_point_in_bbox(chosen_pt, bbox))
            c8 = 1
            c2 = 1
            skip_flags.append(1)
            skip_correct.append(int(ok))
            if is_rescued:
                rescued_killed_by_skip += 1
        else:
            # Count unique points evaluated by 2B among active slots
            seen_keys = {tuple(slots[k]["rounded_point"]) for k in slots_verify}
            best_slot = max(slots_verify, key=lambda k: float(sigmoid_temp(float(slots[k]["logit_margin"]), temperature)))
            chosen_slot = best_slot
            chosen_pt = slots[best_slot]["point"]
            ok = bool(is_point_in_bbox(chosen_pt, bbox))
            c8 = 3
            c2 = len(seen_keys)
            skip_flags.append(0)

        if is_rescued and ok:
            rescued_kept += 1
        if is_type_a and ok:
            type_a_fixed += 1

        correct_vec.append(int(ok))
        calls_8b_vec.append(c8)
        calls_2b_vec.append(c2)
        per_sample.append(
            {
                "sample_id": sid,
                "app_group": str(rec["app_group"]),
                "skipped": bool(did_skip),
                "chosen_slot": chosen_slot,
                "correct": bool(ok),
                "calls_8b": c8,
                "calls_2b": c2,
                "s_full": s_full,
            }
        )

    n_skip = int(sum(skip_flags))
    return {
        "n": n,
        "correct_count": int(sum(correct_vec)),
        "accuracy": float(sum(correct_vec)) / float(max(1, n)),
        "correct_vec": correct_vec,
        "calls_8b_mean": float(np.mean(calls_8b_vec)),
        "calls_2b_mean": float(np.mean(calls_2b_vec)),
        "calls_pairs": list(zip(calls_8b_vec, calls_2b_vec)),
        "skip_count": n_skip,
        "skip_rate": float(n_skip) / float(max(1, n)),
        "early_exit_precision": (float(sum(skip_correct)) / float(n_skip)) if n_skip > 0 else float("nan"),
        "rescued_total": rescued_total,
        "rescued_killed_by_skip": rescued_killed_by_skip,
        "rescued_skip_loss_rate": float(rescued_killed_by_skip) / float(max(1, rescued_total)),
        "rescued_kept": rescued_kept,
        "type_a_total": type_a_total,
        "type_a_fixed": type_a_fixed,
        "per_sample": per_sample,
    }


def replay_holdout_b4(
    records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    *,
    signal: str,
    threshold: float,
) -> dict[str, Any]:
    n = len(records)
    correct_vec: list[int] = []
    calls_8b_vec: list[int] = []
    skip_count = 0
    skip_correct = 0
    rescued_total = 0
    rescued_killed = 0

    for rec in records:
        sid = str(rec["sample_id"])
        val = float(b4_by_id[sid][signal])
        full_ok = bool(rec["full_ok"])
        final_ok = bool(rec["final_ok"])
        is_rescued = (not full_ok) and final_ok
        if is_rescued:
            rescued_total += 1
        if val >= threshold:
            skip_count += 1
            ok = full_ok
            skip_correct += int(ok)
            if is_rescued:
                rescued_killed += 1
            c8 = 1
        else:
            ok = final_ok
            c8 = 3
        correct_vec.append(int(ok))
        calls_8b_vec.append(c8)

    return {
        "n": n,
        "correct_count": int(sum(correct_vec)),
        "accuracy": float(sum(correct_vec)) / float(max(1, n)),
        "correct_vec": correct_vec,
        "calls_8b_mean": float(np.mean(calls_8b_vec)),
        "calls_2b_mean": 0.0,
        "calls_pairs": [(c, 0) for c in calls_8b_vec],
        "skip_count": skip_count,
        "skip_rate": float(skip_count) / float(max(1, n)),
        "early_exit_precision": (float(skip_correct) / float(skip_count)) if skip_count > 0 else float("nan"),
        "rescued_total": rescued_total,
        "rescued_killed_by_skip": rescued_killed,
        "rescued_skip_loss_rate": float(rescued_killed) / float(max(1, rescued_total)),
    }


def compute_holdout_calibration(
    records: Sequence[dict[str, Any]],
    logits_by_id: dict[str, dict[str, Any]],
    temperature: float,
) -> dict[str, Any]:
    margins: list[float] = []
    labels: list[int] = []
    for rec in records:
        slots = logits_by_id[str(rec["sample_id"])]["slots"]
        seen: dict[tuple[int, int], tuple[float, int]] = {}
        for sname in ("full", "sub1", "sub2", "centroid"):
            sd = slots[sname]
            rkey = (int(sd["rounded_point"][0]), int(sd["rounded_point"][1]))
            lbl = 1 if bool(sd["in_bbox"]) else 0
            if rkey not in seen:
                seen[rkey] = (float(sd["logit_margin"]), lbl)
            elif lbl == 1:
                seen[rkey] = (float(sd["logit_margin"]), 1)
        for mv, lv in seen.values():
            margins.append(mv)
            labels.append(lv)
    probs = [float(sigmoid_temp(m, temperature)) for m in margins]
    res = calibration_metrics(probs, labels)
    res["n_unique_candidates"] = len(margins)
    return res


def simulate_holdout_latencies_ms(
    records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    calls_pairs: Sequence[tuple[int, int]],
    *,
    crop_ms: float,
    critic_ms: float,
    legacy_extra_full: bool = False,
) -> dict[str, float]:
    lats: list[float] = []
    for rec, (c8, c2) in zip(records, calls_pairs):
        full_ms = float(b4_by_id[str(rec["sample_id"])]["latency_ms"])
        if legacy_extra_full:
            total = 2.0 * full_ms + max(0, c8 - 2) * crop_ms + c2 * critic_ms
        else:
            total = full_ms + max(0, c8 - 1) * crop_ms + c2 * critic_ms
        lats.append(total)
    arr = np.asarray(lats, dtype=np.float64)
    return {
        "mean_s": float(np.mean(arr) / 1000.0),
        "median_s": float(np.median(arr) / 1000.0),
        "p95_s": float(np.percentile(arr, 95) / 1000.0),
    }


def compute_holdout_visual_tokens(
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
            t8 = 2.0 * full_tok + max(0, c8 - 2) * crop_tokens
        else:
            t8 = full_tok + max(0, c8 - 1) * crop_tokens
        t8_list.append(t8)
        t2_list.append(float(c2) * critic_tokens)
    return {
        "mean_8b_tokens": float(np.mean(t8_list)),
        "mean_2b_tokens": float(np.mean(t2_list)),
        "mean_total_tokens": float(np.mean(t8_list) + np.mean(t2_list)),
    }


def mean_std(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def generate_holdout_figures(
    summary: dict[str, Any],
    rc_seeds: dict[str, list[dict[str, float]]],
    rc_b3: list[dict[str, float]],
    rc_b4: list[dict[str, float]],
    out_dir: Path,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11.5,
            "axes.titlesize": 12.2,
            "axes.labelsize": 11.2,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "legend.fontsize": 9.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    # 1. Holdout Risk-Coverage (mean +/- std across 3 seeds vs B3 & B4)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    seed_keys = sorted(rc_seeds.keys())
    n_pts = len(rc_seeds[seed_keys[0]])
    cov_mean = [float(np.mean([rc_seeds[s][i]["skip_rate"] * 100.0 for s in seed_keys])) for i in range(n_pts)]
    prec_mean = [float(np.nanmean([rc_seeds[s][i]["early_exit_precision"] * 100.0 for s in seed_keys])) for i in range(n_pts)]
    prec_std = [float(np.nanstd([rc_seeds[s][i]["early_exit_precision"] * 100.0 for s in seed_keys], ddof=1)) for i in range(n_pts)]
    loss_mean = [float(np.mean([rc_seeds[s][i]["rescued_skip_loss_rate"] * 100.0 for s in seed_keys])) for i in range(n_pts)]
    loss_std = [float(np.std([rc_seeds[s][i]["rescued_skip_loss_rate"] * 100.0 for s in seed_keys], ddof=1)) for i in range(n_pts)]

    # Sort by coverage ascending for clean curves
    order = np.argsort(cov_mean)
    cm = np.array(cov_mean)[order]
    pm = np.array(prec_mean)[order]
    ps = np.array(prec_std)[order]
    lm = np.array(loss_mean)[order]
    ls = np.array(loss_std)[order]

    ax1.plot(cm, pm, color="#1f77b4", lw=2.5, label="VSR LoRA (3-seed)")
    ax1.fill_between(cm, pm - ps, np.minimum(100.0, pm + ps), color="#1f77b4", alpha=0.18)

    b3_cov = [p["skip_rate"] * 100.0 for p in rc_b3 if p["skip_count"] >= 5]
    b3_prec = [p["early_exit_precision"] * 100.0 for p in rc_b3 if p["skip_count"] >= 5]
    ax1.plot(b3_cov, b3_prec, color="#d62728", lw=1.9, ls="--", label="B3 Zero-Shot (uncal.)")

    b4_cov = [p["skip_rate"] * 100.0 for p in rc_b4 if p["skip_count"] >= 5]
    b4_prec = [p["early_exit_precision"] * 100.0 for p in rc_b4 if p["skip_count"] >= 5]
    ax1.plot(b4_cov, b4_prec, color="#ff7f0e", lw=2.0, ls=":", label="B4 Mean Logprob")

    op = summary["vsr_3seed_verify_skip"]
    ax1.scatter(
        [op["skip_rate"]["mean"] * 100.0],
        [op["early_exit_precision"]["mean"] * 100.0],
        color="#2ca02c",
        s=95,
        zorder=6,
        label=f"VSR tau={summary['frozen_thresholds']['tau_exit']:.2f} (26.2%, 91.0%)",
    )
    b3_fair_m = summary["methods"].get("b3_calibrated_fair")
    if b3_fair_m:
        ax1.scatter(
            [b3_fair_m["skip_rate"] * 100.0],
            [b3_fair_m["early_exit_precision"] * 100.0],
            color="#9467bd",
            marker="D",
            s=78,
            zorder=6,
            label=f"B3 Cal. (14.0%, 91.8%)",
        )
    ax1.axhline(95.0, color="#666666", lw=1.3, ls="-.", label="95% Fold-1 Target")
    ax1.set_title("Holdout (n=520): Early-Exit Precision vs. Coverage")
    ax1.set_xlabel("Early-Exit Coverage (%)")
    ax1.set_ylabel("Early-Exit Precision (%)")
    ax1.set_ylim(55, 102)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, framealpha=0.92)

    ax2.plot(cm, lm, color="#1f77b4", lw=2.5, label="VSR LoRA (3-seed)")
    ax2.fill_between(cm, np.maximum(0.0, lm - ls), lm + ls, color="#1f77b4", alpha=0.18)
    b4_loss = [p["rescued_skip_loss_rate"] * 100.0 for p in rc_b4 if p["skip_count"] >= 5]
    ax2.plot(b4_cov, b4_loss, color="#ff7f0e", lw=2.0, ls=":", label="B4 Mean Logprob")
    ax2.scatter(
        [op["skip_rate"]["mean"] * 100.0],
        [op["rescued_skip_loss_rate"]["mean"] * 100.0],
        color="#2ca02c",
        s=95,
        zorder=6,
        label=f"VSR tau={summary['frozen_thresholds']['tau_exit']:.2f}",
    )
    if b3_fair_m:
        ax2.scatter(
            [b3_fair_m["skip_rate"] * 100.0],
            [b3_fair_m["rescued_skip_loss_rate"] * 100.0],
            color="#9467bd",
            marker="D",
            s=78,
            zorder=6,
            label="B3 Cal. (Fold-1 T*, tau)",
        )
    ax2.axhline(10.0, color="#d62728", lw=1.3, ls="-.", label="10% Safety Reference")
    ax2.set_title("Holdout (n=520): False Early-Exit on 80 MVP-Rescued")
    ax2.set_xlabel("Early-Exit Coverage (%)")
    ax2.set_ylabel("MVP-Rescued Loss Rate (%)")
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    rc_png = out_dir / "holdout_risk_coverage.png"
    rc_pdf = out_dir / "holdout_risk_coverage.pdf"
    fig.savefig(rc_png)
    fig.savefig(rc_pdf)
    plt.close(fig)

    # 2. Holdout Dual Pareto (Accuracy vs 8B Calls & Accuracy vs Est. L4 Latency)
    m = summary["methods"]
    pts = [
        ("B0 Single-View", m["b0_single"]["calls_8b_mean"], m["b0_single"]["latency_s"]["mean_s"], m["b0_single"]["accuracy"] * 100.0, 0.0, "#7f7f7f", "o"),
        ("B1 Legacy MVP (4x)", m["b1_mvp_orig"]["calls_8b_mean"], m["b1_mvp_orig"]["latency_s"]["mean_s"], m["b1_mvp_orig"]["accuracy"] * 100.0, 0.0, "#d62728", "s"),
        ("MVP-Merged (3x)", m["mvp_merged"]["calls_8b_mean"], m["mvp_merged"]["latency_s"]["mean_s"], m["mvp_merged"]["accuracy"] * 100.0, 0.0, "#ff7f0e", "D"),
        ("B2 Agree (14px)", m["b2_agreement_14px"]["calls_8b_mean"], m["b2_agreement_14px"]["latency_s"]["mean_s"], m["b2_agreement_14px"]["accuracy"] * 100.0, 0.0, "#17becf", "X"),
        ("B4+B2 Minimal (no 2B)", m["b4_b2_minimal_cascade"]["calls_8b_mean"], m["b4_b2_minimal_cascade"]["latency_s"]["mean_s"], m["b4_b2_minimal_cascade"]["accuracy"] * 100.0, 0.0, "#bcbd22", "p"),
        ("B3 Calibrated", m["b3_calibrated_fair"]["calls_8b_mean"], m["b3_calibrated_fair"]["latency_s"]["mean_s"], m["b3_calibrated_fair"]["accuracy"] * 100.0, 0.0, "#9467bd", "^"),
        ("B4 Fold-1 thr.", m["b4_logprob"]["calls_8b_mean"], m["b4_logprob"]["latency_s"]["mean_s"], m["b4_logprob"]["accuracy"] * 100.0, 0.0, "#8c564b", "v"),
        ("B4 Iso-26% (post-hoc)", m["b4_iso_coverage_26pct"]["calls_8b_mean"], m["b4_iso_coverage_26pct"]["latency_s"]["mean_s"], m["b4_iso_coverage_26pct"]["accuracy"] * 100.0, 0.0, "#e377c2", "<"),
        ("VSR Verify (3-seed)", summary["vsr_3seed_verify"]["calls_8b_mean"]["mean"], summary["vsr_3seed_verify"]["latency_mean_s"]["mean"], summary["vsr_3seed_verify"]["accuracy"]["mean"] * 100.0, summary["vsr_3seed_verify"]["accuracy"]["std"] * 100.0, "#1f77b4", "P"),
        ("VSR Verify+Skip (3-seed)", op["calls_8b_mean"]["mean"], op["latency_mean_s"]["mean"], op["accuracy"]["mean"] * 100.0, op["accuracy"]["std"] * 100.0, "#2ca02c", "*"),
    ]
    oracle_acc = summary["oracle"]["raw_accuracy"] * 100.0

    def _draw_pareto(ax: Any, use_latency: bool) -> None:
        ax.axhline(oracle_acc, color="#1f77b4", ls="--", lw=1.4, label=f"Raw Oracle ({oracle_acc:.2f}%)")
        for label, c8, lat, acc, acc_sd, col, mk in pts:
            x = lat if use_latency else c8
            ms = 14 if mk == "*" else 8.5
            ax.errorbar([x], [acc], yerr=[acc_sd] if acc_sd > 0 else None, fmt=mk, color=col, markersize=ms, capsize=3, label=label, zorder=5)
        ax.set_xlabel("Estimated L4 Mean Latency (s/sample)" if use_latency else "Mean 8B Inference Calls / Sample")
        ax.set_ylabel("Holdout Accuracy (%, n=520)")
        ax.set_title("Holdout Accuracy vs. Est. Latency" if use_latency else "Holdout Accuracy vs. 8B Calls")
        ax.set_ylim(46, oracle_acc + 3.5)

    fig, (ax_c, ax_l) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=200)
    _draw_pareto(ax_c, False)
    _draw_pareto(ax_l, True)
    handles, labels = ax_c.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9.0, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 1.0))
    pf_pdf = out_dir / "holdout_pareto_frontiers.pdf"
    pf_png = out_dir / "holdout_pareto_frontiers.png"
    fig.savefig(pf_pdf)
    fig.savefig(pf_png)
    plt.close(fig)

    return {
        "risk_coverage_png": str(rc_png),
        "risk_coverage_pdf": str(rc_pdf),
        "pareto_frontiers_pdf": str(pf_pdf),
        "pareto_frontiers_png": str(pf_png),
    }


def run_holdout_evaluation(
    *,
    p2_dir: Path = DEFAULT_P2_DIR,
    all_manifest: Path = DEFAULT_ALL_MANIFEST,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    dev_summary_path: Path = DEFAULT_DEV_SUMMARY,
) -> dict[str, Any]:
    records = load_holdout_records(all_manifest, splits_path)
    dev_sum = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    tau_exit_frozen = float(dev_sum["operating_point"]["tau_exit"])
    if "b4_mean_logprob_threshold" in dev_sum.get("operating_point", {}):
        b4_thr_frozen = float(dev_sum["operating_point"]["b4_mean_logprob_threshold"])
    else:
        import re as _re
        b4_name = str(dev_sum["methods_dev"]["b4_logprob_95p"]["name"])
        m_thr = _re.search(r"th=([-+]?\d+(?:\.\d+)?)", b4_name)
        if not m_thr:
            raise KeyError(f"Cannot parse frozen B4 threshold from dev_evaluation_summary.json: {b4_name!r}")
        b4_thr_frozen = float(m_thr.group(1))

    cal_3seed = json.loads((p2_dir / "fold1_calibration_3seed.json").read_text(encoding="utf-8"))
    b3_by_id = _load_jsonl_by_id(p2_dir / "holdout_b3_logits.jsonl", 520)
    b4_by_id = _load_jsonl_by_id(p2_dir / "holdout_b4_confidence.jsonl", 520)
    lat_3x30 = json.loads((p2_dir / "holdout_latency_3x30.json").read_text(encoding="utf-8"))

    crop_ms = float(lat_3x30["8b_crop"]["across_repeats_mean_ms"])
    critic_ms = float(lat_3x30["2b_crop500_single"]["across_repeats_mean_ms"])
    peak_vram_8b = float(lat_3x30["peak_vram_8b_mb"])
    peak_vram_2b = float(lat_3x30["peak_vram_2b_mb"])

    seeds = (42, 1024, 2026)
    seed_logits = {s: _load_jsonl_by_id(p2_dir / f"holdout_lora_seed{s}_logits.jsonl", 520) for s in seeds}

    apps = [str(r["app_group"]) for r in records]
    b0_vec = [1 if bool(r["full_ok"]) else 0 for r in records]
    b1_vec = [1 if bool(r["final_ok"]) else 0 for r in records]
    oracle_raw_vec = [1 if bool(r["any_ok"]) else 0 for r in records]
    oracle_aug_vec = [1 if (bool(r["any_ok"]) or bool(r["mvp_centroid_candidate"]["in_bbox"])) else 0 for r in records]

    def _pack_fixed(name: str, cvec: list[int], calls_pairs: list[tuple[int, int]], *, legacy_extra: bool = False, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        c8_mean = float(np.mean([a for a, _ in calls_pairs]))
        c2_mean = float(np.mean([b for _, b in calls_pairs]))
        out = {
            "name": name,
            "n": len(cvec),
            "correct": int(sum(cvec)),
            "accuracy": float(sum(cvec)) / float(len(cvec)),
            "calls_8b_mean": c8_mean,
            "calls_2b_mean": c2_mean,
            "latency_s": simulate_holdout_latencies_ms(records, b4_by_id, calls_pairs, crop_ms=crop_ms, critic_ms=critic_ms, legacy_extra_full=legacy_extra),
            "visual_tokens": compute_holdout_visual_tokens(records, b4_by_id, calls_pairs, legacy_extra_full=legacy_extra),
            "mcnemar_vs_b0": exact_mcnemar(b0_vec, cvec),
            "mcnemar_vs_b1": exact_mcnemar(b1_vec, cvec),
            "bootstrap_vs_b0": app_clustered_bootstrap(records, b0_vec, cvec, n_boot=4000, seed=42),
            "bootstrap_vs_b1": app_clustered_bootstrap(records, b1_vec, cvec, n_boot=4000, seed=42),
        }
        if extra:
            out.update(extra)
        return out

    b2_agree = _compute_b2_agreement_baseline(records, 14.0)
    b2_calls_pairs: list[tuple[int, int]] = []
    for _r in records:
        _cm = {c["stage"]: c for c in _r["candidates_raw"]}
        _p0 = _cm["full_image"]["point"]
        _p1 = _cm["subimage_1"]["point"]
        _d = math.hypot(float(_p0[0]) - float(_p1[0]), float(_p0[1]) - float(_p1[1]))
        b2_calls_pairs.append((2 if _d <= 14.0 else 3, 0))
    b3_ver = replay_holdout_vsr(records, b3_by_id, temperature=1.0, tau_exit=1.0, mode="verify")
    b3_vs = replay_holdout_vsr(records, b3_by_id, temperature=1.0, tau_exit=tau_exit_frozen, mode="verify_skip")
    b3_cal = compute_holdout_calibration(records, b3_by_id, 1.0)
    b4_lp = replay_holdout_b4(records, b4_by_id, signal="mean_logprob", threshold=b4_thr_frozen)

    # Fair zero-shot B3 control: fit temperature T* and >=95% precision threshold strictly on Fold 1
    from scipy.optimize import minimize_scalar as _minimize_scalar

    all_rows_manifest = [json.loads(ln) for ln in all_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fold1_records = [r for r in all_rows_manifest if int(r["fold"]) == 1]
    dev_b3_by_id = _load_jsonl_by_id(VSR_ROOT / "artifacts" / "dev_b3_logits.jsonl", 1061)
    f1_z, f1_y = [], []
    for _r in fold1_records:
        _slots = dev_b3_by_id[str(_r["sample_id"])]["slots"]
        _seen: dict[tuple[int, int], tuple[float, float]] = {}
        for _sk in ("full", "sub1", "sub2", "centroid"):
            if _sk in _slots:
                _pt = (int(_slots[_sk]["rounded_point"][0]), int(_slots[_sk]["rounded_point"][1]))
                if _pt not in _seen:
                    _seen[_pt] = (float(_slots[_sk]["logit_margin"]), 1.0 if bool(_slots[_sk]["in_bbox"]) else 0.0)
        for _mv, _lv in _seen.values():
            f1_z.append(_mv)
            f1_y.append(_lv)
    _z_arr = np.asarray(f1_z, dtype=np.float64)
    _y_arr = np.asarray(f1_y, dtype=np.float64)

    def _b3_nll(t_val: float) -> float:
        _p = np.clip(1.0 / (1.0 + np.exp(-np.clip(_z_arr / t_val, -40.0, 40.0))), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(_y_arr * np.log(_p) + (1.0 - _y_arr) * np.log(1.0 - _p)))

    t_b3_fold1 = float(_minimize_scalar(_b3_nll, bounds=(0.1, 10.0), method="bounded").x)
    tau_b3_fold1 = 0.99
    for _idx in range(50, 99):
        _cand_tau = round(_idx / 100.0, 2)
        _rr = replay_holdout_vsr(fold1_records, dev_b3_by_id, temperature=t_b3_fold1, tau_exit=_cand_tau, mode="verify_skip")
        if _rr["skip_count"] > 0 and _rr["early_exit_precision"] >= 0.95:
            tau_b3_fold1 = _cand_tau
            break
    b3_fair_cal = compute_holdout_calibration(records, b3_by_id, t_b3_fold1)
    b3_fair_vs = replay_holdout_vsr(records, b3_by_id, temperature=t_b3_fold1, tau_exit=tau_b3_fold1, mode="verify_skip")

    # Analytical equal-coverage B4 control matched to VSR's Holdout skip rate (~26.15%, 136/520)
    _lp_sorted = sorted([float(b4_by_id[str(r["sample_id"])]["mean_logprob"]) for r in records], reverse=True)
    b4_iso_thr = float(_lp_sorted[135])
    b4_iso = replay_holdout_b4(records, b4_by_id, signal="mean_logprob", threshold=b4_iso_thr)

    # Zero-2B-model minimal cascade: frozen Fold-1 B4 (-0.167) for 1x skip + B2 (14px) for 2x skip
    min_cvec: list[int] = []
    min_calls: list[tuple[int, int]] = []
    min_e1 = min_e2 = 0
    for _r in records:
        _lp = float(b4_by_id[str(_r["sample_id"])]["mean_logprob"])
        _cm = {c["stage"]: c for c in _r["candidates_raw"]}
        if _lp >= b4_thr_frozen:
            min_cvec.append(1 if bool(_r["full_ok"]) else 0)
            min_calls.append((1, 0))
            min_e1 += 1
        else:
            _p0 = _cm["full_image"]["point"]
            _p1 = _cm["subimage_1"]["point"]
            _d = math.hypot(float(_p0[0]) - float(_p1[0]), float(_p0[1]) - float(_p1[1]))
            if _d <= 14.0:
                min_cvec.append(1 if bool(_cm["subimage_1"]["in_bbox"]) else 0)
                min_calls.append((2, 0))
                min_e2 += 1
            else:
                min_cvec.append(1 if bool(_r["final_ok"]) else 0)
                min_calls.append((3, 0))

    methods: dict[str, Any] = {
        "b0_single": _pack_fixed("B0 Single-View", b0_vec, [(1, 0)] * 520),
        "b1_mvp_orig": _pack_fixed("B1 Legacy MVP (4.0)", b1_vec, [(4, 0)] * 520, legacy_extra=True),
        "mvp_merged": _pack_fixed("MVP-Merged (3.0)", b1_vec, [(3, 0)] * 520),
        "b2_agreement_14px": _pack_fixed("B2 Agreement Gate (14px)", b2_agree["correct_vec"], b2_calls_pairs),
        "b4_b2_minimal_cascade": _pack_fixed(
            f"B4+B2 Minimal Cascade (no 2B, thr={b4_thr_frozen:.3f}, 14px)",
            min_cvec,
            min_calls,
            extra={
                "skip_rate": float(min_e1 / len(records)),
                "exit_2x_rate": float(min_e2 / len(records)),
            },
        ),
        "b3_native_verify": _pack_fixed("B3 Native 2B (Verify)", b3_ver["correct_vec"], b3_ver["calls_pairs"], extra={"calibration": b3_cal}),
        "b3_native_verify_skip": _pack_fixed(
            f"B3 Zero-Shot Uncal (borrowed tau={tau_exit_frozen:.2f})",
            b3_vs["correct_vec"],
            b3_vs["calls_pairs"],
            extra={
                "skip_rate": b3_vs["skip_rate"],
                "early_exit_precision": b3_vs["early_exit_precision"],
                "rescued_skip_loss_rate": b3_vs["rescued_skip_loss_rate"],
            },
        ),
        "b3_calibrated_fair": _pack_fixed(
            f"B3 Zero-Shot + Fold-1 Cal (T={t_b3_fold1:.2f}, tau={tau_b3_fold1:.2f})",
            b3_fair_vs["correct_vec"],
            b3_fair_vs["calls_pairs"],
            extra={
                "t_opt_fold1": t_b3_fold1,
                "tau_exit_fold1": tau_b3_fold1,
                "calibration": b3_fair_cal,
                "skip_count": b3_fair_vs["skip_count"],
                "skip_rate": b3_fair_vs["skip_rate"],
                "early_exit_precision": b3_fair_vs["early_exit_precision"],
                "rescued_skip_loss_rate": b3_fair_vs["rescued_skip_loss_rate"],
            },
        ),
        "b4_logprob": _pack_fixed(
            f"B4 Mean Logprob (Fold-1 thr={b4_thr_frozen:.3f})",
            b4_lp["correct_vec"],
            b4_lp["calls_pairs"],
            extra={
                "skip_rate": b4_lp["skip_rate"],
                "early_exit_precision": b4_lp["early_exit_precision"],
                "rescued_skip_loss_rate": b4_lp["rescued_skip_loss_rate"],
            },
        ),
        "b4_iso_coverage_26pct": _pack_fixed(
            f"B4 Mean Logprob (Iso-Cov 26.2%, thr={b4_iso_thr:.3f})",
            b4_iso["correct_vec"],
            b4_iso["calls_pairs"],
            extra={
                "threshold": b4_iso_thr,
                "skip_count": b4_iso["skip_count"],
                "skip_rate": b4_iso["skip_rate"],
                "early_exit_precision": b4_iso["early_exit_precision"],
                "rescued_skip_loss_rate": b4_iso["rescued_skip_loss_rate"],
            },
        ),
    }

    # Evaluate all 3 trained seeds on Fold 2 using each seed's Fold 1 T_opt & frozen tau_exit
    per_seed_verify: dict[str, Any] = {}
    per_seed_verify_aug: dict[str, Any] = {}
    per_seed_vs: dict[str, Any] = {}
    per_seed_cal: dict[str, Any] = {}

    tau_grid = [round(0.40 + 0.01 * i, 2) for i in range(56)]
    rc_seeds: dict[str, list[dict[str, float]]] = {}

    for s in seeds:
        sk = str(s)
        t_opt = float(cal_3seed["seeds"][sk]["t_opt"])
        r_ver = replay_holdout_vsr(records, seed_logits[s], temperature=t_opt, tau_exit=1.0, mode="verify", use_centroid=False)
        r_aug = replay_holdout_vsr(records, seed_logits[s], temperature=t_opt, tau_exit=1.0, mode="verify", use_centroid=True)
        r_vs = replay_holdout_vsr(records, seed_logits[s], temperature=t_opt, tau_exit=tau_exit_frozen, mode="verify_skip", use_centroid=False)
        c_h = compute_holdout_calibration(records, seed_logits[s], t_opt)

        per_seed_verify[sk] = _pack_fixed(f"VSR Verify (seed={s})", r_ver["correct_vec"], r_ver["calls_pairs"], extra={"t_opt": t_opt, "type_a_fixed": r_ver["type_a_fixed"], "type_a_total": r_ver["type_a_total"]})
        per_seed_verify_aug[sk] = _pack_fixed(f"VSR Verify+Centroid (seed={s})", r_aug["correct_vec"], r_aug["calls_pairs"], extra={"t_opt": t_opt})
        per_seed_vs[sk] = _pack_fixed(
            f"VSR Verify+Skip (seed={s}, tau={tau_exit_frozen:.2f})",
            r_vs["correct_vec"],
            r_vs["calls_pairs"],
            extra={
                "t_opt": t_opt,
                "skip_count": r_vs["skip_count"],
                "skip_rate": r_vs["skip_rate"],
                "early_exit_precision": r_vs["early_exit_precision"],
                "rescued_total": r_vs["rescued_total"],
                "rescued_killed_by_skip": r_vs["rescued_killed_by_skip"],
                "rescued_skip_loss_rate": r_vs["rescued_skip_loss_rate"],
                "type_a_fixed": r_vs["type_a_fixed"],
                "type_a_total": r_vs["type_a_total"],
            },
        )
        per_seed_cal[sk] = c_h

        rc_seeds[sk] = [
            {
                "tau": tau,
                "skip_count": rr["skip_count"],
                "skip_rate": rr["skip_rate"],
                "early_exit_precision": rr["early_exit_precision"],
                "rescued_skip_loss_rate": rr["rescued_skip_loss_rate"],
                "accuracy": rr["accuracy"],
            }
            for tau in tau_grid
            for rr in [replay_holdout_vsr(records, seed_logits[s], temperature=t_opt, tau_exit=tau, mode="verify_skip")]
        ]

    rc_b3 = [
        {
            "tau": tau,
            "skip_count": rr["skip_count"],
            "skip_rate": rr["skip_rate"],
            "early_exit_precision": rr["early_exit_precision"],
            "rescued_skip_loss_rate": rr["rescued_skip_loss_rate"],
        }
        for tau in tau_grid
        for rr in [replay_holdout_vsr(records, b3_by_id, temperature=1.0, tau_exit=tau, mode="verify_skip")]
    ]
    lp_vals = sorted({round(float(b4_by_id[str(r["sample_id"])]["mean_logprob"]), 3) for r in records})
    lp_grid = [lp_vals[int(i * (len(lp_vals) - 1) / 35)] for i in range(36)]
    rc_b4 = [
        {
            "thr": th,
            "skip_count": rr["skip_count"],
            "skip_rate": rr["skip_rate"],
            "early_exit_precision": rr["early_exit_precision"],
            "rescued_skip_loss_rate": rr["rescued_skip_loss_rate"],
        }
        for th in lp_grid
        for rr in [replay_holdout_b4(records, b4_by_id, signal="mean_logprob", threshold=th)]
    ]

    # Fold 1 3-Seed calibration mean +/- std
    f1_3seed_stats = {
        "auroc": mean_std([cal_3seed["seeds"][str(s)]["fold1_auroc"] for s in seeds]),
        "auprc": mean_std([cal_3seed["seeds"][str(s)]["fold1_auprc"] for s in seeds]),
        "ece_after": mean_std([cal_3seed["seeds"][str(s)]["fold1_ece_after"] for s in seeds]),
        "brier_after": mean_std([cal_3seed["seeds"][str(s)]["fold1_brier_after"] for s in seeds]),
        "selection_acc_raw3": mean_std([cal_3seed["seeds"][str(s)]["fold1_selection_acc_raw3"] for s in seeds]),
        "t_opt": mean_std([cal_3seed["seeds"][str(s)]["t_opt"] for s in seeds]),
    }

    vsr_3seed_verify = {
        "accuracy": mean_std([per_seed_verify[str(s)]["accuracy"] for s in seeds]),
        "correct": mean_std([per_seed_verify[str(s)]["correct"] for s in seeds]),
        "calls_8b_mean": mean_std([per_seed_verify[str(s)]["calls_8b_mean"] for s in seeds]),
        "calls_2b_mean": mean_std([per_seed_verify[str(s)]["calls_2b_mean"] for s in seeds]),
        "latency_mean_s": mean_std([per_seed_verify[str(s)]["latency_s"]["mean_s"] for s in seeds]),
        "latency_p95_s": mean_std([per_seed_verify[str(s)]["latency_s"]["p95_s"] for s in seeds]),
        "tokens_total": mean_std([per_seed_verify[str(s)]["visual_tokens"]["mean_total_tokens"] for s in seeds]),
        "calibration": {
            "auroc": mean_std([per_seed_cal[str(s)]["auroc"] for s in seeds]),
            "auprc": mean_std([per_seed_cal[str(s)]["auprc"] for s in seeds]),
            "ece": mean_std([per_seed_cal[str(s)]["ece"] for s in seeds]),
            "brier": mean_std([per_seed_cal[str(s)]["brier"] for s in seeds]),
        },
        "per_seed": per_seed_verify,
        "per_seed_augmented_centroid": per_seed_verify_aug,
    }

    vsr_3seed_vs = {
        "accuracy": mean_std([per_seed_vs[str(s)]["accuracy"] for s in seeds]),
        "correct": mean_std([per_seed_vs[str(s)]["correct"] for s in seeds]),
        "calls_8b_mean": mean_std([per_seed_vs[str(s)]["calls_8b_mean"] for s in seeds]),
        "calls_2b_mean": mean_std([per_seed_vs[str(s)]["calls_2b_mean"] for s in seeds]),
        "skip_rate": mean_std([per_seed_vs[str(s)]["skip_rate"] for s in seeds]),
        "early_exit_precision": mean_std([per_seed_vs[str(s)]["early_exit_precision"] for s in seeds]),
        "rescued_skip_loss_rate": mean_std([per_seed_vs[str(s)]["rescued_skip_loss_rate"] for s in seeds]),
        "latency_mean_s": mean_std([per_seed_vs[str(s)]["latency_s"]["mean_s"] for s in seeds]),
        "latency_median_s": mean_std([per_seed_vs[str(s)]["latency_s"]["median_s"] for s in seeds]),
        "latency_p95_s": mean_std([per_seed_vs[str(s)]["latency_s"]["p95_s"] for s in seeds]),
        "tokens_8b": mean_std([per_seed_vs[str(s)]["visual_tokens"]["mean_8b_tokens"] for s in seeds]),
        "tokens_2b": mean_std([per_seed_vs[str(s)]["visual_tokens"]["mean_2b_tokens"] for s in seeds]),
        "tokens_total": mean_std([per_seed_vs[str(s)]["visual_tokens"]["mean_total_tokens"] for s in seeds]),
        "per_seed": per_seed_vs,
    }

    # Fold 2 error breakdown
    f2_breakdown = {
        "both_correct": sum(1 for r in records if r["error_type"] == "both_correct"),
        "rescued_by_mvp": sum(1 for r in records if r["error_type"] == "rescued_by_mvp"),
        "broken_by_mvp": sum(1 for r in records if r["error_type"] == "broken_by_mvp"),
        "selection_miss": sum(1 for r in records if r["error_type"] == "selection_miss"),
        "both_wrong": sum(1 for r in records if r["error_type"] == "both_wrong"),
    }

    # 3-Seed Failure-Detection & Cross-Model Escalation Potential on Holdout (using max(s(p0), s(p1), s(p2)))
    from sklearn.metrics import roc_auc_score as _roc_auc_score

    esc_per_seed: dict[str, Any] = {}
    tc_vec = np.array([1 if r["error_type"] == "both_wrong" else 0 for r in records], dtype=int)
    for s in seeds:
        sk = str(s)
        t_opt = float(cal_3seed["seeds"][sk]["t_opt"])
        r_ver = replay_holdout_vsr(records, seed_logits[s], temperature=t_opt, tau_exit=1.0, mode="verify", use_centroid=False)
        ms = np.array(
            [
                max(
                    float(sigmoid_temp(float(seed_logits[s][str(r["sample_id"])]["slots"][k]["logit_margin"]), t_opt))
                    for k in ("full", "sub1", "sub2")
                )
                for r in records
            ],
            dtype=np.float64,
        )
        vw = 1 - np.array(r_ver["correct_vec"], dtype=int)
        order_asc = np.argsort(ms)
        k25 = int(round(len(records) * 0.25))
        flagged25 = order_asc[:k25]
        esc_per_seed[sk] = {
            "auroc_detect_vsr_error": float(_roc_auc_score(vw, -ms)),
            "auroc_detect_type_c": float(_roc_auc_score(tc_vec, -ms)),
            "bot25_n": k25,
            "bot25_cutoff": float(ms[flagged25[-1]]),
            "bot25_error_precision": float(vw[flagged25].mean()),
            "bot25_error_recall": float(vw[flagged25].sum() / vw.sum()),
            "bot25_type_c_recall": float(tc_vec[flagged25].sum() / tc_vec.sum()),
        }
    escalation_3seed = {
        "auroc_detect_vsr_error": mean_std([esc_per_seed[str(s)]["auroc_detect_vsr_error"] for s in seeds]),
        "auroc_detect_type_c": mean_std([esc_per_seed[str(s)]["auroc_detect_type_c"] for s in seeds]),
        "bot25_error_precision": mean_std([esc_per_seed[str(s)]["bot25_error_precision"] for s in seeds]),
        "bot25_type_c_recall": mean_std([esc_per_seed[str(s)]["bot25_type_c_recall"] for s in seeds]),
        "per_seed": esc_per_seed,
    }

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": "Fold 2 Sealed Holdout (n=520, 10 unseen application/platform groups)",
        "note_on_bootstrap_clusters": "App-clustered bootstrap resamples 10 holdout application clusters; intervals are wider than sample-level tests and reflect genuine cross-app variance.",
        "frozen_thresholds": {
            "tau_exit": tau_exit_frozen,
            "b4_mean_logprob_threshold": b4_thr_frozen,
            "gate2_decision": "FALLBACK_VERIFY_SKIP",
        },
        "hardware": {
            "gpu_name": lat_3x30["gpu_name"],
            "peak_vram_8b_mb": peak_vram_8b,
            "peak_vram_2b_mb": peak_vram_2b,
            "latency_3x30": lat_3x30,
        },
        "fold2_error_breakdown": f2_breakdown,
        "oracle": {
            "raw_correct": int(sum(oracle_raw_vec)),
            "raw_accuracy": float(sum(oracle_raw_vec)) / 520.0,
            "augmented_correct": int(sum(oracle_aug_vec)),
            "augmented_accuracy": float(sum(oracle_aug_vec)) / 520.0,
        },
        "fold1_3seed_calibration": f1_3seed_stats,
        "methods": methods,
        "vsr_3seed_verify": vsr_3seed_verify,
        "vsr_3seed_verify_skip": vsr_3seed_vs,
        "escalation_3seed": escalation_3seed,
    }

    figs = generate_holdout_figures(summary, rc_seeds, rc_b3, rc_b4, p2_dir / "figures")
    summary["figures"] = figs

    out_json = p2_dir / "holdout_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export flat CSV summary
    csv_path = p2_dir / "holdout_evaluation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "accuracy_pct", "std_pct", "calls_8b", "calls_2b", "skip_rate_pct", "early_exit_prec_pct", "latency_mean_s", "latency_p95_s"])
        for key in ("b0_single", "b1_mvp_orig", "mvp_merged", "b2_agreement_14px", "b4_b2_minimal_cascade", "b3_native_verify", "b3_native_verify_skip", "b3_calibrated_fair", "b4_logprob", "b4_iso_coverage_26pct"):
            mm = methods[key]
            w.writerow([
                mm["name"],
                f"{mm['accuracy']*100:.2f}",
                "0.00",
                f"{mm['calls_8b_mean']:.2f}",
                f"{mm['calls_2b_mean']:.2f}",
                f"{mm.get('skip_rate', 0.0)*100:.2f}",
                f"{mm.get('early_exit_precision', float('nan'))*100:.2f}" if "early_exit_precision" in mm and not math.isnan(mm["early_exit_precision"]) else "",
                f"{mm['latency_s']['mean_s']:.2f}",
                f"{mm['latency_s']['p95_s']:.2f}",
            ])
        w.writerow([
            "VSR Verify (3-Seed)",
            f"{vsr_3seed_verify['accuracy']['mean']*100:.2f}",
            f"{vsr_3seed_verify['accuracy']['std']*100:.2f}",
            f"{vsr_3seed_verify['calls_8b_mean']['mean']:.2f}",
            f"{vsr_3seed_verify['calls_2b_mean']['mean']:.2f}",
            "0.00",
            "",
            f"{vsr_3seed_verify['latency_mean_s']['mean']:.2f}",
            f"{vsr_3seed_verify['latency_p95_s']['mean']:.2f}",
        ])
        w.writerow([
            f"VSR Verify+Skip (3-Seed, tau={tau_exit_frozen:.2f})",
            f"{vsr_3seed_vs['accuracy']['mean']*100:.2f}",
            f"{vsr_3seed_vs['accuracy']['std']*100:.2f}",
            f"{vsr_3seed_vs['calls_8b_mean']['mean']:.2f}",
            f"{vsr_3seed_vs['calls_2b_mean']['mean']:.2f}",
            f"{vsr_3seed_vs['skip_rate']['mean']*100:.2f}",
            f"{vsr_3seed_vs['early_exit_precision']['mean']*100:.2f}",
            f"{vsr_3seed_vs['latency_mean_s']['mean']:.2f}",
            f"{vsr_3seed_vs['latency_p95_s']['mean']:.2f}",
        ])

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2 Single-Shot Holdout (Fold 2, n=520) Evaluation")
    parser.add_argument("--p2-dir", type=Path, default=DEFAULT_P2_DIR)
    args = parser.parse_args()
    summary = run_holdout_evaluation(p2_dir=args.p2_dir)
    vs = summary["vsr_3seed_verify_skip"]
    ver = summary["vsr_3seed_verify"]
    print(json.dumps({
        "holdout_b0": round(summary["methods"]["b0_single"]["accuracy"] * 100, 2),
        "holdout_b1_mvp": round(summary["methods"]["b1_mvp_orig"]["accuracy"] * 100, 2),
        "holdout_b3_native": round(summary["methods"]["b3_native_verify"]["accuracy"] * 100, 2),
        "holdout_vsr_verify_3seed": f"{ver['accuracy']['mean']*100:.2f} +/- {ver['accuracy']['std']*100:.2f}",
        "holdout_vsr_verify_skip_3seed": f"{vs['accuracy']['mean']*100:.2f} +/- {vs['accuracy']['std']*100:.2f}",
        "holdout_8b_calls_mean": round(vs["calls_8b_mean"]["mean"], 2),
        "holdout_skip_rate_pct": round(vs["skip_rate"]["mean"] * 100, 2),
        "holdout_ee_prec_pct": round(vs["early_exit_precision"]["mean"] * 100, 2),
        "holdout_latency_mean_s": round(vs["latency_mean_s"]["mean"], 2),
    }, indent=2))


if __name__ == "__main__":
    main()
