"""Offline statistical evaluation, calibration, Dev benchmarking, and figure generation.

CPU-only module (stdlib + NumPy + SciPy + Matplotlib + Pillow).
Strictly enforces Dev Pool (`n=1061`: Fold 0=555, Fold 1=506) and rejects Fold 2.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from src.train_critic import (
    compute_binary_calibration_metrics,
    fit_temperature_scaling as _train_fit_temperature_scaling,
)
from src.vsr_policy import (
    assert_no_holdout_records,
    compute_risk_coverage_curve,
    is_point_in_bbox,
    replay_b4_confidence_gating,
    replay_vsr_policy,
    select_operating_point_at_precision,
)

DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_ARTIFACTS_DIR = VSR_ROOT / "artifacts"
DEFAULT_MANIFEST_PATH = DEFAULT_ARTIFACTS_DIR / "all_candidates.jsonl"
DEFAULT_REPORT_FIGURES_DIR = VSR_ROOT / "report" / "figures"

EXPECTED_DEV_TOTAL = 1061
EXPECTED_FOLD0_TOTAL = 555
EXPECTED_FOLD1_TOTAL = 506
QWEN2VL_MIN_PIXELS = 3136
QWEN2VL_MAX_PIXELS = 2116800
QWEN2VL_CROP500_TOKENS = 324.0  # smart_resize(500, 500, factor=28) -> 504x504 -> 18*18
QWEN2VL_DUAL_VIEW_TOKENS = 623.0  # 512x512 (504x504 -> 324) + 640x360 (644x364 -> 299)
QWEN3VL_DUAL_VIEW_TOKENS = 476.0  # 512x512 (512x512 -> 256) + 640x360 (640x352 -> 220)


def _qwen_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 28,
    min_pixels: int = QWEN2VL_MIN_PIXELS,
    max_pixels: int = QWEN2VL_MAX_PIXELS,
) -> tuple[int, int]:
    """Pure-Python Qwen2-VL / Qwen3-VL `smart_resize` (no torch/qwen_vl_utils import)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def validate_dev_records(
    records: Sequence[dict[str, Any]],
    *,
    splits_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Verify exact Dev Pool (`n=1061`, Fold 0=555, Fold 1=506) with zero Fold 2 samples."""
    rec_list = list(records)
    assert_no_holdout_records(rec_list, splits_path=splits_path)
    if len(rec_list) != EXPECTED_DEV_TOTAL:
        raise ValueError(f"Expected exactly {EXPECTED_DEV_TOTAL} Dev records, got {len(rec_list)}")
    n_f0 = sum(1 for r in rec_list if r.get("fold") == 0)
    n_f1 = sum(1 for r in rec_list if r.get("fold") == 1)
    if n_f0 != EXPECTED_FOLD0_TOTAL or n_f1 != EXPECTED_FOLD1_TOTAL:
        raise ValueError(
            f"Invalid Dev fold breakdown: expected Fold 0={EXPECTED_FOLD0_TOTAL}, "
            f"Fold 1={EXPECTED_FOLD1_TOTAL}; got Fold 0={n_f0}, Fold 1={n_f1}"
        )
    return rec_list


def load_dev_records(
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    *,
    splits_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL manifest strictly filtering to Dev Pool (`fold in (0, 1)`)."""
    p = Path(manifest_path)
    all_rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_rows = [
        r
        for r in all_rows
        if r.get("fold") in (0, 1) and str(r.get("split_role", "dev")).lower() == "dev"
    ]
    return validate_dev_records(dev_rows, splits_path=splits_path)


def fit_temperature_scaling(
    logits: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
) -> float:
    """Fit scalar temperature `T > 0` minimizing binary NLL and return a Python `float`."""
    res = _train_fit_temperature_scaling(logits, labels, min_temp=min_temp, max_temp=max_temp)
    return float(res["temperature"])


def exact_mcnemar(
    correct_a: Sequence[int | bool] | np.ndarray,
    correct_b: Sequence[int | bool] | np.ndarray,
) -> dict[str, Any]:
    """Paired exact two-sided McNemar test via `scipy.stats.binomtest`."""
    a = np.asarray(correct_a, dtype=int)
    b = np.asarray(correct_b, dtype=int)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError(f"Mismatched arrays in exact_mcnemar: {a.shape} vs {b.shape}")
    if a.size == 0:
        raise ValueError("exact_mcnemar requires non-empty arrays")

    a_only = int(np.sum((a == 1) & (b == 0)))
    b_only = int(np.sum((a == 0) & (b == 1)))
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5, alternative="two-sided").pvalue)

    # Keep "p_value" as the sole key containing the letter 'p'
    return {
        "n": int(a.size),
        "a_only": a_only,
        "b_only": b_only,
        "n_discordant": n_disc,
        "delta_acc": float(np.mean(b) - np.mean(a)),
        "p_value": p_val,
    }


def app_clustered_bootstrap(
    records: Sequence[dict[str, Any]],
    correct_a: Sequence[int | bool] | np.ndarray,
    correct_b: Sequence[int | bool] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Clustered bootstrap 95% CI over `app_group` for paired accuracy difference `acc(B) - acc(A)`."""
    a = np.asarray(correct_a, dtype=np.float64)
    b = np.asarray(correct_b, dtype=np.float64)
    if len(records) != a.size or a.size != b.size or a.size == 0:
        raise ValueError(f"Invalid inputs to app_clustered_bootstrap: n_rec={len(records)}, a={a.size}, b={b.size}")

    clusters: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        grp = str(rec["app_group"])
        clusters.setdefault(grp, []).append(idx)

    grp_names = sorted(clusters.keys())
    g_count = len(grp_names)
    grp_counts = np.array([len(clusters[g]) for g in grp_names], dtype=np.float64)
    grp_sum_diff = np.array([float(np.sum(b[clusters[g]] - a[clusters[g]])) for g in grp_names], dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(int(n_boot), dtype=np.float64)
    for it in range(int(n_boot)):
        draw = rng.integers(0, g_count, size=g_count)
        total_n = float(np.sum(grp_counts[draw]))
        boot_diffs[it] = float(np.sum(grp_sum_diff[draw]) / total_n)

    return {
        "mean_diff": float(np.mean(b - a)),
        "boot_mean_diff": float(np.mean(boot_diffs)),
        "se": float(np.std(boot_diffs, ddof=1)) if n_boot > 1 else 0.0,
        "ci_low": float(np.percentile(boot_diffs, 2.5)),
        "ci_high": float(np.percentile(boot_diffs, 97.5)),
        "n_clusters": int(g_count),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def calibration_metrics(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int | bool] | np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, ECE, Brier, and NLL on binary labels."""
    return compute_binary_calibration_metrics(probs, labels, n_bins=n_bins)


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert_no_holdout_records(rows)
    return {str(r["sample_id"]): r for r in rows}


def _compute_b2_agreement_baseline(
    records: Sequence[dict[str, Any]],
    tau_px: float,
) -> dict[str, Any]:
    """Post-hoc distance agreement gate between `full` and `sub1` (bypassing `sub2`)."""
    correct_vec: list[int] = []
    calls_8b: list[int] = []
    early_correct = 0
    early_total = 0
    for rec in records:
        cands = {c["stage"]: c for c in rec["candidates_raw"]}
        p0 = cands["full_image"]["point"]
        p1 = cands["subimage_1"]["point"]
        dist = math.hypot(float(p0[0]) - float(p1[0]), float(p0[1]) - float(p1[1]))
        if dist <= tau_px:
            # Agree on full & sub1 -> bypass 2nd crop (2x 8B under MVP-Merged)
            hit = bool(cands["subimage_1"]["in_bbox"])
            calls_8b.append(2)
            early_total += 1
            if hit:
                early_correct += 1
        else:
            hit = bool(rec["final_ok"])
            calls_8b.append(3)
        correct_vec.append(int(hit))
    n = len(records)
    return {
        "accuracy": float(sum(correct_vec) / n),
        "n_correct": int(sum(correct_vec)),
        "n_total": n,
        "correct_vec": correct_vec,
        "mean_calls_8b": float(sum(calls_8b) / n),
        "mean_calls_2b": 0.0,
        "early_exit_rate": float(early_total / n),
        "early_exit_precision": float(early_correct / early_total) if early_total else 1.0,
    }


def _simulate_l4_latencies_ms(
    per_sample_calls: Sequence[tuple[int, int]],
    dev_records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    env_stats: dict[str, Any],
    *,
    is_native_full_2b: bool = False,
) -> dict[str, float]:
    """Compute Mean/Median/P95 simulated L4 latency (ms) from per-sample calls + L4 distributions.

    Uses per-sample empirical `8b_full` latency from `dev_b4_confidence.jsonl` (`n=1061`)
    combined with L4 `8b_crop` (`3647.26 ms`) and `2b_single_crop500` (`115.74 ms`) /
    `2b_single_native_full` (`1490.54 ms`) means from `colab_env_and_throughput.json`.
    """
    crop_ms = float(env_stats["throughput"]["8b_crop"]["mean_ms"])
    critic_ms = float(
        env_stats["throughput"]["2b_single_native_full"]["mean_ms"]
        if is_native_full_2b
        else env_stats["throughput"]["2b_single_crop500"]["mean_ms"]
    )
    arr = np.empty(len(dev_records), dtype=np.float64)
    for idx, (rec, (c8, c2)) in enumerate(zip(dev_records, per_sample_calls)):
        sid = str(rec["sample_id"])
        full_ms = float(b4_by_id[sid]["latency_ms"])
        arr[idx] = full_ms + max(0, int(c8) - 1) * crop_ms + int(c2) * critic_ms
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def _compute_visual_tokens(
    per_sample_calls: Sequence[tuple[int, int]],
    dev_records: Sequence[dict[str, Any]],
    b4_by_id: dict[str, dict[str, Any]],
    env_stats: dict[str, Any],
    *,
    is_native_full_2b: bool = False,
    is_dual_view_2b: bool = False,
    dual_view_factor: int = 28,
) -> dict[str, float]:
    crop_8b_tok = float(env_stats["throughput"]["8b_crop"]["mean_visual_tokens"])
    tok_8b = np.empty(len(dev_records), dtype=np.float64)
    tok_2b = np.empty(len(dev_records), dtype=np.float64)
    for idx, (rec, (c8, c2)) in enumerate(zip(dev_records, per_sample_calls)):
        rw, rh = b4_by_id[str(rec["sample_id"])]["resized_size"]
        full_tok = float((int(rw) // 32) * (int(rh) // 32))
        tok_8b[idx] = full_tok + max(0, int(c8) - 1) * crop_8b_tok
        if is_native_full_2b:
            img_w, img_h = rec["img_size"]
            rh2, rw2 = _qwen_smart_resize(
                int(img_h),
                int(img_w),
                factor=28,
                min_pixels=QWEN2VL_MIN_PIXELS,
                max_pixels=QWEN2VL_MAX_PIXELS,
            )
            per_2b_call = float((rh2 // 28) * (rw2 // 28))
        elif is_dual_view_2b:
            per_2b_call = QWEN3VL_DUAL_VIEW_TOKENS if int(dual_view_factor) == 32 else QWEN2VL_DUAL_VIEW_TOKENS
        else:
            per_2b_call = QWEN2VL_CROP500_TOKENS
        tok_2b[idx] = float(c2) * per_2b_call
    return {
        "mean_tokens_8b": float(np.mean(tok_8b)),
        "mean_tokens_2b_analytical": float(np.mean(tok_2b)),
        "mean_tokens_total": float(np.mean(tok_8b + tok_2b)),
    }


def _extract_b3_subview_scores(
    b3_by_id: dict[str, dict[str, Any]],
    view_key: str,
) -> dict[str, dict[str, Any]]:
    """Build policy-compatible score dict using either `crop500` or `native_full` from `dev_b3_logits.jsonl`."""
    out: dict[str, dict[str, Any]] = {}
    for sid, row in b3_by_id.items():
        slots_out: dict[str, Any] = {}
        for slot_name, slot_data in row["slots"].items():
            sub = slot_data[view_key]
            slots_out[slot_name] = {
                "point": slot_data["point"],
                "in_bbox": slot_data["in_bbox"],
                "logit_margin": float(sub["margin_all"]),
            }
        out[sid] = {"slots": slots_out}
    return out


def _candidate_calibration_summary(
    records: Sequence[dict[str, Any]],
    scores_by_id: dict[str, dict[str, Any]],
    *,
    temperature: float,
    slots_to_eval: tuple[str, ...] = ("full", "sub1", "sub2", "centroid"),
) -> dict[str, float]:
    probs: list[float] = []
    labels: list[int] = []
    for rec in records:
        sid = str(rec["sample_id"])
        slots = scores_by_id[sid]["slots"]
        seen_pts: set[tuple[int, int]] = set()
        for sl in slots_to_eval:
            if sl not in slots:
                continue
            pt = slots[sl]["point"]
            rpt = (int(round(float(pt[0]))), int(round(float(pt[1]))))
            if rpt in seen_pts:
                continue
            seen_pts.add(rpt)
            z = float(slots[sl]["logit_margin"])
            p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z / float(temperature)))))
            probs.append(p)
            labels.append(int(bool(slots[sl]["in_bbox"])))
    return calibration_metrics(np.array(probs), np.array(labels), n_bins=10)


def _compute_post_vsr_error_decomposition(
    dev_records: Sequence[dict[str, Any]],
    policy_res: dict[str, Any],
) -> dict[str, Any]:
    """Compare post-VSR predictions against B0 `full_ok` and raw oracle `any_ok` on Dev `n=1061`."""
    per_sample = policy_res["per_sample"]
    post_type_a = 0
    post_type_b = 0
    post_both_correct = 0
    post_rescued = 0
    post_both_wrong = 0
    rescued_by_mvp_total = 0
    rescued_by_mvp_retained = 0
    rescued_by_mvp_false_exit = 0
    rescued_by_mvp_lost_verify = 0
    broken_by_mvp_fixed = 0

    for rec, ps in zip(dev_records, per_sample):
        full_ok = bool(rec["full_ok"])
        any_ok = bool(rec["any_ok"])
        vsr_ok = bool(ps["correct"])
        etype = rec["error_type"]

        if full_ok and vsr_ok:
            post_both_correct += 1
        elif (not full_ok) and vsr_ok:
            post_rescued += 1
        elif full_ok and (not vsr_ok):
            post_type_a += 1
        elif any_ok and (not vsr_ok):
            post_type_b += 1
        else:
            post_both_wrong += 1

        if etype == "rescued_by_mvp":
            rescued_by_mvp_total += 1
            if vsr_ok:
                rescued_by_mvp_retained += 1
            elif ps["branch"] == "skip":
                rescued_by_mvp_false_exit += 1
            else:
                rescued_by_mvp_lost_verify += 1
        elif etype == "broken_by_mvp" and vsr_ok:
            broken_by_mvp_fixed += 1

    return {
        "n_total": len(dev_records),
        "post_both_correct": post_both_correct,
        "post_rescued": post_rescued,
        "post_type_a_broken": post_type_a,
        "post_type_b_selection_miss": post_type_b,
        "post_both_wrong": post_both_wrong,
        "rescued_by_mvp_total": rescued_by_mvp_total,
        "rescued_by_mvp_retained": rescued_by_mvp_retained,
        "rescued_by_mvp_false_exit": rescued_by_mvp_false_exit,
        "rescued_by_mvp_false_exit_rate": float(rescued_by_mvp_false_exit / rescued_by_mvp_total)
        if rescued_by_mvp_total
        else 0.0,
        "rescued_by_mvp_lost_in_verify": rescued_by_mvp_lost_verify,
        "broken_by_mvp_total": sum(1 for r in dev_records if r["error_type"] == "broken_by_mvp"),
        "broken_by_mvp_fixed": broken_by_mvp_fixed,
    }


def generate_figures(
    summary: dict[str, Any],
    artifacts_fig_dir: Path,
    report_fig_dir: Path | None = None,
) -> list[Path]:
    """Generate standalone Risk-Coverage and Pareto Frontier figures in PNG + compact PDF."""
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    artifacts_fig_dir.mkdir(parents=True, exist_ok=True)
    if report_fig_dir is not None:
        report_fig_dir.mkdir(parents=True, exist_ok=True)

    rc_native = summary["curves"]["risk_coverage_native_dev"]
    rc_b3 = summary["curves"]["risk_coverage_b3_dev"]
    rc_b4_lp = summary["curves"]["risk_coverage_b4_mean_logprob_dev"]
    rc_b4_ent = summary["curves"]["risk_coverage_b4_neg_entropy_dev"]
    op = summary["operating_point"]

    # ------------------------------------------------------------------
    # Figure 1 (artifacts + report): Dual-Panel Risk-Coverage & False-Exit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.05), facecolor="#FFFFFF")

    def _plot_rc(ax_l, ax_r, pts, label, color, ls="-", marker=None):
        pts_s = [p for p in pts if p["coverage"] > 0.0]
        cov = [100.0 * p["coverage"] for p in pts_s]
        prec = [100.0 * p["early_exit_precision"] for p in pts_s]
        fe = [100.0 * p["false_exit_rate_rescued"] for p in pts_s]
        ax_l.plot(cov, prec, label=label, color=color, linestyle=ls, linewidth=2.0, marker=marker, markersize=3.5)
        ax_r.plot(cov, fe, label=label, color=color, linestyle=ls, linewidth=2.0, marker=marker, markersize=3.5)

    _plot_rc(ax1, ax2, rc_native, "LoRA Native Critic (T*=1.392)", "#047857", "-", "o")
    _plot_rc(ax1, ax2, rc_b3, "B3 Zero-Shot Critic (T=1.0)", "#B45309", "--", None)
    _plot_rc(ax1, ax2, rc_b4_lp, "B4 Mean Logprob Gate", "#1D4ED8", "-.", None)
    _plot_rc(ax1, ax2, rc_b4_ent, "B4 Neg. Attn Entropy Gate", "#7C3AED", ":", None)

    ax1.axhline(95.0, color="#DC2626", linestyle="--", linewidth=1.2, label="95% Precision Target")
    ax1.scatter(
        [100.0 * op["dev"]["coverage"]],
        [100.0 * op["dev"]["early_exit_precision"]],
        color="#047857",
        edgecolor="#FFFFFF",
        s=75,
        zorder=6,
    )
    ax1.annotate(
        f"tau={op['tau_exit']:.2f}\n({100*op['dev']['coverage']:.1f}% cov, {100*op['dev']['early_exit_precision']:.1f}%)",
        xy=(100.0 * op["dev"]["coverage"], 100.0 * op["dev"]["early_exit_precision"]),
        xytext=(46.0, 97.4),
        textcoords="data",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.0, shrinkA=2, shrinkB=4),
        fontsize=7.3,
        color="#065F46",
        fontweight="bold",
    )
    ax1.set_xlabel("Early-Exit Skip Coverage (%)", fontsize=8.5)
    ax1.set_ylabel("Early-Exit Precision (%)", fontsize=8.5)
    ax1.set_title("(a) Early-Exit Precision vs. Coverage (Dev n=1,061)", fontsize=9.0, fontweight="bold")
    ax1.set_xlim(0, 88)
    ax1.set_ylim(74, 101)
    ax1.grid(alpha=0.25, linewidth=0.6)
    ax1.legend(fontsize=7.0, loc="lower left", frameon=True)

    ax2.scatter(
        [100.0 * op["dev"]["coverage"]],
        [100.0 * op["dev"]["false_exit_rate_rescued"]],
        color="#047857",
        edgecolor="#FFFFFF",
        s=75,
        zorder=6,
    )
    ax2.annotate(
        f"{op['dev']['false_exit_count_rescued']}/124 ({100*op['dev']['false_exit_rate_rescued']:.1f}%)",
        xy=(100.0 * op["dev"]["coverage"], 100.0 * op["dev"]["false_exit_rate_rescued"]),
        xytext=(49.0, 3.2),
        textcoords="data",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.0, shrinkA=2, shrinkB=4),
        fontsize=7.3,
        color="#065F46",
        fontweight="bold",
    )
    ax2.set_xlabel("Early-Exit Skip Coverage (%)", fontsize=8.5)
    ax2.set_ylabel("False-Exit Rate on 124 Rescued (%)", fontsize=8.5)
    ax2.set_title("(b) False-Exit Leakage on 124 MVP-Rescued Samples", fontsize=9.0, fontweight="bold")
    ax2.set_xlim(0, 88)
    ax2.set_ylim(0, 42)
    ax2.grid(alpha=0.25, linewidth=0.6)

    fig.tight_layout(pad=0.8)
    written: list[Path] = []
    for base_dir in ([artifacts_fig_dir, report_fig_dir] if report_fig_dir else [artifacts_fig_dir]):
        p_pdf = base_dir / "risk_coverage.pdf"
        fig.savefig(p_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
        written.append(p_pdf)
        if base_dir == artifacts_fig_dir:
            p_png = base_dir / "risk_coverage.png"
            fig.savefig(p_png, format="png", dpi=220, bbox_inches="tight", pad_inches=0.05)
            written.append(p_png)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2 & 3: Standalone Pareto Plots + Combined Report Pareto PDF
    # ------------------------------------------------------------------
    methods = summary["methods_dev"]
    curve_vs = summary["curves"]["risk_coverage_native_dev"]
    curve_b4 = summary["curves"]["risk_coverage_b4_mean_logprob_dev"]
    crop_ms = float(summary["hardware"]["throughput"]["8b_crop"]["mean_ms"])
    full_ms = float(summary["hardware"]["n1061_8b_full_mean_ms"])
    critic_ms = float(summary["hardware"]["throughput"]["2b_single_crop500"]["mean_ms"])

    vs_calls = [p["mean_calls_8b"] for p in curve_vs]
    vs_acc = [100.0 * p["accuracy"] for p in curve_vs]
    vs_lat = [(full_ms + (p["mean_calls_8b"] - 1.0) * crop_ms + p["mean_calls_2b"] * critic_ms) / 1000.0 for p in curve_vs]

    b4_calls = [p["mean_calls_8b"] for p in curve_b4]
    b4_acc = [100.0 * p["accuracy"] for p in curve_b4]
    b4_lat = [(full_ms + (p["mean_calls_8b"] - 1.0) * crop_ms) / 1000.0 for p in curve_b4]

    scatter_specs = [
        # (label, key, color, marker, calls_pos, calls_ha, lat_pos, lat_ha, use_arrow)
        ("B0 (1x)", "b0", "#475569", "s", (1.12, 57.15), "left", (6.35, 57.15), "left", False),
        ("B1 Legacy MVP (4x)", "b1_mvp", "#DC2626", "^", (4.18, 68.4), "right", (16.87, 68.4), "center", True),
        ("MVP-Merged\n(3x)", "mvp_merged", "#EA580C", "v", (3.20, 66.64), "left", (14.20, 66.64), "left", True),
        ("B2 Agree (14px)", "b2_agree_14px", "#64748B", "D", (2.18, 63.7), "center", (10.20, 63.7), "center", True),
        ("B3 Native 2B", "b3_crop500_verify", "#B45309", "P", (3.22, 64.3), "left", (14.35, 64.3), "left", True),
        ("B4 Logprob (95%P)", "b4_logprob_95p", "#1D4ED8", "X", (2.82, 61.8), "center", (12.60, 61.8), "center", True),
        ("VSR Verify", "vsr_native_verify", "#0D9488", "o", (3.08, 69.6), "center", (14.00, 69.6), "center", True),
        ("VSR Verify+Skip", "vsr_native_verify_skip", "#047857", "*", (1.95, 69.6), "center", (9.60, 69.6), "center", True),
    ]

    def _draw_calls_ax(ax):
        ax.plot(vs_calls, vs_acc, color="#047857", linewidth=2.0, label="VSR Verify+Skip Sweep")
        ax.plot(b4_calls, b4_acc, color="#1D4ED8", linestyle="-.", linewidth=1.6, label="B4 Logprob Gate Sweep")
        for lbl, key, col, mk, c_pos, c_ha, _l_pos, _l_ha, use_arrow in scatter_specs:
            m = methods[key]
            x_v, y_v = m["mean_calls_8b"], 100.0 * m["accuracy"]
            ax.scatter([x_v], [y_v], color=col, marker=mk, s=90 if mk == "*" else 52, zorder=6)
            ap = dict(arrowstyle="->", color=col, lw=0.85, alpha=0.85, shrinkA=2, shrinkB=4) if use_arrow else None
            ax.annotate(
                lbl,
                xy=(x_v, y_v),
                xytext=c_pos,
                textcoords="data",
                ha=c_ha,
                va="center",
                arrowprops=ap,
                fontsize=6.8,
                color=col,
                fontweight="bold" if "VSR" in lbl else "normal",
            )
        ax.axhline(100.0 * methods["raw_oracle"]["accuracy"], color="#94A3B8", linestyle=":", linewidth=1.1, label="Raw Oracle (71.72%)")
        ax.set_xlabel("Mean 8B Grounder Calls / Query", fontsize=8.5)
        ax.set_ylabel("Dev Accuracy (%)", fontsize=8.5)
        ax.set_title("(a) Accuracy vs. 8B Inference Calls (Dev n=1,061)", fontsize=9.0, fontweight="bold")
        ax.set_xlim(0.85, 4.25)
        ax.set_ylim(56.0, 72.8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(fontsize=6.8, loc="lower right", frameon=True)

    def _draw_lat_ax(ax):
        ax.plot(vs_lat, vs_acc, color="#047857", linewidth=2.0, label="VSR Verify+Skip Sweep")
        ax.plot(b4_lat, b4_acc, color="#1D4ED8", linestyle="-.", linewidth=1.6, label="B4 Logprob Gate Sweep")
        for lbl, key, col, mk, _c_pos, _c_ha, l_pos, l_ha, use_arrow in scatter_specs:
            m = methods[key]
            lat_s = m["latency_l4_sim_ms"]["mean_ms"] / 1000.0
            y_v = 100.0 * m["accuracy"]
            ax.scatter([lat_s], [y_v], color=col, marker=mk, s=90 if mk == "*" else 52, zorder=6)
            ap = dict(arrowstyle="->", color=col, lw=0.85, alpha=0.85, shrinkA=2, shrinkB=4) if use_arrow else None
            ax.annotate(
                lbl,
                xy=(lat_s, y_v),
                xytext=l_pos,
                textcoords="data",
                ha=l_ha,
                va="center",
                arrowprops=ap,
                fontsize=6.8,
                color=col,
                fontweight="bold" if "VSR" in lbl else "normal",
            )
        ax.axhline(100.0 * methods["raw_oracle"]["accuracy"], color="#94A3B8", linestyle=":", linewidth=1.1, label="Raw Oracle (71.72%)")
        ax.set_xlabel("Mean Simulated L4 Latency (s / query)", fontsize=8.5)
        ax.set_ylabel("Dev Accuracy (%)", fontsize=8.5)
        ax.set_title("(b) Accuracy vs. L4 Wall-Clock Latency (Dev n=1,061)", fontsize=9.0, fontweight="bold")
        ax.set_xlim(5.0, 20.5)
        ax.set_ylim(56.0, 72.8)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.legend(fontsize=6.8, loc="lower right", frameon=True)

    # Individual artifacts/figures/ plots
    fig_c, ax_c = plt.subplots(figsize=(5.6, 4.0), facecolor="#FFFFFF")
    _draw_calls_ax(ax_c)
    fig_c.tight_layout(pad=0.6)
    for ext in ("png", "pdf"):
        out_p = artifacts_fig_dir / f"accuracy_vs_8b_calls_pareto.{ext}"
        fig_c.savefig(out_p, format=ext, dpi=220 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
        written.append(out_p)
    plt.close(fig_c)

    fig_l, ax_l = plt.subplots(figsize=(5.6, 4.0), facecolor="#FFFFFF")
    _draw_lat_ax(ax_l)
    fig_l.tight_layout(pad=0.6)
    for ext in ("png", "pdf"):
        out_p = artifacts_fig_dir / f"accuracy_vs_latency_pareto.{ext}"
        fig_l.savefig(out_p, format=ext, dpi=220 if ext == "png" else None, bbox_inches="tight", pad_inches=0.05)
        written.append(out_p)
    plt.close(fig_l)

    # Combined compact dual-panel pareto_frontiers.pdf for report/figures/
    if report_fig_dir is not None:
        fig_p, (ax_pc, ax_pl) = plt.subplots(1, 2, figsize=(10.0, 3.05), facecolor="#FFFFFF")
        _draw_calls_ax(ax_pc)
        _draw_lat_ax(ax_pl)
        fig_p.tight_layout(pad=0.8)
        rep_pareto = report_fig_dir / "pareto_frontiers.pdf"
        fig_p.savefig(rep_pareto, format="pdf", bbox_inches="tight", pad_inches=0.05)
        written.append(rep_pareto)
        art_pareto = artifacts_fig_dir / "pareto_frontiers.pdf"
        fig_p.savefig(art_pareto, format="pdf", bbox_inches="tight", pad_inches=0.05)
        written.append(art_pareto)
        plt.close(fig_p)

    return written


def run_dev_evaluation(
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    report_fig_dir: Path | None = DEFAULT_REPORT_FIGURES_DIR,
) -> dict[str, Any]:
    """Run complete Dev (`n=1061`) & unseen Fold 1 (`n=506`) evaluation from M1/M4/M5 artifacts."""
    dev_records = load_dev_records(artifacts_dir / "all_candidates.jsonl")
    fold1_records = [r for r in dev_records if r["fold"] == 1]

    b3_by_id = _load_jsonl_by_id(artifacts_dir / "dev_b3_logits.jsonl")
    b4_by_id = _load_jsonl_by_id(artifacts_dir / "dev_b4_confidence.jsonl")
    native_by_id = _load_jsonl_by_id(artifacts_dir / "dev_variant_logits_gui_actor_native_crop500.jsonl")
    dual_by_id = _load_jsonl_by_id(artifacts_dir / "dev_variant_logits_dual_view_crosshair.jsonl")
    nomark_by_id = _load_jsonl_by_id(artifacts_dir / "dev_variant_logits_no_mark_centered.jsonl")
    q3_2b_by_id = _load_jsonl_by_id(artifacts_dir / "dev_variant_logits_qwen3_vl_2b_dual_view.jsonl")

    cal_abl = json.loads((artifacts_dir / "seed42_fold1_calibration_and_ablations.json").read_text(encoding="utf-8"))
    gate2 = json.loads((artifacts_dir / "gate2_recovery_dev.json").read_text(encoding="utf-8"))
    env_stats = json.loads((artifacts_dir / "colab_env_and_throughput.json").read_text(encoding="utf-8"))
    equiv_stats = json.loads((artifacts_dir / "mvp_merged_equivalence.json").read_text(encoding="utf-8"))

    t_native = float(cal_abl["variants"]["native"]["t_opt"])
    t_dual = float(cal_abl["variants"]["dual_view"]["t_opt"])
    t_nomark = float(cal_abl["variants"]["no_mark"]["t_opt"])
    t_q3 = float(cal_abl["variants"]["qwen3_vl_2b"]["t_opt"])
    gate2_decision = str(gate2["decision"])

    b3_crop500_scores = _extract_b3_subview_scores(b3_by_id, "crop500")
    b3_full_scores = _extract_b3_subview_scores(b3_by_id, "native_full")

    # Select Fold-1 operating point tau_exit achieving >= 95% early-exit precision on unseen Fold 1
    tau_grid = [round(0.40 + 0.01 * i, 2) for i in range(56)]  # 0.40 .. 0.95
    rc_native_f1 = compute_risk_coverage_curve(
        fold1_records, native_by_id, tau_grid, temperature=t_native, mode="verify_skip", use_centroid=False
    )
    rc_native_dev = compute_risk_coverage_curve(
        dev_records, native_by_id, tau_grid, temperature=t_native, mode="verify_skip", use_centroid=False
    )
    rc_b3_dev = compute_risk_coverage_curve(
        dev_records, b3_crop500_scores, tau_grid, temperature=1.0, mode="verify_skip", use_centroid=False
    )

    op_f1 = select_operating_point_at_precision(rc_native_f1, min_precision=0.95, min_exits=20)
    assert op_f1 is not None
    tau_exit_opt = float(op_f1["tau_exit"])

    # B4 Risk-Coverage sweeps (mean_logprob & neg_entropy) + Fold-1 95% operating point
    lp_vals = sorted({round(float(b4_by_id[str(r["sample_id"])]["mean_logprob"]), 3) for r in fold1_records})
    lp_grid = [lp_vals[int(i * (len(lp_vals) - 1) / 35)] for i in range(36)]
    rc_b4_lp_f1 = [
        {**replay_b4_confidence_gating(fold1_records, b4_by_id, signal="mean_logprob", threshold=th), "tau_exit": th}
        for th in lp_grid
    ]
    rc_b4_lp_dev = [
        {**replay_b4_confidence_gating(dev_records, b4_by_id, signal="mean_logprob", threshold=th), "tau_exit": th}
        for th in lp_grid
    ]
    op_b4_lp_f1 = select_operating_point_at_precision(rc_b4_lp_f1, min_precision=0.95, min_exits=20)
    th_b4_lp = float(op_b4_lp_f1["tau_exit"]) if op_b4_lp_f1 else -0.22

    ent_vals = sorted({round(float(b4_by_id[str(r["sample_id"])]["neg_entropy"]), 3) for r in fold1_records})
    ent_grid = [ent_vals[int(i * (len(ent_vals) - 1) / 35)] for i in range(36)]
    rc_b4_ent_dev = [
        {**replay_b4_confidence_gating(dev_records, b4_by_id, signal="neg_entropy", threshold=th), "tau_exit": th}
        for th in ent_grid
    ]

    # Reference vectors on Dev and Fold 1
    b0_vec = np.array([int(bool(r["full_ok"])) for r in dev_records], dtype=int)
    b1_vec = np.array([int(bool(r["final_ok"])) for r in dev_records], dtype=int)
    oracle_vec = np.array([int(bool(r["any_ok"])) for r in dev_records], dtype=int)

    b0_f1_vec = np.array([int(bool(r["full_ok"])) for r in fold1_records], dtype=int)
    b1_f1_vec = np.array([int(bool(r["final_ok"])) for r in fold1_records], dtype=int)

    # Replays for all methods
    res_b2_14 = _compute_b2_agreement_baseline(dev_records, 14.0)
    res_b2_50 = _compute_b2_agreement_baseline(dev_records, 50.0)
    res_b3_crop_v = replay_vsr_policy(dev_records, b3_crop500_scores, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=1.0)
    res_b3_crop_vs = replay_vsr_policy(dev_records, b3_crop500_scores, tau_exit=tau_exit_opt, tau_recover=0.0, mode="verify_skip", temperature=1.0)
    res_b3_full_v = replay_vsr_policy(dev_records, b3_full_scores, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=1.0)
    res_b4_lp = replay_b4_confidence_gating(dev_records, b4_by_id, signal="mean_logprob", threshold=th_b4_lp)
    res_b4_ent = replay_b4_confidence_gating(dev_records, b4_by_id, signal="neg_entropy", threshold=-4.75)

    res_vsr_verify = replay_vsr_policy(dev_records, native_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_native)
    res_vsr_verify_aug = replay_vsr_policy(dev_records, native_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_native, use_centroid=True)
    res_vsr_skip = replay_vsr_policy(dev_records, native_by_id, tau_exit=tau_exit_opt, tau_recover=0.70, mode="verify_skip", temperature=t_native)
    res_vsr_gate2 = replay_vsr_policy(
        dev_records,
        native_by_id,
        tau_exit=tau_exit_opt,
        tau_recover=0.70,
        delta_rec=0.05,
        mode="verify_skip_recover",
        temperature=t_native,
        gate2_decision=gate2_decision,
    )
    res_vsr_theo_rec = replay_vsr_policy(
        dev_records,
        native_by_id,
        tau_exit=tau_exit_opt,
        tau_recover=0.70,
        delta_rec=0.05,
        mode="verify_skip_recover",
        temperature=t_native,
        gate2_decision=None,
    )

    # Fold-1 unseen replays for variants
    f1_b3_crop_v = replay_vsr_policy(fold1_records, b3_crop500_scores, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=1.0)
    f1_vsr_verify = replay_vsr_policy(fold1_records, native_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_native)
    f1_vsr_skip = replay_vsr_policy(fold1_records, native_by_id, tau_exit=tau_exit_opt, tau_recover=0.70, mode="verify_skip", temperature=t_native)
    f1_dual_verify = replay_vsr_policy(fold1_records, dual_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_dual)
    f1_dual_aug = replay_vsr_policy(fold1_records, dual_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_dual, use_centroid=True)
    f1_nomark_verify = replay_vsr_policy(fold1_records, nomark_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_nomark)
    f1_q3_verify = replay_vsr_policy(fold1_records, q3_2b_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_q3)
    f1_b4_lp = replay_b4_confidence_gating(fold1_records, b4_by_id, signal="mean_logprob", threshold=th_b4_lp)

    dev_dual_verify = replay_vsr_policy(dev_records, dual_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_dual)
    dev_dual_aug = replay_vsr_policy(dev_records, dual_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_dual, use_centroid=True)
    dev_nomark_verify = replay_vsr_policy(dev_records, nomark_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_nomark)
    dev_q3_verify = replay_vsr_policy(dev_records, q3_2b_by_id, tau_exit=1.0, tau_recover=0.0, mode="verify", temperature=t_q3)

    def _pack_method(
        name: str,
        vec: Sequence[int] | np.ndarray,
        calls_list: Sequence[tuple[int, int]],
        *,
        is_native_full_2b: bool = False,
        is_dual_view_2b: bool = False,
        dual_view_factor: int = 28,
        peak_vram_mb: float = 17888.01,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arr = np.asarray(vec, dtype=int)
        c8 = float(np.mean([x[0] for x in calls_list]))
        c2 = float(np.mean([x[1] for x in calls_list]))
        mc_b0 = exact_mcnemar(b0_vec, arr)
        mc_b1 = exact_mcnemar(b1_vec, arr)
        bs_b0 = app_clustered_bootstrap(dev_records, b0_vec, arr, n_boot=2000, seed=42)
        bs_b1 = app_clustered_bootstrap(dev_records, b1_vec, arr, n_boot=2000, seed=42)
        lat = _simulate_l4_latencies_ms(calls_list, dev_records, b4_by_id, env_stats, is_native_full_2b=is_native_full_2b)
        toks = _compute_visual_tokens(
            calls_list,
            dev_records,
            b4_by_id,
            env_stats,
            is_native_full_2b=is_native_full_2b,
            is_dual_view_2b=is_dual_view_2b,
            dual_view_factor=dual_view_factor,
        )
        out = {
            "name": name,
            "n_total": int(arr.size),
            "n_correct": int(np.sum(arr)),
            "accuracy": float(np.mean(arr)),
            "mean_calls_8b": c8,
            "mean_calls_2b": c2,
            "visual_tokens": toks,
            "latency_l4_sim_ms": lat,
            "peak_vram_mb": peak_vram_mb,
            "mcnemar_vs_b0": mc_b0,
            "mcnemar_vs_b1": mc_b1,
            "bootstrap_ci_vs_b0": bs_b0,
            "bootstrap_ci_vs_b1": bs_b1,
        }
        if extra:
            out.update(extra)
        return out

    b4_full_rerun_vec = np.array(
        [
            int(is_point_in_bbox(b4_by_id[str(r["sample_id"])]["full_point_rerun"], r["target_bbox"]))
            for r in dev_records
        ],
        dtype=int,
    )

    methods_dev = {
        "b0": _pack_method("B0 Single-View (8B)", b0_vec, [(1, 0)] * len(dev_records), peak_vram_mb=16732.90, extra={"b0_rerun_n_correct": int(np.sum(b4_full_rerun_vec)), "b0_rerun_accuracy": float(np.mean(b4_full_rerun_vec))}),
        "b1_mvp": _pack_method("B1 Legacy MVP (4x 8B)", b1_vec, [(4, 0)] * len(dev_records), peak_vram_mb=17892.86),
        "mvp_merged": _pack_method("MVP-Merged (3x 8B)", b1_vec, [(3, 0)] * len(dev_records), peak_vram_mb=17892.86),
        "b2_agree_14px": _pack_method(
            "B2 Agree (tau=14px)",
            res_b2_14["correct_vec"],
            [(2 if math.hypot(r["candidates_raw"][0]["point"][0] - r["candidates_raw"][1]["point"][0], r["candidates_raw"][0]["point"][1] - r["candidates_raw"][1]["point"][1]) <= 14.0 else 3, 0) for r in dev_records],
            peak_vram_mb=17892.86,
        ),
        "b2_agree_50px": _pack_method(
            "B2 Agree (tau=50px)",
            res_b2_50["correct_vec"],
            [(2 if math.hypot(dev_records[i]["candidates_raw"][0]["point"][0] - dev_records[i]["candidates_raw"][1]["point"][0], dev_records[i]["candidates_raw"][0]["point"][1] - dev_records[i]["candidates_raw"][1]["point"][1]) <= 50.0 else 3, 0) for i in range(len(dev_records))],
            peak_vram_mb=17892.86,
        ),
        "b3_crop500_verify": _pack_method(
            "B3 Native 2B Critic (crop500)",
            res_b3_crop_v["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_b3_crop_v["per_sample"]],
        ),
        "b3_crop500_verify_skip": _pack_method(
            "B3 Native 2B (Verify+Skip)",
            res_b3_crop_vs["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_b3_crop_vs["per_sample"]],
            extra={"skip_rate": res_b3_crop_vs["skip_rate"], "early_exit_precision": res_b3_crop_vs["early_exit_precision"]},
        ),
        "b3_native_full_verify": _pack_method(
            "B3 Native 2B (Full Image)",
            res_b3_full_v["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_b3_full_v["per_sample"]],
            is_native_full_2b=True,
        ),
        "b4_logprob_95p": _pack_method(
            f"B4 Mean Logprob Gate (th={th_b4_lp:.3f})",
            res_b4_lp["correct_vec"],
            [(3 if br == "verify" else 1, 0) for br in ["skip" if float(b4_by_id[str(r["sample_id"])]["mean_logprob"]) >= th_b4_lp else "verify" for r in dev_records]],
            peak_vram_mb=17892.86,
            extra={
                "skip_rate": res_b4_lp["skip_rate"],
                "early_exit_precision": res_b4_lp["early_exit_precision"],
                "false_exit_count_rescued": res_b4_lp["false_exit_count_rescued"],
                "false_exit_rate_rescued": res_b4_lp["false_exit_rate_rescued"],
            },
        ),
        "vsr_native_verify": _pack_method(
            "VSR Verify (Native LoRA C_raw)",
            res_vsr_verify["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_vsr_verify["per_sample"]],
        ),
        "vsr_native_verify_aug": _pack_method(
            "VSR Verify (Native LoRA C_aug)",
            res_vsr_verify_aug["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_vsr_verify_aug["per_sample"]],
        ),
        "vsr_native_verify_skip": _pack_method(
            f"VSR Verify+Skip (tau={tau_exit_opt:.2f})",
            res_vsr_skip["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_vsr_skip["per_sample"]],
            extra={
                "branch_counts": res_vsr_skip["branch_counts"],
                "skip_rate": res_vsr_skip["skip_rate"],
                "early_exit_precision": res_vsr_skip["early_exit_precision"],
                "early_exit_correct": res_vsr_skip["early_exit_correct"],
                "early_exit_total": res_vsr_skip["early_exit_total"],
                "false_exit_count_rescued": res_vsr_skip["false_exit_count_rescued"],
                "false_exit_rate_rescued": res_vsr_skip["false_exit_rate_rescued"],
            },
        ),
        "vsr_gate2_active": _pack_method(
            "Full VSR (Gate-2 FALLBACK_VERIFY_SKIP)",
            res_vsr_gate2["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_vsr_gate2["per_sample"]],
            extra={
                "effective_mode": res_vsr_gate2["effective_mode"],
                "branch_counts": res_vsr_gate2["branch_counts"],
            },
        ),
        "vsr_theoretical_recover": _pack_method(
            "VSR Theoretical Recover Replay (Type C slots)",
            res_vsr_theo_rec["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in res_vsr_theo_rec["per_sample"]],
            extra={
                "effective_mode": res_vsr_theo_rec["effective_mode"],
                "recover_attempted": res_vsr_theo_rec["recover_attempted_count"],
                "recover_accepted": res_vsr_theo_rec["recover_accepted_count"],
                "note": "Only Type C rows have rec logits; Gate-2 non-TC check found -11 net delta (-0.66% Dev net).",
            },
        ),
        "ablation_dual_view_verify": _pack_method(
            "LoRA Dual-View Crosshair (Verify C_raw)",
            dev_dual_verify["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in dev_dual_verify["per_sample"]],
            is_dual_view_2b=True,
            dual_view_factor=28,
        ),
        "ablation_dual_view_verify_aug": _pack_method(
            "LoRA Dual-View Crosshair (Verify C_aug)",
            dev_dual_aug["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in dev_dual_aug["per_sample"]],
            is_dual_view_2b=True,
            dual_view_factor=28,
        ),
        "ablation_no_mark_verify": _pack_method(
            "LoRA No-Mark Centered (Verify C_raw)",
            dev_nomark_verify["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in dev_nomark_verify["per_sample"]],
        ),
        "ablation_qwen3_2b_verify": _pack_method(
            "LoRA Qwen3-VL-2B Dual-View (Verify C_raw)",
            dev_q3_verify["correct_vec"],
            [(p["calls_8b"], p["calls_2b"]) for p in dev_q3_verify["per_sample"]],
            is_dual_view_2b=True,
            dual_view_factor=32,
        ),
        "raw_oracle": _pack_method("Raw Candidate Oracle", oracle_vec, [(3, 0)] * len(dev_records)),
    }

    # Unseen Fold 1 (n=506) metrics
    def _pack_f1(name: str, res_or_vec: Any) -> dict[str, Any]:
        vec = np.asarray(res_or_vec["correct_vec"] if isinstance(res_or_vec, dict) else res_or_vec, dtype=int)
        return {
            "name": name,
            "n_total": int(vec.size),
            "n_correct": int(np.sum(vec)),
            "accuracy": float(np.mean(vec)),
            "mcnemar_vs_b0": exact_mcnemar(b0_f1_vec, vec),
            "mcnemar_vs_b1": exact_mcnemar(b1_f1_vec, vec),
            "bootstrap_ci_vs_b0": app_clustered_bootstrap(fold1_records, b0_f1_vec, vec, n_boot=2000, seed=42),
            "bootstrap_ci_vs_b1": app_clustered_bootstrap(fold1_records, b1_f1_vec, vec, n_boot=2000, seed=42),
        }

    methods_fold1 = {
        "b0": _pack_f1("B0 Single-View", b0_f1_vec),
        "b1_mvp": _pack_f1("B1 MVP / MVP-Merged", b1_f1_vec),
        "b3_crop500_verify": _pack_f1("B3 Native 2B (crop500)", f1_b3_crop_v),
        "b4_logprob_95p": {**_pack_f1("B4 Mean Logprob Gate", f1_b4_lp), "skip_rate": f1_b4_lp["skip_rate"], "early_exit_precision": f1_b4_lp["early_exit_precision"], "mean_calls_8b": f1_b4_lp["mean_calls_8b"]},
        "vsr_native_verify": _pack_f1("VSR Verify (Native LoRA)", f1_vsr_verify),
        "vsr_native_verify_skip": {
            **_pack_f1(f"VSR Verify+Skip (tau={tau_exit_opt:.2f})", f1_vsr_skip),
            "skip_rate": f1_vsr_skip["skip_rate"],
            "early_exit_precision": f1_vsr_skip["early_exit_precision"],
            "false_exit_count_rescued": f1_vsr_skip["false_exit_count_rescued"],
            "false_exit_rate_rescued": f1_vsr_skip["false_exit_rate_rescued"],
            "mean_calls_8b": f1_vsr_skip["mean_calls_8b"],
            "mean_calls_2b": f1_vsr_skip["mean_calls_2b"],
        },
        "ablation_dual_view_verify": _pack_f1("LoRA Dual-View (C_raw)", f1_dual_verify),
        "ablation_dual_view_verify_aug": _pack_f1("LoRA Dual-View (C_aug)", f1_dual_aug),
        "ablation_no_mark_verify": _pack_f1("LoRA No-Mark (C_raw)", f1_nomark_verify),
        "ablation_qwen3_2b_verify": _pack_f1("LoRA Qwen3-VL-2B (C_raw)", f1_q3_verify),
    }

    # Calibration summaries (Fold 1 unseen + Full Dev)
    cal_b3_f1 = _candidate_calibration_summary(fold1_records, b3_crop500_scores, temperature=1.0)
    cal_b3_dev = _candidate_calibration_summary(dev_records, b3_crop500_scores, temperature=1.0)
    cal_native_pre_f1 = _candidate_calibration_summary(fold1_records, native_by_id, temperature=1.0)
    cal_native_post_f1 = _candidate_calibration_summary(fold1_records, native_by_id, temperature=t_native)
    cal_native_post_dev = _candidate_calibration_summary(dev_records, native_by_id, temperature=t_native)

    # B4 single-pass intrinsic AUROCs on Dev (n=1061) & Fold 1 (n=506)
    def _b4_auroc(recs: Sequence[dict[str, Any]], sig: str) -> float:
        vals = np.array(
            [
                (-float(b4_by_id[str(r["sample_id"])]["attn_spread"]) if sig == "neg_attn_spread"
                 else -float(b4_by_id[str(r["sample_id"])]["mean_pair_l2"]) if sig == "neg_mean_pair_l2"
                 else float(b4_by_id[str(r["sample_id"])][sig]))
                for r in recs
            ],
            dtype=np.float64,
        )
        # Rank-normalize to (0, 1) solely for threshold-free AUROC computation
        ranks = np.argsort(np.argsort(vals)) / max(1.0, float(len(vals) - 1))
        y = np.array([int(bool(r["full_ok"])) for r in recs], dtype=np.float64)
        return calibration_metrics(ranks, y)["auroc"]

    n1061_8b_lat = np.array([float(b4_by_id[str(r["sample_id"])]["latency_ms"]) for r in dev_records], dtype=np.float64)
    n1061_8b_tok = np.array(
        [(int(b4_by_id[str(r["sample_id"])]["resized_size"][0]) // 32) * (int(b4_by_id[str(r["sample_id"])]["resized_size"][1]) // 32) for r in dev_records],
        dtype=np.float64,
    )

    summary: dict[str, Any] = {
        "split_boundary": {
            "dev_total": len(dev_records),
            "fold_0_train": sum(1 for r in dev_records if r["fold"] == 0),
            "fold_1_val": len(fold1_records),
            "dev_rescued_by_mvp": sum(1 for r in dev_records if r["error_type"] == "rescued_by_mvp"),
            "dev_type_c": sum(1 for r in dev_records if r["error_type"] == "both_wrong"),
            "note": "Fold 0 (n=555) is in-sample for LoRA; Fold 1 (n=506) is unseen out-of-sample.",
        },
        "gate1": {
            "winner_short_key": cal_abl["winning_short_key"],
            "winner_variant": cal_abl["winning_variant"],
            "t_opt": t_native,
            "fold1_ablations": {
                k: {
                    "variant": v["variant"],
                    "t_opt": v["t_opt"],
                    "fold1_selection_acc_raw3": v["fold1_selection_acc_raw3"],
                    "fold1_auroc": v["fold1_auroc"],
                    "fold1_auprc": v["fold1_auprc"],
                    "fold1_ece_before": v["fold1_ece_before"],
                    "fold1_ece_after": v["fold1_ece_after"],
                    "fold1_brier_before": v["fold1_brier_before"],
                    "fold1_brier_after": v["fold1_brier_after"],
                    "train_time_sec": v["train_time_sec"],
                    "peak_vram_mb": v["train_meta"]["peak_vram_mb"],
                }
                for k, v in cal_abl["variants"].items()
            },
        },
        "gate2": {
            "decision": gate2_decision,
            "n_dev_type_c": gate2["n_dev_type_c"],
            "covered": gate2["covered"],
            "missed": gate2["missed"],
            "non_tc_low_conf_check": gate2["non_tc_low_conf_check"],
            "methods": gate2["methods"],
        },
        "calibration": {
            "b3_zero_shot_fold1": cal_b3_f1,
            "b3_zero_shot_dev": cal_b3_dev,
            "lora_native_pre_fold1": cal_native_pre_f1,
            "lora_native_post_fold1": cal_native_post_f1,
            "lora_native_post_dev_includes_train": cal_native_post_dev,
            "b4_intrinsic_full_ok_auroc": {
                "dev_mean_logprob": _b4_auroc(dev_records, "mean_logprob"),
                "fold1_mean_logprob": _b4_auroc(fold1_records, "mean_logprob"),
                "dev_neg_entropy": _b4_auroc(dev_records, "neg_entropy"),
                "fold1_neg_entropy": _b4_auroc(fold1_records, "neg_entropy"),
                "dev_neg_attn_spread": _b4_auroc(dev_records, "neg_attn_spread"),
                "dev_neg_mean_pair_l2_post_crop": _b4_auroc(dev_records, "neg_mean_pair_l2"),
            },
        },
        "operating_point": {
            "tau_exit": tau_exit_opt,
            "target_early_exit_precision": 0.95,
            "fold1": {
                "coverage": f1_vsr_skip["skip_rate"],
                "early_exit_precision": f1_vsr_skip["early_exit_precision"],
                "early_exit_correct": f1_vsr_skip["early_exit_correct"],
                "early_exit_total": f1_vsr_skip["early_exit_total"],
                "false_exit_count_rescued": f1_vsr_skip["false_exit_count_rescued"],
                "false_exit_rate_rescued": f1_vsr_skip["false_exit_rate_rescued"],
                "accuracy": f1_vsr_skip["accuracy"],
                "mean_calls_8b": f1_vsr_skip["mean_calls_8b"],
            },
            "dev": {
                "coverage": res_vsr_skip["skip_rate"],
                "early_exit_precision": res_vsr_skip["early_exit_precision"],
                "early_exit_correct": res_vsr_skip["early_exit_correct"],
                "early_exit_total": res_vsr_skip["early_exit_total"],
                "false_exit_count_rescued": res_vsr_skip["false_exit_count_rescued"],
                "false_exit_rate_rescued": res_vsr_skip["false_exit_rate_rescued"],
                "accuracy": res_vsr_skip["accuracy"],
                "mean_calls_8b": res_vsr_skip["mean_calls_8b"],
            },
        },
        "methods_dev": methods_dev,
        "methods_fold1": methods_fold1,
        "error_decomposition_dev": {
            "verify": _compute_post_vsr_error_decomposition(dev_records, res_vsr_verify),
            "verify_skip": _compute_post_vsr_error_decomposition(dev_records, res_vsr_skip),
        },
        "hardware": {
            "gpu_name": env_stats["gpu_name"],
            "n1061_8b_full_mean_ms": float(np.mean(n1061_8b_lat)),
            "n1061_8b_full_median_ms": float(np.median(n1061_8b_lat)),
            "n1061_8b_full_p95_ms": float(np.percentile(n1061_8b_lat, 95)),
            "n1061_8b_full_mean_visual_tokens": float(np.mean(n1061_8b_tok)),
            "qwen2vl_2b_crop500_visual_tokens_analytical": QWEN2VL_CROP500_TOKENS,
            "coexistence_peak_vram_mb": env_stats["coexistence"]["peak_vram_coexistence_mb"],
            "throughput": env_stats["throughput"],
            "mvp_merged_equivalence": equiv_stats["summary"],
        },
        "curves": {
            "risk_coverage_native_fold1": rc_native_f1,
            "risk_coverage_native_dev": rc_native_dev,
            "risk_coverage_b3_dev": rc_b3_dev,
            "risk_coverage_b4_mean_logprob_dev": rc_b4_lp_dev,
            "risk_coverage_b4_neg_entropy_dev": rc_b4_ent_dev,
        },
    }

    assert_no_holdout_records(dev_records)
    out_json = artifacts_dir / "dev_evaluation_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact CSV table for quick inspection
    out_csv = artifacts_dir / "dev_evaluation_summary.csv"
    csv_fields = [
        "key",
        "name",
        "n_total",
        "n_correct",
        "accuracy",
        "mean_calls_8b",
        "mean_calls_2b",
        "mean_tokens_8b",
        "mean_tokens_2b_analytical",
        "lat_mean_ms",
        "lat_median_ms",
        "lat_p95_ms",
        "peak_vram_mb",
        "mcnemar_p_vs_b0",
        "mcnemar_p_vs_b1",
        "ci95_low_vs_b0",
        "ci95_high_vs_b0",
        "ci95_low_vs_b1",
        "ci95_high_vs_b1",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for k, m in methods_dev.items():
            writer.writerow(
                {
                    "key": k,
                    "name": m["name"],
                    "n_total": m["n_total"],
                    "n_correct": m["n_correct"],
                    "accuracy": f"{m['accuracy']:.6f}",
                    "mean_calls_8b": f"{m['mean_calls_8b']:.4f}",
                    "mean_calls_2b": f"{m['mean_calls_2b']:.4f}",
                    "mean_tokens_8b": f"{m['visual_tokens']['mean_tokens_8b']:.1f}",
                    "mean_tokens_2b_analytical": f"{m['visual_tokens']['mean_tokens_2b_analytical']:.1f}",
                    "lat_mean_ms": f"{m['latency_l4_sim_ms']['mean_ms']:.2f}",
                    "lat_median_ms": f"{m['latency_l4_sim_ms']['median_ms']:.2f}",
                    "lat_p95_ms": f"{m['latency_l4_sim_ms']['p95_ms']:.2f}",
                    "peak_vram_mb": f"{m['peak_vram_mb']:.2f}",
                    "mcnemar_p_vs_b0": f"{m['mcnemar_vs_b0']['p_value']:.6g}",
                    "mcnemar_p_vs_b1": f"{m['mcnemar_vs_b1']['p_value']:.6g}",
                    "ci95_low_vs_b0": f"{m['bootstrap_ci_vs_b0']['ci_low']:.6f}",
                    "ci95_high_vs_b0": f"{m['bootstrap_ci_vs_b0']['ci_high']:.6f}",
                    "ci95_low_vs_b1": f"{m['bootstrap_ci_vs_b1']['ci_low']:.6f}",
                    "ci95_high_vs_b1": f"{m['bootstrap_ci_vs_b1']['ci_high']:.6f}",
                }
            )

    generate_figures(summary, artifacts_dir / "figures", report_fig_dir=report_fig_dir)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VSR offline Dev evaluation and generate figures.")
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--report-figures-dir", type=Path, default=DEFAULT_REPORT_FIGURES_DIR)
    parser.add_argument("--no-report-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rep_dir = None if args.no_report_figures else args.report_figures_dir
    summary = run_dev_evaluation(artifacts_dir=args.artifacts_dir, report_fig_dir=rep_dir)
    op = summary["operating_point"]
    print(
        json.dumps(
            {
                "dev_total": summary["split_boundary"]["dev_total"],
                "gate1_winner": summary["gate1"]["winner_variant"],
                "t_opt": summary["gate1"]["t_opt"],
                "gate2_decision": summary["gate2"]["decision"],
                "tau_exit_opt": op["tau_exit"],
                "fold1_verify_skip": op["fold1"],
                "dev_verify_skip": op["dev"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
