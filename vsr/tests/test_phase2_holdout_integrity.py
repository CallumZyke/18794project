"""Phase 2 Sealed Holdout (Fold 2, n=520) Integrity, Reconciliation & Dev Anti-Leakage Tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

VSR_ROOT = Path(__file__).resolve().parents[1]
P2_DIR = VSR_ROOT / "artifacts" / "phase2_holdout"
DEV_ARTIFACTS = [
    VSR_ROOT / "artifacts" / "dev_b3_logits.jsonl",
    VSR_ROOT / "artifacts" / "dev_b4_confidence.jsonl",
    VSR_ROOT / "artifacts" / "dev_evaluation_summary.json",
    VSR_ROOT / "artifacts" / "dev_evaluation_summary.csv",
    VSR_ROOT / "artifacts" / "morning_gate_report.md",
]


def test_phase2_artifacts_complete_and_reconcile_full_benchmark() -> None:
    summary_path = P2_DIR / "holdout_evaluation_summary.json"
    assert summary_path.exists(), "Missing Phase 2 holdout_evaluation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    dev_sum = json.loads((VSR_ROOT / "artifacts" / "dev_evaluation_summary.json").read_text(encoding="utf-8"))
    audit = json.loads((VSR_ROOT / "artifacts" / "manifest_audit.json").read_text(encoding="utf-8"))

    # Exact frozen threshold provenance from Dev
    assert summary["frozen_thresholds"]["tau_exit"] == dev_sum["operating_point"]["tau_exit"] == 0.77
    assert summary["frozen_thresholds"]["b4_mean_logprob_threshold"] == -0.167
    assert summary["frozen_thresholds"]["gate2_decision"] == "FALLBACK_VERIFY_SKIP"

    # Exact reconciliation: Dev (1061) + Holdout (520) == Full Benchmark (1581)
    assert dev_sum["split_boundary"]["dev_total"] + summary["methods"]["b0_single"]["n"] == 1581
    assert dev_sum["methods_dev"]["b0"]["n_correct"] + summary["methods"]["b0_single"]["correct"] == 864
    assert dev_sum["methods_dev"]["b1_mvp"]["n_correct"] + summary["methods"]["b1_mvp_orig"]["correct"] == 1025
    assert dev_sum["methods_dev"]["raw_oracle"]["n_correct"] + summary["oracle"]["raw_correct"] == 1114
    assert audit["total_samples"] == 1581

    # 3 seeds all present and valid
    for seed_key in ("42", "1024", "2026"):
        assert seed_key in summary["vsr_3seed_verify"]["per_seed"]
        assert seed_key in summary["vsr_3seed_verify_skip"]["per_seed"]
        assert (P2_DIR / f"holdout_lora_seed{seed_key}_logits.jsonl").exists()
        # Every seed beats B1 MVP on Verify+Skip
        assert summary["vsr_3seed_verify_skip"]["per_seed"][seed_key]["accuracy"] > summary["methods"]["b1_mvp_orig"]["accuracy"]

    # Figures & 3x30 latency benchmark present
    for fname in ("holdout_risk_coverage.pdf", "holdout_risk_coverage.png", "holdout_pareto_frontiers.pdf", "holdout_pareto_frontiers.png"):
        assert (P2_DIR / "figures" / fname).exists()
    lat = summary["hardware"]["latency_3x30"]
    assert lat["n_samples"] == 30 and lat["n_repeats"] == 3


def test_dev_artifacts_remain_strictly_free_of_fold2_leakage() -> None:
    splits = json.loads((VSR_ROOT / "configs" / "splits.json").read_text(encoding="utf-8"))
    fold2_groups = set(splits["holdout_groups"])
    assert len(fold2_groups) == 10
    pat = re.compile(r"\b(?:" + "|".join(re.escape(g) for g in sorted(fold2_groups)) + r")\b", re.IGNORECASE)
    for p in DEV_ARTIFACTS:
        assert p.exists(), f"Missing Dev artifact {p}"
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = pat.search(txt)
        assert not m, f"Fold 2 group {m.group(0)!r} leaked into Phase-1 Dev artifact {p.name}"


def test_report_and_script_have_zero_pending_holdout_placeholders() -> None:
    for rel in ("report/main.tex", "report/presentation_6min.md"):
        txt = (VSR_ROOT / rel).read_text(encoding="utf-8")
        for forbidden in ("PENDING_HOLDOUT", r"\phold", r"\pendingholdout", "TBD", "TODO"):
            assert forbidden not in txt, f"Unfilled placeholder {forbidden!r} remains in {rel}"
    assert (VSR_ROOT / "report" / "main.pdf").stat().st_size > 100_000
    assert (VSR_ROOT / "report" / "figures" / "holdout_risk_coverage.pdf").exists()
    assert (VSR_ROOT / "report" / "figures" / "holdout_pareto_frontiers.pdf").exists()
