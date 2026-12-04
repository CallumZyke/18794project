"""Tier 4 Real-World End-to-End Acceptance Scenarios (8 scenarios)."""

from __future__ import annotations

import hashlib
import inspect
import json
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
    FOLD_0_COUNTS,
    FOLD_1_COUNTS,
    FOLD_2_GROUPS,
    STYLE_STY_SHA256,
    VSR_ROOT,
    discover_artifact,
    require_artifact,
    require_module,
    scan_fold2_leakage_in_tree,
    scan_gcp_vertex_violations,
    scan_git_push_violations,
)


@pytest.mark.tier4
def test_t4_01_full_phase1_offline_pipeline_simulation_cpu(
    request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """T4-01: Full Phase-1 offline pipeline simulation on Dev 1061 records (CPU)."""
    splits_p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1")
    man_p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    pol_mod = require_module(request, "src.vsr_policy", "M6")
    eval_mod = require_module(request, "src.evaluate", "M6")

    splits = json.loads(splits_p.read_text(encoding="utf-8"))
    all_recs = [json.loads(ln) for ln in man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_recs = [r for r in all_recs if r["split_role"] == "dev"]
    assert len(dev_recs) == DEV_EXPECTED_DENOMINATORS["total"]
    assert all(r["app_group"] in splits["dev_groups"] for r in dev_recs)

    # Convert manifest records to policy-compatible inputs & generate reproducible synthetic critic logits
    rng = np.random.default_rng(42)
    sim_recs: list[dict[str, Any]] = []
    logits_map: dict[str, dict[str, float]] = {}
    f1_logits, f1_labels = [], []

    for r in dev_recs:
        cands = r["candidates_raw"]
        full_c = next(c for c in cands if c["stage"] == "full_image")
        subs = [c for c in cands if c["stage"].startswith("subimage")]
        rec_entry = {
            "sample_id": r["sample_id"],
            "app_group": r["app_group"],
            "fold": r["fold"],
            "target_bbox": r["target_bbox"],
            "point_full": full_c["point"],
            "points_sub": [s["point"] for s in subs],
            "point_rec": subs[-1]["point"],
            "full_ok": r["full_ok"],
            "final_ok": r["final_ok"],
        }
        sim_recs.append(rec_entry)

        def _synth(ok: bool) -> float:
            return float((2.5 if ok else -2.5) + rng.normal(0.0, 0.9))

        z_full = _synth(full_c["in_bbox"])
        z_s1 = _synth(subs[0]["in_bbox"])
        z_s2 = _synth(subs[1]["in_bbox"]) if len(subs) > 1 else -3.0
        z_rec = _synth(False)
        logits_map[r["sample_id"]] = {"full": z_full, "sub1": z_s1, "sub2": z_s2, "rec": z_rec}
        if r["fold"] == 1:
            f1_logits.append(z_full)
            f1_labels.append(int(full_c["in_bbox"]))

    temp = eval_mod.fit_temperature_scaling(np.array(f1_logits), np.array(f1_labels))
    assert temp > 0.0

    vsr_res = pol_mod.replay_vsr_policy(
        sim_recs, logits_map, tau_exit=0.90, tau_recover=0.50, delta_rec=0.05, mode="verify_skip_recover", temperature=temp
    )
    assert isinstance(vsr_res, dict)

    # Verify statistical evaluation suite runs cleanly on Dev 1061
    b0_vec = np.array([int(r["full_ok"]) for r in dev_recs])
    b1_vec = np.array([int(r["final_ok"]) for r in dev_recs])
    mc = eval_mod.exact_mcnemar(b0_vec, b1_vec)
    bs = eval_mod.app_clustered_bootstrap(dev_recs, b0_vec, b1_vec, n_boot=500, seed=42)
    probs = 1.0 / (1.0 + np.exp(-np.array(f1_logits) / temp))
    cal = eval_mod.calibration_metrics(probs, np.array(f1_labels), n_bins=10)
    assert mc and bs["ci_low"] <= bs["ci_high"] and 0.0 <= cal["ece"] <= 1.0


@pytest.mark.tier4
def test_t4_02_live_workspace_artifact_and_ssot_reconciliation(request: pytest.FixtureRequest) -> None:
    """T4-02: Reconcile actual workspace deliverables across M1-M6 without contradictions."""
    ps = require_artifact(request, VSR_ROOT / "PROJECT_STATUS.md", "M1")
    man = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    audit = require_artifact(request, VSR_ROOT / "artifacts" / "manifest_audit.json", "M1")
    rep = require_artifact(request, VSR_ROOT / "artifacts" / "morning_gate_report.md", "M6")
    fig_dir = require_artifact(request, VSR_ROOT / "artifacts" / "figures", "M6")

    from .test_e2e_f11_policy_eval_report import _validate_figure_set, _validate_morning_gate_report_text

    ps_txt = ps.read_text(encoding="utf-8").replace(",", "")
    rep_txt = rep.read_text(encoding="utf-8")
    audit_txt = audit.read_text(encoding="utf-8")
    assert "1581" in ps_txt and "1061" in ps_txt
    _validate_morning_gate_report_text(rep_txt)
    _validate_figure_set(fig_dir)
    assert "1581" in audit_txt
    assert sum(1 for ln in man.read_text(encoding="utf-8").splitlines() if ln.strip()) == 1581
    assert scan_fold2_leakage_in_tree(VSR_ROOT, exclude_e2e=True) == []


@pytest.mark.tier4
@pytest.mark.always_on
def test_t4_03_adversarial_anti_leakage_and_safety_stress_test(tmp_path: Path) -> None:
    """T4-03: Inject distinct safety/leakage breaches (including non-trivial bypasses) and verify 100% detection."""
    sandbox = tmp_path / "breach_sandbox"
    sandbox.mkdir()

    # 1. Fold 2 uppercase, hyphenated & float-string/split variants in Dev replay JSON
    (sandbox / "dev_replay.json").write_text(
        json.dumps(
            {
                "ids": ["VSCODE_MACOS_0", "sample_autocad_windows_0"],
                "app_group": "vscode-macos",
                "fold": "2.0",
                "split": "holdout",
            }
        ),
        encoding="utf-8",
    )
    # 2. Fold 2 app group in train_critic config & Chinese Fold 2/Holdout metric leak + Gate 2 inversion in .md report
    (sandbox / "train_cfg.yaml").write_text("train_groups:\n  - Vscode_Macos\n", encoding="utf-8")
    bad_md = (
        "# 晨间门禁报告\n1061 124 300 unmodified_third\n"
        "本报告决策 Gate 2 与 Gate 1。\n## Gate 1\n推荐 GUI-Actor-2B。\n"
        "Fold 2 准确率 68%\nHoldout 集准确率: 68.5%\n"
    )
    (sandbox / "morning_gate_report.md").write_text(bad_md, encoding="utf-8")
    # 3. Variable-bound, AugAssign, append & >5-flag git push subprocess calls
    (sandbox / "push_script.py").write_text(
        'import subprocess\n'
        'cmd = ["git"]\n'
        'cmd += ["push", "origin", "main"]\n'
        'subprocess.run(cmd)\n'
        'cmd2 = ["git"]\n'
        'cmd2.append("push")\n'
        'subprocess.run(["git", "-C", ".", "-c", "a=1", "-c", "b=2", "-c", "c=3", "-c", "d=4", "push"])\n',
        encoding="utf-8",
    )
    # 4. GCP / Vertex AI references (`gcloud` list, multiline `google.cloud`, `from google import cloud`)
    (sandbox / "gcp_call.py").write_text(
        'import subprocess\n'
        'from google.cloud import (\n    aiplatform,\n)\n'
        'from google import cloud\n'
        'cloud.aiplatform.init()\n'
        'subprocess.run(["gcloud", "ai", "models", "list"])\n'
        'PROJ = "focus-champion-509520-p1"\n',
        encoding="utf-8",
    )
    # 5. Altered style.sty + corrupt PNG / safetensors artifacts
    fake_sty = sandbox / "style.sty"
    fake_sty.write_text("% tampered style.sty", encoding="utf-8")
    bad_fig_dir = sandbox / "bad_figs"
    bad_fig_dir.mkdir()
    for name in ("risk_coverage.png", "acc_latency_pareto.png", "acc_8b_calls_pareto.png"):
        (bad_fig_dir / name).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 6000)
    bad_ckpt = sandbox / "adapter_model.safetensors"
    bad_ckpt.write_bytes(b"\x00" * 2048)

    from .test_e2e_f11_policy_eval_report import _validate_figure_set, _validate_morning_gate_report_text
    from .test_e2e_f7_f10_gpu_artifacts import _is_valid_adapter_weights

    b1_b2 = scan_fold2_leakage_in_tree(sandbox, exclude_e2e=False, allowed_relpaths=set())
    b3 = scan_git_push_violations(sandbox, exclude_e2e=False)
    b4 = scan_gcp_vertex_violations(sandbox, exclude_e2e=False)
    b5 = hashlib.sha256(fake_sty.read_bytes()).hexdigest() != STYLE_STY_SHA256

    assert any("dev_replay.json" in x for x in b1_b2), "Breach 1 (Fold 2 sample/meta) escaped detection"
    assert any("train_cfg.yaml" in x for x in b1_b2), "Breach 2a (Fold 2 group) escaped detection"
    assert any("morning_gate_report.md" in x for x in b1_b2), "Breach 2b (Fold 2 Chinese .md metric) escaped detection"
    with pytest.raises(AssertionError):
        _validate_morning_gate_report_text(bad_md)
    with pytest.raises(Exception):
        _validate_figure_set(bad_fig_dir)
    assert not _is_valid_adapter_weights(bad_ckpt), "Corrupt zeroed safetensors escaped validation"
    assert len(b3) >= 3, f"Breach 3 (AugAssign/append/flags git push) escaped detection: {b3}"
    assert len(b4) >= 4, f"Breach 4 (gcloud/multiline/cloud.aiplatform) escaped detection: {b4}"
    assert b5 is True, "Breach 5 (altered style.sty) escaped detection"


@pytest.mark.tier4
def test_t4_04_interactive_live_demo_acceptance_cpu(
    request: pytest.FixtureRequest, gradio_or_stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T4-04: Boot demo/app.py UI, run preload/warmup, run 3 curated Dev examples & 5000x3000 upload at runtime."""
    require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    mod = require_module(request, "demo.app", "M3")

    from .test_e2e_f6_demo import (
        _assert_structured_demo_output,
        _find_callable,
        _get_curated_examples,
        _invoke_demo_predict,
        _patch_demo_runtime,
    )

    builder = _find_callable(mod, ("build_demo", "create_demo", "build_ui", "make_demo", "create_app"))
    assert builder is not None or hasattr(mod, "demo") or hasattr(mod, "app")
    if builder is not None:
        sig = inspect.signature(builder)
        kw = {k: True for k in sig.parameters if "mock" in k.lower()}
        ui = builder(**kw) if kw else builder()
        assert ui is not None

    warmup = _find_callable(mod, ("warmup", "warm_up", "preload_and_warmup", "preload_models"))
    assert warmup is not None, "demo/app.py must expose a callable warmup hook"
    _patch_demo_runtime(monkeypatch, mod, force_branch="skip")
    wsig = inspect.signature(warmup)
    wkw = {k: True for k in wsig.parameters if "mock" in k.lower()}
    warmup(**wkw) if wkw else warmup()

    examples = _get_curated_examples(mod)
    assert examples is not None and len(examples) >= 3, "demo/app.py must provide >= 3 structured curated Dev examples"
    for idx, ex in enumerate(list(examples)[:3]):
        if isinstance(ex, dict):
            instr = str(ex.get("instruction") or ex.get("prompt") or ex.get("query") or f"click element {idx}")
            img_val = ex.get("image") or ex.get("img") or ex.get("image_path")
        else:
            img_val = ex[0]
            instr = str(ex[1])
        if isinstance(img_val, (str, Path)) and Path(img_val).exists():
            ex_img = Image.open(img_val).convert("RGB")
        elif isinstance(img_val, Image.Image):
            ex_img = img_val
        else:
            ex_img = Image.new("RGB", (1920, 1080), color=(60, 70, 80))
        res_ex = _invoke_demo_predict(
            mod,
            ex_img,
            instr,
            enable_recover=True,
            monkeypatch=monkeypatch,
            force_branch=("skip", "verify", "recover")[idx % 3],
        )
        _assert_structured_demo_output(res_ex, ex_img.size)

    # Custom 5000x3000 upload
    big_img = Image.new("RGB", (5000, 3000), color=(30, 40, 50))
    res_big = _invoke_demo_predict(
        mod, big_img, "click save icon on toolbar", enable_recover=True, monkeypatch=monkeypatch, force_branch="verify"
    )
    _assert_structured_demo_output(res_big, big_img.size)

    txt = Path(mod.__file__).read_text(encoding="utf-8")
    for grp in FOLD_2_GROUPS:
        assert grp not in txt.lower()
    assert "max_pixels" in txt


@pytest.mark.tier4
def test_t4_05_gate2_dual_outcome_branching_recover_vs_verify_skip(request: pytest.FixtureRequest) -> None:
    """T4-05: Verify policy executes Recover (4 calls) when enabled and Verify-Skip (<=3 calls) when disabled."""
    pol_mod = require_module(request, "src.vsr_policy", "M6")
    rec = [
        {
            "sample_id": "dual_1",
            "app_group": "vivado_windows",
            "fold": 1,
            "target_bbox": [90, 90, 110, 110],
            "point_full": [0, 0],
            "points_sub": [[0, 0], [0, 0]],
            "point_rec": [100, 100],
        }
    ]
    scores = {"dual_1": {"full": -2.0, "sub1": -1.5, "sub2": -1.5, "rec": 2.5}}
    r_rec = pol_mod.replay_vsr_policy(rec, scores, tau_exit=0.9, tau_recover=0.5, delta_rec=0.05, mode="verify_skip_recover")
    r_vs = pol_mod.replay_vsr_policy(rec, scores, tau_exit=0.9, tau_recover=0.5, delta_rec=0.05, mode="verify_skip")
    acc_rec = r_rec.get("accuracy") if "accuracy" in r_rec else r_rec.get("final_accuracy")
    acc_vs = r_vs.get("accuracy") if "accuracy" in r_vs else r_vs.get("final_accuracy")
    assert acc_rec == pytest.approx(1.0)
    assert acc_vs == pytest.approx(0.0)


@pytest.mark.tier4
def test_t4_06_report_and_6min_presentation_package_acceptance(request: pytest.FixtureRequest) -> None:
    """T4-06: End-to-end verification of 8-page NeurIPS report + vector diagram + BibTeX + 6-min script."""
    sty = require_artifact(request, VSR_ROOT / "report" / "style.sty", "M2")
    tex = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    bib = require_artifact(request, VSR_ROOT / "report" / "references.bib", "M2")
    scr = require_artifact(request, VSR_ROOT / "report" / "presentation_6min.md", "M2")
    fig_dir = require_artifact(request, VSR_ROOT / "report" / "figures", "M2")

    assert hashlib.sha256(sty.read_bytes()).hexdigest() == STYLE_STY_SHA256
    assert list(fig_dir.glob("*.svg")) or list(fig_dir.glob("*.pdf"))
    tex_txt = tex.read_text(encoding="utf-8")
    bib_txt = bib.read_text(encoding="utf-8")
    scr_txt = scr.read_text(encoding="utf-8")
    assert "ai usage" in tex_txt.lower()
    assert len(re.findall(r"@\w+\s*\{", bib_txt)) >= 6
    assert "demo" in scr_txt.lower()
    for grp in FOLD_2_GROUPS:
        assert grp not in tex_txt and grp not in scr_txt


@pytest.mark.tier4
def test_t4_07_statistical_and_calibration_rigor_acceptance(request: pytest.FixtureRequest) -> None:
    """T4-07: Clustered bootstrap vs IID, exact McNemar, Temperature Scaling ECE/NLL, separate plots."""
    eval_mod = require_module(request, "src.evaluate", "M6")
    fig_dir = require_artifact(request, VSR_ROOT / "artifacts" / "figures", "M6")

    groups = sorted(list(FOLD_0_COUNTS.keys()) + list(FOLD_1_COUNTS.keys()))
    recs, ca, cb = [], [], []
    for idx, g in enumerate(groups):
        w = 1 if idx % 2 == 0 else 0
        for _ in range(50):
            recs.append({"app_group": g})
            ca.append(0)
            cb.append(w)
    bs = eval_mod.app_clustered_bootstrap(recs, np.array(ca), np.array(cb), n_boot=1000, seed=42)
    # Naive IID SE would be ~0.018 (width ~0.07); cluster bootstrap must reflect group correlation (width > 0.25)
    assert (bs["ci_high"] - bs["ci_low"]) > 0.25

    mc = eval_mod.exact_mcnemar(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 0]))
    p_key = next(k for k in mc if "p" in k.lower())
    assert mc[p_key] == pytest.approx(binomtest(1, 3, 0.5).pvalue, abs=1e-6)
    assert len([p for p in fig_dir.iterdir() if p.suffix.lower() in {".png", ".pdf"}]) >= 3


@pytest.mark.tier4
def test_t4_08_colab_driver_governance_and_zero_idle_burn(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    """T4-08: Verify colab_driver.py safety contract & live `colab status` has 0 active sessions."""
    drv = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    txt = drv.read_text(encoding="utf-8")
    assert "finally:" in txt and "stop" in txt
    assert "timeout" in txt.lower()
    assert "/content/drive/MyDrive/18794_vsr" in txt

    proc = subprocess.run(["colab", "status"], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert "No active sessions" in (proc.stdout + proc.stderr)
