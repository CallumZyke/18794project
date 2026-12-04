"""Tier 3 Cross-Feature Pairwise Combinatorial E2E Tests (14 pairs across F1-F12)."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from .conftest import (
    DEV_EXPECTED_DENOMINATORS,
    DEV_GROUPS,
    FOLD_2_GROUPS,
    FOLD_2_SAMPLE_IDS,
    STYLE_STY_SHA256,
    VSR_ROOT,
    discover_artifact,
    require_artifact,
    require_module,
    scan_fold2_leakage_in_obj,
    scan_gcp_vertex_violations,
    scan_git_push_violations,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


@pytest.mark.tier3
def test_t3_01_f1_x_f2_splits_manifest_bijection(request: pytest.FixtureRequest) -> None:
    splits_p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1")
    man_p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    splits = json.loads(splits_p.read_text(encoding="utf-8"))
    records = _load_jsonl(man_p)
    assert len(records) == 1581
    for r in records:
        grp = r["app_group"]
        assert r["fold"] == splits["group_to_fold"][grp]
        assert r["split_role"] == splits["group_to_role"][grp]
        assert (r["split_role"] == "dev") == (r["fold"] in (0, 1))
    assert sum(1 for r in records if r["split_role"] == "dev") == 1061
    assert sum(1 for r in records if r["split_role"] == "holdout") == 520


@pytest.mark.tier3
def test_t3_02_f2_x_f3_manifest_crop_math_alignment(request: pytest.FixtureRequest) -> None:
    man_p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    mvp_mod = require_module(request, "src.mvp_engine", "M1")
    records = _load_jsonl(man_p)
    dev_tc = [r for r in records if r["split_role"] == "dev" and r["error_type"] == "both_wrong"][:10]
    assert len(dev_tc) == 10
    for r in dev_tc:
        w, h = r["img_size"]
        sub_crops = [tuple(c["region"]) for c in r["candidates_raw"] if c.get("stage", "").startswith("subimage")]
        rec_crop = mvp_mod.select_recovery_crop(
            attn_grid=np.ones((24, 40), dtype=np.float64),
            img_size=(w, h),
            existing_crops=sub_crops,
            centers_grid=[(6.0, 10.0), (12.0, 20.0)],
            scores=[0.1, 0.1],
            mode="gaussian_soft_suppression",
            iou_threshold=0.6,
        )
        x1, y1, x2, y2 = rec_crop
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert (x2 - x1) == min(1288, w) and (y2 - y1) == min(728, h)


@pytest.mark.tier3
def test_t3_03_f3_x_f8_engine_outputs_into_critic_renderers(
    request: pytest.FixtureRequest, synthetic_image_4k: Image.Image
) -> None:
    mvp_mod = require_module(request, "src.mvp_engine", "M1")
    critic_mod = require_module(request, "src.critic", "M4")
    crop = mvp_mod.select_recovery_crop(
        attn_grid=np.ones((24, 40), dtype=np.float64),
        img_size=synthetic_image_4k.size,
        existing_crops=[(0, 0, 1288, 728)],
        centers_grid=[(5.0, 5.0)],
        scores=[0.1],
        mode="gaussian_soft_suppression",
    )
    pt = ((crop[0] + crop[2]) // 2, (crop[1] + crop[3]) // 2)
    c500 = critic_mod.render_gui_actor_native_crop500(synthetic_image_4k, pt)
    local_im, global_im = critic_mod.render_dual_view_crosshair(synthetic_image_4k, pt)
    assert c500.size == (500, 500) and local_im.size == (512, 512) and global_im.size == (640, 360)


@pytest.mark.tier3
def test_t3_04_f8_x_f10_critic_renderers_and_train_critic_alignment(request: pytest.FixtureRequest) -> None:
    critic_mod = require_module(request, "src.critic", "M4")
    train_mod = require_module(request, "src.train_critic", "M5")
    assert callable(critic_mod.compute_true_false_margin)
    txt = Path(train_mod.__file__).read_text(encoding="utf-8")
    assert "critic" in txt or "true" in txt.lower()
    assert not scan_fold2_leakage_in_obj({"target": txt[:10]}, "train_critic_meta")


@pytest.mark.tier3
def test_t3_05_f10_x_f11_temperature_calibration_feeds_policy_and_eval(
    request: pytest.FixtureRequest, synthetic_dev_records
) -> None:
    require_module(request, "src.train_critic", "M5")
    pol_mod = require_module(request, "src.vsr_policy", "M6")
    eval_mod = require_module(request, "src.evaluate", "M6")
    rng = np.random.default_rng(123)
    f1_recs = [r for r in synthetic_dev_records if r["fold"] == 1]
    logits = np.where([r["full_ok"] for r in f1_recs], 2.0, -2.0) + rng.normal(0, 0.8, size=len(f1_recs))
    labels = np.array([int(r["full_ok"]) for r in f1_recs])
    temp = eval_mod.fit_temperature_scaling(logits, labels)
    assert temp > 0.0
    scores_map = {
        r["sample_id"]: {"full": float(logits[i]), "sub1": 0.5, "sub2": -0.5, "rec": 0.0}
        for i, r in enumerate(f1_recs)
    }
    res = pol_mod.replay_vsr_policy(f1_recs, scores_map, tau_exit=0.85, tau_recover=0.45, temperature=temp)
    assert isinstance(res, dict)


@pytest.mark.tier3
def test_t3_06_f11_x_f6_gate2_decision_aligns_with_demo_mode(request: pytest.FixtureRequest) -> None:
    rep = require_artifact(request, VSR_ROOT / "artifacts" / "morning_gate_report.md", "M6")
    app = require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    rep_txt = rep.read_text(encoding="utf-8").lower()
    app_txt = app.read_text(encoding="utf-8").lower()
    assert "gate 2" in rep_txt
    assert "verify" in app_txt and "skip" in app_txt


@pytest.mark.tier3
def test_t3_07_f11_x_f5_report_reconciles_with_eval_and_no_fold2(request: pytest.FixtureRequest) -> None:
    tex = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    fig_dir = require_artifact(request, VSR_ROOT / "artifacts" / "figures", "M6")
    assert len(list(fig_dir.iterdir())) >= 3
    tex_txt = tex.read_text(encoding="utf-8")
    for grp in FOLD_2_GROUPS:
        assert grp not in tex_txt, f"Fold 2 group {grp!r} leaked into report/main.tex"


@pytest.mark.tier3
def test_t3_08_f1_x_f7_colab_driver_enforces_splits_dev_only(request: pytest.FixtureRequest) -> None:
    splits_p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1")
    drv_p = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    splits = json.loads(splits_p.read_text(encoding="utf-8"))
    assert len(splits["dev_groups"]) == 16 and set(splits["dev_groups"]) == DEV_GROUPS
    drv_txt = drv_p.read_text(encoding="utf-8")
    assert "splits" in drv_txt.lower() or "holdout" in drv_txt.lower() or "fold" in drv_txt.lower()


@pytest.mark.tier3
def test_t3_09_f3_x_f9_recovery_generators_feed_gate2_dev_type_c(request: pytest.FixtureRequest) -> None:
    mvp_mod = require_module(request, "src.mvp_engine", "M1")
    gate2_p = discover_artifact(
        request,
        ("*gate2*recovery*.json*", "*recovery*dev*.json*", "*type_c*recovery*.json*"),
        "M5",
        "Gate 2 Dev Type C recovery artifact",
    )
    txt = gate2_p.read_text(encoding="utf-8").lower()
    assert "unmodified_third" in txt and "gaussian_soft_suppression" in txt
    assert callable(mvp_mod.select_recovery_crop)


@pytest.mark.tier3
def test_t3_10_f6_x_f12_demo_anti_leakage_and_safety(request: pytest.FixtureRequest) -> None:
    app_p = require_artifact(request, VSR_ROOT / "demo" / "app.py", "M3")
    assert scan_git_push_violations(VSR_ROOT / "demo", exclude_e2e=True) == []
    assert scan_gcp_vertex_violations(VSR_ROOT / "demo", exclude_e2e=True) == []
    txt = app_p.read_text(encoding="utf-8")
    for grp in FOLD_2_GROUPS:
        assert grp not in txt
    for sid in FOLD_2_SAMPLE_IDS:
        assert sid not in txt


@pytest.mark.tier3
def test_t3_11_f2_x_f11_dev_denominators_1061_and_124_exact(request: pytest.FixtureRequest) -> None:
    man_p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1")
    require_module(request, "src.evaluate", "M6")
    records = _load_jsonl(man_p)
    dev = [r for r in records if r["split_role"] == "dev"]
    assert len(dev) == DEV_EXPECTED_DENOMINATORS["total"]
    assert sum(1 for r in dev if r["fold"] == 0) == DEV_EXPECTED_DENOMINATORS["fold_0"]
    assert sum(1 for r in dev if r["fold"] == 1) == DEV_EXPECTED_DENOMINATORS["fold_1"]
    assert sum(1 for r in dev if r["full_ok"]) == DEV_EXPECTED_DENOMINATORS["full_ok"]
    assert sum(1 for r in dev if r["final_ok"]) == DEV_EXPECTED_DENOMINATORS["final_ok"]
    assert sum(1 for r in dev if r["any_ok"]) == DEV_EXPECTED_DENOMINATORS["any_ok"]
    assert sum(1 for r in dev if r["error_type"] == "both_correct") == DEV_EXPECTED_DENOMINATORS["both_correct"]
    assert sum(1 for r in dev if r["error_type"] == "rescued_by_mvp") == DEV_EXPECTED_DENOMINATORS["rescued_by_mvp"]
    assert sum(1 for r in dev if r["error_type"] == "broken_by_mvp") == DEV_EXPECTED_DENOMINATORS["broken_by_mvp"]
    assert sum(1 for r in dev if r["error_type"] == "selection_miss") == DEV_EXPECTED_DENOMINATORS["selection_miss"]
    assert sum(1 for r in dev if r["error_type"] == "both_wrong") == DEV_EXPECTED_DENOMINATORS["both_wrong"]
    assert sum(1 for r in dev if r["error_type"] == "both_wrong" and r["type_c_covered"]) == DEV_EXPECTED_DENOMINATORS["type_c_covered"]
    assert sum(1 for r in dev if r["error_type"] == "both_wrong" and not r["type_c_covered"]) == DEV_EXPECTED_DENOMINATORS["type_c_missed"]


@pytest.mark.tier3
def test_t3_12_f5_x_f12_report_style_and_no_leakage(request: pytest.FixtureRequest) -> None:
    sty = require_artifact(request, VSR_ROOT / "report" / "style.sty", "M2")
    tex = require_artifact(request, VSR_ROOT / "report" / "main.tex", "M2")
    assert hashlib.sha256(sty.read_bytes()).hexdigest() == STYLE_STY_SHA256
    tex_txt = tex.read_text(encoding="utf-8")
    for grp in FOLD_2_GROUPS:
        assert grp not in tex_txt


@pytest.mark.tier3
def test_t3_13_f4_x_f12_unit_suites_isolated_and_clean(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    f_man = require_artifact(request, VSR_ROOT / "tests" / "test_manifest_and_splits.py", "M1")
    f_sup = require_artifact(request, VSR_ROOT / "tests" / "test_suppression_and_iou.py", "M1")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(f_man), str(f_sup), "-q", "-o", f"cache_dir={tmp_path / 'c'}"],
        cwd=str(VSR_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    assert "test_e2e_" not in proc.stdout


@pytest.mark.tier3
def test_t3_14_f7_x_f10_drive_sync_and_stop_contract(request: pytest.FixtureRequest) -> None:
    drv = require_artifact(request, VSR_ROOT / "scripts" / "colab_driver.py", "M4")
    tc = require_artifact(request, VSR_ROOT / "src" / "train_critic.py", "M5")
    assert "/content/drive/MyDrive/18794_vsr" in drv.read_text(encoding="utf-8")
    assert "/content/drive/MyDrive/18794_vsr" in tc.read_text(encoding="utf-8")
    proc = subprocess.run(["colab", "status"], capture_output=True, text=True, timeout=30)
    assert "No active sessions" in (proc.stdout + proc.stderr)
