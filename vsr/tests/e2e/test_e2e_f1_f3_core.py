"""E2E Tests for F1 (SSOT & Splits), F2 (Unified Manifest & Audit), and F3 (MVP-Merged Engine)."""

from __future__ import annotations

import copy
import inspect
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from .conftest import (
    ALL_GROUPS,
    DEV_GROUPS,
    FOLD_0_COUNTS,
    FOLD_0_GROUPS,
    FOLD_1_COUNTS,
    FOLD_1_GROUPS,
    FOLD_2_COUNTS,
    FOLD_2_GROUPS,
    FULL_EXPECTED_DENOMINATORS,
    MIDTERM_BASELINE_DIR,
    REQUIRED_MANIFEST_FIELDS,
    VALID_ERROR_TYPES,
    VSR_ROOT,
    is_point_in_bbox_inclusive,
    require_artifact,
    require_module,
)


# ---------------------------------------------------------------------------
# Helpers for Independent Verification
# ---------------------------------------------------------------------------

def _validate_splits_dict(splits: dict[str, Any], baseline_counts: dict[str, int] | None = None) -> None:
    required_keys = {"folds", "dev_groups", "holdout_groups", "group_to_fold", "group_to_role", "expected_counts"}
    missing = required_keys - set(splits.keys())
    if missing:
        raise ValueError(f"Missing splits.json keys: {sorted(missing)}")

    folds = splits["folds"]
    if set(folds.keys()) != {"0", "1", "2"}:
        raise ValueError(f"Expected folds keys {{'0','1','2'}}, got {set(folds.keys())}")

    f0, f1, f2 = set(folds["0"]), set(folds["1"]), set(folds["2"])
    if (f0 & f1) or (f0 & f2) or (f1 & f2):
        raise ValueError("Folds are not pairwise disjoint")
    if f0 != FOLD_0_GROUPS or f1 != FOLD_1_GROUPS or f2 != FOLD_2_GROUPS:
        raise ValueError("Fold group membership does not match frozen R1.3 specification")

    dev_g = set(splits["dev_groups"])
    hold_g = set(splits["holdout_groups"])
    if dev_g & hold_g:
        raise ValueError("dev_groups and holdout_groups overlap")
    if dev_g != (f0 | f1) or hold_g != f2:
        raise ValueError("dev_groups/holdout_groups bijection mismatch")

    g2f = splits["group_to_fold"]
    g2r = splits["group_to_role"]
    if set(g2f.keys()) != ALL_GROUPS or set(g2r.keys()) != ALL_GROUPS:
        raise ValueError("group_to_fold or group_to_role missing/extra groups")
    for g in ALL_GROUPS:
        expected_fold = 0 if g in f0 else (1 if g in f1 else 2)
        expected_role = "dev" if expected_fold in (0, 1) else "holdout"
        if g2f[g] != expected_fold:
            raise ValueError(f"group_to_fold[{g}]={g2f[g]} != {expected_fold}")
        if g2r[g] != expected_role:
            raise ValueError(f"group_to_role[{g}]={g2r[g]} != {expected_role}")

    exp = splits["expected_counts"]
    expected_target = {"total": 1581, "fold_0": 555, "fold_1": 506, "fold_2": 520}
    for k, v in expected_target.items():
        if exp.get(k) != v:
            raise ValueError(f"expected_counts[{k}]={exp.get(k)} != {v}")

    if baseline_counts is not None:
        if set(baseline_counts.keys()) != ALL_GROUPS:
            raise ValueError("Group set mismatch against baseline annotation stems")
        if sum(baseline_counts[g] for g in f0) != exp["fold_0"]:
            raise ValueError("Fold 0 baseline count mismatch")
        if sum(baseline_counts[g] for g in f1) != exp["fold_1"]:
            raise ValueError("Fold 1 baseline count mismatch")
        if sum(baseline_counts[g] for g in f2) != exp["fold_2"]:
            raise ValueError("Fold 2 baseline count mismatch")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AssertionError(f"Invalid JSON on line {idx} of {path}: {exc}") from exc
    return records


def _recompute_manifest_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    for r in records:
        if r.get("final_ok") and not r.get("any_ok"):
            raise AssertionError(f"Impossible invariant violated: final_ok=True, any_ok=False on {r.get('sample_id')}")
        if r.get("error_type") != "both_wrong" and r.get("type_c_covered") is not False:
            raise AssertionError(f"Non-Type-C record {r.get('sample_id')} must have type_c_covered=False")
    counts = {
        "total": len(records),
        "fold_0": sum(1 for r in records if r["fold"] == 0),
        "fold_1": sum(1 for r in records if r["fold"] == 1),
        "fold_2": sum(1 for r in records if r["fold"] == 2),
        "dev": sum(1 for r in records if r["split_role"] == "dev"),
        "full_ok": sum(1 for r in records if r["full_ok"]),
        "final_ok": sum(1 for r in records if r["final_ok"]),
        "any_ok": sum(1 for r in records if r["any_ok"]),
        "both_correct": sum(1 for r in records if r["error_type"] == "both_correct"),
        "rescued_by_mvp": sum(1 for r in records if r["error_type"] == "rescued_by_mvp"),
        "broken_by_mvp": sum(1 for r in records if r["error_type"] == "broken_by_mvp"),
        "selection_miss": sum(1 for r in records if r["error_type"] == "selection_miss"),
        "both_wrong": sum(1 for r in records if r["error_type"] == "both_wrong"),
        "type_c_covered": sum(1 for r in records if r["error_type"] == "both_wrong" and r["type_c_covered"]),
        "type_c_missed": sum(1 for r in records if r["error_type"] == "both_wrong" and not r["type_c_covered"]),
    }
    return counts


def _verify_audit_matches_records(audit: dict[str, Any], records: list[dict[str, Any]]) -> None:
    if not isinstance(audit, dict) or not audit:
        raise AssertionError("manifest_audit.json must be a non-empty JSON object")

    recomputed = _recompute_manifest_counts(records)
    required_top = (
        "total_samples",
        "unique_sample_ids",
        "unique_img_filenames",
        "fold_counts",
        "dev_count",
        "holdout_count",
        "per_app_counts",
        "baseline_metrics",
        "error_breakdown",
        "fold_error_breakdown",
        "type_c_coverage",
    )
    missing_top = [k for k in required_top if k not in audit]
    if missing_top:
        raise AssertionError(f"manifest_audit.json missing required keys: {missing_top}")

    assert audit["total_samples"] == recomputed["total"], (
        f"Audit total_samples={audit['total_samples']} != {recomputed['total']}"
    )
    assert audit["unique_sample_ids"] == len({r["sample_id"] for r in records}), "unique_sample_ids mismatch"
    assert audit["unique_img_filenames"] == len({r["img_filename"] for r in records}), "unique_img_filenames mismatch"
    assert audit["dev_count"] == recomputed["dev"], (
        f"Audit dev_count={audit['dev_count']} != {recomputed['dev']}"
    )
    expected_holdout = recomputed["fold_2"]
    assert audit["holdout_count"] == expected_holdout, (
        f"Audit holdout_count={audit['holdout_count']} != {expected_holdout}"
    )

    fold_counts = audit["fold_counts"]
    assert isinstance(fold_counts, dict) and set(fold_counts.keys()) == {"0", "1", "2"}, (
        f"Invalid fold_counts keys: {fold_counts}"
    )
    for fk, rkey in (("0", "fold_0"), ("1", "fold_1"), ("2", "fold_2")):
        assert fold_counts[fk] == recomputed[rkey], (
            f"Audit fold_counts[{fk!r}]={fold_counts[fk]} != {recomputed[rkey]}"
        )

    expected_per_app: dict[str, int] = {}
    for r in records:
        expected_per_app[r["app_group"]] = expected_per_app.get(r["app_group"], 0) + 1
    assert audit["per_app_counts"] == expected_per_app, "Audit per_app_counts mismatch"

    bm = audit["baseline_metrics"]
    assert isinstance(bm, dict), "baseline_metrics must be a dict"
    bm_checks = {
        "b0_full_correct": recomputed["full_ok"],
        "b1_mvp_correct": recomputed["final_ok"],
        "oracle_raw_correct": recomputed["any_ok"],
        "mvp_correct_and_all_raw_wrong_count": 0,
    }
    for k, exp_v in bm_checks.items():
        assert k in bm, f"baseline_metrics missing {k!r}"
        assert bm[k] == exp_v, f"baseline_metrics[{k!r}]={bm[k]} != {exp_v}"
    assert "augmented_oracle_correct" in bm and bm["augmented_oracle_correct"] >= recomputed["any_ok"]

    eb = audit["error_breakdown"]
    assert isinstance(eb, dict), "error_breakdown must be a dict"
    for et in VALID_ERROR_TYPES:
        assert et in eb, f"error_breakdown missing {et!r}"
        assert eb[et] == recomputed[et], f"error_breakdown[{et!r}]={eb[et]} != {recomputed[et]}"

    feb = audit["fold_error_breakdown"]
    assert isinstance(feb, dict) and set(feb.keys()) == {"0", "1", "2"}, (
        f"Invalid fold_error_breakdown keys: {feb}"
    )
    for f_idx in (0, 1, 2):
        sub_recs = [r for r in records if r["fold"] == f_idx]
        sub_counts = _recompute_manifest_counts(sub_recs)
        f_eb = feb[str(f_idx)]
        assert isinstance(f_eb, dict), f"fold_error_breakdown[{f_idx}] must be a dict"
        for et in VALID_ERROR_TYPES:
            assert et in f_eb, f"fold_error_breakdown[{f_idx}] missing {et!r}"
            assert f_eb[et] == sub_counts[et], (
                f"fold_error_breakdown[{f_idx}][{et!r}]={f_eb[et]} != {sub_counts[et]}"
            )

    tcc = audit["type_c_coverage"]
    assert isinstance(tcc, dict), "type_c_coverage must be a dict"
    tcc_checks = {
        "total_type_c": recomputed["both_wrong"],
        "center_in_crop_covered": recomputed["type_c_covered"],
        "center_in_crop_missed": recomputed["type_c_missed"],
    }
    for k, exp_v in tcc_checks.items():
        assert k in tcc, f"type_c_coverage missing {k!r}"
        assert tcc[k] == exp_v, f"type_c_coverage[{k!r}]={tcc[k]} != {exp_v}"


# ===========================================================================
# FEATURE F1 — Project SSOT & Frozen Splits (5 Tier 1 + 5 Tier 2)
# ===========================================================================

@pytest.mark.tier1
def test_f1_t1_project_status_ssot_present(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "PROJECT_STATUS.md", "M1", "Project SSOT")
    text = p.read_text(encoding="utf-8")
    norm = text.replace(",", "")
    assert len(text.strip()) > 200, "PROJECT_STATUS.md is unexpectedly short"
    assert "4.57.1" in text, "Must document transformers==4.57.1"
    assert "/content/drive/MyDrive/18794_vsr" in text, "Must document Google Drive root"
    for denom in ("1581", "1061", "520"):
        assert denom in norm, f"Must document denominator {denom}"
    assert "Gate 1" in text and "Gate 2" in text, "Must track Gate 1 and Gate 2"


@pytest.mark.tier1
def test_f1_t1_splits_schema_and_keys(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    for key in ("folds", "dev_groups", "holdout_groups", "group_to_fold", "group_to_role", "expected_counts"):
        assert key in splits, f"Missing required key {key!r} in configs/splits.json"
    assert set(splits["folds"].keys()) == {"0", "1", "2"}


@pytest.mark.tier1
def test_f1_t1_splits_exact_group_membership(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    assert set(splits["folds"]["0"]) == FOLD_0_GROUPS
    assert set(splits["folds"]["1"]) == FOLD_1_GROUPS
    assert set(splits["folds"]["2"]) == FOLD_2_GROUPS
    assert len(splits["dev_groups"]) == 16
    assert len(splits["holdout_groups"]) == 10


@pytest.mark.tier1
def test_f1_t1_splits_bijection_consistency(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    _validate_splits_dict(splits)


@pytest.mark.tier1
def test_f1_t1_splits_expected_counts_match_raw_annotations(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    ann_dir = MIDTERM_BASELINE_DIR / "results" / "annotations"
    raw_counts = {
        jf.stem: len(json.loads(jf.read_text(encoding="utf-8")))
        for jf in sorted(ann_dir.glob("*.json"))
    }
    assert len(raw_counts) == 26
    _validate_splits_dict(splits, baseline_counts=raw_counts)


@pytest.mark.tier2
def test_f1_t2_splits_pairwise_disjoint_folds(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    f0, f1, f2 = set(splits["folds"]["0"]), set(splits["folds"]["1"]), set(splits["folds"]["2"])
    assert f0.isdisjoint(f1) and f0.isdisjoint(f2) and f1.isdisjoint(f2)
    assert set(splits["dev_groups"]).isdisjoint(set(splits["holdout_groups"]))


@pytest.mark.tier2
def test_f1_t2_splits_rejects_fold2_in_dev_synthetic(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    corrupted = copy.deepcopy(splits)
    corrupted["dev_groups"].append("vscode_macos")
    corrupted["group_to_role"]["vscode_macos"] = "dev"
    with pytest.raises(ValueError):
        _validate_splits_dict(corrupted)


@pytest.mark.tier2
def test_f1_t2_splits_rejects_missing_or_extra_group(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    dropped = copy.deepcopy(splits)
    dropped["folds"]["0"] = dropped["folds"]["0"][:-1]
    with pytest.raises(ValueError):
        _validate_splits_dict(dropped)

    extra = copy.deepcopy(splits)
    extra["folds"]["1"].append("phantom_app_windows")
    with pytest.raises(ValueError):
        _validate_splits_dict(extra)


@pytest.mark.tier2
def test_f1_t2_splits_rejects_corrupted_expected_counts(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "configs" / "splits.json", "M1", "Frozen splits.json")
    splits = json.loads(p.read_text(encoding="utf-8"))
    corrupted = copy.deepcopy(splits)
    corrupted["expected_counts"]["fold_2"] = 519
    with pytest.raises(ValueError):
        _validate_splits_dict(corrupted)


@pytest.mark.tier2
def test_f1_t2_splits_no_holdout_tuning_directive_in_status(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "PROJECT_STATUS.md", "M1", "Project SSOT")
    text = p.read_text(encoding="utf-8")
    # Fold 2 may only be referenced as sealed/frozen/holdout (520), never with evaluated accuracy/AUROC rows
    forbidden = re.compile(r"fold\s*2[^\n]{0,60}(?:auroc|ece|brier|b3|lora|accuracy\s*[=:]\s*\d)", re.IGNORECASE)
    assert not forbidden.search(text), "PROJECT_STATUS.md appears to report Fold 2 evaluation/tuning metrics!"


# ===========================================================================
# FEATURE F2 — Unified Manifest & Audit (6 Tier 1 + 6 Tier 2)
# ===========================================================================

@pytest.mark.tier1
def test_f2_t1_manifest_line_count_and_unique_ids(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(p)
    assert len(records) == 1581
    sample_ids = [r["sample_id"] for r in records]
    img_files = [r["img_filename"] for r in records]
    assert len(set(sample_ids)) == 1581
    assert len(set(img_files)) == 1581

    res_dir = MIDTERM_BASELINE_DIR / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa"
    raw_ids = {
        item["id"]
        for jf in res_dir.glob("*.json")
        for item in json.loads(jf.read_text(encoding="utf-8"))["detailed_results"]
    }
    assert set(sample_ids) == raw_ids


@pytest.mark.tier1
def test_f2_t1_manifest_required_schema_and_types(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(p)
    assert len(records) == 1581
    for r in records:
        for field in REQUIRED_MANIFEST_FIELDS:
            assert field in r, f"Missing field {field!r} in {r.get('sample_id')}"
        w, h = r["img_size"]
        assert isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0
        x1, y1, x2, y2 = r["target_bbox"]
        # ScreenSpot-Pro official annotations include negative edge y1=-1 (e.g., inventor_windows_60)
        assert x1 < x2 and y1 < y2 and x2 <= w and y2 <= h and x1 >= -10 and y1 >= -10
        expected_area = ((x2 - x1) * (y2 - y1)) / (w * h)
        assert r["target_area_ratio"] == pytest.approx(expected_area, abs=0.01)
        assert isinstance(r["candidates_raw"], list) and len(r["candidates_raw"]) == 3
        cent = r["mvp_centroid_candidate"]
        assert len(cent["point"]) == 2 and isinstance(cent["in_bbox"], bool) and 1 <= cent["group_size"] <= 3
        assert r["error_type"] in VALID_ERROR_TYPES
        assert isinstance(r["type_c_covered"], bool)


@pytest.mark.tier1
def test_f2_t1_manifest_exact_baseline_counts_recomputed(request: pytest.FixtureRequest) -> None:
    p = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(p)
    recomputed = _recompute_manifest_counts(records)
    for k, expected_val in FULL_EXPECTED_DENOMINATORS.items():
        assert recomputed[k] == expected_val, f"Manifest count {k}: got {recomputed[k]}, expected {expected_val}"


@pytest.mark.tier1
def test_f2_t1_manifest_audit_json_matches_jsonl(request: pytest.FixtureRequest) -> None:
    m_path = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    a_path = require_artifact(request, VSR_ROOT / "artifacts" / "manifest_audit.json", "M1", "Manifest audit JSON")
    records = _load_jsonl(m_path)
    audit = json.loads(a_path.read_text(encoding="utf-8"))
    _verify_audit_matches_records(audit, records)
    assert sum(1 for r in records if r["final_ok"] and not r["any_ok"]) == 0


@pytest.mark.tier1
def test_f2_t1_manifest_centroid_and_type_c_center_semantics(request: pytest.FixtureRequest) -> None:
    m_path = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(m_path)
    res_dir = MIDTERM_BASELINE_DIR / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa"
    raw_by_id: dict[str, dict[str, Any]] = {}
    for jf in res_dir.glob("*.json"):
        for item in json.loads(jf.read_text(encoding="utf-8"))["detailed_results"]:
            raw_by_id[item["id"]] = item

    for r in records:
        raw = raw_by_id[r["sample_id"]]
        lg = raw["largest_group"]
        exp_cx = sum(p["point"][0] for p in lg) / len(lg)
        exp_cy = sum(p["point"][1] for p in lg) / len(lg)
        got_cx, got_cy = r["mvp_centroid_candidate"]["point"]
        assert got_cx == pytest.approx(exp_cx, abs=1e-4)
        assert got_cy == pytest.approx(exp_cy, abs=1e-4)

        x1, y1, x2, y2 = r["target_bbox"]
        bcx, bcy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        sub_covered = any(
            c["region"][0] <= bcx <= c["region"][2] and c["region"][1] <= bcy <= c["region"][3]
            for c in r["candidates_raw"]
            if c.get("stage", "").startswith("subimage")
        )
        expected_tc = (r["error_type"] == "both_wrong") and sub_covered
        assert r["type_c_covered"] is expected_tc, f"type_c_covered mismatch on {r['sample_id']}"


@pytest.mark.tier1
def test_f2_t1_build_manifest_cli_reproducible_in_tmp(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    script = require_artifact(request, VSR_ROOT / "data" / "build_manifest.py", "M1", "build_manifest.py")
    orig_manifest = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    help_res = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=30)
    assert help_res.returncode == 0
    help_text = help_res.stdout + help_res.stderr

    # Invoke via discovered output CLI flags or module API if output dir flags differ
    out_manifest = tmp_path / "all_candidates.jsonl"
    out_audit = tmp_path / "manifest_audit.json"
    cmd = [sys.executable, str(script)]
    if "--out-dir" in help_text:
        cmd += ["--out-dir", str(tmp_path)]
    elif "--output-dir" in help_text:
        cmd += ["--output-dir", str(tmp_path)]
    elif "--out-jsonl" in help_text or "--manifest-out" in help_text:
        flag = "--out-jsonl" if "--out-jsonl" in help_text else "--manifest-out"
        cmd += [flag, str(out_manifest)]
        if "--out-audit" in help_text:
            cmd += ["--out-audit", str(out_audit)]
        elif "--audit-out" in help_text:
            cmd += ["--audit-out", str(out_audit)]
    else:
        pytest.fail(f"build_manifest.py --help exposes no recognizable temporary output flag:\n{help_text}")

    run_res = subprocess.run(cmd, cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=60)
    assert run_res.returncode == 0, f"build_manifest.py failed in tmp_path: {run_res.stderr}"

    generated = list(tmp_path.rglob("*.jsonl"))
    assert generated, "build_manifest.py produced no .jsonl in tmp_path"
    assert _load_jsonl(generated[0]) == _load_jsonl(orig_manifest)


@pytest.mark.tier2
def test_f2_t2_fabricated_audit_detected(request: pytest.FixtureRequest) -> None:
    m_path = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    a_path = require_artifact(request, VSR_ROOT / "artifacts" / "manifest_audit.json", "M1", "Manifest audit JSON")
    records = _load_jsonl(m_path)
    audit = json.loads(a_path.read_text(encoding="utf-8"))

    # 1. Empty {} audit must fail loudly
    with pytest.raises(AssertionError):
        _verify_audit_matches_records({}, records)

    # 2. Tampered top-level dev_count / holdout_count / fold_counts / fold_error_breakdown must fail loudly
    bad_dev = copy.deepcopy(audit)
    bad_dev["dev_count"] = 999
    bad_dev["holdout_count"] = 1
    with pytest.raises(AssertionError):
        _verify_audit_matches_records(bad_dev, records)

    bad_fold = copy.deepcopy(audit)
    bad_fold["fold_counts"]["0"] = 554
    with pytest.raises(AssertionError):
        _verify_audit_matches_records(bad_fold, records)

    bad_feb = copy.deepcopy(audit)
    bad_feb["fold_error_breakdown"]["0"]["rescued_by_mvp"] = 999
    with pytest.raises(AssertionError):
        _verify_audit_matches_records(bad_feb, records)

    # 3. Tampered error_breakdown must fail loudly
    tampered = copy.deepcopy(audit)
    tampered["error_breakdown"]["rescued_by_mvp"] += 1
    with pytest.raises(AssertionError):
        _verify_audit_matches_records(tampered, records)


@pytest.mark.tier2
def test_f2_t2_mvp_correct_all_raw_wrong_impossible(request: pytest.FixtureRequest) -> None:
    m_path = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(m_path)
    assert sum(1 for r in records if r["final_ok"] and not r["any_ok"]) == 0

    bad = copy.deepcopy(records[:2])
    bad[0]["final_ok"] = True
    bad[0]["any_ok"] = False
    with pytest.raises(AssertionError):
        _recompute_manifest_counts(bad)


@pytest.mark.tier2
def test_f2_t2_non_type_c_must_have_type_c_covered_false(request: pytest.FixtureRequest) -> None:
    m_path = require_artifact(request, VSR_ROOT / "artifacts" / "all_candidates.jsonl", "M1", "Unified manifest")
    records = _load_jsonl(m_path)
    non_tc = [r for r in records if r["error_type"] != "both_wrong"]
    assert len(non_tc) == 1114
    assert all(r["type_c_covered"] is False for r in non_tc)
    partition_sum = sum(
        sum(1 for r in records if r["error_type"] == et) for et in VALID_ERROR_TYPES
    )
    assert partition_sum == 1581


@pytest.mark.tier2
def test_f2_t2_bbox_inclusive_boundary_point() -> None:
    bbox = (100, 200, 150, 240)
    assert is_point_in_bbox_inclusive((100, 200), bbox) is True
    assert is_point_in_bbox_inclusive((150, 240), bbox) is True
    assert is_point_in_bbox_inclusive((99, 200), bbox) is False
    assert is_point_in_bbox_inclusive((151, 240), bbox) is False


@pytest.mark.tier2
def test_f2_t2_no_silent_skip_on_missing_annotation_or_sample(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    script = require_artifact(request, VSR_ROOT / "data" / "build_manifest.py", "M1", "build_manifest.py")
    help_res = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=30)
    help_text = help_res.stdout + help_res.stderr
    # Only test CLI injection if build_manifest supports custom results/annotations dir flags
    res_dir = tmp_path / "results"
    ann_dir = tmp_path / "annotations"
    res_dir.mkdir()
    ann_dir.mkdir()
    # Copy 1 group result JSON without its matching annotation JSON
    src_res = MIDTERM_BASELINE_DIR / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa" / "vivado_windows.json"
    (res_dir / "vivado_windows.json").write_text(src_res.read_text(encoding="utf-8"), encoding="utf-8")

    cmd = [sys.executable, str(script)]
    if "--results-dir" in help_text and "--annotations-dir" in help_text:
        cmd += ["--results-dir", str(res_dir), "--annotations-dir", str(ann_dir)]
    elif "--baseline-dir" in help_text:
        (tmp_path / "Qwen3-VL-8B-Instruct_k2_sdpa").mkdir()
        (tmp_path / "Qwen3-VL-8B-Instruct_k2_sdpa" / "vivado_windows.json").write_text(
            src_res.read_text(encoding="utf-8"), encoding="utf-8"
        )
        cmd += ["--baseline-dir", str(tmp_path)]
    else:
        # Fallback: verify build_manifest source raises explicitly on missing groups/annotations
        mod = require_module(request, "data.build_manifest", "M1")
        src_text = Path(mod.__file__).read_text(encoding="utf-8")
        assert "raise " in src_text, "build_manifest.py must raise on missing annotations/samples"
        return

    if "--out-dir" in help_text:
        cmd += ["--out-dir", str(tmp_path / "out")]
    proc = subprocess.run(cmd, cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode != 0, "build_manifest.py silently succeeded despite missing annotation JSON!"


@pytest.mark.tier2
def test_f2_t2_duplicate_sample_id_rejected(request: pytest.FixtureRequest, tmp_path: Path) -> None:
    script = require_artifact(request, VSR_ROOT / "data" / "build_manifest.py", "M1", "build_manifest.py")
    help_text = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, timeout=30).stdout
    if "--results-dir" not in help_text or "--annotations-dir" not in help_text:
        mod = require_module(request, "data.build_manifest", "M1")
        src_text = Path(mod.__file__).read_text(encoding="utf-8")
        assert "duplicate" in src_text.lower() or "set(" in src_text
        return

    res_dir = tmp_path / "res"
    ann_dir = tmp_path / "ann"
    out_dir = tmp_path / "out"
    res_dir.mkdir(); ann_dir.mkdir(); out_dir.mkdir()
    r_data = json.loads((MIDTERM_BASELINE_DIR / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa" / "vivado_windows.json").read_text(encoding="utf-8"))
    a_data = json.loads((MIDTERM_BASELINE_DIR / "results" / "annotations" / "vivado_windows.json").read_text(encoding="utf-8"))
    r_data["detailed_results"][1]["id"] = r_data["detailed_results"][0]["id"]
    a_data[1]["id"] = a_data[0]["id"]
    (res_dir / "vivado_windows.json").write_text(json.dumps(r_data), encoding="utf-8")
    (ann_dir / "vivado_windows.json").write_text(json.dumps(a_data), encoding="utf-8")
    cmd = [sys.executable, str(script), "--results-dir", str(res_dir), "--annotations-dir", str(ann_dir)]
    if "--out-dir" in help_text:
        cmd += ["--out-dir", str(out_dir)]
    proc = subprocess.run(cmd, cwd=str(VSR_ROOT), capture_output=True, text=True, timeout=30)
    assert proc.returncode != 0, "Duplicate sample_id was not rejected!"


# ===========================================================================
# FEATURE F3 — MVP-Merged Engine & Recovery Generators (6 Tier 1 + 6 Tier 2)
# ===========================================================================

def _build_mock_model_and_processor(
    *,
    output_text: str = "(500, 500)",
    include_comma_token: bool = True,
    stale_states: dict[str, Any] | None = None,
):
    call_log: list[dict[str, Any]] = []
    # Vision start=151652, 4x4=16 visual tokens, vision end=151653
    prompt_ids = [10, 151652] + [151655] * 16 + [151653, 20]
    gen_tokens = [30, 11, 31] if include_comma_token else [30, 31]
    eos_id = 151645

    class _MockProcessor:
        def __init__(self) -> None:
            self.image_processor = SimpleNamespace(
                patch_size=16,
                merge_size=2,
                min_pixels=3136,
                max_pixels=4096 * 2160,
            )
            self.tokenizer = SimpleNamespace(eos_token_id=151645)

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True) -> str:
            return "mock_prompt"

        def __call__(self, text=None, images=None, videos=None, padding=True, return_tensors="pt"):
            t = torch.tensor([prompt_ids], dtype=torch.long)
            return {"input_ids": t} if False else SimpleNamespace(
                input_ids=t,
                to=lambda dev: {"input_ids": t},
            )

        def batch_decode(self, seqs, skip_special_tokens=True, clean_up_tokenization_spaces=True):
            return [output_text]

    class _MockModel:
        def __init__(self) -> None:
            self.captured_states = dict(stale_states) if stale_states else {"query_states": None, "key_states": None}
            self.device = torch.device("cpu")

        def clear_captured_states(self) -> None:
            call_log.append({"event": "clear_captured_states"})
            self.captured_states = {"query_states": None, "key_states": None}

        def get_captured_states(self) -> dict[str, Any]:
            return self.captured_states

        def parameters(self):
            yield torch.zeros(1)

        def generate(self, **kwargs):
            call_log.append({"event": "generate", "kwargs": dict(kwargs)})
            if include_comma_token:
                # 4 heads, q_len=1, head_dim=8; seq_len=len(prompt_ids)=20
                q = torch.zeros((1, 4, 1, 8), dtype=torch.float32)
                k = torch.zeros((1, 4, len(prompt_ids), 8), dtype=torch.float32)
                # Make visual patch index 5 (row 1, col 1 in 4x4) peak sharply
                q[0, :, 0, 0] = 5.0
                k[0, :, 2 + 5, 0] = 5.0
                self.captured_states = {"query_states": q, "key_states": k}
            full_seq = torch.tensor([prompt_ids + gen_tokens + [eos_id]], dtype=torch.long)
            vocab = 152000
            scores = []
            for tok in gen_tokens:
                sc = torch.full((1, vocab), -10.0)
                sc[0, tok] = 2.0
                scores.append(sc)
            return SimpleNamespace(sequences=full_seq, scores=tuple(scores))

    return _MockModel(), _MockProcessor(), call_log


def _instantiate_mock_engine(cls, model, processor):
    sig = inspect.signature(cls.__init__)
    params = list(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    if "model" in params:
        kwargs["model"] = model
    if "processor" in params:
        kwargs["processor"] = processor
    if "device" in params:
        kwargs["device"] = "cpu"
    if kwargs:
        return cls(**kwargs)
    inst = cls.__new__(cls)
    inst.model = model
    inst.processor = processor
    inst.device = "cpu"
    return inst


@pytest.mark.tier1
def test_f3_t1_cpu_import_no_gpu_required(request: pytest.FixtureRequest) -> None:
    require_module(request, "src.mvp_engine", "M1")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    code = (
        "import sys; sys.path.insert(0, r'" + str(VSR_ROOT) + "'); "
        "from src.mvp_engine import gaussian_soft_suppression, compute_iou, select_recovery_crop, compute_attention_metrics, MVPMergedEngine; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"CPU import failed: {proc.stderr}"
    assert "OK" in proc.stdout


@pytest.mark.tier1
def test_f3_t1_gaussian_soft_suppression_formula_exact(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    grid = np.ones((24, 40), dtype=np.float64)
    centers = [(10.0, 20.0), (5.0, 8.0)]
    scores = [0.1, 0.9]
    lam, sigma = 0.8, 2.0

    got = mod.gaussian_soft_suppression(grid, centers, scores, lam=lam, sigma=sigma)

    yy, xx = np.mgrid[0:24, 0:40]
    expected = grid.copy()
    for (cy, cx), s in zip(centers, scores):
        # Support either (row, col) = (y, x) or (x, y) center convention? Check PROJECT.md: (row, col) or (x, y)
        # Try (y, x) first and verify against (x, y) if transposed convention
        dist2_rc = (yy - cy) ** 2 + (xx - cx) ** 2
        expected *= 1.0 - lam * (1.0 - s) * np.exp(-dist2_rc / (2 * sigma ** 2))

    expected_xy = grid.copy()
    for (cx, cy), s in zip(centers, scores):
        dist2_xy = (yy - cy) ** 2 + (xx - cx) ** 2
        expected_xy *= 1.0 - lam * (1.0 - s) * np.exp(-dist2_xy / (2 * sigma ** 2))

    assert got.shape == grid.shape
    assert np.allclose(got, expected, atol=1e-5) or np.allclose(got, expected_xy, atol=1e-5)
    # Near s=1.0 -> suppression factor ~ 1.0; near s=0.0 -> strong attenuation
    zero_sup = mod.gaussian_soft_suppression(np.ones((10, 10)), [(5.0, 5.0)], [0.0], lam=0.8, sigma=2.0)
    one_sup = mod.gaussian_soft_suppression(np.ones((10, 10)), [(5.0, 5.0)], [1.0], lam=0.8, sigma=2.0)
    assert zero_sup[5, 5] == pytest.approx(0.2, abs=1e-5)
    assert one_sup[5, 5] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.tier1
def test_f3_t1_compute_iou_exact_geometry(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    assert mod.compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0, abs=1e-9)
    assert mod.compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0, abs=1e-9)
    assert mod.compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0, abs=1e-6)


@pytest.mark.tier1
def test_f3_t1_select_recovery_crop_modes(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    grid = np.zeros((30, 60), dtype=np.float64)
    grid[5, 10] = 10.0   # Failed peak 1 (top-left: col=10, row=5)
    grid[6, 12] = 9.0    # Failed peak 2 (near peak 1: col=12, row=6)
    grid[23:26, 48:52] = 7.0  # Secondary distant cluster (bottom-right: col~50, row~24)
    existing = [(0, 0, 1288, 728), (120, 40, 1408, 768)]

    for mode in ("unmodified_third", "gaussian_soft_suppression", "random_retry", "red_x"):
        crop = mod.select_recovery_crop(
            attn_grid=grid,
            img_size=(3840, 2160),
            existing_crops=existing,
            centers_grid=[(10.0, 5.0), (12.0, 6.0)],
            scores=[0.05, 0.10],
            mode=mode,
            iou_threshold=0.6,
        )
        assert isinstance(crop, (tuple, list)) and len(crop) == 4
        x1, y1, x2, y2 = crop
        assert all(isinstance(v, (int, np.integer)) for v in crop)
        assert 0 <= x1 < x2 <= 3840 and 0 <= y1 < y2 <= 2160
        assert (x2 - x1) == 1288 and (y2 - y1) == 728
        if mode == "gaussian_soft_suppression":
            assert all(mod.compute_iou(tuple(crop), ex) <= 0.6 + 1e-9 for ex in existing)
            assert x1 > 1000 and y1 > 700, f"Expected shift to distant secondary peak, got {crop}"


@pytest.mark.tier1
def test_f3_t1_compute_attention_metrics_peaked_vs_uniform(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    peaked = np.zeros((20, 20), dtype=np.float64)
    peaked[10, 10] = 1.0
    uniform = np.full((20, 20), 1.0 / 400.0, dtype=np.float64)

    m_peak = mod.compute_attention_metrics(peaked)
    m_unif = mod.compute_attention_metrics(uniform)
    assert isinstance(m_peak, dict) and isinstance(m_unif, dict)

    # Check entropy / negative entropy and spread keys
    ent_key = next(k for k in m_peak if "entropy" in k.lower())
    spr_key = next(k for k in m_peak if "spread" in k.lower() or "var" in k.lower() or "std" in k.lower())
    if "neg" in ent_key.lower():
        assert m_peak[ent_key] > m_unif[ent_key]
    else:
        assert m_peak[ent_key] < m_unif[ent_key]
    assert m_peak[spr_key] < m_unif[spr_key]


@pytest.mark.tier1
def test_f3_t1_mvp_merged_mock_contract(request: pytest.FixtureRequest, qwen_vl_utils_or_stub) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    model, processor, call_log = _build_mock_model_and_processor(output_text="(500, 500)", include_comma_token=True)
    engine = _instantiate_mock_engine(mod.MVPMergedEngine, model, processor)

    img = Image.new("RGB", (2560, 1440), color=(30, 40, 50))
    res = engine.run_full_pass(img, "click save")

    events = [c["event"] for c in call_log]
    assert "clear_captured_states" in events and "generate" in events
    assert events.index("clear_captured_states") < events.index("generate")
    gen_kwargs = next(c["kwargs"] for c in call_log if c["event"] == "generate")
    assert gen_kwargs.get("output_scores") is True
    assert gen_kwargs.get("return_dict_in_generate") is True
    assert gen_kwargs.get("output_attentions") is not True

    for key in ("point", "raw_output", "visual_attention_grid", "mean_logprob", "attn_entropy", "attn_spread", "resized_size", "captured_ok"):
        assert key in res, f"Missing key {key!r} from run_full_pass()"
    assert res["captured_ok"] is True
    assert np.isfinite(res["mean_logprob"])

    crop_res = engine.run_crop_pass(img, (100, 200, 1388, 928), "click save")
    # With mock output (500, 500) -> resize=True halves to (250, 250) -> 250/1000 * (2*1288) + 100 = 744
    cx, cy = crop_res["point"]
    assert 740 <= cx <= 748 and 560 <= cy <= 568


@pytest.mark.tier2
def test_f3_t2_iou_threshold_boundary_0_6(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    # 10x10 boxes: intersection 7.5x10? Use integer boxes 100x100:
    # A=(0,0,100,100) area=10000. B=(25,0,125,100) -> inter=75*100=7500, union=12500 -> IoU=7500/12500=0.60 EXACT!
    box_a = (0, 0, 100, 100)
    box_exact_06 = (25, 0, 125, 100)
    box_over_06 = (24, 0, 124, 100)  # inter=7600, union=12400 -> IoU=0.6129 > 0.6
    assert mod.compute_iou(box_a, box_exact_06) == pytest.approx(0.6, abs=1e-9)
    assert mod.compute_iou(box_a, box_over_06) > 0.6

    # Verify select_recovery_crop rejects > 0.6 overlap
    grid = np.zeros((20, 40), dtype=np.float64)
    grid[2, 3] = 10.0
    grid[15, 35] = 8.0
    existing = [(0, 0, 1288, 728)]
    crop = mod.select_recovery_crop(
        attn_grid=grid,
        img_size=(3840, 2160),
        existing_crops=existing,
        centers_grid=[(2.0, 3.0)],
        scores=[0.0],
        mode="gaussian_soft_suppression",
        iou_threshold=0.6,
    )
    assert mod.compute_iou(tuple(crop), existing[0]) <= 0.6 + 1e-9


@pytest.mark.tier2
def test_f3_t2_small_image_smaller_than_crop(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    grid = np.ones((10, 10), dtype=np.float64)
    crop = mod.select_recovery_crop(
        attn_grid=grid,
        img_size=(800, 600),
        existing_crops=[(0, 0, 800, 600)],
        centers_grid=[(5.0, 5.0)],
        scores=[0.1],
        mode="gaussian_soft_suppression",
        iou_threshold=0.6,
    )
    assert tuple(crop) == (0, 0, 800, 600)


@pytest.mark.tier2
def test_f3_t2_missing_comma_fallback_captured_states_none(request: pytest.FixtureRequest, qwen_vl_utils_or_stub) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    model, processor, _ = _build_mock_model_and_processor(output_text="(500, 500)", include_comma_token=False)
    engine = _instantiate_mock_engine(mod.MVPMergedEngine, model, processor)
    img = Image.new("RGB", (1920, 1080), color=(10, 20, 30))
    res = engine.run_full_pass(img, "click help")
    assert res["captured_ok"] is False


@pytest.mark.tier2
def test_f3_t2_stale_captured_states_cleared_between_calls(request: pytest.FixtureRequest, qwen_vl_utils_or_stub) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    stale = {"query_states": torch.ones((1, 4, 1, 8)), "key_states": torch.ones((1, 4, 20, 8))}
    model, processor, _ = _build_mock_model_and_processor(
        output_text="(500, 500)", include_comma_token=False, stale_states=stale
    )
    engine = _instantiate_mock_engine(mod.MVPMergedEngine, model, processor)
    img = Image.new("RGB", (1920, 1080), color=(10, 20, 30))
    res = engine.run_full_pass(img, "click help")
    assert res["captured_ok"] is False, "Stale captured_states from prior sample must be cleared before generate()"


@pytest.mark.tier2
def test_f3_t2_zero_or_unnormalized_attn_grid(request: pytest.FixtureRequest) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    for grid in (np.zeros((12, 12)), np.full((12, 12), -0.5), np.array([[42.0]])):
        sup = mod.gaussian_soft_suppression(grid, [(0.0, 0.0)], [0.2])
        met = mod.compute_attention_metrics(grid)
        assert np.all(np.isfinite(sup))
        assert all(np.isfinite(v) for v in met.values() if isinstance(v, (int, float)))


@pytest.mark.tier2
def test_f3_t2_malformed_coord_output_and_invalid_mode(request: pytest.FixtureRequest, qwen_vl_utils_or_stub) -> None:
    mod = require_module(request, "src.mvp_engine", "M1")
    model, processor, _ = _build_mock_model_and_processor(output_text="unable to locate", include_comma_token=False)
    engine = _instantiate_mock_engine(mod.MVPMergedEngine, model, processor)
    img = Image.new("RGB", (1280, 720), color=(0, 0, 0))
    res = engine.run_full_pass(img, "missing button")
    assert tuple(res["point"]) == (0, 0)

    with pytest.raises((ValueError, KeyError)):
        mod.select_recovery_crop(
            attn_grid=np.ones((10, 10)),
            img_size=(3840, 2160),
            existing_crops=[],
            centers_grid=[],
            scores=[],
            mode="unknown_mode",
        )
