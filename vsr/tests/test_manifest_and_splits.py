"""Unit tests for frozen splits, unified manifest, and baseline denominator reconciliation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from data.build_manifest import (  # noqa: E402
    VALID_ERROR_TYPES,
    check_type_c_coverage,
    classify_error_type,
    compute_centroid_candidate,
    load_and_validate_splits,
)


SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
MANIFEST_PATH = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
AUDIT_PATH = VSR_ROOT / "artifacts" / "manifest_audit.json"

REQUIRED_RECORD_FIELDS = {
    "sample_id",
    "app_group",
    "application",
    "platform",
    "category_group",
    "ui_type",
    "fold",
    "split_role",
    "img_filename",
    "img_size",
    "instruction",
    "instruction_cn",
    "target_bbox",
    "target_area_ratio",
    "candidates_raw",
    "mvp_centroid_candidate",
    "mvp_final_prediction",
    "full_ok",
    "final_ok",
    "any_ok",
    "error_type",
    "type_c_covered",
}


def _load_records() -> dict[str, dict]:
    lines = MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return {rec["sample_id"]: rec for rec in records}


def test_frozen_splits_disjoint_and_exact() -> None:
    splits = load_and_validate_splits(SPLITS_PATH)
    f0 = set(splits["folds"]["0"])
    f1 = set(splits["folds"]["1"])
    f2 = set(splits["folds"]["2"])

    assert len(f0) == 8
    assert len(f1) == 8
    assert len(f2) == 10
    assert len(f0 | f1 | f2) == 26
    assert f0.isdisjoint(f1)
    assert f0.isdisjoint(f2)
    assert f1.isdisjoint(f2)

    assert len(splits["dev_groups"]) == 16
    assert len(splits["holdout_groups"]) == 10
    assert set(splits["dev_groups"]) == (f0 | f1)
    assert set(splits["holdout_groups"]) == f2
    assert splits["expected_counts"]["total"] == 1581
    assert splits["expected_counts"]["fold_0"] == 555
    assert splits["expected_counts"]["fold_1"] == 506
    assert splits["expected_counts"]["fold_2"] == 520


def test_manifest_schema_uniqueness_and_no_cross_fold_leakage() -> None:
    splits = load_and_validate_splits(SPLITS_PATH)
    lines = [line for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1581

    records = [json.loads(line) for line in lines]
    sample_ids = set()
    img_filenames = set()

    for rec in records:
        assert REQUIRED_RECORD_FIELDS.issubset(rec.keys())
        sample_ids.add(rec["sample_id"])
        img_filenames.add(rec["img_filename"])

        app_group = rec["app_group"]
        assert rec["fold"] == splits["group_to_fold"][app_group]
        assert rec["split_role"] == splits["group_to_role"][app_group]
        if rec["fold"] == 2:
            assert rec["split_role"] == "holdout"
            assert app_group in splits["holdout_groups"]
        else:
            assert rec["split_role"] == "dev"
            assert app_group in splits["dev_groups"]

        assert len(rec["candidates_raw"]) == 3
        assert [c["stage"] for c in rec["candidates_raw"]] == [
            "full_image",
            "subimage_1",
            "subimage_2",
        ]
        assert isinstance(rec["mvp_centroid_candidate"]["point"], list)
        assert len(rec["mvp_centroid_candidate"]["point"]) == 2
        assert all(isinstance(v, float) for v in rec["mvp_centroid_candidate"]["point"])
        assert rec["target_area_ratio"] > 0.0
        assert rec["error_type"] in VALID_ERROR_TYPES

    assert len(sample_ids) == 1581
    assert len(img_filenames) == 1581


def test_manifest_reconciles_baseline_denominators_and_audit() -> None:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    by_id = _load_records()
    assert len(by_id) == 1581

    fold_counts = {0: 0, 1: 0, 2: 0}
    err_counts = {k: 0 for k in VALID_ERROR_TYPES}
    full_ok = 0
    final_ok = 0
    any_ok = 0
    aug_oracle = 0
    mvp_only_correct = 0
    type_c_covered = 0
    type_c_missed = 0

    for rec in by_id.values():
        fold_counts[rec["fold"]] += 1
        err_counts[rec["error_type"]] += 1
        full_ok += int(rec["full_ok"])
        final_ok += int(rec["final_ok"])
        any_ok += int(rec["any_ok"])
        aug_oracle += int(rec["any_ok"] or rec["mvp_centroid_candidate"]["in_bbox"])
        if rec["final_ok"] and not rec["any_ok"]:
            mvp_only_correct += 1
        if rec["error_type"] == "both_wrong":
            if rec["type_c_covered"]:
                type_c_covered += 1
            else:
                type_c_missed += 1
        else:
            assert rec["type_c_covered"] is False

    assert fold_counts == {0: 555, 1: 506, 2: 520}
    assert full_ok == 864
    assert final_ok == 1025
    assert any_ok == 1114
    assert aug_oracle == 1114
    assert mvp_only_correct == 0
    assert err_counts == {
        "both_correct": 821,
        "rescued_by_mvp": 204,
        "broken_by_mvp": 43,
        "selection_miss": 46,
        "both_wrong": 467,
    }
    assert type_c_covered == 256
    assert type_c_missed == 211

    assert audit["baseline_metrics"]["b0_full_correct"] == 864
    assert audit["baseline_metrics"]["b1_mvp_correct"] == 1025
    assert audit["baseline_metrics"]["oracle_raw_correct"] == 1114
    assert audit["baseline_metrics"]["augmented_oracle_correct"] == 1114
    assert audit["baseline_metrics"]["mvp_correct_and_all_raw_wrong_count"] == 0
    assert audit["type_c_coverage"]["center_in_crop_covered"] == 256
    assert audit["type_c_coverage"]["center_in_crop_missed"] == 211
    assert audit["type_c_coverage"]["bbox_intersect_covered"] == 261
    assert audit["type_c_coverage"]["full_contain_covered"] == 250
    assert audit["edge_case_audit"]["largest_group_ne_groups0_count"] == 232
    assert audit["edge_case_audit"]["centroid_vs_final_diff_count"] == 7
    assert "screenshot_2024-12-02_13-27-03.png" in audit["basename_collisions"]


def test_known_dataset_edge_case_samples() -> None:
    by_id = _load_records()

    # 1. Negative y1 in official annotation JSON (must be preserved cleanly).
    inv60 = by_id["inventor_windows_60"]
    assert inv60["target_bbox"] == [135, -1, 151, 19]
    assert inv60["target_area_ratio"] > 0.0

    # 2. Half-pixel centroid boundary: 469.5 < 470 -> float in_bbox is False while final_ok is True.
    exc63 = by_id["excel_macos_63"]
    assert exc63["mvp_centroid_candidate"]["point"] == [469.5, 178.0]
    assert exc63["mvp_centroid_candidate"]["in_bbox"] is False
    assert exc63["final_ok"] is True

    # 3. Centroid hits bbox while MVP final_prediction misses.
    ev20 = by_id["eviews_windows_20"]
    assert ev20["mvp_centroid_candidate"]["in_bbox"] is True
    assert ev20["final_ok"] is False

    # 4. Singleton tie-break uses largest_group (subimage_1/2), not groups[0] (full_image).
    # vivado_windows_2 is a singleton tie where full_image (cov=0) loses to subimage_1 (cov>0).
    viv0 = by_id["vivado_windows_0"]
    assert viv0["mvp_centroid_candidate"]["group_size"] == 2
    # Also check an explicit singleton case where final stage is group_2_best_coverage.
    singleton_group2 = [
        rec
        for rec in by_id.values()
        if rec["mvp_final_prediction"]["stage"] == "group_2_best_coverage"
    ]
    assert len(singleton_group2) > 0
    for rec in singleton_group2[:10]:
        assert rec["mvp_centroid_candidate"]["group_size"] == 1
        assert rec["mvp_centroid_candidate"]["point"] == [
            float(rec["mvp_final_prediction"]["point"][0]),
            float(rec["mvp_final_prediction"]["point"][1]),
        ]


def test_manifest_helper_functions() -> None:
    assert classify_error_type(True, True, True) == "both_correct"
    assert classify_error_type(False, True, True) == "rescued_by_mvp"
    assert classify_error_type(True, False, True) == "broken_by_mvp"
    assert classify_error_type(False, False, True) == "selection_miss"
    assert classify_error_type(False, False, False) == "both_wrong"

    centroid = compute_centroid_candidate(
        [{"point": [463, 172]}, {"point": [476, 184]}],
        [470, 173, 492, 198],
    )
    assert centroid == {"point": [469.5, 178.0], "in_bbox": False, "group_size": 2}

    cov = check_type_c_coverage([100, 100, 120, 120], [[0, 0, 105, 105], [200, 200, 300, 300]])
    assert cov == {
        "center_in_crop": False,
        "bbox_intersect": True,
        "full_contain": False,
    }
