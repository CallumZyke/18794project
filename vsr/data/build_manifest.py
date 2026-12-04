"""Build unified ScreenSpot-Pro manifest and audit report from 26 SDPA MVP baselines.

Reads the 26 baseline result JSONs and 26 annotation JSONs under
`projects/midterm_baseline/results/` together with the frozen application-isolated
split specification (`configs/splits.json`), validates all baseline counts and known
dataset edge cases, and emits:
  - `artifacts/all_candidates.jsonl` (1,581 unified records)
  - `artifacts/manifest_audit.json`  (exact denominators, error breakdown, audits)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any


VSR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = VSR_ROOT.parent.parent

DEFAULT_RESULTS_DIR = (
    REPO_ROOT / "projects" / "midterm_baseline" / "results" / "Qwen3-VL-8B-Instruct_k2_sdpa"
)
DEFAULT_ANNOTATIONS_DIR = REPO_ROOT / "projects" / "midterm_baseline" / "results" / "annotations"
DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_OUT_JSONL = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
DEFAULT_OUT_AUDIT = VSR_ROOT / "artifacts" / "manifest_audit.json"

VALID_ERROR_TYPES = (
    "both_correct",
    "rescued_by_mvp",
    "broken_by_mvp",
    "selection_miss",
    "both_wrong",
)


def point_in_bbox(point: list[float] | tuple[float, float], bbox: list[int] | tuple[int, int, int, int]) -> bool:
    """Return True if `(x, y)` lies inclusively inside `[x1, y1, x2, y2]`."""
    x, y = float(point[0]), float(point[1])
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def classify_error_type(full_ok: bool, final_ok: bool, any_ok: bool) -> str:
    """Classify sample into mutually exclusive baseline outcome categories."""
    if full_ok and final_ok:
        return "both_correct"
    if (not full_ok) and final_ok:
        return "rescued_by_mvp"
    if full_ok and (not final_ok):
        return "broken_by_mvp"
    if (not full_ok) and any_ok and (not final_ok):
        return "selection_miss"
    return "both_wrong"


def compute_centroid_candidate(
    largest_group: list[dict[str, Any]],
    target_bbox: list[int] | tuple[int, int, int, int],
) -> dict[str, Any]:
    """Compute exact float centroid of `largest_group` and check `in_bbox` without rounding.

    IMPORTANT: Must receive `item["largest_group"]` (NOT `item["groups"][0]`), because
    baseline MVP breaks singleton ties using `size + avg_coverage / 1000`. Also keeps
    unrounded float coordinates for `in_bbox` (avoiding banker's rounding edge cases
    such as `excel_macos_63` where `469.5 < 470`).
    """
    if not largest_group:
        raise ValueError("largest_group must be non-empty")
    n = len(largest_group)
    cx = sum(float(pred["point"][0]) for pred in largest_group) / float(n)
    cy = sum(float(pred["point"][1]) for pred in largest_group) / float(n)
    return {
        "point": [cx, cy],
        "in_bbox": point_in_bbox((cx, cy), target_bbox),
        "group_size": n,
    }


def check_type_c_coverage(
    target_bbox: list[int] | tuple[int, int, int, int],
    subimage_regions: list[list[int] | tuple[int, int, int, int]],
) -> dict[str, bool]:
    """Compute three coverage definitions of `target_bbox` across subimage crop regions."""
    x1, y1, x2, y2 = target_bbox
    bcx = (x1 + x2) / 2.0
    bcy = (y1 + y2) / 2.0

    center_in_crop = False
    bbox_intersect = False
    full_contain = False

    for region in subimage_regions:
        rx1, ry1, rx2, ry2 = region
        if rx1 <= bcx <= rx2 and ry1 <= bcy <= ry2:
            center_in_crop = True
        if max(x1, rx1) <= min(x2, rx2) and max(y1, ry1) <= min(y2, ry2):
            bbox_intersect = True
        if rx1 <= x1 and x2 <= rx2 and ry1 <= y1 and y2 <= ry2:
            full_contain = True

    return {
        "center_in_crop": center_in_crop,
        "bbox_intersect": bbox_intersect,
        "full_contain": full_contain,
    }


def load_and_validate_splits(splits_path: Path) -> dict[str, Any]:
    """Load `splits.json` and assert disjointness and completeness of the 26 groups."""
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    folds = splits["folds"]
    if set(folds.keys()) != {"0", "1", "2"}:
        raise ValueError(f"Expected folds 0, 1, 2; got {sorted(folds.keys())}")

    s0 = set(folds["0"])
    s1 = set(folds["1"])
    s2 = set(folds["2"])

    if len(s0) != len(folds["0"]) or len(s1) != len(folds["1"]) or len(s2) != len(folds["2"]):
        raise ValueError("Duplicate app_group inside a fold list")
    if (s0 & s1) or (s0 & s2) or (s1 & s2):
        raise ValueError("Folds must be pairwise disjoint")

    all_groups = s0 | s1 | s2
    if len(all_groups) != 26:
        raise ValueError(f"Expected 26 app_groups across folds, found {len(all_groups)}")

    if set(splits["dev_groups"]) != (s0 | s1):
        raise ValueError("dev_groups must equal Fold 0 U Fold 1")
    if set(splits["holdout_groups"]) != s2:
        raise ValueError("holdout_groups must equal Fold 2")

    for g in all_groups:
        expected_fold = 0 if g in s0 else (1 if g in s1 else 2)
        expected_role = "holdout" if expected_fold == 2 else "dev"
        if splits["group_to_fold"].get(g) != expected_fold:
            raise ValueError(f"group_to_fold mismatch for {g}")
        if splits["group_to_role"].get(g) != expected_role:
            raise ValueError(f"group_to_role mismatch for {g}")

    return splits


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    annotations_dir: Path = DEFAULT_ANNOTATIONS_DIR,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    out_jsonl: Path = DEFAULT_OUT_JSONL,
    out_audit: Path = DEFAULT_OUT_AUDIT,
    images_dir: Path | None = None,
) -> dict[str, Any]:
    """Build `all_candidates.jsonl` and `manifest_audit.json`, enforcing all invariants."""
    splits = load_and_validate_splits(splits_path)
    expected_groups = set(splits["group_to_fold"].keys())

    # Check exact 26 JSON stems in both directories (ignoring non-JSON like timing.csv).
    result_jsons = {p.stem: p for p in results_dir.glob("*.json")}
    ann_jsons = {p.stem: p for p in annotations_dir.glob("*.json")}

    if set(result_jsons.keys()) != expected_groups:
        missing = sorted(expected_groups - set(result_jsons.keys()))
        extra = sorted(set(result_jsons.keys()) - expected_groups)
        raise FileNotFoundError(f"Result JSON set mismatch: missing={missing}, extra={extra}")
    if set(ann_jsons.keys()) != expected_groups:
        missing = sorted(expected_groups - set(ann_jsons.keys()))
        extra = sorted(set(ann_jsons.keys()) - expected_groups)
        raise FileNotFoundError(f"Annotation JSON set mismatch: missing={missing}, extra={extra}")

    # Process in deterministic fold + splits order.
    ordered_groups = splits["folds"]["0"] + splits["folds"]["1"] + splits["folds"]["2"]

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_filenames: set[str] = set()
    basename_to_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    per_app_counts: Counter[str] = Counter()
    fold_counts: Counter[int] = Counter()
    error_counts: Counter[str] = Counter()
    fold_error_counts: dict[str, Counter[str]] = {"0": Counter(), "1": Counter(), "2": Counter()}

    full_correct = 0
    final_correct = 0
    any_correct = 0
    aug_oracle_correct = 0
    mvp_correct_and_all_raw_wrong = 0
    centroid_vs_final_diffs: list[dict[str, Any]] = []
    largest_group_ne_groups0_count = 0

    type_c_covered_count = 0
    type_c_missed_count = 0
    type_c_bbox_intersect_count = 0
    type_c_full_contain_count = 0
    negative_bbox_coords: list[dict[str, Any]] = []

    for app_group in ordered_groups:
        res_data = json.loads(result_jsons[app_group].read_text(encoding="utf-8"))
        ann_data = json.loads(ann_jsons[app_group].read_text(encoding="utf-8"))

        detailed = res_data["detailed_results"]
        if len(detailed) != len(ann_data):
            raise ValueError(f"{app_group}: detailed_results ({len(detailed)}) != annotations ({len(ann_data)})")

        ann_by_id = {item["id"]: item for item in ann_data}
        if len(ann_by_id) != len(ann_data):
            raise ValueError(f"{app_group}: duplicate id in annotations")

        fold = int(splits["group_to_fold"][app_group])
        split_role = str(splits["group_to_role"][app_group])

        for item in detailed:
            sample_id = str(item["id"])
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id across dataset: {sample_id}")
            seen_ids.add(sample_id)

            if sample_id not in ann_by_id:
                raise KeyError(f"{app_group}: sample_id {sample_id} missing from annotations")
            ann = ann_by_id[sample_id]

            if item["target_bbox"] != ann["bbox"]:
                raise ValueError(f"{sample_id}: target_bbox mismatch {item['target_bbox']} vs {ann['bbox']}")
            if item["filename"] != ann["img_filename"]:
                raise ValueError(f"{sample_id}: filename mismatch {item['filename']} vs {ann['img_filename']}")

            img_filename = str(ann["img_filename"])
            if img_filename in seen_filenames:
                raise ValueError(f"Duplicate img_filename across dataset: {img_filename}")
            seen_filenames.add(img_filename)

            img_size = [int(ann["img_size"][0]), int(ann["img_size"][1])]
            width, height = img_size
            if width <= 0 or height <= 0:
                raise ValueError(f"{sample_id}: invalid img_size {img_size}")

            bbox = [int(v) for v in ann["bbox"]]
            x1, y1, x2, y2 = bbox
            # Note: Do NOT assert y1 >= 0; ScreenSpot-Pro contains official y1 = -1 (inventor_windows_60).
            if not (x1 < x2 and y1 < y2):
                raise ValueError(f"{sample_id}: invalid target_bbox {bbox}")
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                negative_bbox_coords.append({"sample_id": sample_id, "target_bbox": bbox, "img_size": img_size})

            target_area_ratio = float((x2 - x1) * (y2 - y1)) / float(width * height)
            if target_area_ratio <= 0.0:
                raise ValueError(f"{sample_id}: non-positive target_area_ratio {target_area_ratio}")

            basename_to_samples[Path(img_filename).name].append(
                {"sample_id": sample_id, "app_group": app_group, "img_filename": img_filename, "img_size": img_size}
            )

            full_pred = item["full_image_prediction"]
            sub_preds = item["subimage_predictions"]
            if len(sub_preds) != 2 or len(item["all_predictions"]) != 3:
                raise ValueError(f"{sample_id}: expected 1 full + 2 subimage predictions")

            candidates_raw = [
                {
                    "stage": str(p["stage"]),
                    "point": [int(p["point"][0]), int(p["point"][1])],
                    "in_bbox": bool(p["in_bbox"]),
                    "output": str(p["output"]),
                    "region": [int(v) for v in p["region"]],
                    "coverage": p["coverage"],
                }
                for p in (full_pred, *sub_preds)
            ]

            for cand in candidates_raw:
                recomputed_in_bbox = point_in_bbox(cand["point"], bbox)
                if recomputed_in_bbox != cand["in_bbox"]:
                    raise ValueError(
                        f"{sample_id} ({cand['stage']}): in_bbox mismatch "
                        f"recomputed={recomputed_in_bbox} vs stored={cand['in_bbox']}"
                    )

            final_pred_raw = item["final_prediction"]
            final_pred = {
                "stage": str(final_pred_raw["stage"]),
                "point": [int(final_pred_raw["point"][0]), int(final_pred_raw["point"][1])],
                "in_bbox": bool(final_pred_raw["in_bbox"]),
                "output": str(final_pred_raw["output"]),
                "region": [int(v) for v in final_pred_raw["region"]],
                "coverage": final_pred_raw["coverage"],
            }
            if point_in_bbox(final_pred["point"], bbox) != final_pred["in_bbox"]:
                raise ValueError(f"{sample_id}: final_prediction in_bbox mismatch")

            largest_group = item["largest_group"]
            if item["groups"] and largest_group != item["groups"][0]:
                largest_group_ne_groups0_count += 1
            mvp_centroid = compute_centroid_candidate(largest_group, bbox)

            full_ok = bool(candidates_raw[0]["in_bbox"])
            final_ok = bool(final_pred["in_bbox"])
            any_ok = any(bool(c["in_bbox"]) for c in candidates_raw)
            if any_ok != bool(item["any_correct"]):
                raise ValueError(f"{sample_id}: any_correct mismatch")

            if final_ok and (not any_ok):
                mvp_correct_and_all_raw_wrong += 1

            if mvp_centroid["in_bbox"] != final_ok:
                centroid_vs_final_diffs.append(
                    {
                        "sample_id": sample_id,
                        "centroid_point": mvp_centroid["point"],
                        "centroid_in_bbox": mvp_centroid["in_bbox"],
                        "final_point": final_pred["point"],
                        "final_in_bbox": final_ok,
                        "target_bbox": bbox,
                    }
                )

            error_type = classify_error_type(full_ok, final_ok, any_ok)

            sub_regions = [c["region"] for c in candidates_raw[1:]]
            cov_flags = check_type_c_coverage(bbox, sub_regions)
            if error_type == "both_wrong":
                type_c_covered = cov_flags["center_in_crop"]
                type_c_center_in_crop = cov_flags["center_in_crop"]
                type_c_bbox_intersect = cov_flags["bbox_intersect"]
                type_c_full_contain = cov_flags["full_contain"]
                if type_c_covered:
                    type_c_covered_count += 1
                else:
                    type_c_missed_count += 1
                if type_c_bbox_intersect:
                    type_c_bbox_intersect_count += 1
                if type_c_full_contain:
                    type_c_full_contain_count += 1
            else:
                type_c_covered = False
                type_c_center_in_crop = False
                type_c_bbox_intersect = False
                type_c_full_contain = False

            per_app_counts[app_group] += 1
            fold_counts[fold] += 1
            error_counts[error_type] += 1
            fold_error_counts[str(fold)][error_type] += 1

            full_correct += int(full_ok)
            final_correct += int(final_ok)
            any_correct += int(any_ok)
            aug_oracle_correct += int(any_ok or mvp_centroid["in_bbox"])

            record = {
                "sample_id": sample_id,
                "app_group": app_group,
                "application": str(ann["application"]),
                "platform": str(ann["platform"]),
                "category_group": str(ann["group"]),
                "ui_type": str(ann["ui_type"]),
                "fold": fold,
                "split_role": split_role,
                "img_filename": img_filename,
                "img_size": img_size,
                "instruction": str(ann["instruction"]),
                "instruction_cn": str(ann.get("instruction_cn", "")),
                "target_bbox": bbox,
                "target_area_ratio": target_area_ratio,
                "candidates_raw": candidates_raw,
                "mvp_centroid_candidate": mvp_centroid,
                "mvp_final_prediction": final_pred,
                "full_ok": full_ok,
                "final_ok": final_ok,
                "any_ok": any_ok,
                "error_type": error_type,
                "type_c_covered": type_c_covered,
                "type_c_center_in_crop": type_c_center_in_crop,
                "type_c_bbox_intersect": type_c_bbox_intersect,
                "type_c_full_contain": type_c_full_contain,
            }
            records.append(record)

    # Hard verification against frozen expectations and verified baseline denominators.
    expected = splits["expected_counts"]
    assert len(records) == expected["total"] == 1581, f"Expected 1581 records, got {len(records)}"
    assert len(seen_ids) == 1581
    assert len(seen_filenames) == 1581
    assert dict(fold_counts) == {0: 555, 1: 506, 2: 520}, f"Fold count mismatch: {dict(fold_counts)}"

    expected_per_app = expected.get("per_app", {})
    for app_group, exp_cnt in expected_per_app.items():
        assert per_app_counts[app_group] == exp_cnt, (
            f"{app_group}: count {per_app_counts[app_group]} != expected {exp_cnt}"
        )

    assert full_correct == 864, f"full_correct={full_correct} != 864"
    assert final_correct == 1025, f"final_correct={final_correct} != 1025"
    assert any_correct == 1114, f"any_correct={any_correct} != 1114"
    assert aug_oracle_correct == 1114, f"aug_oracle={aug_oracle_correct} != 1114"
    assert mvp_correct_and_all_raw_wrong == 0, f"mvp_correct_and_all_raw_wrong={mvp_correct_and_all_raw_wrong}"
    assert dict(error_counts) == {
        "both_correct": 821,
        "rescued_by_mvp": 204,
        "broken_by_mvp": 43,
        "selection_miss": 46,
        "both_wrong": 467,
    }, f"error_counts mismatch: {dict(error_counts)}"
    assert type_c_covered_count == 256, f"type_c_covered={type_c_covered_count} != 256"
    assert type_c_missed_count == 211, f"type_c_missed={type_c_missed_count} != 211"
    assert type_c_bbox_intersect_count == 261, f"type_c_bbox_intersect={type_c_bbox_intersect_count} != 261"
    assert type_c_full_contain_count == 250, f"type_c_full_contain={type_c_full_contain_count} != 250"
    assert len(centroid_vs_final_diffs) == 7, f"centroid_vs_final_diffs={len(centroid_vs_final_diffs)} != 7"

    basename_collisions = {
        name: entries for name, entries in sorted(basename_to_samples.items()) if len(entries) > 1
    }

    image_disk_audit: dict[str, Any] = {"checked": False}
    if images_dir is not None:
        missing_images: list[str] = []
        hash_to_files: dict[str, list[str]] = defaultdict(list)
        size_to_files: dict[int, list[str]] = defaultdict(list)
        for rec in records:
            img_path = images_dir / rec["img_filename"]
            if not img_path.is_file():
                missing_images.append(rec["img_filename"])
                continue
            size_bytes = img_path.stat().st_size
            size_to_files[size_bytes].append(rec["img_filename"])
            hash_to_files[_sha256_file(img_path)].append(rec["img_filename"])
        image_disk_audit = {
            "checked": True,
            "images_dir": str(images_dir),
            "missing_count": len(missing_images),
            "missing_samples": missing_images[:20],
            "unique_sha256": len(hash_to_files),
            "sha256_collisions": {k: v for k, v in hash_to_files.items() if len(v) > 1},
            "byte_size_collisions_count": sum(1 for v in size_to_files.values() if len(v) > 1),
        }
        if missing_images:
            raise FileNotFoundError(f"Missing {len(missing_images)} images under {images_dir}")

    audit = {
        "total_samples": len(records),
        "unique_sample_ids": len(seen_ids),
        "unique_img_filenames": len(seen_filenames),
        "basename_collision_count": len(basename_collisions),
        "basename_collisions": basename_collisions,
        "fold_counts": {str(k): int(v) for k, v in sorted(fold_counts.items())},
        "dev_count": int(fold_counts[0] + fold_counts[1]),
        "holdout_count": int(fold_counts[2]),
        "per_app_counts": dict(sorted(per_app_counts.items())),
        "baseline_metrics": {
            "b0_full_correct": full_correct,
            "b0_full_accuracy": full_correct / len(records),
            "b1_mvp_correct": final_correct,
            "b1_mvp_accuracy": final_correct / len(records),
            "oracle_raw_correct": any_correct,
            "oracle_raw_accuracy": any_correct / len(records),
            "augmented_oracle_correct": aug_oracle_correct,
            "augmented_oracle_accuracy": aug_oracle_correct / len(records),
            "p_mvp_correct_and_all_raw_wrong": mvp_correct_and_all_raw_wrong / len(records),
            "mvp_correct_and_all_raw_wrong_count": mvp_correct_and_all_raw_wrong,
        },
        "error_breakdown": {k: int(error_counts[k]) for k in VALID_ERROR_TYPES},
        "fold_error_breakdown": {
            f: {k: int(fold_error_counts[f][k]) for k in VALID_ERROR_TYPES} for f in ("0", "1", "2")
        },
        "type_c_coverage": {
            "total_type_c": int(error_counts["both_wrong"]),
            "center_in_crop_covered": type_c_covered_count,
            "center_in_crop_missed": type_c_missed_count,
            "bbox_intersect_covered": type_c_bbox_intersect_count,
            "full_contain_covered": type_c_full_contain_count,
        },
        "edge_case_audit": {
            "largest_group_ne_groups0_count": largest_group_ne_groups0_count,
            "centroid_vs_final_diff_count": len(centroid_vs_final_diffs),
            "centroid_vs_final_diffs": centroid_vs_final_diffs,
            "out_of_bounds_target_bboxes": negative_bbox_coords,
        },
        "image_disk_audit": image_disk_audit,
    }

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ScreenSpot-Pro unified manifest and audit.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--annotations-dir", type=Path, default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--out-audit", type=Path, default=DEFAULT_OUT_AUDIT)
    parser.add_argument("--images-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = build_manifest(
        results_dir=args.results_dir,
        annotations_dir=args.annotations_dir,
        splits_path=args.splits_path,
        out_jsonl=args.out_jsonl,
        out_audit=args.out_audit,
        images_dir=args.images_dir,
    )
    bm = audit["baseline_metrics"]
    tc = audit["type_c_coverage"]
    print(
        f"Manifest built: {audit['total_samples']} samples "
        f"(Dev={audit['dev_count']}, Holdout={audit['holdout_count']})"
    )
    print(
        f"B0={bm['b0_full_correct']} ({bm['b0_full_accuracy']:.4%}), "
        f"B1={bm['b1_mvp_correct']} ({bm['b1_mvp_accuracy']:.4%}), "
        f"Oracle@raw={bm['oracle_raw_correct']} ({bm['oracle_raw_accuracy']:.4%}), "
        f"AugOracle={bm['augmented_oracle_correct']}"
    )
    print(
        f"Errors: {audit['error_breakdown']} | "
        f"Type C covered={tc['center_in_crop_covered']}/missed={tc['center_in_crop_missed']}"
    )


if __name__ == "__main__":
    main()
