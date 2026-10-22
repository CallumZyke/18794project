#!/usr/bin/env python3
"""Independently validate complete coverage before accepting an MVP score."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def point_correct(prediction, bbox):
    if not isinstance(prediction, dict):
        raise ValueError("Missing prediction")
    point = prediction.get("point")
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        raise ValueError("Invalid coordinate pair")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in point):
        raise ValueError("Nonfinite/non-numeric coordinate")
    x, y = point
    x1, y1, x2, y2 = bbox
    correct = x1 <= x <= x2 and y1 <= y <= y2
    if prediction.get("in_bbox") is not correct:
        raise ValueError("Upstream in_bbox disagrees with independent bbox check")
    return correct


def validate(run_dir):
    run_dir = Path(run_dir)
    manifests = [load(path) for path in sorted(run_dir.glob("rank-*.manifest.json"))]
    if not manifests:
        raise ValueError("No rank manifests")
    reference = manifests[0]
    world = reference["world_size"]
    if sorted(m["rank"] for m in manifests) != list(range(world)):
        raise ValueError("Missing or duplicate rank manifests")
    if any(m["contract_sha256"] != reference["contract_sha256"] for m in manifests):
        raise ValueError("Ranks have different input/code/config/environment contracts")
    for name, expected_hash in reference["source_sha256"].items():
        path = Path(reference["repo"]) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Source changed after run: {path}")
    records = []
    if len(list(run_dir.glob("rank-*.jsonl"))) != world:
        raise ValueError("Missing or unexpected rank journals")
    for rank in range(world):
        done = load(run_dir / f"rank-{rank:03d}.done.json")
        if done.get("rank") != rank or done.get("status") != "finished":
            raise ValueError(f"Rank {rank} did not finish successfully")
        with (run_dir / f"rank-{rank:03d}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                if record.get("rank") != rank:
                    raise ValueError("Journal rank mismatch")
                records.append(record)
    expected = reference["expected"]
    counts = Counter(record["index"] for record in records)
    if len(records) != len(expected) or set(counts) != set(range(len(expected))) or any(n != 1 for n in counts.values()):
        missing = sorted(set(range(len(expected))) - set(counts))
        duplicates = sorted(index for index, count in counts.items() if count > 1)
        raise ValueError(f"Incomplete/duplicate coverage: expected={len(expected)}, records={len(records)}, missing={missing[:20]}, duplicates={duplicates[:20]}")
    failures = [record["index"] for record in records if record.get("status") != "success"]
    if failures:
        raise ValueError(f"Cannot accept score: {len(failures)} failed samples; indices={failures[:20]}")
    total, full, final, oracle = len(expected), 0, 0, 0
    by_group, by_ui_type = {}, {}
    for record in records:
        item = expected[record["index"]]
        for key in ("index", "id", "filename", "bbox", "input_sha256"):
            if record.get(key) != item[key]:
                raise ValueError(f"Input identity mismatch: index={item['index']}, key={key}")
        result = record["result"]
        if result.get("id") != item["id"] or result.get("filename") != item["filename"] or result.get("target_bbox") != item["bbox"]:
            raise ValueError(f"Result identity/bbox mismatch: index={item['index']}")
        full_correct = point_correct(result["full_image_prediction"], item["bbox"])
        final_correct = point_correct(result["final_prediction"], item["bbox"])
        any_correct = any([point_correct(pred, item["bbox"]) for pred in result["all_predictions"]])
        if result.get("any_correct") is not any_correct:
            raise ValueError("Candidate oracle disagrees with independent check")
        full += full_correct
        final += final_correct
        oracle += any_correct
        for field, groups in (("group", by_group), ("ui_type", by_ui_type)):
            group = groups.setdefault(result.get(field, "unknown"), {"total": 0, "correct": 0})
            group["total"] += 1
            group["correct"] += final_correct
    return {"accepted": True, "scope": reference["scope"],
            "baseline_eligible": reference["scope"] == "full", "failures": 0,
            "total": total, "full_correct": full, "final_correct": final, "any_correct": oracle,
            "full_accuracy": full / total, "final_accuracy": final / total, "any_accuracy": oracle / total,
            "by_group": by_group, "by_ui_type": by_ui_type,
            "contract_sha256": reference["contract_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expected-total", type=int, help="Require this count (use the official dataset count for a full baseline)")
    args = parser.parse_args()
    exit_code = 0
    try:
        report = validate(args.run_dir)
        if args.expected_total is not None and report["total"] != args.expected_total:
            raise ValueError(f"Expected {args.expected_total} benchmark samples, got {report['total']}")
    except (ValueError, KeyError, TypeError, OSError) as error:
        report = {"accepted": False, "error": str(error)}
        exit_code = 1
    # Overwrite a previous success report on a failed recheck; never leave stale accepted metrics.
    with (args.run_dir / "validated_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr if exit_code else sys.stdout)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
