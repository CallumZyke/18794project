#!/usr/bin/env python3
"""Independent bbox evaluator, run only after the fixed predictions are frozen."""
import json
import math
from pathlib import Path
import sys


def evaluate(predictions, labels):
    def indexed(rows):
        result = {json.dumps(row["id"], sort_keys=True): row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate evaluation IDs")
        return result
    pred, gt = indexed(predictions), indexed(labels)
    if not pred or set(pred) != set(gt):
        raise ValueError("Incomplete prediction coverage")
    def hit(point, box):
        if len(point) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point):
            raise ValueError("Invalid prediction point")
        if len(box) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Invalid label bbox")
        return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
    baseline = variant = helped = harmed = 0
    for key, row in gt.items():
        before = hit(row["baseline_point"], row["bbox"])
        after = hit(pred[key]["point"], row["bbox"])
        baseline += before
        variant += after
        helped += after and not before
        harmed += before and not after
    count = len(gt)
    return {"total": count, "baseline_correct": baseline, "variant_correct": variant,
            "baseline_accuracy": baseline / count, "variant_accuracy": variant / count,
            "delta_percentage_points": 100 * (variant - baseline) / count,
            "helped": helped, "harmed": harmed, "observed_improvement": variant > baseline,
            "interpretation": "One preregistered variant, evaluated once; no claim of statistical reliability or paper-score reproduction."}


if __name__ == "__main__":
    result = evaluate(json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")
