#!/usr/bin/env python3
"""Fixed label-blind predictor. Input contains only IDs and winning-group coordinates."""
import json
import math
from pathlib import Path
import sys


def predict(rows):
    output, seen = [], set()
    for row in rows:
        if set(row) != {"id", "points"}:
            raise ValueError("Predictor accepts exactly id and points; no labels or scores")
        key = json.dumps(row["id"], sort_keys=True)
        if key in seen:
            raise ValueError("Duplicate ID")
        seen.add(key)
        points = row["points"]
        if not points or any(len(p) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in p) for p in points):
            raise ValueError("Invalid winning-group coordinates")
        output.append({"id": row["id"], "point": [math.fsum(p[axis] for p in points) / len(points) for axis in (0, 1)]})
    return output


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(predict(rows), indent=2) + "\n")
