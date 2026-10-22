#!/usr/bin/env python3
"""CPU-only integration: durable journal, smoke subset, failed/missing/duplicate rejection."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from validate_run import validate


FAKE_UPSTREAM = '''import argparse, json, os
from pathlib import Path
calls = 0
def process_single_image(row, *args, **kwargs):
    global calls
    if calls:
        assert len(Path("rank-000.jsonl").read_text().splitlines()) == calls
    calls += 1
    print("processed", row["id"])
    if row["id"] == "fail":
        return None
    pred = {"point": [5, 5], "in_bbox": True}
    return {"id": row["id"], "filename": row["img_filename"], "target_bbox": row["bbox"],
            "full_image_prediction": pred, "final_prediction": pred,
            "all_predictions": [pred], "any_correct": True, "group": "toy", "ui_type": "text"}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json_file_dir")
    args, _ = parser.parse_known_args()
    for name in os.listdir(args.json_file_dir):
        for row in json.loads((Path(args.json_file_dir) / name).read_text()):
            process_single_image(row)
'''


def must_reject(run, message):
    try:
        validate(run)
    except ValueError as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError("Invalid run accepted")


def main():
    with tempfile.TemporaryDirectory(prefix="mvp-journal-test-") as directory:
        base = Path(directory)
        repo = base / "repo"
        (repo / "repro_tools").mkdir(parents=True)
        (repo / "qwen3_vl").mkdir()
        for name in ("run_baseline.py", "validate_run.py"):
            shutil.copy(Path(__file__).parent / name, repo / "repro_tools" / name)
        (repo / "mvp_sspro_qwen3vl.py").write_text(FAKE_UPSTREAM)
        (repo / "requirements.txt").write_text("")
        (repo / "eval_qwen3vl8b.sh").write_text("")
        annotations = base / "annotations"
        annotations.mkdir()
        rows = [{"id": label, "img_filename": label + ".png", "bbox": [0, 0, 10, 10]}
                for label in ("first", "second", "fail")]
        (annotations / "input.json").write_text(json.dumps(rows))
        env = {key: value for key, value in os.environ.items() if key not in ("RANK", "LOCAL_RANK", "WORLD_SIZE")}
        def launch(name, smoke=None):
            run = base / name
            command = [sys.executable, str(repo / "repro_tools/run_baseline.py"), "--run-dir", str(run),
                       "--model_path", str(base / "model"), "--base_image_dir", str(base / "images"),
                       "--json_file_dir", str(annotations)]
            if smoke is not None:
                command += ["--smoke-count", str(smoke)]
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            return run
        smoke = launch("smoke", 2)
        report = validate(smoke)
        assert report["total"] == 2 and report["final_accuracy"] == 1 and not report["baseline_eligible"]
        assert "processed first" in (smoke / "rank-000.log").read_text()
        journal = smoke / "rank-000.jsonl"
        original = journal.read_text()
        journal.write_text(original.splitlines()[0] + "\n")
        must_reject(smoke, "Incomplete/duplicate coverage")
        journal.write_text(original + original.splitlines()[0] + "\n")
        must_reject(smoke, "Incomplete/duplicate coverage")
        journal.write_text(original)
        failed = launch("failed")
        must_reject(failed, "failed samples")
        assert json.loads((failed / "rank-000.jsonl").read_text().splitlines()[-1])["status"] == "failure"
        print("PASS: incremental journal, unchanged rows/order, smoke, failure/missing/duplicate rejection")


if __name__ == "__main__":
    main()
