#!/usr/bin/env python3
"""Queue only the unchanged MVP 8B baseline. No downloads or installation.

Run after review: python3 repro_tools/pipeline.py --root /tmp/mvp-repro-20261021
Operational checks without CUDA or dependencies: python3 repro_tools/pipeline.py --self-test
"""
import argparse
import contextlib
import csv
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import traceback

UPSTREAM_SHA = "988ff3c61b9f7632d780ae27c83260de75b3c95f"
FLASH_VERSION = "2.8.0.post2"


class PipelineError(RuntimeError):
    pass


class Cancelled(PipelineError):
    pass


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def terminate_group(child):
    # Only groups created by this pipeline with start_new_session=True are passed here.
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    # The leader may have exited while one of its workers remained alive.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=20)


def run_command(command, log, timeout, cwd=None, env=None, capture=False):
    print(json.dumps({"event": "command", "argv": [str(x) for x in command], "timeout_seconds": timeout}), file=log, flush=True)
    # Captured output also goes through a disk file, never a pipe that can fill up.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as output:
        child = subprocess.Popen([str(x) for x in command], cwd=cwd, env=env,
                                 stdout=output if capture else log, stderr=subprocess.STDOUT,
                                 start_new_session=True, text=True)
        try:
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise PipelineError(f"Command timed out after {timeout}s: {command[0]}") from error
            if capture:
                output.seek(0)
                text = output.read()
                log.write(text)
                log.flush()
            else:
                text = ""
            if code:
                raise PipelineError(f"Command exited with code {code}: {command[0]}")
            return text
        finally:
            terminate_group(child)


def check_process_rows(rows, selected_uuids, cmdline_reader):
    blockers = []
    for row in rows:
        if len(row) != 4:
            raise PipelineError(f"Unexpected nvidia-smi process row: {row}")
        uuid, pid, name, memory = [value.strip() for value in row]
        if uuid not in selected_uuids:
            continue
        try:
            command = cmdline_reader(int(pid))
            memory_mib = float(memory)
        except (ValueError, OSError):
            blockers.append({"pid": pid, "name": name, "memory_mib": memory, "reason": "Cannot verify process identity/memory"})
            continue
        # Never permit arbitrary Python commands merely containing the worker name.
        executable = Path(name).name
        proc_executable = Path(command[0]).name if command else ""
        allowed = executable == "gpu_load_worker" and proc_executable == "gpu_load_worker" and 0 <= memory_mib <= 512
        if not allowed:
            blockers.append({"pid": pid, "name": name, "memory_mib": memory_mib})
    if blockers:
        raise PipelineError("Selected GPUs have competing/unverified processes: " + json.dumps(blockers))


AUDIT_CODE = r'''
import hashlib, json, math, os, sys
from pathlib import Path
from PIL import Image
data, model, output = map(Path, sys.argv[1:])
annotations, rows = {}, []
order = [name for name in os.listdir(data / "annotations") if name.endswith((".json", ".jsonl"))]
for name in order:
    path = data / "annotations" / name
    annotations[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()] if name.endswith(".jsonl") else json.load(f)
    if not isinstance(items, list):
        raise ValueError("Invalid annotation container: " + name)
    rows.extend(items)
if len(rows) != 1581:
    raise ValueError(f"Expected 1581 annotations; found {len(rows)}")
ids = [json.dumps(row["id"], sort_keys=True) for row in rows]
if len(set(ids)) != 1581:
    raise ValueError("Duplicate annotation IDs")
sizes = {}
boundary_overflows = []
image_root = (data / "images").resolve()
for row in rows:
    image_path = (image_root / row["img_filename"]).resolve()
    if not image_path.is_relative_to(image_root) or not image_path.is_file():
        raise ValueError("Missing/invalid image path: " + str(image_path))
    if str(image_path) not in sizes:
        with Image.open(image_path) as image:
            size = image.size
            image.verify()
        sizes[str(image_path)] = size
    width, height = sizes[str(image_path)]
    box = row.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
        raise ValueError("Invalid bbox for ID " + str(row["id"]))
    x1, y1, x2, y2 = box
    if not (x1 < x2 and y1 < y2 and max(0, x1) < min(width, x2) and max(0, y1) < min(height, y2)):
        raise ValueError("Empty/nonintersecting bbox for ID " + str(row["id"]))
    if not (0 <= x1 and 0 <= y1 and x2 <= width and y2 <= height):
        boundary_overflows.append({"id": row["id"], "bbox": box, "image_size": [width, height]})
    if not isinstance(row.get("instruction"), str) or not row["instruction"].strip():
        raise ValueError("Missing instruction")
index_path = model / "model.safetensors.index.json"
index = json.loads(index_path.read_text())
shards = sorted(set(index["weight_map"].values()))
if not shards or any(not (model / name).is_file() or (model / name).stat().st_size == 0 for name in shards):
    raise ValueError("Missing/empty model shard")
for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
    json.loads((model / name).read_text())
report = {"total": len(rows), "unique_ids": len(set(ids)), "unique_images": len(sizes),
          "bbox_boundary_overflows": boundary_overflows,
          "annotation_file_order": order, "annotation_sha256": annotations,
          "model_shards": {name: (model / name).stat().st_size for name in shards}}
temporary = output.with_suffix(".tmp")
temporary.write_text(json.dumps(report, indent=2) + "\n")
os.replace(temporary, output)
print(json.dumps(report))
'''


PREFLIGHT_CODE = r'''
import importlib.metadata as metadata
import json, torch, transformers, flash_attn, qwen_vl_utils
from qwen3_vl import Qwen3VLConfig, Qwen3VLForConditionalGeneration
expected = {"torch": "2.6.0", "transformers": "4.57.1", "flash-attn": "2.8.0.post2", "qwen-vl-utils": "0.0.11"}
versions = {name: metadata.version(name) for name in expected}
for name, version in expected.items():
    if versions[name].split("+")[0] != version:
        raise RuntimeError(f"Dependency mismatch: {name}={versions[name]}, expected {version}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
    raise RuntimeError("Expected exactly GPUs 0 and 1 visible")
print(json.dumps({"packages": versions, "torch_cuda": torch.version.cuda,
                  "gpus": [torch.cuda.get_device_name(i) for i in range(2)]}))
'''


class Pipeline:
    def __init__(self, options, log):
        self.options, self.log = options, log
        self.root = options.root.resolve()
        self.repo = self.root / "repo"
        self.python = self.root / "venv/bin/python"
        self.model = self.root / "models/Qwen3-VL-8B-Instruct"
        self.data = self.root / "data/ScreenSpot-Pro"
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(4)
        self.status = {"run_id": self.run_id, "pid": os.getpid(), "root": str(self.root), "upstream_sha": UPSTREAM_SHA}
        self.env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        # A shell inherited from torchrun must not accidentally join its process group.
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            self.env.pop(name, None)

    def stage(self, name, **values):
        self.status.update(stage=name, updated_at=datetime.now(timezone.utc).isoformat(), **values)
        atomic_json(self.root / "pipeline_status.json", self.status)
        print(json.dumps(self.status, ensure_ascii=False), file=self.log, flush=True)

    def run(self, command, timeout, capture=False, cwd=None):
        return run_command(command, self.log, timeout, cwd or self.repo, self.env, capture)

    def ready(self):
        deadline = time.monotonic() + self.options.wait_timeout
        self.stage("waiting_inputs")
        while time.monotonic() < deadline:
            markers = [self.root / name for name in ("model_download_complete.json", "dataset_download_complete.json")]
            if self.python.is_file() and all(path.is_file() for path in markers):
                for path in markers:
                    if not isinstance(json.loads(path.read_text()), dict):
                        raise PipelineError("Invalid completion marker: " + str(path))
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    version = self.run([self.python, "-c", "import torch, flash_attn, importlib.metadata; print(importlib.metadata.version('flash-attn'))"], min(30, remaining), True, self.root).strip()
                except Cancelled:
                    raise
                except PipelineError:
                    version = None
                if version is not None and version.split("+")[0] == FLASH_VERSION:
                    return
            time.sleep(min(30, max(0, deadline - time.monotonic())))
        raise PipelineError(f"Readiness wait exceeded {self.options.wait_timeout}s")

    def idle_gpus(self):
        gpu_text = self.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], 30, True)
        mapping = {row[0].strip(): row[1].strip() for row in csv.reader(gpu_text.splitlines()) if len(row) == 2}
        if "0" not in mapping or "1" not in mapping:
            raise PipelineError("GPUs 0 and 1 were not found")
        text = self.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], 30, True)
        rows = [row for row in csv.reader(text.splitlines()) if row]
        def cmdline(pid):
            return [part.decode(errors="replace") for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if part]
        check_process_rows(rows, {mapping["0"], mapping["1"]}, cmdline)

    def execute(self):
        self.ready()
        self.stage("auditing")
        commit = self.run(["git", "rev-parse", "HEAD"], 30, True).strip()
        if commit != UPSTREAM_SHA:
            raise PipelineError(f"Upstream commit mismatch: {commit}")
        self.run(["git", "diff", "--exit-code", "HEAD", "--", "mvp_sspro_qwen3vl.py", "qwen3_vl", "eval_qwen3vl8b.sh", "requirements.txt"], 30)
        self.run([self.python, "-c", AUDIT_CODE, self.data, self.model, self.root / "input_audit.json"], 600)
        self.stage("preflight")
        self.idle_gpus()
        self.run([self.python, "-c", PREFLIGHT_CODE], 120)
        for label, total, timeout in (("smoke", 8, self.options.smoke_timeout), ("full", 1581, self.options.full_timeout)):
            self.idle_gpus()
            run_dir = self.root / "runs" / (self.run_id + "-" + label)
            self.stage(label + "_running", **{label + "_run_dir": str(run_dir)})
            command = [self.python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                       self.repo / "repro_tools/run_baseline.py", "--run-dir", run_dir,
                       "--model_path", self.model, "--json_file_dir", self.data / "annotations",
                       "--base_image_dir", self.data / "images", "--attn_layer", "24",
                       "--target_token_id", ",", "--max_inferences", "2", "--batch_size", "1"]
            if label == "smoke":
                command += ["--smoke-count", "8"]
            self.run(command, timeout)
            self.stage(label + "_validating")
            self.run([self.python, self.repo / "repro_tools/validate_run.py", run_dir, "--expected-total", str(total)], 120)
            metrics = json.loads((run_dir / "validated_metrics.json").read_text())
            if metrics.get("accepted") is not True or metrics.get("failures") != 0 or metrics.get("total") != total:
                raise PipelineError(f"{label} validation did not confirm complete, failure-free coverage")
            if label == "full" and metrics.get("baseline_eligible") is not True:
                raise PipelineError("Full run is not eligible as a baseline")
            self.status[label + "_metrics"] = metrics
        self.stage("completed", actual_final_accuracy=metrics["final_accuracy"], actual_final_accuracy_percent=100 * metrics["final_accuracy"])


def self_test():
    from io import StringIO
    selected = {"GPU-a", "GPU-b"}
    check_process_rows([["GPU-a", "12", "/tmp/gpu_load_worker", "300"]], selected, lambda pid: ["/tmp/gpu_load_worker"])
    check_process_rows([["GPU-c", "99", "python", "10000"]], selected, lambda pid: ["python"])
    for row in (["GPU-a", "12", "python", "300"], ["GPU-a", "12", "/tmp/gpu_load_worker", "900"]):
        try:
            check_process_rows([row], selected, lambda pid: ["/tmp/gpu_load_worker"])
        except PipelineError:
            pass
        else:
            raise AssertionError("Competing process was allowed")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "state.json"
        atomic_json(path, {"stage": "first"})
        atomic_json(path, {"stage": "second"})
        assert json.loads(path.read_text())["stage"] == "second"
        with (Path(temporary) / "test.log").open("w+") as log:
            assert run_command([sys.executable, "-c", "print('ok')"], log, 5, capture=True).strip() == "ok"
            try:
                run_command([sys.executable, "-c", "import time; time.sleep(30)"], log, 0.1)
            except PipelineError as error:
                assert "timed out" in str(error)
            else:
                raise AssertionError("Timeout did not abort process")
        root = Path(temporary) / "ready-root"
        (root / "venv/bin").mkdir(parents=True)
        (root / "venv/bin/python").touch()
        for name in ("model_download_complete.json", "dataset_download_complete.json"):
            (root / name).write_text("{}")
        options = argparse.Namespace(root=root, wait_timeout=1)
        pipeline = Pipeline(options, StringIO())
        pipeline.run = lambda *args, **kwargs: "2.8.0.post2+cu12torch2.6cxx11abiFALSE\n"
        pipeline.ready()
        def cancelled(*args, **kwargs):
            raise Cancelled("test cancellation")
        pipeline.run = cancelled
        try:
            pipeline.ready()
        except Cancelled:
            pass
        else:
            raise AssertionError("Readiness swallowed cancellation")
    print("PASS: atomic status, GPU admission, child output, timeout cleanup, wheel readiness/cancellation (no GPU used)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/mvp-repro-20261021"))
    parser.add_argument("--wait-timeout", type=int, default=6 * 3600)
    parser.add_argument("--smoke-timeout", type=int, default=1800)
    parser.add_argument("--full-timeout", type=int, default=6 * 3600)
    parser.add_argument("--self-test", action="store_true")
    options = parser.parse_args()
    if options.self_test:
        self_test()
        return
    if not 0 < options.wait_timeout <= 6 * 3600 or min(options.smoke_timeout, options.full_timeout) <= 0:
        parser.error("Readiness timeout must be 1..21600 seconds; inference timeouts must be positive")
    options.root.mkdir(parents=True, exist_ok=True)
    with (options.root / "pipeline.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another baseline pipeline holds pipeline.lock; nothing launched")
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + "\n")
        lock.flush()
        with (options.root / "pipeline.log").open("a", buffering=1, encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                pipeline = Pipeline(options, log)
                def cancel(signum, frame):
                    # Ignore subsequent termination signals while cleaning up our children.
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                    raise Cancelled(f"Received signal {signum}")
                signal.signal(signal.SIGTERM, cancel)
                signal.signal(signal.SIGINT, cancel)
                try:
                    pipeline.execute()
                except BaseException as error:
                    traceback.print_exc()
                    pipeline.stage("cancelled" if isinstance(error, Cancelled) else "failed", error=str(error))
                    raise SystemExit(1)


if __name__ == "__main__":
    main()
