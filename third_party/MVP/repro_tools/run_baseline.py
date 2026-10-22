#!/usr/bin/env python3
"""Run upstream MVP unchanged, with durable per-sample audit records.

Usage: torchrun --standalone --nproc_per_node=2 repro_tools/run_baseline.py
  --run-dir /absolute/new-run [--smoke-count 8] <upstream arguments>
Every invocation needs a fresh run directory. This does not resume inference.
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    def __init__(self, path):
        self.stream = Path(path).open("x", encoding="utf-8")

    def append(self, value):
        self.stream.write(canonical(value) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def close(self):
        self.stream.close()


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def isatty(self):
        return False


def replace_path_arg(arguments, name, replacement=None):
    """Require explicit input paths; preserve every other upstream option."""
    hits = [i for i, arg in enumerate(arguments) if arg == name or arg.startswith(name + "=")]
    if len(hits) != 1:
        raise ValueError(f"Supply {name} exactly once")
    index = hits[0]
    inline = arguments[index].startswith(name + "=")
    value = arguments[index].split("=", 1)[1] if inline else arguments[index + 1]
    resolved = str(Path(value).expanduser().resolve())
    if inline:
        arguments[index] = name + "=" + (replacement or resolved)
    else:
        arguments[index + 1] = replacement or resolved
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--smoke-count", type=int)
    options, upstream_args = parser.parse_known_args()
    if options.smoke_count is not None and options.smoke_count < 1:
        parser.error("--smoke-count must be positive")
    repo = Path(__file__).resolve().parent.parent
    script = repo / "mvp_sspro_qwen3vl.py"
    run_dir = Path(options.run_dir).expanduser().resolve()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    if options.smoke_count is not None and options.smoke_count < world:
        parser.error("Use at least one smoke sample per rank")
    run_dir.mkdir(parents=True, exist_ok=True)
    # Each rank's exclusive claim prevents accidental overwrites or same-rank runs.
    claim = run_dir / f"rank-{rank:03d}.claim"
    with claim.open("x") as stream:
        stream.write(f"pid={os.getpid()}\n")
    annotation_dir = Path(replace_path_arg(upstream_args, "--json_file_dir"))
    image_dir = replace_path_arg(upstream_args, "--base_image_dir")
    model_dir = replace_path_arg(upstream_args, "--model_path")
    original_args = list(upstream_args)
    rows, annotation_hashes = [], {}
    # Match upstream os.listdir order exactly; do not change inference order.
    annotation_file_order = [name for name in os.listdir(annotation_dir) if name.endswith((".json", ".jsonl"))]
    for name in annotation_file_order:
        path = annotation_dir / name
        if path.suffix not in (".json", ".jsonl"):
            continue
        annotation_hashes[path.name] = digest(path)
        with path.open(encoding="utf-8") as stream:
            items = ([json.loads(line) for line in stream if line.strip()]
                     if path.suffix == ".jsonl" else json.load(stream))
        if not isinstance(items, list):
            raise ValueError(f"Annotation file must contain a list: {path}")
        rows.extend(items)
    source_count = len(rows)
    if not source_count:
        raise ValueError("No input annotations")
    if options.smoke_count is not None:
        rows = rows[:options.smoke_count]
    ids = [canonical(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input IDs; resolve the annotation set before running")
    expected = [{"index": i, "id": row["id"], "filename": row["img_filename"],
                 "bbox": row["bbox"], "input_sha256": hashlib.sha256(canonical(row).encode()).hexdigest()}
                for i, row in enumerate(rows)]
    by_fingerprint = {item["input_sha256"]: item for item in expected}
    # Snapshot the upstream file/sample order. Rows and per-sample inference are unchanged.
    snapshot = run_dir / f"inputs-rank-{rank:03d}"
    snapshot.mkdir()
    write_json(snapshot / "annotations.json", rows)
    replace_path_arg(upstream_args, "--json_file_dir", str(snapshot))
    paths = [script, repo / "eval_qwen3vl8b.sh", repo / "requirements.txt"]
    paths += sorted((repo / "qwen3_vl").glob("*.py"))
    paths += sorted((repo / "repro_tools").glob("*.py"))
    sources = {str(path.relative_to(repo)): digest(path) for path in paths}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    versions = {}
    for package in ("torch", "torchvision", "transformers", "flash-attn", "qwen-vl-utils", "accelerate", "Pillow", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    contract = {"schema_version": 1, "repo": str(repo), "git_commit": commit,
                "source_sha256": sources, "annotation_dir": str(annotation_dir),
                "annotation_sha256": annotation_hashes, "annotation_file_order": annotation_file_order,
                "source_count": source_count,
                "scope": "smoke" if options.smoke_count is not None else "full",
                "expected": expected, "upstream_args": original_args,
                "model_dir": model_dir, "image_dir": image_dir, "world_size": world,
                "packages": versions, "python": sys.version}
    manifest = {**contract, "rank": rank, "contract_sha256": hashlib.sha256(canonical(contract).encode()).hexdigest(),
                "started_at_unix": time.time(), "effective_argv": upstream_args}
    write_json(run_dir / f"rank-{rank:03d}.manifest.json", manifest)
    journal = Journal(run_dir / f"rank-{rank:03d}.jsonl")
    log = (run_dir / f"rank-{rank:03d}.log").open("x", encoding="utf-8")
    status = "failed"
    with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
        try:
            print(canonical({"event": "start", "rank": rank, "contract_sha256": manifest["contract_sha256"], "packages": versions}), flush=True)
            sys.path.insert(0, str(repo))
            spec = importlib.util.spec_from_file_location("mvp_sspro_qwen3vl", script)
            upstream = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = upstream
            spec.loader.exec_module(upstream)
            original_process = upstream.process_single_image

            def process_and_journal(row, *args, **kwargs):
                fingerprint = hashlib.sha256(canonical(row).encode()).hexdigest()
                identity = by_fingerprint[fingerprint]
                record = {**identity, "rank": rank, "status": "failure"}
                start = time.monotonic()
                try:
                    result = original_process(row, *args, **kwargs)
                    if result is None:
                        record["error"] = "Upstream returned None; see rank log for exception or missing image"
                    else:
                        record.update(status="success", result=result)
                    return result
                except BaseException:
                    record["error"] = traceback.format_exc()
                    raise
                finally:
                    record["elapsed_seconds"] = time.monotonic() - start
                    journal.append(record)

            upstream.process_single_image = process_and_journal
            sys.argv = [str(script), *upstream_args]
            os.chdir(run_dir)
            upstream.main()
            status = "finished"
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            journal.close()
            write_json(run_dir / f"rank-{rank:03d}.done.json", {"rank": rank, "status": status, "finished_at_unix": time.time()})
    log.close()


if __name__ == "__main__":
    main()
