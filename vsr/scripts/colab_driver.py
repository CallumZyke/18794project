"""Colab GPU lifecycle driver for VSR Phase 1 (Workstream B1 & B2).

Implements safe, Windows-compatible Colab CLI orchestration:
  - Strict anti-leakage guard (`validate_groups_no_fold2`, `filter_dev_manifest`)
    loaded dynamically from `configs/splits.json` (zero Fold 2 identifiers in source).
  - Single `.tar.gz` bundle upload + pure-ASCII stdin launcher (avoids Windows
    encoding bugs in `colab exec -f` and single-file limits of `colab upload`).
  - Detached remote worker with status sentinels & short polling `colab exec --timeout`.
  - Non-blocking Google Drive mount probe (`/content/drive/MyDrive/18794_vsr/`) +
    mandatory `colab download` sync to `projects/vsr/artifacts/`.
  - `try ... finally:` guaranteed `colab stop -s <session>` cleanup.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Iterable


VSR_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = VSR_ROOT.parent.parent

DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_ALL_MANIFEST = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
DEFAULT_ARTIFACTS_DIR = VSR_ROOT / "artifacts"

DRIVE_VSR_DIR = "/content/drive/MyDrive/18794_vsr"
REMOTE_WORK_DIR = "/content/vsr_work"
REMOTE_ARTIFACTS_DIR = "/content/vsr_artifacts"
REMOTE_LOGS_DIR = "/content/vsr_logs"

CREATE_NEW_PROCESS_GROUP = 0x00000200 if os.name == "nt" else 0


def load_splits(splits_path: Path = DEFAULT_SPLITS_PATH) -> dict[str, Any]:
    """Load frozen application-isolated split specification."""
    return json.loads(splits_path.read_text(encoding="utf-8"))


def validate_groups_no_fold2(
    groups: Iterable[str],
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> list[str]:
    """Reject any sealed holdout (Fold 2) or unknown app_group before GPU submission."""
    splits = load_splits(splits_path)
    holdout_groups = set(splits["holdout_groups"])
    dev_groups = set(splits["dev_groups"])

    validated: list[str] = []
    for grp in groups:
        g = str(grp)
        if g in holdout_groups:
            raise ValueError(
                f"Blocked sealed fold_2 / holdout group from GPU execution: {g!r}"
            )
        if g not in dev_groups:
            raise ValueError(f"Unknown app_group not in dev_groups: {g!r}")
        validated.append(g)
    return validated


def filter_dev_manifest(
    all_jsonl: Path = DEFAULT_ALL_MANIFEST,
    out_dev_jsonl: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> list[dict[str, Any]]:
    """Filter `all_candidates.jsonl` to Dev Pool ONLY (Fold 0 + Fold 1, n=1061)."""
    splits = load_splits(splits_path)
    expected_dev = int(splits["expected_counts"]["dev"])
    holdout_groups = set(splits["holdout_groups"])

    dev_records: list[dict[str, Any]] = []
    for line in all_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        fold = int(rec["fold"])
        role = str(rec["split_role"])
        grp = str(rec["app_group"])
        if fold in (0, 1) and role == "dev":
            if grp in holdout_groups:
                raise ValueError(f"Holdout group leaked into dev role: {grp}")
            dev_records.append(rec)

    validate_groups_no_fold2({r["app_group"] for r in dev_records}, splits_path=splits_path)
    if len(dev_records) != expected_dev:
        raise AssertionError(
            f"Expected {expected_dev} Dev records, got {len(dev_records)}"
        )

    if out_dev_jsonl is not None:
        out_dev_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_dev_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for rec in dev_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return dev_records


def _run_cmd(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout: int = 120,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        input=input_text,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def get_colab_status() -> str:
    """Return raw `colab status` output."""
    proc = _run_cmd(["colab", "status"], timeout=30, check=True)
    return (proc.stdout or "") + (proc.stderr or "")


def session_exists(session: str) -> bool:
    """Check whether `session` appears in `colab status`."""
    status = get_colab_status()
    if "No active sessions" in status:
        return False
    return session in status


def create_session(
    session: str,
    gpu: str = "A100",
    high_mem: bool = False,
    fallback_gpus: tuple[str, ...] = ("H100", "G4", "L4"),
    max_rounds: int = 5,
    round_wait_sec: int = 45,
) -> str:
    """Create a Colab GPU session with fallback & backoff if capacity returns 503."""
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "1"
    candidates: list[tuple[str, bool]] = [(gpu, high_mem)]
    if high_mem:
        candidates.append((gpu, False))
    for fb in fallback_gpus:
        if fb != gpu:
            candidates.append((fb, False))

    last_err = ""
    for round_idx in range(1, max_rounds + 1):
        for idx, (cand_gpu, cand_hm) in enumerate(candidates):
            if idx > 0:
                time.sleep(5)
            cmd = ["colab", "new", "-s", session, "--gpu", cand_gpu]
            if cand_hm:
                cmd.append("--high-mem")
            proc = subprocess.run(
                cmd,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=240,
                check=False,
            )
            if proc.returncode == 0:
                print(
                    f"[driver] Allocated {cand_gpu} (high_mem={cand_hm}) for {session} on round {round_idx}",
                    flush=True,
                )
                return cand_gpu
            last_err = f"{cand_gpu}(hm={cand_hm}): {(proc.stdout or '').strip()} {(proc.stderr or '').strip()}"
            print(
                f"[driver] Round {round_idx}/{max_rounds} allocation failed for {cand_gpu} (hm={cand_hm}); trying next...",
                flush=True,
            )
        if round_idx < max_rounds:
            print(f"[driver] All GPUs 503 on round {round_idx}; sleeping {round_wait_sec}s before retry...", flush=True)
            time.sleep(round_wait_sec)
    raise RuntimeError(f"Failed to allocate Colab session {session}: {last_err}")


def stop_session(session: str, retries: int = 3) -> bool:
    """Stop Colab session with retries and verify via `colab status`."""
    for attempt in range(1, retries + 1):
        try:
            proc = _run_cmd(["colab", "stop", "-s", session], timeout=60, check=False)
            out = (proc.stdout or "") + (proc.stderr or "")
            if proc.returncode == 0 or "not found" in out.lower() or "no active" in out.lower():
                break
        except Exception as exc:
            print(f"[driver] colab stop attempt {attempt} error: {exc}", flush=True)
        time.sleep(2)

    status = get_colab_status()
    clean = ("No active sessions" in status) or (session not in status)
    if not clean:
        print(f"[driver] WARNING: colab status still shows session:\n{status}", flush=True)
    return clean


class RemoteJobFailedError(RuntimeError):
    """Raised when the remote detached job explicitly reports state='failed' or non-zero returncode."""


def colab_exec_ascii(session: str, code: str, timeout: int = 120, retries: int = 3) -> str:
    """Execute pure-ASCII Python code via `colab exec` stdin and fail loudly on remote traceback."""
    wrapped = (
        "import traceback, sys\n"
        "try:\n"
        + "\n".join("    " + ln for ln in code.splitlines())
        + "\n    print('__VSR_EXEC_OK__')\n"
        "except Exception:\n"
        "    traceback.print_exc()\n"
        "    print('__VSR_EXEC_FAIL__')\n"
    )
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            proc = _run_cmd(
                ["colab", "exec", "-s", session, "--timeout", str(timeout)],
                input_text=wrapped,
                timeout=timeout + 30,
                check=True,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            if "__VSR_EXEC_FAIL__" in combined or "Traceback (most recent call last)" in combined:
                if "Connection was lost" in combined and attempt < retries:
                    time.sleep(5)
                    continue
                raise RuntimeError(f"Remote colab exec failed:\n{combined}")
            if "__VSR_EXEC_OK__" not in combined:
                raise RuntimeError(f"Remote colab exec did not emit completion marker:\n{combined}")
            return proc.stdout or ""
        except (subprocess.TimeoutExpired, RuntimeError) as exc:
            last_err = exc
            msg = str(exc)
            is_remote_code_err = "__VSR_EXEC_FAIL__" in msg and "Connection was lost" not in msg
            if is_remote_code_err or attempt >= retries:
                raise
            time.sleep(5 * attempt)
    raise RuntimeError(f"Remote colab exec failed: {last_err}")


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=15,
            check=False,
        )
    else:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def probe_drivemount(session: str, mount_path: str = "/content/drive", timeout_sec: int = 25) -> bool:
    """Non-blocking probe for Google Drive mount without hanging on interactive OAuth stdin."""
    proc = subprocess.Popen(
        ["colab", "drivemount", "-s", session, mount_path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=CREATE_NEW_PROCESS_GROUP,
    )
    deadline = time.monotonic() + float(timeout_sec)
    captured: list[str] = []
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                rem = proc.stdout.read() if proc.stdout else ""
                if rem:
                    captured.append(rem)
                break
            if time.monotonic() >= deadline:
                print(
                    f"[driver] Drive mount timed out after {timeout_sec}s; continuing with local download sync.",
                    flush=True,
                )
                _kill_process_tree(proc)
                return False
            time.sleep(1.0)
    finally:
        if proc.poll() is None:
            _kill_process_tree(proc)

    output = "".join(captured)
    low = output.lower()
    if "authorization needed" in low or "unauthorized" in low or proc.returncode != 0:
        print(f"[driver] Drive mount unavailable ({output.strip()[:200]}).", flush=True)
        return False

    try:
        colab_exec_ascii(
            session,
            "import os\n"
            f"for sub in ('', 'cache', 'artifacts', 'logs', 'checkpoints'):\n"
            f"    os.makedirs(os.path.join({DRIVE_VSR_DIR!r}, sub), exist_ok=True)\n"
            f"probe = os.path.join({DRIVE_VSR_DIR!r}, 'artifacts', '.write_probe')\n"
            "open(probe, 'w').write('ok')\n"
            "os.remove(probe)\n"
            "print('DRIVE_WRITABLE')\n",
            timeout=30,
        )
        return True
    except Exception as exc:
        print(f"[driver] Drive directory write probe failed: {exc}", flush=True)
        return False


def build_bundle_file_list(stage: str) -> list[tuple[Path, str]]:
    """Return `(local_path, archive_relpath)` pairs included in the Colab bundle."""
    items: list[tuple[Path, str]] = [
        (VSR_ROOT / "configs" / "splits.json", "projects/vsr/configs/splits.json"),
        (VSR_ROOT / "src" / "__init__.py", "projects/vsr/src/__init__.py"),
        (VSR_ROOT / "src" / "mvp_engine.py", "projects/vsr/src/mvp_engine.py"),
        (VSR_ROOT / "src" / "critic.py", "projects/vsr/src/critic.py"),
        (VSR_ROOT / "data" / "build_manifest.py", "projects/vsr/data/build_manifest.py"),
    ]
    train_critic_p = VSR_ROOT / "src" / "train_critic.py"
    if train_critic_p.is_file():
        items.append((train_critic_p, "projects/vsr/src/train_critic.py"))

    jobs_dir = VSR_ROOT / "scripts" / "colab_jobs"
    for p in sorted(jobs_dir.glob("*.py")):
        items.append((p, f"projects/vsr/scripts/colab_jobs/{p.name}"))

    mvp_dir = REPO_ROOT / "18794project" / "third_party" / "MVP"
    items.append((mvp_dir / "mvp_sspro_qwen3vl.py", "18794project/third_party/MVP/mvp_sspro_qwen3vl.py"))
    for p in sorted((mvp_dir / "qwen3_vl").glob("*.py")):
        items.append((p, f"18794project/third_party/MVP/qwen3_vl/{p.name}"))

    if stage in ("all", "b1_1"):
        base_res = REPO_ROOT / "projects" / "midterm_baseline" / "results"
        for p in sorted((base_res / "annotations").glob("*.json")):
            items.append((p, f"projects/midterm_baseline/results/annotations/{p.name}"))
        for p in sorted((base_res / "Qwen3-VL-8B-Instruct_k2_sdpa").glob("*.json")):
            items.append((p, f"projects/midterm_baseline/results/Qwen3-VL-8B-Instruct_k2_sdpa/{p.name}"))

    if stage in ("b2_1", "b2_2", "b2_all"):
        for fname in ("dev_b4_attn_grids.npz", "dev_b3_logits.jsonl"):
            p = VSR_ROOT / "artifacts" / fname
            if p.is_file():
                items.append((p, f"projects/vsr/artifacts/{fname}"))
        if stage in ("b2_2", "b2_all"):
            tc_p = VSR_ROOT / "artifacts" / "dev_type_c_candidates.jsonl"
            if tc_p.is_file():
                items.append((tc_p, "projects/vsr/artifacts/dev_type_c_candidates.jsonl"))

    return items


def upload_workspace_bundle(
    session: str,
    stage: str,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    all_manifest: Path = DEFAULT_ALL_MANIFEST,
) -> None:
    """Pack code + filtered Dev manifest into one `.tar.gz`, upload, and extract on VM."""
    items = build_bundle_file_list(stage)
    for local_p, _ in items:
        if not local_p.is_file():
            raise FileNotFoundError(f"Missing bundle source file: {local_p}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        dev_jsonl = tmp_path / "dev_candidates.jsonl"
        filter_dev_manifest(all_manifest, dev_jsonl, splits_path=splits_path)

        tar_path = tmp_path / "vsr_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for local_p, arc_p in items:
                tf.add(local_p, arcname=arc_p)
            tf.add(dev_jsonl, arcname="projects/vsr/artifacts/dev_candidates.jsonl")

        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[driver] Uploading vsr_bundle.tar.gz ({size_mb:.2f} MB)...", flush=True)
        _run_cmd(
            ["colab", "upload", "-s", session, str(tar_path), "/content/vsr_bundle.tar.gz"],
            timeout=240,
            check=True,
        )

    extract_code = (
        "import os, shutil, tarfile\n"
        f"work = {REMOTE_WORK_DIR!r}\n"
        "os.makedirs(work, exist_ok=True)\n"
        f"os.makedirs({REMOTE_ARTIFACTS_DIR!r}, exist_ok=True)\n"
        f"os.makedirs({REMOTE_LOGS_DIR!r}, exist_ok=True)\n"
        "with tarfile.open('/content/vsr_bundle.tar.gz', 'r:gz') as tf:\n"
        "    tf.extractall(work)\n"
        "print('BUNDLE_EXTRACTED')\n"
    )
    colab_exec_ascii(session, extract_code, timeout=120)


def poll_job(
    session: str,
    job_name: str,
    *,
    poll_interval: int = 30,
    job_timeout: int = 5400,
) -> dict[str, Any]:
    """Poll an already-running detached remote job until completion or failure."""
    status_path = f"{REMOTE_ARTIFACTS_DIR}/{job_name}_status.json"
    log_path = f"{REMOTE_LOGS_DIR}/{job_name}.log"
    start_ts = time.monotonic()
    poll_code = (
        "import json, os\n"
        f"sp = {status_path!r}\n"
        f"lp = {log_path!r}\n"
        "st = json.load(open(sp, 'r', encoding='utf-8')) if os.path.exists(sp) else {'state': 'starting'}\n"
        "lines = open(lp, 'r', encoding='utf-8', errors='replace').read().splitlines()[-12:] if os.path.exists(lp) else []\n"
        "print('__STATUS__' + json.dumps({'status': st, 'tail': lines}))\n"
    )

    consecutive_errs = 0
    while True:
        elapsed = time.monotonic() - start_ts
        if elapsed > float(job_timeout):
            raise TimeoutError(f"Job {job_name} exceeded timeout of {job_timeout}s")

        try:
            poll_out = colab_exec_ascii(session, poll_code, timeout=60)
            consecutive_errs = 0
            marker = "__STATUS__"
            idx = poll_out.rfind(marker)
            if idx == -1:
                raise RuntimeError(f"Missing status marker in poll output: {poll_out}")
            json_line = poll_out[idx + len(marker) :].splitlines()[0].strip()
            payload = json.loads(json_line)
            st = payload["status"]
            tail = payload.get("tail", [])
            state = st.get("state", "unknown")
            progress = st.get("progress", "")
            last_line = tail[-1] if tail else ""
            print(
                f"[poll {job_name} {int(elapsed)}s] state={state} progress={progress} | {last_line}",
                flush=True,
            )
            if state == "done":
                if int(st.get("returncode", 0)) != 0:
                    raise RemoteJobFailedError(f"Job {job_name} finished with non-zero rc: {st}")
                return st
            if state == "failed":
                tail_str = "\n".join(tail)
                raise RemoteJobFailedError(f"Job {job_name} failed: {st}\nLast log lines:\n{tail_str}")
        except RemoteJobFailedError:
            raise
        except Exception as exc:
            consecutive_errs += 1
            short_msg = str(exc).splitlines()[0][:200]
            print(f"[poll {job_name}] transient error ({consecutive_errs}/15): {short_msg}", flush=True)
            if consecutive_errs >= 15:
                raise

        time.sleep(max(5, int(poll_interval)))


def launch_and_poll_job(
    session: str,
    script_relpath: str,
    job_name: str,
    extra_args: list[str] | None = None,
    *,
    drive_mounted: bool = False,
    poll_interval: int = 30,
    job_timeout: int = 5400,
) -> dict[str, Any]:
    """Launch a detached remote Python job and poll its JSON status sentinel until completion."""
    status_path = f"{REMOTE_ARTIFACTS_DIR}/{job_name}_status.json"
    log_path = f"{REMOTE_LOGS_DIR}/{job_name}.log"
    args_list = list(extra_args or [])
    if drive_mounted:
        args_list.extend(["--drive-dir", DRIVE_VSR_DIR])

    cmd_list = [
        "python3",
        "-u",
        f"{REMOTE_WORK_DIR}/projects/vsr/{script_relpath}",
        "--status-file",
        status_path,
        *args_list,
    ]
    launch_code = (
        "import json, os, subprocess\n"
        f"status_path = {status_path!r}\n"
        f"log_path = {log_path!r}\n"
        f"cmd = {cmd_list!r}\n"
        "if os.path.exists(status_path):\n"
        "    os.remove(status_path)\n"
        "env = os.environ.copy()\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        f"env['PYTHONPATH'] = {REMOTE_WORK_DIR + '/projects/vsr'!r} + ':' + env.get('PYTHONPATH', '')\n"
        "log_f = open(log_path, 'w', encoding='utf-8')\n"
        f"proc = subprocess.Popen(cmd, cwd={REMOTE_WORK_DIR + '/projects/vsr'!r}, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(json.dumps({'launched_pid': proc.pid}))\n"
    )
    print(f"[driver] Launching {job_name} ({script_relpath})...", flush=True)
    out = colab_exec_ascii(session, launch_code, timeout=120, retries=3)
    print(f"[driver] {out.strip()}", flush=True)
    return poll_job(session, job_name, poll_interval=poll_interval, job_timeout=job_timeout)


def download_artifact(
    session: str,
    remote_path: str,
    local_path: Path,
    *,
    retries: int = 3,
) -> Path:
    """Download an artifact from Colab via `colab download` with atomic write & validation."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = local_path.with_suffix(local_path.suffix + ".part")

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if part_path.exists():
                part_path.unlink()
            _run_cmd(
                ["colab", "download", "-s", session, remote_path, str(part_path)],
                timeout=300,
                check=True,
            )
            if local_path.suffix.lower() == ".json":
                json.loads(part_path.read_text(encoding="utf-8"))
            elif local_path.suffix.lower() == ".jsonl":
                rows = [
                    json.loads(ln)
                    for ln in part_path.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                if not rows:
                    raise ValueError(f"Downloaded empty JSONL: {remote_path}")
            elif local_path.suffix.lower() == ".safetensors":
                raw = part_path.read_bytes()
                if len(raw) <= 1024:
                    raise ValueError(f"Downloaded safetensors too small ({len(raw)} bytes): {remote_path}")
                header_len = struct.unpack("<Q", raw[:8])[0]
                if header_len == 0 or header_len > len(raw) - 8:
                    raise ValueError(f"Invalid safetensors header_len={header_len}: {remote_path}")
                header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
                if not isinstance(header, dict) or not any(k != "__metadata__" for k in header):
                    raise ValueError(f"Empty safetensors tensor map: {remote_path}")
            os.replace(part_path, local_path)
            size_kb = local_path.stat().st_size / 1024.0
            print(f"[driver] Synced {remote_path} -> {local_path} ({size_kb:.1f} KB)", flush=True)
            return local_path
        except Exception as exc:
            last_err = exc
            print(f"[driver] download retry {attempt}/{retries} for {remote_path}: {exc}", flush=True)
            time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {remote_path}: {last_err}")


def sync_stage_artifacts(session: str, stage: str, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
    """Download all completed M4 stage artifacts into `projects/vsr/artifacts/`."""
    downloads: list[tuple[str, Path]] = []
    if stage in ("all", "b1_1"):
        downloads.append((f"{REMOTE_ARTIFACTS_DIR}/colab_image_audit.json", artifacts_dir / "colab_image_audit.json"))
    if stage in ("all", "b1_2"):
        downloads.extend(
            [
                (f"{REMOTE_ARTIFACTS_DIR}/colab_env_and_throughput.json", artifacts_dir / "colab_env_and_throughput.json"),
                (f"{REMOTE_ARTIFACTS_DIR}/mvp_merged_equivalence.json", artifacts_dir / "mvp_merged_equivalence.json"),
            ]
        )
    if stage in ("all", "b1_3"):
        downloads.extend(
            [
                (f"{REMOTE_ARTIFACTS_DIR}/dev_b3_logits.jsonl", artifacts_dir / "dev_b3_logits.jsonl"),
                (f"{REMOTE_ARTIFACTS_DIR}/dev_b4_confidence.jsonl", artifacts_dir / "dev_b4_confidence.jsonl"),
                (f"{REMOTE_ARTIFACTS_DIR}/dev_b4_attn_grids.npz", artifacts_dir / "dev_b4_attn_grids.npz"),
            ]
        )
    if stage in ("b2_1", "b2_all"):
        downloads.extend(
            [
                (f"{REMOTE_ARTIFACTS_DIR}/gate2_recovery_dev.json", artifacts_dir / "gate2_recovery_dev.json"),
                (f"{REMOTE_ARTIFACTS_DIR}/dev_type_c_candidates.jsonl", artifacts_dir / "dev_type_c_candidates.jsonl"),
            ]
        )
    if stage in ("b2_2", "b2_all"):
        downloads.extend(
            [
                (f"{REMOTE_ARTIFACTS_DIR}/seed42_lora_dev_logits.jsonl", artifacts_dir / "seed42_lora_dev_logits.jsonl"),
                (
                    f"{REMOTE_ARTIFACTS_DIR}/seed42_fold1_calibration_and_ablations.json",
                    artifacts_dir / "seed42_fold1_calibration_and_ablations.json",
                ),
            ]
        )
        list_code = (
            "import json, pathlib\n"
            f"art = pathlib.Path({REMOTE_ARTIFACTS_DIR!r})\n"
            "rels = []\n"
            "for pat in ('dev_variant_logits_*.jsonl', 'dev_variant_summary_*.json'):\n"
            "    for p in sorted(art.glob(pat)):\n"
            "        rels.append(p.relative_to(art).as_posix())\n"
            "ckpt_root = art / 'checkpoints'\n"
            "if ckpt_root.is_dir():\n"
            "    for d in sorted(ckpt_root.iterdir()):\n"
            "        if d.is_dir():\n"
            "            for fname in ('adapter_config.json', 'adapter_model.safetensors', 'train_meta.json'):\n"
            "                fp = d / fname\n"
            "                if fp.is_file():\n"
            "                    rels.append(fp.relative_to(art).as_posix())\n"
            "print('__RELS__' + json.dumps(rels))\n"
        )
        out = colab_exec_ascii(session, list_code, timeout=60)
        marker = "__RELS__"
        idx = out.rfind(marker)
        if idx != -1:
            rels = json.loads(out[idx + len(marker) :].splitlines()[0].strip())
            for rel in rels:
                downloads.append((f"{REMOTE_ARTIFACTS_DIR}/{rel}", artifacts_dir / rel))

    for remote_p, local_p in downloads:
        download_artifact(session, remote_p, local_p)
        if local_p.name == "dev_b4_confidence.jsonl":
            alias_p = artifacts_dir / "b4_dev_confidence_cache.jsonl"
            shutil.copy2(local_p, alias_p)
            print(f"[driver] Mirrored {local_p.name} -> {alias_p.name}", flush=True)


def run_driver(args: argparse.Namespace) -> None:
    """Execute requested Colab M4 stage(s) with guaranteed `finally:` cleanup."""
    dev_records = filter_dev_manifest(
        all_jsonl=DEFAULT_ALL_MANIFEST,
        out_dev_jsonl=None,
        splits_path=DEFAULT_SPLITS_PATH,
    )
    dev_groups = sorted({r["app_group"] for r in dev_records})
    validate_groups_no_fold2(dev_groups, splits_path=DEFAULT_SPLITS_PATH)

    if args.dry_run:
        items = build_bundle_file_list(args.stage)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "stage": args.stage,
                    "session": args.session,
                    "gpu": args.gpu,
                    "dev_records": len(dev_records),
                    "dev_groups": len(dev_groups),
                    "drive_dir": DRIVE_VSR_DIR,
                    "bundle_files": len(items),
                },
                indent=2,
            )
        )
        return

    created_here = False
    if args.reuse_session and session_exists(args.session):
        print(f"[driver] Reusing active Colab session: {args.session}", flush=True)
    else:
        if session_exists(args.session):
            print(f"[driver] Stopping pre-existing session {args.session} first...", flush=True)
            stop_session(args.session)
        print(f"[driver] Creating Colab session {args.session} (--gpu {args.gpu})...", flush=True)
        create_session(args.session, gpu=args.gpu, high_mem=args.high_mem)
        created_here = True

    try:
        if args.poll_only:
            if args.stage not in ("b1_1", "b1_2", "b1_3", "b2_1", "b2_2"):
                raise ValueError("--poll-only requires --stage in {b1_1, b1_2, b1_3, b2_1, b2_2}")
            poll_job(
                args.session,
                args.stage,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, args.stage)
            return

        drive_mounted = False
        if not args.skip_drivemount:
            drive_mounted = probe_drivemount(args.session, mount_path="/content/drive", timeout_sec=25)
        print(f"[driver] Drive mounted: {drive_mounted}", flush=True)

        upload_workspace_bundle(args.session, args.stage)
        if args.stage == "setup_only":
            return

        if args.stage in ("all", "b1_1"):
            launch_and_poll_job(
                args.session,
                "scripts/colab_jobs/b1_1_fetch_and_audit.py",
                "b1_1",
                drive_mounted=drive_mounted,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, "b1_1")

        if args.stage in ("all", "b1_2"):
            launch_and_poll_job(
                args.session,
                "scripts/colab_jobs/b1_2_env_throughput_equiv.py",
                "b1_2",
                extra_args=["--n-samples", str(args.equiv_samples)],
                drive_mounted=drive_mounted,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, "b1_2")

        if args.stage in ("all", "b1_3"):
            b3_args = ["--b3-batch-crop500", str(args.b3_batch_crop500), "--b3-batch-full", str(args.b3_batch_full)]
            if args.skip_native_full:
                b3_args.append("--skip-native-full")
            launch_and_poll_job(
                args.session,
                "scripts/colab_jobs/b1_3_dev_b3_b4_cache.py",
                "b1_3",
                extra_args=b3_args,
                drive_mounted=drive_mounted,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, "b1_3")

        if args.stage in ("b2_1", "b2_all"):
            b2_1_args = ["--control-n", str(args.control_n)]
            if args.skip_low_conf_non_tc:
                b2_1_args.append("--skip-low-conf-non-tc")
            launch_and_poll_job(
                args.session,
                "scripts/colab_jobs/b2_1_gate2_recovery.py",
                "b2_1",
                extra_args=b2_1_args,
                drive_mounted=drive_mounted,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, "b2_1")

        if args.stage in ("b2_2", "b2_all"):
            b2_2_args = [
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--grad-accum",
                str(args.grad_accum),
                "--lr",
                str(args.lr),
                "--seed",
                str(args.seed),
            ]
            if args.include_qwen3_2b:
                b2_2_args.append("--include-qwen3-2b")
            launch_and_poll_job(
                args.session,
                "scripts/colab_jobs/b2_2_train_lora_eval.py",
                "b2_2",
                extra_args=b2_2_args,
                drive_mounted=drive_mounted,
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_stage_artifacts(args.session, "b2_2")
    finally:
        if not args.keep_session:
            print(f"[driver] Cleaning up Colab session {args.session} via colab stop...", flush=True)
            stopped = stop_session(args.session)
            if not stopped and created_here:
                print("[driver] WARNING: verify `colab status` manually!", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VSR Colab GPU driver (Workstream B1 & B2)")
    parser.add_argument(
        "--stage",
        choices=("all", "b1_1", "b1_2", "b1_3", "b2_1", "b2_2", "b2_all", "setup_only"),
        default="all",
    )
    parser.add_argument("--session", default="vsr_m4")
    parser.add_argument("--gpu", default="A100", choices=("A100", "H100", "L4", "T4"))
    parser.add_argument("--high-mem", action="store_true")
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--reuse-session", action="store_true")
    parser.add_argument("--skip-drivemount", action="store_true")
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--job-timeout", type=int, default=7200)
    parser.add_argument("--equiv-samples", type=int, default=36)
    parser.add_argument("--b3-batch-crop500", type=int, default=8)
    parser.add_argument("--b3-batch-full", type=int, default=4)
    parser.add_argument("--skip-native-full", action="store_true")
    parser.add_argument("--control-n", type=int, default=60)
    parser.add_argument("--skip-low-conf-non-tc", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-qwen3-2b", action="store_true")
    parser.add_argument("--poll-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_driver(args)


if __name__ == "__main__":
    main()
