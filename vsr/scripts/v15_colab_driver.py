"""Colab GPU Lifecycle Driver for VSR 1.5 Real GPU Suite (G1 + G2 + G3).

Orchestrates `vsr_v15_gpu` session on Google Colab:
  - Strict Dev-only manifest filtering (`filter_dev_manifest` + `validate_groups_no_fold2`).
  - Requests `--gpu L4` first (`fallback_gpus=("A100", "H100")`, `max_rounds=3`, `round_wait_sec=20`).
  - Uploads single `.tar.gz` bundle containing `demo/app.py`, `src/*.py`, `configs/splits.json`,
    filtered `dev_candidates.jsonl`, `seed42` LoRA checkpoint, and `18794project/third_party/MVP/*`.
  - Runs `scripts/colab_jobs/v15_gpu_suite.py` and syncs `v15_gpu_summary.json`,
    `v15_stage_profiling.json`, and `v15_zoom_ablation.jsonl` to `artifacts/v15_colab/`.
  - Mandatory `try ... finally: stop_session("vsr_v15_gpu")` cleanup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from scripts.colab_driver import (
    DEFAULT_ALL_MANIFEST,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_SPLITS_PATH,
    REMOTE_ARTIFACTS_DIR,
    REMOTE_LOGS_DIR,
    REMOTE_WORK_DIR,
    REPO_ROOT,
    _run_cmd,
    colab_exec_ascii,
    create_session,
    download_artifact,
    filter_dev_manifest,
    get_colab_status,
    launch_and_poll_job,
    poll_job,
    probe_drivemount,
    session_exists,
    stop_session,
    validate_groups_no_fold2,
)

SESSION_NAME = "vsr_v15_gpu"
MVP_ROOT = REPO_ROOT / "18794project" / "third_party" / "MVP"
REMOTE_V15_ARTIFACTS = f"{REMOTE_ARTIFACTS_DIR}/v15_colab"
LOCAL_V15_ARTIFACTS = DEFAULT_ARTIFACTS_DIR / "v15_colab"


def build_v15_bundle() -> list[tuple[Path, str]]:
    """Return `(local_path, archive_relpath)` pairs for the VSR 1.5 GPU bundle."""
    items: list[tuple[Path, str]] = [
        (VSR_ROOT / "configs" / "splits.json", "projects/vsr/configs/splits.json"),
        (VSR_ROOT / "demo" / "app.py", "projects/vsr/demo/app.py"),
        (VSR_ROOT / "scripts" / "colab_jobs" / "v15_gpu_suite.py", "projects/vsr/scripts/colab_jobs/v15_gpu_suite.py"),
    ]
    demo_init = VSR_ROOT / "demo" / "__init__.py"
    if demo_init.is_file():
        items.append((demo_init, "projects/vsr/demo/__init__.py"))
    jobs_init = VSR_ROOT / "scripts" / "colab_jobs" / "__init__.py"
    if jobs_init.is_file():
        items.append((jobs_init, "projects/vsr/scripts/colab_jobs/__init__.py"))

    for src_p in sorted((VSR_ROOT / "src").glob("*.py")):
        items.append((src_p, f"projects/vsr/src/{src_p.name}"))

    seed42_logits = DEFAULT_ARTIFACTS_DIR / "seed42_lora_dev_logits.jsonl"
    if seed42_logits.is_file():
        items.append((seed42_logits, "projects/vsr/artifacts/seed42_lora_dev_logits.jsonl"))

    seed42_dir = DEFAULT_ARTIFACTS_DIR / "checkpoints" / "gui_actor_native_crop500_seed42"
    for fname in ("adapter_config.json", "adapter_model.safetensors", "train_meta.json"):
        fp = seed42_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Required seed42 LoRA file missing: {fp}")
        items.append((fp, f"projects/vsr/artifacts/checkpoints/gui_actor_native_crop500_seed42/{fname}"))

    items.append((MVP_ROOT / "mvp_sspro_qwen3vl.py", "18794project/third_party/MVP/mvp_sspro_qwen3vl.py"))
    for mvp_p in sorted((MVP_ROOT / "qwen3_vl").glob("*.py")):
        items.append((mvp_p, f"18794project/third_party/MVP/qwen3_vl/{mvp_p.name}"))

    for local_p, _ in items:
        if not local_p.is_file():
            raise FileNotFoundError(f"Missing VSR 1.5 bundle file: {local_p}")
    return items


def upload_v15_bundle(session: str) -> None:
    """Pack filtered Dev manifest + code + seed42 LoRA into one `.tar.gz` and extract on Colab."""
    items = build_v15_bundle()
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        dev_jsonl = tmp_dir / "dev_candidates.jsonl"
        dev_records = filter_dev_manifest(DEFAULT_ALL_MANIFEST, dev_jsonl, splits_path=DEFAULT_SPLITS_PATH)
        validate_groups_no_fold2({r["app_group"] for r in dev_records}, splits_path=DEFAULT_SPLITS_PATH)

        tar_path = tmp_dir / "vsr_v15_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for local_p, arcname in items:
                tf.add(local_p, arcname=arcname)
            tf.add(dev_jsonl, arcname="projects/vsr/artifacts/dev_candidates.jsonl")

        size_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[v15_driver:{session}] Uploading {len(items) + 1} files as single bundle ({size_mb:.2f} MB)...",
            flush=True,
        )
        for attempt in range(1, 4):
            proc = _run_cmd(
                ["colab", "upload", "-s", session, str(tar_path), "/content/vsr_v15_bundle.tar.gz"],
                timeout=300,
                check=False,
            )
            if proc.returncode == 0:
                break
            print(f"[v15_driver:{session}] bundle upload retry {attempt}/3", flush=True)
            time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"Failed uploading bundle to {session}")

    extract_code = (
        "import os, tarfile\n"
        f"for d in ({REMOTE_WORK_DIR!r}, {REMOTE_ARTIFACTS_DIR!r}, {REMOTE_LOGS_DIR!r}, {REMOTE_V15_ARTIFACTS!r}):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        f"with tarfile.open('/content/vsr_v15_bundle.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall({REMOTE_WORK_DIR!r})\n"
        "print('V15_BUNDLE_EXTRACTED_OK')\n"
    )
    out = colab_exec_ascii(session, extract_code, timeout=120, retries=3)
    if "V15_BUNDLE_EXTRACTED_OK" not in out:
        raise RuntimeError(f"Bundle extraction failed on {session}: {out[:300]}")
    print(f"[v15_driver:{session}] Bundle uploaded and extracted cleanly.", flush=True)


def allocate_v15_gpu_session(session: str, preferred_gpu: str = "L4", initial_cooldown_sec: int = 0) -> str:
    """Same-UUID-reconciling Colab GPU allocator prioritizing L4."""
    import os
    import subprocess

    if initial_cooldown_sec > 0:
        print(f"[v15_driver] Cooling down {initial_cooldown_sec}s so Colab /tun/m/assign window resets...", flush=True)
        time.sleep(initial_cooldown_sec)

    env = os.environ.copy()
    # Keep COLAB_CLI_ASSIGN_RETRIES=2 so colab-cli reconciles the SAME notebook_hash via _get_assignment!
    env["COLAB_CLI_ASSIGN_RETRIES"] = "2"
    env["COLAB_CLI_RETRY_BACKOFF"] = "10"

    shape_schedule: list[tuple[str, bool]] = [
        (preferred_gpu, False),
        ("L4", False),
        ("A100", False),
        ("A100", True),
        ("G4", False),
        ("H100", False),
        ("H100", True),
    ]
    # Deduplicate consecutive identical pairs if preferred_gpu == "L4"
    dedup_schedule: list[tuple[str, bool]] = []
    for item in shape_schedule:
        if not dedup_schedule or dedup_schedule[-1] != item:
            dedup_schedule.append(item)

    last_err = ""
    for round_idx in range(1, 9):
        for idx, (cand_gpu, cand_hm) in enumerate(dedup_schedule):
            if idx > 0:
                time.sleep(15)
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
                timeout=300,
                check=False,
            )
            if proc.returncode == 0:
                label = f"{cand_gpu}{'_highmem' if cand_hm else ''}"
                print(f"[v15_driver] Allocated {label} for {session} on round {round_idx}!", flush=True)
                return label
            combined_lines = [ln.strip() for ln in ((proc.stdout or "") + "\n" + (proc.stderr or "")).splitlines() if ln.strip()]
            tail_reason = " | ".join(combined_lines[-3:]) if combined_lines else f"rc={proc.returncode}"
            last_err = f"{cand_gpu}(hm={cand_hm}): {tail_reason}"
            print(
                f"[v15_driver] Round {round_idx}/8: {cand_gpu} (hm={cand_hm}) unavailable ({tail_reason[-140:]}); sleeping 15s...",
                flush=True,
            )
        if round_idx < 8:
            print(f"[v15_driver] Round {round_idx}/8 complete; sleeping 45s before next round...", flush=True)
            time.sleep(45)
    raise RuntimeError(f"Failed to allocate Colab session {session}: {last_err}")


def sync_v15_artifacts(session: str) -> list[Path]:
    """Download all 3 VSR 1.5 Colab artifacts into `artifacts/v15_colab/`."""
    LOCAL_V15_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    synced: list[Path] = []
    for fname in ("v15_gpu_summary.json", "v15_stage_profiling.json", "v15_zoom_ablation.jsonl"):
        lp = download_artifact(
            session,
            f"{REMOTE_V15_ARTIFACTS}/{fname}",
            LOCAL_V15_ARTIFACTS / fname,
        )
        synced.append(lp)
    return synced


def main() -> None:
    parser = argparse.ArgumentParser(description="VSR 1.5 Real Colab GPU Suite Driver")
    parser.add_argument("--session", default=SESSION_NAME)
    parser.add_argument("--gpu", default="L4", choices=("L4", "A100", "H100"))
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--job-timeout", type=int, default=5400)
    parser.add_argument("--initial-cooldown-sec", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--poll-only", action="store_true")
    args = parser.parse_args()

    dev_records = filter_dev_manifest(DEFAULT_ALL_MANIFEST, None, splits_path=DEFAULT_SPLITS_PATH)
    dev_groups = sorted({str(r["app_group"]) for r in dev_records})
    validate_groups_no_fold2(dev_groups, splits_path=DEFAULT_SPLITS_PATH)

    if args.dry_run:
        items = build_v15_bundle()
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "session": args.session,
                    "preferred_gpu": args.gpu,
                    "fallback_gpus": ["A100", "H100"],
                    "dev_records": len(dev_records),
                    "dev_groups": len(dev_groups),
                    "bundle_files": len(items) + 1,
                    "target_artifacts_dir": str(LOCAL_V15_ARTIFACTS),
                },
                indent=2,
            )
        )
        return

    session = str(args.session)
    try:
        if args.poll_only:
            if not session_exists(session):
                raise RuntimeError(f"Session {session} is not active for --poll-only")
            poll_job(
                session,
                "v15_gpu_suite",
                poll_interval=args.poll_interval,
                job_timeout=args.job_timeout,
            )
            sync_v15_artifacts(session)
            return

        if session_exists(session):
            print(f"[v15_driver] Stopping pre-existing session {session} first...", flush=True)
            stop_session(session)

        print(f"[v15_driver] Requesting Colab GPU session {session} (--gpu {args.gpu} first)...", flush=True)
        allocated_gpu = allocate_v15_gpu_session(
            session,
            preferred_gpu=args.gpu,
            initial_cooldown_sec=int(args.initial_cooldown_sec),
        )
        print(f"[v15_driver] Session {session} active on GPU tier: {allocated_gpu}", flush=True)

        drive_mounted = probe_drivemount(session, mount_path="/content/drive", timeout_sec=25)
        print(f"[v15_driver] Drive mounted: {drive_mounted}", flush=True)

        upload_v15_bundle(session)
        launch_and_poll_job(
            session,
            "scripts/colab_jobs/v15_gpu_suite.py",
            "v15_gpu_suite",
            drive_mounted=drive_mounted,
            poll_interval=args.poll_interval,
            job_timeout=args.job_timeout,
        )
        synced_paths = sync_v15_artifacts(session)
        print(
            f"[v15_driver] Synced {len(synced_paths)} artifacts cleanly to {LOCAL_V15_ARTIFACTS}",
            flush=True,
        )
    finally:
        print(f"[v15_driver] Mandatory cleanup: stopping session {session}...", flush=True)
        clean = stop_session(session)
        status_txt = get_colab_status()
        print(f"[v15_driver] Post-stop colab status (clean={clean}):\n{status_txt.strip()}", flush=True)


if __name__ == "__main__":
    main()
