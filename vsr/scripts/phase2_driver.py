"""Phase 2 Colab Orchestration Driver: Parallel Dual-L4 (with Automatic Single-L4 Fallback).

Runs:
  - Job 1 (`p2_1`): Train seeds 1024 & 2026 on Fold 0, Fold 1 calibration, single-shot Fold 2 2B scoring (B3 + 3 seeds).
  - Job 2 (`p2_2`): Fold 2 B4 8B confidence cache (520 samples) + same-hardware 3x30 repeated latency benchmark.

Attempts 2 concurrent L4 sessions to cut wall-clock from ~2.2h down to ~1h.
If Colab limits concurrent GPU assignments, seamlessly runs Job 2 sequentially on the first session.
Guarantees `colab stop` cleanup in `finally:` for every session created.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tarfile
import tempfile
import time

VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from scripts.colab_driver import (
    DEFAULT_ARTIFACTS_DIR,
    REMOTE_ARTIFACTS_DIR,
    REMOTE_LOGS_DIR,
    REMOTE_WORK_DIR,
    REPO_ROOT,
    colab_exec_ascii,
    create_session,
    download_artifact,
    launch_and_poll_job,
    poll_job,
    probe_drivemount,
    session_exists,
    stop_session,
    _run_cmd,
)

MVP_ROOT = REPO_ROOT / "18794project" / "third_party" / "MVP"
REMOTE_P2_ARTIFACTS = f"{REMOTE_ARTIFACTS_DIR}/phase2_holdout"
LOCAL_P2_ARTIFACTS = DEFAULT_ARTIFACTS_DIR / "phase2_holdout"


def build_phase2_bundle() -> list[tuple[Path, str]]:
    """Bundle code + all_candidates.jsonl + dev_b3_logits.jsonl + seed42 checkpoint."""
    items: list[tuple[Path, str]] = []
    vsr_files = [
        "configs/splits.json",
        "artifacts/all_candidates.jsonl",
        "artifacts/dev_b3_logits.jsonl",
        "artifacts/dev_variant_summary_gui_actor_native_crop500.json",
        "src/__init__.py",
        "src/mvp_engine.py",
        "src/critic.py",
        "src/train_critic.py",
        "scripts/colab_jobs/__init__.py",
        "scripts/colab_jobs/p2_1_seeds_and_2b_holdout.py",
        "scripts/colab_jobs/p2_2_fold2_b4_and_latency.py",
    ]
    for rel in vsr_files:
        p = VSR_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required Phase 2 bundle file missing: {p}")
        items.append((p, f"projects/vsr/{rel}"))

    seed42_dir = DEFAULT_ARTIFACTS_DIR / "checkpoints" / "gui_actor_native_crop500_seed42"
    for fname in ("adapter_config.json", "adapter_model.safetensors", "train_meta.json"):
        fp = seed42_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Required seed42 checkpoint missing: {fp}")
        items.append((fp, f"projects/vsr/artifacts/checkpoints/gui_actor_native_crop500_seed42/{fname}"))

    for rel in (
        "mvp_sspro_qwen3vl.py",
        "qwen3_vl/__init__.py",
        "qwen3_vl/configuration_qwen3_vl.py",
        "qwen3_vl/modeling_qwen3_vl.py",
        "qwen3_vl/processing_qwen3_vl.py",
        "qwen3_vl/video_processing_qwen3_vl.py",
    ):
        p = MVP_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Required MVP file missing: {p}")
        items.append((p, f"18794project/third_party/MVP/{rel}"))
    return items


def upload_phase2_bundle(session: str) -> None:
    items = build_phase2_bundle()
    with tempfile.TemporaryDirectory() as tmpd:
        tar_path = Path(tmpd) / "p2_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            for local_p, arcname in items:
                tf.add(local_p, arcname=arcname)
        size_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[p2_driver:{session}] Uploading {len(items)} files as single bundle ({size_mb:.1f} MB)...", flush=True)
        for attempt in range(1, 4):
            proc = _run_cmd(["colab", "upload", "-s", session, str(tar_path), "/content/p2_bundle.tar.gz"], timeout=300)
            if proc.returncode == 0:
                break
            print(f"[p2_driver:{session}] bundle upload retry {attempt}/3", flush=True)
            time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"Failed uploading bundle to {session}")

    extract_code = (
        "import os, tarfile\n"
        f"for d in ({REMOTE_WORK_DIR!r}, {REMOTE_ARTIFACTS_DIR!r}, {REMOTE_LOGS_DIR!r}, {REMOTE_P2_ARTIFACTS!r}):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        f"with tarfile.open('/content/p2_bundle.tar.gz', 'r:gz') as tf:\n"
        f"    tf.extractall({REMOTE_WORK_DIR!r})\n"
        "print('BUNDLE_EXTRACTED_OK')\n"
    )
    out = colab_exec_ascii(session, extract_code, timeout=120, retries=3)
    if "BUNDLE_EXTRACTED_OK" not in out:
        raise RuntimeError(f"Bundle extraction failed on {session}: {out[:300]}")
    print(f"[p2_driver:{session}] Bundle uploaded and extracted cleanly.", flush=True)


def sync_p2_1_artifacts(session: str) -> None:
    LOCAL_P2_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    files = [
        "fold1_calibration_3seed.json",
        "fold1_lora_seed1024_logits.jsonl",
        "fold1_lora_seed2026_logits.jsonl",
        "holdout_b3_logits.jsonl",
        "holdout_lora_seed42_logits.jsonl",
        "holdout_lora_seed1024_logits.jsonl",
        "holdout_lora_seed2026_logits.jsonl",
    ]
    for fname in files:
        download_artifact(session, f"{REMOTE_P2_ARTIFACTS}/{fname}", LOCAL_P2_ARTIFACTS / fname)

    for seed in (1024, 2026):
        rel_dir = f"checkpoints/gui_actor_native_crop500_seed{seed}"
        for fname in ("adapter_config.json", "adapter_model.safetensors", "train_meta.json"):
            download_artifact(
                session,
                f"{REMOTE_P2_ARTIFACTS}/{rel_dir}/{fname}",
                LOCAL_P2_ARTIFACTS / rel_dir / fname,
            )


def sync_p2_2_artifacts(session: str) -> None:
    LOCAL_P2_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for fname in ("holdout_b4_confidence.jsonl", "holdout_latency_3x30.json"):
        download_artifact(session, f"{REMOTE_P2_ARTIFACTS}/{fname}", LOCAL_P2_ARTIFACTS / fname)


def run_job1(session: str, drive_mounted: bool, poll_interval: int, job_timeout: int) -> None:
    launch_and_poll_job(
        session,
        "scripts/colab_jobs/p2_1_seeds_and_2b_holdout.py",
        "p2_1",
        extra_args=["--eval-batch-size", "16"],
        drive_mounted=drive_mounted,
        poll_interval=poll_interval,
        job_timeout=job_timeout,
    )
    sync_p2_1_artifacts(session)


def run_job2(session: str, drive_mounted: bool, poll_interval: int, job_timeout: int) -> None:
    launch_and_poll_job(
        session,
        "scripts/colab_jobs/p2_2_fold2_b4_and_latency.py",
        "p2_2",
        drive_mounted=drive_mounted,
        poll_interval=poll_interval,
        job_timeout=job_timeout,
    )
    sync_p2_2_artifacts(session)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Colab Dual-L4 Driver")
    parser.add_argument("--gpu", default="L4", choices=("L4", "A100", "H100"))
    parser.add_argument("--no-parallel", action="store_true", help="Force single-session sequential mode")
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--job-timeout", type=int, default=10800)
    parser.add_argument("--resume-p2-2", action="store_true", help="Attach to already-running p2_2 on vsr_p2_2b, sync artifacts, and stop")
    args = parser.parse_args()

    s1 = "vsr_p2_2b"
    s2 = "vsr_p2_8b"
    created: list[str] = []

    try:
        if args.resume_p2_2:
            if not session_exists(s1):
                raise RuntimeError(f"Cannot resume p2_2: session {s1} is not active")
            created.append(s1)
            print(f"[p2_driver] Resuming poll for already-running p2_2 on {s1}...", flush=True)
            poll_job(s1, "p2_2", poll_interval=args.poll_interval, job_timeout=args.job_timeout)
            sync_p2_2_artifacts(s1)
            print("[p2_driver] RESUMED p2_2 COMPLETE AND SYNCED LOCALLY!", flush=True)
            return

        if session_exists(s1):
            stop_session(s1)
        print(f"[p2_driver] Creating Session 1 ({s1}, --gpu {args.gpu})...", flush=True)
        create_session(s1, gpu=args.gpu, fallback_gpus=("L4",), max_rounds=3, round_wait_sec=20)
        created.append(s1)

        parallel_ok = False
        if not args.no_parallel:
            if session_exists(s2):
                stop_session(s2)
            print(f"[p2_driver] Attempting parallel Session 2 ({s2}, --gpu {args.gpu})...", flush=True)
            try:
                create_session(s2, gpu=args.gpu, fallback_gpus=("L4",), max_rounds=1, round_wait_sec=5)
                created.append(s2)
                parallel_ok = True
                print("[p2_driver] SUCCESS: Dual-L4 parallel mode active! (~1 hour ETA)", flush=True)
            except Exception as exc:
                print(f"[p2_driver] Second GPU session unavailable ({exc}); falling back to sequential single-L4 (~2 hours ETA).", flush=True)

        if parallel_ok:
            def _worker1() -> None:
                try:
                    dm1 = probe_drivemount(s1, mount_path="/content/drive", timeout_sec=25)
                    print(f"[p2_driver:{s1}] Drive mounted: {dm1}", flush=True)
                    upload_phase2_bundle(s1)
                    run_job1(s1, dm1, args.poll_interval, args.job_timeout)
                finally:
                    print(f"[p2_driver:{s1}] Stopping session {s1}...", flush=True)
                    stop_session(s1)

            def _worker2() -> None:
                try:
                    dm2 = probe_drivemount(s2, mount_path="/content/drive", timeout_sec=25)
                    print(f"[p2_driver:{s2}] Drive mounted: {dm2}", flush=True)
                    upload_phase2_bundle(s2)
                    run_job2(s2, dm2, args.poll_interval, args.job_timeout)
                finally:
                    print(f"[p2_driver:{s2}] Stopping session {s2}...", flush=True)
                    stop_session(s2)

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_worker1)
                f2 = pool.submit(_worker2)
                err1 = None
                err2 = None
                try:
                    f1.result()
                except Exception as exc:
                    err1 = exc
                    print(f"[p2_driver] Job 1 failed: {exc}", flush=True)
                try:
                    f2.result()
                except Exception as exc:
                    err2 = exc
                    print(f"[p2_driver] Job 2 failed: {exc}", flush=True)
                if err1 or err2:
                    raise RuntimeError(f"Parallel Phase 2 errors: job1={err1!r}, job2={err2!r}")
        else:
            dm1 = probe_drivemount(s1, mount_path="/content/drive", timeout_sec=25)
            print(f"[p2_driver:{s1}] Drive mounted: {dm1}", flush=True)
            upload_phase2_bundle(s1)
            run_job1(s1, dm1, args.poll_interval, args.job_timeout)
            run_job2(s1, dm1, args.poll_interval, args.job_timeout)

        print("[p2_driver] ALL PHASE 2 GPU JOBS COMPLETE AND SYNCED LOCALLY!", flush=True)
    finally:
        for s in created:
            if session_exists(s):
                print(f"[p2_driver] Final cleanup stopping {s}...", flush=True)
                stop_session(s)


if __name__ == "__main__":
    main()
