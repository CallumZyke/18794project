"""Colab B1.1: Fetch ScreenSpot-Pro (1,581 images) with 429 backoff and verify completeness."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


WORK_VSR = Path("/content/vsr_work/projects/vsr")
WORK_BASE_RES = Path("/content/vsr_work/projects/midterm_baseline/results")
DATA_DIR = Path("/content/data/screenspot-pro")
ARTIFACTS_DIR = Path("/content/vsr_artifacts")
BASE_IMAGE_URL = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"


def write_status(status_file: Path, state: str, progress: str = "", returncode: int | None = None, error: str = "") -> None:
    status_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": state,
        "progress": progress,
        "returncode": returncode,
        "error": error,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    tmp = status_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, status_file)


def ensure_packages() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "pillow"],
        check=True,
    )


def restore_from_drive_cache(drive_dir: Path | None) -> bool:
    if not drive_dir:
        return False
    cache_images = drive_dir / "cache" / "screenspot-pro" / "images"
    cache_anns = drive_dir / "cache" / "screenspot-pro" / "annotations"
    if cache_images.is_dir() and any(cache_images.rglob("*.png")):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dst_img = DATA_DIR / "images"
        dst_ann = DATA_DIR / "annotations"
        if not dst_img.exists():
            os.symlink(str(cache_images), str(dst_img))
        if cache_anns.is_dir() and not dst_ann.exists():
            os.symlink(str(cache_anns), str(dst_ann))
        print(f"[b1_1] Linked Drive ScreenSpot-Pro cache: {cache_images}", flush=True)
        return True
    return False


def download_dataset_with_backoff() -> None:
    from huggingface_hub import snapshot_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wait = 30
    for attempt in range(1, 7):
        try:
            snapshot_download(
                "likaixin/ScreenSpot-Pro",
                repo_type="dataset",
                allow_patterns=["images/*.png", "images/*/*.png", "annotations/*.json"],
                local_dir=str(DATA_DIR),
                max_workers=2,
            )
            return
        except Exception as exc:
            print(f"[b1_1] snapshot_download attempt {attempt} warning: {exc}", flush=True)
            if attempt == 6:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 300)


def collect_expected_images() -> list[tuple[str, list[int]]]:
    ann_files = sorted(glob.glob(str(WORK_BASE_RES / "annotations" / "*.json")))
    if len(ann_files) != 26:
        ann_files = sorted(glob.glob(str(DATA_DIR / "annotations" / "*.json")))
    if len(ann_files) != 26:
        raise RuntimeError(f"Expected 26 annotation JSONs, found {len(ann_files)}")

    expected: list[tuple[str, list[int]]] = []
    for p in ann_files:
        for item in json.loads(Path(p).read_text(encoding="utf-8")):
            expected.append((str(item["img_filename"]), [int(item["img_size"][0]), int(item["img_size"][1])]))
    if len(expected) != 1581:
        raise AssertionError(f"Expected 1581 annotation records, got {len(expected)}")
    return expected


def fetch_missing_images_direct(expected: list[tuple[str, list[int]]]) -> None:
    images_root = DATA_DIR / "images"
    missing = sorted({name for name, _ in expected if not (images_root / name).is_file()})
    print(f"[b1_1] Missing images after snapshot_download: {len(missing)}", flush=True)
    if not missing:
        return

    done = 0
    wait = 5
    for name in missing:
        target = images_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        url = BASE_IMAGE_URL + urllib.parse.quote(name, safe="/")
        while True:
            try:
                urllib.request.urlretrieve(url, str(part))
                os.replace(part, target)
                done += 1
                wait = 5
                break
            except urllib.error.HTTPError as exc:
                if exc.code != 429:
                    raise RuntimeError(f"HTTP {exc.code} fetching {url}") from exc
                print(f"[b1_1] 429 rate limit, sleeping {wait}s ({done}/{len(missing)})", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 300)
        if done % 100 == 0 or done == len(missing):
            print(f"[b1_1] Direct fetch progress: {done}/{len(missing)}", flush=True)


def verify_pil_decodability(expected: list[tuple[str, list[int]]]) -> dict[str, Any]:
    from PIL import Image

    images_root = DATA_DIR / "images"
    corrupt: list[str] = []
    size_mismatches: list[dict[str, Any]] = []
    verified = 0
    for name, exp_size in expected:
        p = images_root / name
        if not p.is_file():
            corrupt.append(name)
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im2:
                w, h = im2.size
            if [w, h] != exp_size:
                size_mismatches.append({"img_filename": name, "actual": [w, h], "expected": exp_size})
            else:
                verified += 1
        except Exception as exc:
            corrupt.append(f"{name}: {exc}")

    return {
        "pil_verified_count": verified,
        "pil_corrupt_count": len(corrupt),
        "pil_corrupt_samples": corrupt[:20],
        "pil_size_mismatch_count": len(size_mismatches),
        "pil_size_mismatches": size_mismatches[:20],
    }


def run_build_manifest_audit() -> dict[str, Any]:
    sys.path.insert(0, str(WORK_VSR))
    from data.build_manifest import build_manifest

    tmp_jsonl = Path("/tmp/vsr_b1_1_manifest_check.jsonl")
    out_audit = ARTIFACTS_DIR / "colab_image_audit.json"
    try:
        audit = build_manifest(
            results_dir=WORK_BASE_RES / "Qwen3-VL-8B-Instruct_k2_sdpa",
            annotations_dir=WORK_BASE_RES / "annotations",
            splits_path=WORK_VSR / "configs" / "splits.json",
            out_jsonl=tmp_jsonl,
            out_audit=out_audit,
            images_dir=DATA_DIR / "images",
        )
    finally:
        # Remove temporary full manifest so no Fold 2 JSONL persists on disk.
        if tmp_jsonl.exists():
            tmp_jsonl.unlink()
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    args = parser.parse_args()

    write_status(args.status_file, "running", "starting b1_1")
    try:
        ensure_packages()
        drive_cached = restore_from_drive_cache(args.drive_dir)
        expected = collect_expected_images()
        write_status(args.status_file, "running", "downloading dataset")
        download_dataset_with_backoff()
        fetch_missing_images_direct(expected)

        write_status(args.status_file, "running", "verifying PIL integrity and SHA-256")
        pil_audit = verify_pil_decodability(expected)
        manifest_audit = run_build_manifest_audit()

        missing_count = int(manifest_audit["image_disk_audit"]["missing_count"])
        raw_disk_audit = dict(manifest_audit["image_disk_audit"])
        collisions = raw_disk_audit.pop("sha256_collisions", {})
        raw_disk_audit["sha256_collision_groups_count"] = len(collisions)
        enriched = {
            "total_expected": 1581,
            "present_count": 1581 - missing_count,
            "missing_count": missing_count,
            "drive_cached": drive_cached,
            "zero_inference": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **pil_audit,
            "image_disk_audit": raw_disk_audit,
            "manifest_total_samples": manifest_audit["total_samples"],
        }
        out_audit = ARTIFACTS_DIR / "colab_image_audit.json"
        out_audit.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

        assert missing_count == 0, f"Expected missing_count == 0, got {missing_count}"
        assert pil_audit["pil_corrupt_count"] == 0, f"Corrupt images: {pil_audit}"
        assert pil_audit["pil_size_mismatch_count"] == 0, f"Size mismatches: {pil_audit}"

        if args.drive_dir:
            drive_art = args.drive_dir / "artifacts"
            drive_art.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_audit, drive_art / out_audit.name)
            drive_data = args.drive_dir / "cache" / "screenspot-pro"
            if not (drive_data / "images").exists():
                drive_data.mkdir(parents=True, exist_ok=True)
                shutil.copytree(DATA_DIR / "images", drive_data / "images", dirs_exist_ok=True)
                if (DATA_DIR / "annotations").is_dir():
                    shutil.copytree(DATA_DIR / "annotations", drive_data / "annotations", dirs_exist_ok=True)

        print(f"[b1_1] COMPLETE: 1581/1581 verified, 0 missing, 0 corrupt.", flush=True)
        write_status(args.status_file, "done", "1581/1581 verified", returncode=0)
    except Exception as exc:
        tb = traceback.format_exc()
        print(tb, flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
