"""Colab Phase 2 Job 2: Fold 2 (n=520) B4 8B Confidence Cache + Same-Hardware 3x30 Latency Repeat Benchmark.

Runs cleanly in parallel with Job 1 on a second Colab L4 (or sequentially on the same L4 if concurrency is capped).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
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

import numpy as np


WORK_VSR = Path("/content/vsr_work/projects/vsr")
DATA_DIR = Path("/content/data/screenspot-pro")
MODELS_DIR = Path("/content/models")
ARTIFACTS_DIR = Path("/content/vsr_artifacts/phase2_holdout")
MODEL_8B_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"
VIEW_MODE = "gui_actor_native_crop500"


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
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers==4.57.1",
            "qwen-vl-utils",
            "accelerate",
            "huggingface_hub",
            "peft",
        ],
        check=True,
    )


def validate_all_finite(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float detected: {obj}")
    elif isinstance(obj, dict):
        for v in obj.values():
            validate_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            validate_all_finite(v)


def _l2(p1: list[float] | tuple[float, float], p2: list[float] | tuple[float, float]) -> float:
    return float(math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1])))


def compute_geometric_consistency(rec: dict[str, Any]) -> dict[str, Any]:
    cands = rec["candidates_raw"]
    p_full = cands[0]["point"]
    p_s1 = cands[1]["point"]
    p_s2 = cands[2]["point"]
    d_f_s1 = _l2(p_full, p_s1)
    d_f_s2 = _l2(p_full, p_s2)
    d_s1_s2 = _l2(p_s1, p_s2)
    centroid_size = int(rec["mvp_centroid_candidate"]["group_size"])
    covs = [float(c.get("coverage", 0) or 0) for c in cands[1:]]
    return {
        "full_to_sub1_l2": d_f_s1,
        "full_to_sub2_l2": d_f_s2,
        "sub1_to_sub2_l2": d_s1_s2,
        "min_pair_l2": min(d_f_s1, d_f_s2, d_s1_s2),
        "max_pair_l2": max(d_f_s1, d_f_s2, d_s1_s2),
        "mean_pair_l2": (d_f_s1 + d_f_s2 + d_s1_s2) / 3.0,
        "largest_group_size": centroid_size,
        "mean_sub_coverage": sum(covs) / float(len(covs)),
        "sub1_region": cands[1]["region"],
        "sub2_region": cands[2]["region"],
    }


def ensure_fold2_images(fold2_records: list[dict[str, Any]], drive_dir: Path | None) -> None:
    needed = sorted({str(r["img_filename"]) for r in fold2_records})
    img_root = DATA_DIR / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    missing = [f for f in needed if not (img_root / f).is_file()]

    if missing and drive_dir is not None:
        drive_imgs = drive_dir / "screenspot_images"
        if drive_imgs.is_dir():
            for f in list(missing):
                src = drive_imgs / f
                if src.is_file():
                    dst = img_root / f
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            missing = [f for f in needed if not (img_root / f).is_file()]

    if missing:
        from huggingface_hub import snapshot_download

        patterns = sorted({f"images/{Path(f).parent.as_posix()}/*.png" for f in missing})
        print(f"[p2_2] Fetching Fold 2 images ({len(missing)} missing) across {len(patterns)} dirs...", flush=True)
        try:
            snapshot_download(
                "likaixin/ScreenSpot-Pro",
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(DATA_DIR),
            )
        except Exception as exc:
            print(f"[p2_2] snapshot_download warning: {exc}; falling back to direct resolve.", flush=True)
        missing = [f for f in needed if not (img_root / f).is_file()]

    if missing:
        base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
        wait = 5
        for idx, name in enumerate(missing, 1):
            target = img_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(8):
                try:
                    urllib.request.urlretrieve(base_url + urllib.parse.quote(name), str(target) + ".part")
                    os.replace(str(target) + ".part", str(target))
                    wait = 5
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429:
                        raise
                    time.sleep(wait)
                    wait = min(wait * 2, 120)
            if idx % 100 == 0 or idx == len(missing):
                print(f"[p2_2] Direct-fetch {idx}/{len(missing)}", flush=True)

    still_missing = [f for f in needed if not (img_root / f).is_file()]
    assert not still_missing, f"Still missing {len(still_missing)} Fold 2 images: {still_missing[:5]}"
    print(f"[p2_2] All {len(needed)} Fold 2 images verified present.", flush=True)


def load_ckpt_jsonl(ckpt_path: Path, drive_ckpt: Path | None) -> dict[str, dict[str, Any]]:
    src = ckpt_path if ckpt_path.is_file() else (drive_ckpt if (drive_ckpt and drive_ckpt.is_file()) else None)
    done: dict[str, dict[str, Any]] = {}
    if src is None:
        return done
    for ln in src.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            done[str(row["sample_id"])] = row
        except Exception:
            continue
    return done


def summarize_ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def select_representative_30(fold2_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_app: dict[str, list[dict[str, Any]]] = {}
    for r in fold2_records:
        by_app.setdefault(str(r["app_group"]), []).append(r)
    picked: list[dict[str, Any]] = []
    for app in sorted(by_app.keys()):
        rows = sorted(by_app[app], key=lambda x: str(x["sample_id"]))
        n = len(rows)
        idxs = [0, n // 2, n - 1]
        for i in idxs:
            picked.append(rows[i])
    assert len(picked) == 30, f"Expected 30 representative samples, got {len(picked)}"
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Job 2: Fold 2 B4 8B Confidence Cache + 3x30 Latency Benchmark")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    args = parser.parse_args()

    write_status(args.status_file, "running", "initializing Phase 2 Job 2")
    try:
        ensure_packages()
        import torch
        from PIL import Image
        from huggingface_hub import snapshot_download

        sys.path.insert(0, str(WORK_VSR))
        from src.mvp_engine import MVPMergedEngine

        all_path = WORK_VSR / "artifacts" / "all_candidates.jsonl"
        all_records = [json.loads(ln) for ln in all_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        fold2_recs = [r for r in all_records if int(r["fold"]) == 2]
        assert len(fold2_recs) == 520, f"Expected 520 Fold 2 records, got {len(fold2_recs)}"
        expected_ids = {str(r["sample_id"]) for r in fold2_recs}

        write_status(args.status_file, "running", "ensuring 520 Fold 2 images present")
        ensure_fold2_images(fold2_recs, args.drive_dir)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        drive_p2 = (args.drive_dir / "phase2_holdout") if args.drive_dir else None

        dir_8b = MODELS_DIR / "Qwen3-VL-8B-Instruct"
        if not (dir_8b / "config.json").is_file():
            snapshot_download(MODEL_8B_ID, local_dir=str(dir_8b))

        engine = MVPMergedEngine.from_pretrained(
            str(dir_8b),
            attn_layer=24,
            target_token_id=",",
            min_pixels=3136,
            max_pixels=4096 * 2160,
            attn_implementation="sdpa",
            device_map="cuda:0",
            torch_dtype="bfloat16",
        )
        torch.cuda.reset_peak_memory_stats()

        # Step A: B4 Confidence Cache on all 520 Fold 2 samples
        out_final = ARTIFACTS_DIR / "holdout_b4_confidence.jsonl"
        ckpt_path = ARTIFACTS_DIR / "holdout_b4_confidence.ckpt.jsonl"
        drive_ckpt = (drive_p2 / ckpt_path.name) if drive_p2 else None
        drive_final = (drive_p2 / out_final.name) if drive_p2 else None

        existing = load_ckpt_jsonl(out_final if out_final.is_file() else ckpt_path, drive_final if (drive_final and drive_final.is_file()) else drive_ckpt)
        todo = [r for r in fold2_recs if str(r["sample_id"]) not in existing]
        print(f"[p2_2] Fold 2 B4 starting: {len(existing)} cached, {len(todo)} remaining.", flush=True)

        if todo:
            with ckpt_path.open("w", encoding="utf-8", newline="\n") as ckpt_f:
                for r in fold2_recs:
                    sid = str(r["sample_id"])
                    if sid in existing:
                        ckpt_f.write(json.dumps(existing[sid], ensure_ascii=False) + "\n")
                ckpt_f.flush()

                for idx, rec in enumerate(todo, 1):
                    sid = str(rec["sample_id"])
                    img_p = DATA_DIR / "images" / rec["img_filename"]
                    with Image.open(img_p) as im:
                        im_rgb = im.convert("RGB")

                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    res = engine.run_full_pass(im_rgb, rec["instruction"], max_new_tokens=32)
                    torch.cuda.synchronize()
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    baseline_full_pt = [int(rec["candidates_raw"][0]["point"][0]), int(rec["candidates_raw"][0]["point"][1])]
                    geom = compute_geometric_consistency(rec)
                    row = {
                        "sample_id": sid,
                        "app_group": str(rec["app_group"]),
                        "fold": int(rec["fold"]),
                        "split_role": str(rec["split_role"]),
                        "full_point_rerun": [int(res["point"][0]), int(res["point"][1])],
                        "baseline_full_point": baseline_full_pt,
                        "matches_baseline_full_point": [int(res["point"][0]), int(res["point"][1])] == baseline_full_pt,
                        "full_ok": bool(rec["full_ok"]),
                        "raw_output": str(res["raw_output"]),
                        "captured_ok": bool(res["captured_ok"]),
                        "mean_logprob": float(res["mean_logprob"]),
                        "num_generated_tokens": int(res["num_generated_tokens"]),
                        "attn_entropy": float(res["attn_entropy"]),
                        "neg_entropy": float(res["neg_entropy"]),
                        "normalized_entropy": float(res["normalized_entropy"]),
                        "attn_spread": float(res["attn_spread"]),
                        "spatial_variance": float(res["spatial_variance"]),
                        "norm_spatial_spread": float(res["norm_spatial_spread"]),
                        "max_prob": float(res["max_prob"]),
                        "resized_size": [int(res["resized_size"][0]), int(res["resized_size"][1])],
                        "latency_ms": float(lat_ms),
                        **geom,
                    }
                    validate_all_finite(row)
                    existing[sid] = row
                    ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")

                    if idx % 10 == 0 or idx == len(todo):
                        ckpt_f.flush()
                    if idx % 50 == 0 or idx == len(todo):
                        msg = f"Fold2 B4 {len(existing)}/520"
                        write_status(args.status_file, "running", msg)
                        print(f"[p2_2] {msg}", flush=True)
                        if drive_ckpt is not None:
                            drive_ckpt.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(ckpt_path, drive_ckpt)

        assert len(existing) == 520 and set(existing.keys()) == expected_ids
        tmp_out = out_final.with_suffix(".tmp.jsonl")
        with tmp_out.open("w", encoding="utf-8", newline="\n") as f:
            for r in fold2_recs:
                row = existing[str(r["sample_id"])]
                validate_all_finite(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp_out, out_final)
        if drive_final is not None:
            drive_final.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_final, drive_final)

        peak_vram_8b_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

        # Step B: Same-Hardware 3x Repeated Latency Measurement on 30 Representative Fold 2 Samples
        write_status(args.status_file, "running", "Running 3x30 same-hardware latency benchmark (8B)")
        rep30 = select_representative_30(fold2_recs)

        full_runs_ms: list[list[float]] = []
        crop_runs_ms: list[list[float]] = []
        for rep_idx in range(3):
            f_ms: list[float] = []
            c_ms: list[float] = []
            for rec in rep30:
                img_p = DATA_DIR / "images" / rec["img_filename"]
                with Image.open(img_p) as im:
                    im_rgb = im.convert("RGB")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = engine.run_full_pass(im_rgb, rec["instruction"], max_new_tokens=32)
                torch.cuda.synchronize()
                f_ms.append((time.perf_counter() - t0) * 1000.0)

                reg = rec["candidates_raw"][1]["region"]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = engine.run_crop_pass(im_rgb, tuple(int(v) for v in reg), rec["instruction"], max_new_tokens=32)
                torch.cuda.synchronize()
                c_ms.append((time.perf_counter() - t0) * 1000.0)

            full_runs_ms.append(f_ms)
            crop_runs_ms.append(c_ms)
            print(
                f"[p2_2] 8B latency repeat {rep_idx + 1}/3: "
                f"full_mean={np.mean(f_ms):.1f}ms, crop_mean={np.mean(c_ms):.1f}ms",
                flush=True,
            )

        peak_vram_8b_bench_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        del engine
        gc.collect()
        torch.cuda.empty_cache()

        # Now measure 2B crop500 single-candidate 3x30 latency on the exact same hardware
        write_status(args.status_file, "running", "Running 3x30 same-hardware latency benchmark (2B)")
        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        if not (dir_2b / "config.json").is_file():
            snapshot_download(MODEL_2B_ID, local_dir=str(dir_2b))

        from src.critic import CriticScorer

        seed42_dir = WORK_VSR / "artifacts" / "checkpoints" / f"{VIEW_MODE}_seed42"
        torch.cuda.reset_peak_memory_stats()
        scorer = CriticScorer.from_pretrained(
            str(dir_2b),
            adapter_path=str(seed42_dir) if (seed42_dir / "adapter_model.safetensors").is_file() else None,
            view_mode=VIEW_MODE,
            attn_implementation="sdpa",
            torch_dtype="bfloat16",
            device_map="cuda:0",
        )
        # Warm-up 2 iterations
        with Image.open(DATA_DIR / "images" / rep30[0]["img_filename"]) as im0:
            im0_rgb = im0.convert("RGB")
        p0 = rep30[0]["candidates_raw"][0]["point"]
        _ = scorer.score_batch([(im0_rgb, (int(round(p0[0])), int(round(p0[1]))), rep30[0]["instruction"])], batch_size=1, view_mode=VIEW_MODE)

        c2b_runs_ms: list[list[float]] = []
        for rep_idx in range(3):
            vals: list[float] = []
            for rec in rep30:
                img_p = DATA_DIR / "images" / rec["img_filename"]
                with Image.open(img_p) as im:
                    im_rgb = im.convert("RGB")
                pt = rec["candidates_raw"][0]["point"]
                key = (int(round(float(pt[0]))), int(round(float(pt[1]))))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = scorer.score_batch([(im_rgb, key, str(rec["instruction"]))], batch_size=1, view_mode=VIEW_MODE)
                torch.cuda.synchronize()
                vals.append((time.perf_counter() - t0) * 1000.0)
            c2b_runs_ms.append(vals)
            print(f"[p2_2] 2B latency repeat {rep_idx + 1}/3: single_mean={np.mean(vals):.1f}ms", flush=True)

        peak_vram_2b_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

        full_means = [float(np.mean(r)) for r in full_runs_ms]
        crop_means = [float(np.mean(r)) for r in crop_runs_ms]
        c2b_means = [float(np.mean(r)) for r in c2b_runs_ms]

        lat_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": torch.cuda.get_device_name(0),
            "n_samples": len(rep30),
            "n_repeats": 3,
            "sample_ids": [str(r["sample_id"]) for r in rep30],
            "peak_vram_8b_mb": round(max(peak_vram_8b_mb, peak_vram_8b_bench_mb), 2),
            "peak_vram_2b_mb": round(peak_vram_2b_mb, 2),
            "8b_full": {
                "repeat_means_ms": full_means,
                "across_repeats_mean_ms": float(np.mean(full_means)),
                "across_repeats_std_ms": float(np.std(full_means, ddof=1)),
                "pooled": summarize_ms([x for r in full_runs_ms for x in r]),
            },
            "8b_crop": {
                "repeat_means_ms": crop_means,
                "across_repeats_mean_ms": float(np.mean(crop_means)),
                "across_repeats_std_ms": float(np.std(crop_means, ddof=1)),
                "pooled": summarize_ms([x for r in crop_runs_ms for x in r]),
            },
            "2b_crop500_single": {
                "repeat_means_ms": c2b_means,
                "across_repeats_mean_ms": float(np.mean(c2b_means)),
                "across_repeats_std_ms": float(np.std(c2b_means, ddof=1)),
                "pooled": summarize_ms([x for r in c2b_runs_ms for x in r]),
            },
        }
        validate_all_finite(lat_payload)
        lat_path = ARTIFACTS_DIR / "holdout_latency_3x30.json"
        lat_path.write_text(json.dumps(lat_payload, indent=2), encoding="utf-8")
        if drive_p2 is not None:
            drive_p2.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lat_path, drive_p2 / lat_path.name)

        print("[p2_2] COMPLETE: Fold 2 B4 (520/520) and 3x30 latency benchmark done.", flush=True)
        write_status(args.status_file, "done", "p2_2 complete (Fold 2 B4 520/520 + 3x30 latency)", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
