"""Colab B1.3: Dev Pool (n=1061, Fold 0+1 ONLY) B3 Logits Cache & B4 Confidence/Attention Cache."""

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
from typing import Any

import numpy as np


WORK_VSR = Path("/content/vsr_work/projects/vsr")
DATA_DIR = Path("/content/data/screenspot-pro")
MODELS_DIR = Path("/content/models")
ARTIFACTS_DIR = Path("/content/vsr_artifacts")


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


def load_dev_records_strict() -> tuple[list[dict[str, Any]], set[str]]:
    splits = json.loads((WORK_VSR / "configs" / "splits.json").read_text(encoding="utf-8"))
    holdout_groups = set(splits["holdout_groups"])
    dev_groups = set(splits["dev_groups"])

    dev_path = WORK_VSR / "artifacts" / "dev_candidates.jsonl"
    records = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(records) == 1061, f"Expected 1061 Dev records, got {len(records)}"
    expected_ids: set[str] = set()
    for r in records:
        assert int(r["fold"]) in (0, 1)
        assert r["split_role"] == "dev"
        assert r["app_group"] in dev_groups and r["app_group"] not in holdout_groups
        expected_ids.add(str(r["sample_id"]))
    assert len(expected_ids) == 1061
    return records, expected_ids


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


def run_b3(
    records: list[dict[str, Any]],
    expected_ids: set[str],
    status_file: Path,
    drive_dir: Path | None,
    batch_crop500: int,
    batch_full: int,
    skip_native_full: bool,
) -> None:
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(WORK_VSR))
    from src.critic import CriticScorer

    out_final = ARTIFACTS_DIR / "dev_b3_logits.jsonl"
    ckpt_path = ARTIFACTS_DIR / "dev_b3_logits.ckpt.jsonl"
    drive_ckpt = (drive_dir / "checkpoints" / ckpt_path.name) if drive_dir else None

    existing = load_ckpt_jsonl(ckpt_path, drive_ckpt)
    if len(existing) == 1061 and set(existing.keys()) == expected_ids:
        with out_final.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps(existing[r["sample_id"]], ensure_ascii=False) + "\n")
        print("[b1_3] B3 already complete from checkpoint (1061/1061).", flush=True)
        return

    dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
    if not dir_2b.is_dir():
        snapshot_download("microsoft/GUI-Actor-Verifier-2B", local_dir=str(dir_2b))

    scorer = CriticScorer.from_pretrained(
        str(dir_2b),
        view_mode="gui_actor_native_crop500",
        attn_implementation="sdpa",
        torch_dtype="bfloat16",
        device_map="cuda:0",
    )

    todo = [r for r in records if r["sample_id"] not in existing]
    print(f"[b1_3] B3 starting: {len(existing)} cached, {len(todo)} remaining.", flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("w", encoding="utf-8", newline="\n") as ckpt_f:
        for r in records:
            sid = r["sample_id"]
            if sid in existing:
                ckpt_f.write(json.dumps(existing[sid], ensure_ascii=False) + "\n")
        ckpt_f.flush()

        chunk_size = 10
        done_count = 0
        for chunk_start in range(0, len(todo), chunk_size):
            chunk_recs = todo[chunk_start : chunk_start + chunk_size]
            chunk_meta: list[dict[str, Any]] = []
            chunk_items_c500: list[tuple[Any, tuple[int, int], str]] = []
            opened_imgs: list[Any] = []

            for rec in chunk_recs:
                img_p = DATA_DIR / "images" / rec["img_filename"]
                im_rgb = Image.open(img_p).convert("RGB")
                opened_imgs.append(im_rgb)

                cands = rec["candidates_raw"]
                cent = rec["mvp_centroid_candidate"]
                slots_raw = {
                    "full": (cands[0]["point"], bool(cands[0]["in_bbox"])),
                    "sub1": (cands[1]["point"], bool(cands[1]["in_bbox"])),
                    "sub2": (cands[2]["point"], bool(cands[2]["in_bbox"])),
                    "centroid": (cent["point"], bool(cent["in_bbox"])),
                }

                unique_keys: list[tuple[int, int]] = []
                slot_to_key: dict[str, tuple[int, int]] = {}
                for slot_name, (pt, _) in slots_raw.items():
                    key = (int(round(float(pt[0]))), int(round(float(pt[1]))))
                    slot_to_key[slot_name] = key
                    if key not in unique_keys:
                        unique_keys.append(key)

                start_idx = len(chunk_items_c500)
                for pt_key in unique_keys:
                    chunk_items_c500.append((im_rgb, pt_key, rec["instruction"]))
                end_idx = len(chunk_items_c500)
                chunk_meta.append(
                    {
                        "rec": rec,
                        "slots_raw": slots_raw,
                        "unique_keys": unique_keys,
                        "slot_to_key": slot_to_key,
                        "slice": (start_idx, end_idx),
                    }
                )

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res_c500_all = scorer.score_batch(
                chunk_items_c500, batch_size=batch_crop500, view_mode="gui_actor_native_crop500"
            )
            torch.cuda.synchronize()
            chunk_c500_ms = (time.perf_counter() - t0) * 1000.0

            if skip_native_full:
                res_full_all = None
                chunk_full_ms = 0.0
            else:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                res_full_all = scorer.score_batch(
                    chunk_items_c500, batch_size=batch_full, view_mode="gui_actor_native_full"
                )
                torch.cuda.synchronize()
                chunk_full_ms = (time.perf_counter() - t0) * 1000.0

            for im_rgb in opened_imgs:
                im_rgb.close()

            n_chunk_items = max(1, len(chunk_items_c500))
            for meta in chunk_meta:
                rec = meta["rec"]
                slots_raw = meta["slots_raw"]
                unique_keys = meta["unique_keys"]
                slot_to_key = meta["slot_to_key"]
                s_idx, e_idx = meta["slice"]

                res_c500 = res_c500_all[s_idx:e_idx]
                c500_by_key = {k: v for k, v in zip(unique_keys, res_c500)}
                if res_full_all is not None:
                    res_full = res_full_all[s_idx:e_idx]
                    full_by_key = {k: v for k, v in zip(unique_keys, res_full)}
                else:
                    full_by_key = {}

                frac = float(len(unique_keys)) / float(n_chunk_items)
                slot_out: dict[str, Any] = {}
                for slot_name, (pt, in_bbox) in slots_raw.items():
                    k = slot_to_key[slot_name]
                    sc_c = c500_by_key[k]
                    entry: dict[str, Any] = {
                        "point": [float(pt[0]), float(pt[1])],
                        "rounded_point": [k[0], k[1]],
                        "in_bbox": in_bbox,
                        "pos_logsumexp": sc_c["pos_logsumexp"],
                        "neg_logsumexp": sc_c["neg_logsumexp"],
                        "logit_margin": sc_c["margin_all"],
                        "official_true_false_margin": sc_c["margin_official"],
                        "prob_all": sc_c["prob_all"],
                        "prob_official": sc_c["prob_official"],
                        "crop500": sc_c,
                    }
                    if full_by_key:
                        entry["native_full"] = full_by_key[k]
                    slot_out[slot_name] = entry

                row = {
                    "sample_id": rec["sample_id"],
                    "app_group": rec["app_group"],
                    "fold": int(rec["fold"]),
                    "split_role": rec["split_role"],
                    "unique_points_evaluated": len(unique_keys),
                    "latency_crop500_ms": float(chunk_c500_ms * frac),
                    "latency_native_full_ms": float(chunk_full_ms * frac),
                    "slots": slot_out,
                }
                validate_all_finite(row)
                existing[rec["sample_id"]] = row
                ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                done_count += 1

            ckpt_f.flush()
            if done_count % 50 == 0 or done_count == len(todo):
                write_status(status_file, "running", f"B3 {len(existing)}/1061")
                print(f"[b1_3] B3 progress {len(existing)}/1061", flush=True)
                if drive_dir:
                    (drive_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ckpt_path, drive_dir / "checkpoints" / ckpt_path.name)

    assert len(existing) == 1061 and set(existing.keys()) == expected_ids
    tmp_out = out_final.with_suffix(".tmp.jsonl")
    with tmp_out.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            row = existing[r["sample_id"]]
            validate_all_finite(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_out, out_final)
    if drive_dir:
        (drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_final, drive_dir / "artifacts" / out_final.name)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()


def run_b4(
    records: list[dict[str, Any]],
    expected_ids: set[str],
    status_file: Path,
    drive_dir: Path | None,
) -> None:
    import torch
    from PIL import Image
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(WORK_VSR))
    from src.mvp_engine import MVPMergedEngine

    out_final = ARTIFACTS_DIR / "dev_b4_confidence.jsonl"
    out_npz = ARTIFACTS_DIR / "dev_b4_attn_grids.npz"
    ckpt_path = ARTIFACTS_DIR / "dev_b4_confidence.ckpt.jsonl"
    ckpt_npz = ARTIFACTS_DIR / "dev_b4_attn_grids.ckpt.npz"
    drive_ckpt = (drive_dir / "checkpoints" / ckpt_path.name) if drive_dir else None
    drive_npz = (drive_dir / "checkpoints" / ckpt_npz.name) if drive_dir else None

    existing = load_ckpt_jsonl(ckpt_path, drive_ckpt)
    grids_map: dict[str, np.ndarray] = {}
    npz_src = ckpt_npz if ckpt_npz.is_file() else (drive_npz if (drive_npz and drive_npz.is_file()) else None)
    if npz_src is not None:
        with np.load(npz_src) as npz_data:
            for k in npz_data.files:
                grids_map[k] = np.array(npz_data[k], dtype=np.float16)

    dir_8b = MODELS_DIR / "Qwen3-VL-8B-Instruct"
    if not dir_8b.is_dir():
        snapshot_download("Qwen/Qwen3-VL-8B-Instruct", local_dir=str(dir_8b))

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

    todo = [r for r in records if r["sample_id"] not in existing or r["sample_id"] not in grids_map]
    print(f"[b1_3] B4 starting: {len(records) - len(todo)} cached, {len(todo)} remaining.", flush=True)

    with ckpt_path.open("w", encoding="utf-8", newline="\n") as ckpt_f:
        for r in records:
            sid = r["sample_id"]
            if sid in existing and sid in grids_map:
                ckpt_f.write(json.dumps(existing[sid], ensure_ascii=False) + "\n")
        ckpt_f.flush()

        for idx, rec in enumerate(todo, 1):
            sid = rec["sample_id"]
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
                "app_group": rec["app_group"],
                "fold": int(rec["fold"]),
                "split_role": rec["split_role"],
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
            grids_map[sid] = res["visual_attention_grid"].astype(np.float16)
            ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")

            if idx % 10 == 0 or idx == len(todo):
                ckpt_f.flush()
            if idx % 50 == 0 or idx == len(todo):
                write_status(status_file, "running", f"B4 {len(existing)}/1061")
                print(f"[b1_3] B4 progress {len(existing)}/1061", flush=True)
            if idx % 200 == 0 or idx == len(todo):
                np.savez_compressed(ckpt_npz, **grids_map)
                if drive_dir:
                    (drive_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ckpt_path, drive_dir / "checkpoints" / ckpt_path.name)
                    shutil.copy2(ckpt_npz, drive_dir / "checkpoints" / ckpt_npz.name)

    assert len(existing) == 1061 and set(existing.keys()) == expected_ids
    assert len(grids_map) == 1061 and set(grids_map.keys()) == expected_ids

    tmp_out = out_final.with_suffix(".tmp.jsonl")
    with tmp_out.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            row = existing[r["sample_id"]]
            validate_all_finite(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_out, out_final)

    tmp_npz = out_npz.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, **grids_map)
    os.replace(tmp_npz, out_npz)

    if drive_dir:
        (drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_final, drive_dir / "artifacts" / out_final.name)
        shutil.copy2(out_npz, drive_dir / "artifacts" / out_npz.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--b3-batch-crop500", type=int, default=8)
    parser.add_argument("--b3-batch-full", type=int, default=4)
    parser.add_argument("--skip-native-full", action="store_true")
    args = parser.parse_args()

    write_status(args.status_file, "running", "starting B1.3")
    try:
        ensure_packages()
        records, expected_ids = load_dev_records_strict()
        run_b3(
            records,
            expected_ids,
            args.status_file,
            args.drive_dir,
            batch_crop500=args.b3_batch_crop500,
            batch_full=args.b3_batch_full,
            skip_native_full=args.skip_native_full,
        )
        run_b4(records, expected_ids, args.status_file, args.drive_dir)
        print("[b1_3] COMPLETE: B3 (1061) and B4 (1061 + npz) verified.", flush=True)
        write_status(args.status_file, "done", "B3 and B4 complete (1061/1061)", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
