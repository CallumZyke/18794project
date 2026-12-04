"""Colab B2.1: Gate 2 Recovery Feasibility on Dev Type C (n=300, Fold 0+1 ONLY).

Reuses cached Layer-24 attention grids (`dev_b4_attn_grids.npz`) and B3 logits
(`dev_b3_logits.jsonl`), executes sequential 2-phase GPU inference on L4/A100/H100:
  - Phase 1: Qwen3-VL-8B-Instruct (`MVPMergedEngine`) +1 crop pass on 300 Dev Type C
    for `unmodified_third` and `gaussian_soft_suppression` (deduplicated crops),
    plus stratified `n=60` controls (`random_retry`, `red_x`), and 47 low-conf non-Type-C
    Dev samples (`B3 max_s < 0.70`) for full-Dev anti-regression accounting.
  - Phase 2: Unload 8B -> load `microsoft/GUI-Actor-Verifier-2B` (`CriticScorer`)
    to score all recovery points and evaluate `s_new > s_old + delta_rec` (`0.05`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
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

MODEL_8B_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"


def write_status(
    status_file: Path,
    state: str,
    progress: str = "",
    returncode: int | None = None,
    error: str = "",
) -> None:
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
        [sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
        check=False,
    )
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
            "scipy",
        ],
        check=True,
    )


def ensure_images_available(samples: list[dict[str, Any]], drive_dir: Path | None) -> None:
    import urllib.error
    import urllib.parse
    import urllib.request

    images_root = DATA_DIR / "images"
    if not images_root.exists() and drive_dir is not None:
        drive_imgs = drive_dir / "cache" / "screenspot-pro" / "images"
        if drive_imgs.is_dir():
            images_root.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(drive_imgs), str(images_root))
            print(f"[b2_1] Symlinked Drive images cache: {drive_imgs}", flush=True)

    missing = sorted(
        {str(r["img_filename"]) for r in samples if not (images_root / str(r["img_filename"])).is_file()}
    )
    if not missing:
        return
    base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
    print(f"[b2_1] Fetching {len(missing)} missing Dev images from HuggingFace...", flush=True)
    for name in missing:
        target = images_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        url = base_url + urllib.parse.quote(name, safe="/")
        wait = 5
        while True:
            try:
                urllib.request.urlretrieve(url, str(part))
                os.replace(part, target)
                break
            except urllib.error.HTTPError as exc:
                if exc.code != 429:
                    raise
                time.sleep(wait)
                wait = min(wait * 2, 300)


def download_model_with_retry(repo_id: str, local_dir: Path) -> str:
    from huggingface_hub import HfApi, snapshot_download

    rev = "unknown"
    try:
        rev = str(HfApi().model_info(repo_id).sha)
    except Exception:
        pass
    if local_dir.is_dir() and any(local_dir.iterdir()):
        return rev
    wait = 30
    for attempt in range(1, 6):
        try:
            snapshot_download(repo_id, local_dir=str(local_dir), max_workers=4)
            return rev
        except Exception as exc:
            print(f"[b2_1] download {repo_id} attempt {attempt} warning: {exc}", flush=True)
            if attempt == 5:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 300)
    return rev


def is_in_bbox(pt: list[float] | tuple[float, float], bbox: list[int] | tuple[int, int, int, int]) -> bool:
    x, y = float(pt[0]), float(pt[1])
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return x1 <= x <= x2 and y1 <= y <= y2


def load_dev_inputs(drive_dir: Path | None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    splits = json.loads((WORK_VSR / "configs" / "splits.json").read_text(encoding="utf-8"))
    holdout_groups = set(splits["holdout_groups"])
    dev_groups = set(splits["dev_groups"])

    dev_path = WORK_VSR / "artifacts" / "dev_candidates.jsonl"
    records = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(records) == 1061, f"Expected 1061 Dev records, got {len(records)}"
    for rec in records:
        assert int(rec["fold"]) in (0, 1)
        assert rec["split_role"] == "dev"
        assert rec["app_group"] in dev_groups and rec["app_group"] not in holdout_groups

    b3_path = WORK_VSR / "artifacts" / "dev_b3_logits.jsonl"
    if not b3_path.is_file() and drive_dir is not None:
        b3_path = drive_dir / "artifacts" / "dev_b3_logits.jsonl"
    b3_rows = [json.loads(ln) for ln in b3_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(b3_rows) == 1061
    b3_by_id: dict[str, dict[str, Any]] = {}
    for row in b3_rows:
        assert int(row["fold"]) in (0, 1)
        assert row["app_group"] in dev_groups and row["app_group"] not in holdout_groups
        b3_by_id[str(row["sample_id"])] = row

    npz_path = WORK_VSR / "artifacts" / "dev_b4_attn_grids.npz"
    if not npz_path.is_file() and drive_dir is not None:
        npz_path = drive_dir / "artifacts" / "dev_b4_attn_grids.npz"
    grids: dict[str, np.ndarray] = {}
    with np.load(npz_path) as data:
        for k in data.files:
            grids[str(k)] = np.array(data[k], dtype=np.float64)
    assert len(grids) == 1061
    return records, b3_by_id, grids


def select_stratified_control_ids(
    type_c_records: list[dict[str, Any]],
    control_n: int = 60,
    seed: int = 42,
) -> set[str]:
    if control_n >= len(type_c_records):
        return {str(r["sample_id"]) for r in type_c_records}
    rng = random.Random(int(seed))
    cov = [r for r in type_c_records if bool(r["type_c_covered"])]
    mis = [r for r in type_c_records if not bool(r["type_c_covered"])]
    rng.shuffle(cov)
    rng.shuffle(mis)
    n_cov = min(len(cov), int(round(control_n * len(cov) / float(len(type_c_records)))))
    n_mis = min(len(mis), control_n - n_cov)
    chosen = cov[:n_cov] + mis[:n_mis]
    return {str(r["sample_id"]) for r in chosen}


def load_phase1_ckpt(ckpt_path: Path, drive_ckpt: Path | None) -> dict[str, dict[str, Any]]:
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


def summarize_method_metrics(
    rows: list[dict[str, Any]],
    method: str,
    delta_rec: float,
    total_dev_n: int = 1061,
    non_tc_delta_count: int = 0,
) -> dict[str, Any]:
    sub_rows = [r for r in rows if method in r.get("methods", {})]
    n_eval = len(sub_rows)
    cov_rows = [r for r in sub_rows if bool(r["type_c_covered"])]
    mis_rows = [r for r in sub_rows if not bool(r["type_c_covered"])]

    def _subset_stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        oracle_cnt = 0
        acc_cnt = 0
        acc_correct_cnt = 0
        ious: list[float] = []
        for r in subset:
            m = r["methods"][method]
            in_box = bool(m["in_bbox"])
            accepted = bool(float(m["b3_s_new"]) > float(r["s_old"]) + float(delta_rec))
            if in_box:
                oracle_cnt += 1
            if accepted:
                acc_cnt += 1
                if in_box:
                    acc_correct_cnt += 1
            ious.append(float(m.get("max_existing_iou", 0.0)))
        return {
            "n": n,
            "oracle_rescue_count": oracle_cnt,
            "oracle_rescue_rate": (float(oracle_cnt) / float(n)) if n > 0 else 0.0,
            "accepted_count": acc_cnt,
            "accepted_correct_count": acc_correct_cnt,
            "accepted_rescue_rate": (float(acc_correct_cnt) / float(n)) if n > 0 else 0.0,
            "crop_iou_mean": (float(np.mean(ious)) if ious else 0.0),
        }

    overall = _subset_stats(sub_rows)
    cov_stats = _subset_stats(cov_rows)
    mis_stats = _subset_stats(mis_rows)
    dedup_reused = sum(1 for r in sub_rows if bool(r["methods"][method].get("reused_from_unmodified_third")))

    type_c_net_delta = float(overall["accepted_correct_count"]) / float(total_dev_n)
    if method == "gaussian_soft_suppression":
        full_dev_net_delta = float(overall["accepted_correct_count"] + non_tc_delta_count) / float(total_dev_n)
    else:
        full_dev_net_delta = type_c_net_delta

    return {
        "n_evaluated": n_eval,
        "oracle_rescue_count": overall["oracle_rescue_count"],
        "oracle_rescue_rate": overall["oracle_rescue_rate"],
        "accepted_count": overall["accepted_count"],
        "accepted_correct_count": overall["accepted_correct_count"],
        "accepted_rescue_rate": overall["accepted_rescue_rate"],
        "candidate_coverage_delta": float(overall["oracle_rescue_count"]) / float(total_dev_n),
        "type_c_net_accuracy_delta": type_c_net_delta,
        "net_accuracy_delta": full_dev_net_delta,
        "crop_iou_mean": overall["crop_iou_mean"],
        "dedup_reused_crops": dedup_reused,
        "covered": cov_stats,
        "missed": mis_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab B2.1: Gate 2 Recovery Feasibility (Dev Type C)")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--control-n", type=int, default=60)
    parser.add_argument("--delta-rec", type=float, default=0.05)
    parser.add_argument("--lam", type=float, default=0.8)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--iou-threshold", type=float, default=0.6)
    parser.add_argument("--tau-recover", type=float, default=0.70)
    parser.add_argument("--skip-low-conf-non-tc", action="store_true")
    args = parser.parse_args()

    write_status(args.status_file, "running", "starting B2.1 Gate 2 Recovery")
    try:
        ensure_packages()
        import torch
        from PIL import Image

        sys.path.insert(0, str(WORK_VSR))
        from src.critic import CriticScorer
        from src.mvp_engine import (
            MVPMergedEngine,
            compute_iou,
            draw_red_x_markers,
            pixel_to_grid,
            select_recovery_crop,
        )

        records, b3_by_id, grids = load_dev_inputs(args.drive_dir)
        type_c_recs = [r for r in records if r["error_type"] == "both_wrong"]
        assert len(type_c_recs) == 300, f"Expected 300 Dev Type C, got {len(type_c_recs)}"
        n_cov = sum(1 for r in type_c_recs if bool(r["type_c_covered"]))
        n_mis = len(type_c_recs) - n_cov
        assert n_cov == 160 and n_mis == 140, f"Expected 160 covered / 140 missed, got {n_cov}/{n_mis}"

        control_ids = select_stratified_control_ids(type_c_recs, control_n=args.control_n, seed=42)

        low_conf_non_tc: list[dict[str, Any]] = []
        if not args.skip_low_conf_non_tc:
            for r in records:
                if r["error_type"] == "both_wrong":
                    continue
                sid = str(r["sample_id"])
                slots = b3_by_id[sid]["slots"]
                s_old = max(float(slots[k]["prob_all"]) for k in ("full", "sub1", "sub2"))
                if s_old < float(args.tau_recover):
                    low_conf_non_tc.append(r)

        ensure_images_available(type_c_recs + low_conf_non_tc, args.drive_dir)

        # Phase 1: 8B recovery crop passes
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        phase1_ckpt = ARTIFACTS_DIR / "b2_1_phase1_ckpt.jsonl"
        drive_p1_ckpt = (args.drive_dir / "checkpoints" / phase1_ckpt.name) if args.drive_dir else None
        p1_done = load_phase1_ckpt(phase1_ckpt, drive_p1_ckpt)

        need_p1 = any(str(r["sample_id"]) not in p1_done for r in type_c_recs + low_conf_non_tc)
        if need_p1:
            write_status(args.status_file, "running", "Phase 1: downloading/loading Qwen3-VL-8B-Instruct")
            dir_8b = MODELS_DIR / "Qwen3-VL-8B-Instruct"
            download_model_with_retry(MODEL_8B_ID, dir_8b)
            torch.cuda.reset_peak_memory_stats()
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
            # Warmup 1 crop
            w_rec = type_c_recs[0]
            with Image.open(DATA_DIR / "images" / w_rec["img_filename"]) as im_w:
                _ = engine.run_crop_pass(
                    im_w.convert("RGB"),
                    tuple(w_rec["candidates_raw"][1]["region"]),
                    w_rec["instruction"],
                    resize=True,
                )

            all_p1_targets = [(r, True) for r in type_c_recs] + [(r, False) for r in low_conf_non_tc]
            todo_p1 = [(r, is_tc) for r, is_tc in all_p1_targets if str(r["sample_id"]) not in p1_done]
            print(f"[b2_1] Phase 1: {len(p1_done)} cached, {len(todo_p1)} remaining.", flush=True)

            with phase1_ckpt.open("w", encoding="utf-8", newline="\n") as ckpt_f:
                for sid, row in p1_done.items():
                    ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                ckpt_f.flush()

                for idx, (rec, is_tc) in enumerate(todo_p1, 1):
                    sid = str(rec["sample_id"])
                    img_size = (int(rec["img_size"][0]), int(rec["img_size"][1]))
                    attn_grid = grids[sid]
                    cands = rec["candidates_raw"]
                    existing_crops = [
                        tuple(int(v) for v in cands[1]["region"]),
                        tuple(int(v) for v in cands[2]["region"]),
                    ]
                    centers_grid = [
                        pixel_to_grid(c["point"][0], c["point"][1], img_size, attn_grid.shape)
                        for c in cands
                    ]
                    slots = b3_by_id[sid]["slots"]
                    b3_scores = [float(slots[k]["prob_all"]) for k in ("full", "sub1", "sub2")]
                    s_old = max(b3_scores)
                    old_best_slot = max(("full", "sub1", "sub2"), key=lambda k: float(slots[k]["prob_all"]))
                    old_best_in_bbox = bool(slots[old_best_slot]["in_bbox"])

                    with Image.open(DATA_DIR / "images" / rec["img_filename"]) as im:
                        im_rgb = im.convert("RGB")
                        instr = str(rec["instruction"])
                        bbox = rec["target_bbox"]

                        methods_out: dict[str, Any] = {}
                        if is_tc:
                            box_u = select_recovery_crop(
                                attn_grid,
                                img_size,
                                existing_crops,
                                centers_grid,
                                b3_scores,
                                mode="unmodified_third",
                                iou_threshold=float(args.iou_threshold),
                                lam=float(args.lam),
                                sigma=float(args.sigma),
                            )
                            res_u = engine.run_crop_pass(im_rgb, box_u, instr, resize=True)
                            pt_u = [int(res_u["point"][0]), int(res_u["point"][1])]
                            methods_out["unmodified_third"] = {
                                "crop_box": list(box_u),
                                "point_rec": pt_u,
                                "in_bbox": is_in_bbox(pt_u, bbox),
                                "max_existing_iou": max(compute_iou(box_u, ex) for ex in existing_crops),
                                "mean_logprob": float(res_u["mean_logprob"]),
                                "reused_from_unmodified_third": False,
                            }

                        box_g = select_recovery_crop(
                            attn_grid,
                            img_size,
                            existing_crops,
                            centers_grid,
                            b3_scores,
                            mode="gaussian_soft_suppression",
                            iou_threshold=float(args.iou_threshold),
                            lam=float(args.lam),
                            sigma=float(args.sigma),
                        )
                        if is_tc and tuple(box_g) == tuple(box_u):
                            res_g = res_u
                            reused = True
                        else:
                            res_g = engine.run_crop_pass(im_rgb, box_g, instr, resize=True)
                            reused = False
                        pt_g = [int(res_g["point"][0]), int(res_g["point"][1])]
                        methods_out["gaussian_soft_suppression"] = {
                            "crop_box": list(box_g),
                            "point_rec": pt_g,
                            "in_bbox": is_in_bbox(pt_g, bbox),
                            "max_existing_iou": max(compute_iou(box_g, ex) for ex in existing_crops),
                            "mean_logprob": float(res_g["mean_logprob"]),
                            "reused_from_unmodified_third": reused,
                        }

                        if is_tc and sid in control_ids:
                            box_r = select_recovery_crop(
                                attn_grid,
                                img_size,
                                existing_crops,
                                centers_grid,
                                b3_scores,
                                mode="random_retry",
                                iou_threshold=float(args.iou_threshold),
                                seed=42 + idx,
                            )
                            res_r = engine.run_crop_pass(im_rgb, box_r, instr, resize=True)
                            pt_r = [int(res_r["point"][0]), int(res_r["point"][1])]
                            methods_out["random_retry"] = {
                                "crop_box": list(box_r),
                                "point_rec": pt_r,
                                "in_bbox": is_in_bbox(pt_r, bbox),
                                "max_existing_iou": max(compute_iou(box_r, ex) for ex in existing_crops),
                                "mean_logprob": float(res_r["mean_logprob"]),
                                "reused_from_unmodified_third": False,
                            }

                            failed_pts = [(float(c["point"][0]), float(c["point"][1])) for c in cands]
                            im_red_x = draw_red_x_markers(im_rgb, failed_pts)
                            box_rx = select_recovery_crop(
                                attn_grid,
                                img_size,
                                existing_crops,
                                centers_grid,
                                b3_scores,
                                mode="red_x",
                                iou_threshold=float(args.iou_threshold),
                            )
                            res_rx = engine.run_crop_pass(im_red_x, box_rx, instr, resize=True)
                            pt_rx = [int(res_rx["point"][0]), int(res_rx["point"][1])]
                            methods_out["red_x"] = {
                                "crop_box": list(box_rx),
                                "point_rec": pt_rx,
                                "in_bbox": is_in_bbox(pt_rx, bbox),
                                "max_existing_iou": max(compute_iou(box_rx, ex) for ex in existing_crops),
                                "mean_logprob": float(res_rx["mean_logprob"]),
                                "reused_from_unmodified_third": False,
                            }

                    row = {
                        "sample_id": sid,
                        "app_group": rec["app_group"],
                        "fold": int(rec["fold"]),
                        "split_role": rec["split_role"],
                        "img_filename": rec["img_filename"],
                        "instruction": instr,
                        "target_bbox": bbox,
                        "is_type_c": bool(is_tc),
                        "type_c_covered": bool(rec.get("type_c_covered", False)),
                        "s_old": float(s_old),
                        "old_best_slot": old_best_slot,
                        "old_best_in_bbox": bool(old_best_in_bbox),
                        "methods": methods_out,
                    }
                    p1_done[sid] = row
                    ckpt_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if idx % 20 == 0 or idx == len(todo_p1):
                        ckpt_f.flush()
                        write_status(args.status_file, "running", f"Phase 1 (8B): {idx}/{len(todo_p1)}")
                        print(f"[b2_1] Phase 1 progress {idx}/{len(todo_p1)}", flush=True)
                        if args.drive_dir:
                            (args.drive_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                            shutil.copy2(phase1_ckpt, args.drive_dir / "checkpoints" / phase1_ckpt.name)

            peak_8b_mb = float(torch.cuda.max_memory_allocated() / (1024**2))
            engine._original_model().clear_captured_states()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        else:
            peak_8b_mb = 0.0

        # Phase 2: 2B Critic scoring (`crop500`)
        write_status(args.status_file, "running", "Phase 2: scoring recovery points with 2B Critic")
        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        download_model_with_retry(MODEL_2B_ID, dir_2b)
        torch.cuda.reset_peak_memory_stats()
        scorer = CriticScorer.from_pretrained(
            str(dir_2b),
            view_mode="gui_actor_native_crop500",
            attn_implementation="sdpa",
            torch_dtype="bfloat16",
            device_map="cuda:0",
        )

        all_rows = [p1_done[str(r["sample_id"])] for r in type_c_recs + low_conf_non_tc]
        score_refs: list[tuple[dict[str, Any], str]] = []
        batch_items: list[tuple[Any, tuple[float, float], str]] = []
        opened_imgs: list[Any] = []

        # Score in chunks of 20 samples to keep memory bounded
        for start in range(0, len(all_rows), 20):
            chunk = all_rows[start : start + 20]
            batch_items.clear()
            score_refs.clear()
            opened_imgs.clear()
            for row in chunk:
                im_rgb = Image.open(DATA_DIR / "images" / row["img_filename"]).convert("RGB")
                opened_imgs.append(im_rgb)
                for mname, mdata in row["methods"].items():
                    batch_items.append((im_rgb, tuple(mdata["point_rec"]), row["instruction"]))
                    score_refs.append((row, mname))
            res_list = scorer.score_batch(batch_items, batch_size=8, view_mode="gui_actor_native_crop500")
            for (row, mname), sc in zip(score_refs, res_list):
                row["methods"][mname]["b3_margin_new"] = float(sc["margin_all"])
                row["methods"][mname]["b3_s_new"] = float(sc["prob_all"])
            for im_rgb in opened_imgs:
                im_rgb.close()

        peak_2b_mb = float(torch.cuda.max_memory_allocated() / (1024**2))
        del scorer
        gc.collect()
        torch.cuda.empty_cache()

        tc_rows = [p1_done[str(r["sample_id"])] for r in type_c_recs]
        non_tc_rows = [p1_done[str(r["sample_id"])] for r in low_conf_non_tc]

        non_tc_delta_count = 0
        non_tc_accepted = 0
        non_tc_broken = 0
        non_tc_rescued = 0
        for row in non_tc_rows:
            m = row["methods"]["gaussian_soft_suppression"]
            accepted = float(m["b3_s_new"]) > float(row["s_old"]) + float(args.delta_rec)
            if accepted:
                non_tc_accepted += 1
                diff = int(bool(m["in_bbox"])) - int(bool(row["old_best_in_bbox"]))
                non_tc_delta_count += diff
                if diff < 0:
                    non_tc_broken += 1
                elif diff > 0:
                    non_tc_rescued += 1

        methods_summary: dict[str, Any] = {}
        for mname in ("unmodified_third", "gaussian_soft_suppression", "random_retry", "red_x"):
            methods_summary[mname] = summarize_method_metrics(
                tc_rows,
                mname,
                delta_rec=float(args.delta_rec),
                total_dev_n=1061,
                non_tc_delta_count=non_tc_delta_count,
            )

        u_rescue = float(methods_summary["unmodified_third"]["oracle_rescue_rate"])
        g_rescue = float(methods_summary["gaussian_soft_suppression"]["oracle_rescue_rate"])
        g_net = float(methods_summary["gaussian_soft_suppression"]["net_accuracy_delta"])
        should_retain = (g_rescue >= 0.10) and (g_rescue > u_rescue) and (g_net > 0.0)
        decision = "PASS_RETAIN_RECOVER" if should_retain else "FALLBACK_VERIFY_SKIP"

        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": torch.cuda.get_device_name(0),
            "n_dev_total": 1061,
            "n_dev_type_c": 300,
            "covered": 160,
            "missed": 140,
            "delta_rec": float(args.delta_rec),
            "lam": float(args.lam),
            "sigma": float(args.sigma),
            "iou_threshold": float(args.iou_threshold),
            "tau_recover": float(args.tau_recover),
            "control_n": int(len(control_ids)),
            "non_tc_low_conf_check": {
                "n_checked": len(non_tc_rows),
                "accepted_count": non_tc_accepted,
                "rescued_count": non_tc_rescued,
                "broken_count": non_tc_broken,
                "net_delta_count": non_tc_delta_count,
            },
            "peak_vram_phase1_8b_mb": round(peak_8b_mb, 2),
            "peak_vram_phase2_2b_mb": round(peak_2b_mb, 2),
            "methods": methods_summary,
            "decision": decision,
        }

        out_json = ARTIFACTS_DIR / "gate2_recovery_dev.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        out_jsonl = ARTIFACTS_DIR / "dev_type_c_candidates.jsonl"
        with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for row in tc_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        if args.drive_dir:
            (args.drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_json, args.drive_dir / "artifacts" / out_json.name)
            shutil.copy2(out_jsonl, args.drive_dir / "artifacts" / out_jsonl.name)

        print(
            f"[b2_1] COMPLETE: decision={decision}, g_rescue={g_rescue:.4f}, u_rescue={u_rescue:.4f}, g_net={g_net:.4f}",
            flush=True,
        )
        write_status(args.status_file, "done", f"B2.1 complete: {decision}", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
