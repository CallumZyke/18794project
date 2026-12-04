"""Colab B2.2: seed=42 Hard-Negative LoRA Training (Fold 0) & Fold 1 Calibration + Ablations.

Trains BF16 LM-only LoRA (`r=16, alpha=32, lr=5e-5, bs=4, grad_accum=4`) strictly on
Fold 0 (n=555), validates and fits Temperature Scaling (T > 0) strictly on Fold 1
(n=506), evaluates all 1,061 Dev samples (zero Fold 2!) across:
  1. `gui_actor_native_crop500` (`microsoft/GUI-Actor-Verifier-2B`)
  2. `dual_view_crosshair` (`microsoft/GUI-Actor-Verifier-2B`)
  3. `no_mark_centered` (`microsoft/GUI-Actor-Verifier-2B`)
  4. Optional `--include-qwen3-2b`: `Qwen/Qwen3-VL-2B-Instruct` (`dual_view_crosshair`)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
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

MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"
MODEL_QWEN3_2B_ID = "Qwen/Qwen3-VL-2B-Instruct"


class LRUImageStore:
    """Bounded LRU image loader mapping `img_filename` -> PIL RGB Image."""

    def __init__(self, images_root: Path, maxsize: int = 64) -> None:
        from PIL import Image

        self._Image = Image
        self.images_root = images_root
        self.maxsize = max(8, int(maxsize))
        self._cache: OrderedDict[str, Any] = OrderedDict()

    def __getitem__(self, img_filename: str) -> Any:
        key = str(img_filename)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        p = self.images_root / key
        with self._Image.open(p) as im:
            rgb = im.convert("RGB")
        self._cache[key] = rgb
        while len(self._cache) > self.maxsize:
            _, old = self._cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return rgb

    def close_all(self) -> None:
        for im in self._cache.values():
            try:
                im.close()
            except Exception:
                pass
        self._cache.clear()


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
    # CRITICAL: uninstall torchao before importing peft to avoid ImportError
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
            print(f"[b2_2] Symlinked Drive images cache: {drive_imgs}", flush=True)

    missing = sorted(
        {str(r["img_filename"]) for r in samples if not (images_root / str(r["img_filename"])).is_file()}
    )
    if not missing:
        return
    base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
    print(f"[b2_2] Fetching {len(missing)} missing Dev images...", flush=True)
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
            print(f"[b2_2] download {repo_id} attempt {attempt} warning: {exc}", flush=True)
            if attempt == 5:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 300)
    return rev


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


def evaluate_dev_pool(
    *,
    variant_name: str,
    model_path: str,
    adapter_dir: Path,
    view_mode: str,
    dev_records: list[dict[str, Any]],
    type_c_rec_by_id: dict[str, dict[str, Any]],
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score all 1,061 Dev samples and fit Fold 1 Temperature Scaling."""
    import torch
    from PIL import Image

    sys.path.insert(0, str(WORK_VSR))
    from src.critic import CriticScorer
    from src.train_critic import (
        apply_temperature_scaling,
        compute_binary_calibration_metrics,
        fit_temperature_scaling,
    )

    scorer = CriticScorer.from_pretrained(
        model_path,
        adapter_path=str(adapter_dir),
        view_mode=view_mode,
        attn_implementation="sdpa",
        torch_dtype="bfloat16",
        device_map="cuda:0",
    )

    rows_out: list[dict[str, Any]] = []
    chunk_size = 12
    for chunk_start in range(0, len(dev_records), chunk_size):
        chunk_recs = dev_records[chunk_start : chunk_start + chunk_size]
        chunk_items: list[tuple[Any, tuple[int, int], str]] = []
        chunk_meta: list[dict[str, Any]] = []
        opened_imgs: list[Any] = []

        for rec in chunk_recs:
            sid = str(rec["sample_id"])
            img_p = DATA_DIR / "images" / rec["img_filename"]
            im_rgb = Image.open(img_p).convert("RGB")
            opened_imgs.append(im_rgb)

            cands = rec["candidates_raw"]
            cent = rec["mvp_centroid_candidate"]
            slots_raw: dict[str, tuple[list[float], bool]] = {
                "full": (cands[0]["point"], bool(cands[0]["in_bbox"])),
                "sub1": (cands[1]["point"], bool(cands[1]["in_bbox"])),
                "sub2": (cands[2]["point"], bool(cands[2]["in_bbox"])),
                "centroid": (cent["point"], bool(cent["in_bbox"])),
            }
            if sid in type_c_rec_by_id:
                tc_methods = type_c_rec_by_id[sid].get("methods", {})
                g_rec = tc_methods.get("gaussian_soft_suppression")
                if g_rec is not None:
                    slots_raw["rec"] = (g_rec["point_rec"], bool(g_rec["in_bbox"]))

            unique_keys: list[tuple[int, int]] = []
            slot_to_key: dict[str, tuple[int, int]] = {}
            for sname, (pt, _) in slots_raw.items():
                key = (int(round(float(pt[0]))), int(round(float(pt[1]))))
                slot_to_key[sname] = key
                if key not in unique_keys:
                    unique_keys.append(key)

            s_idx = len(chunk_items)
            for pt_key in unique_keys:
                chunk_items.append((im_rgb, pt_key, str(rec["instruction"])))
            e_idx = len(chunk_items)
            chunk_meta.append(
                {
                    "rec": rec,
                    "slots_raw": slots_raw,
                    "unique_keys": unique_keys,
                    "slot_to_key": slot_to_key,
                    "slice": (s_idx, e_idx),
                }
            )

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scored_all = scorer.score_batch(chunk_items, batch_size=batch_size, view_mode=view_mode)
        torch.cuda.synchronize()
        chunk_ms = (time.perf_counter() - t0) * 1000.0
        for im_rgb in opened_imgs:
            im_rgb.close()

        n_items = max(1, len(chunk_items))
        for meta in chunk_meta:
            rec = meta["rec"]
            s_idx, e_idx = meta["slice"]
            unique_keys = meta["unique_keys"]
            slot_to_key = meta["slot_to_key"]
            slots_raw = meta["slots_raw"]
            by_key = {k: sc for k, sc in zip(unique_keys, scored_all[s_idx:e_idx])}
            frac = float(len(unique_keys)) / float(n_items)

            slot_out: dict[str, Any] = {}
            for sname, (pt, in_bbox) in slots_raw.items():
                k = slot_to_key[sname]
                sc = by_key[k]
                slot_out[sname] = {
                    "point": [float(pt[0]), float(pt[1])],
                    "rounded_point": [k[0], k[1]],
                    "in_bbox": bool(in_bbox),
                    "pos_logsumexp": float(sc["pos_logsumexp"]),
                    "neg_logsumexp": float(sc["neg_logsumexp"]),
                    "logit_margin": float(sc["margin_all"]),
                    "official_true_false_margin": float(sc["margin_official"]),
                    "prob_all": float(sc["prob_all"]),
                    "prob_official": float(sc["prob_official"]),
                }
            row = {
                "sample_id": str(rec["sample_id"]),
                "app_group": str(rec["app_group"]),
                "fold": int(rec["fold"]),
                "split_role": str(rec["split_role"]),
                "variant": variant_name,
                "unique_points_evaluated": len(unique_keys),
                "latency_ms": float(chunk_ms * frac),
                "slots": slot_out,
            }
            validate_all_finite(row)
            rows_out.append(row)

        if (chunk_start // chunk_size) % 20 == 0:
            print(f"[b2_2:{variant_name}] Dev eval {len(rows_out)}/{len(dev_records)}", flush=True)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()

    # Fit Temperature Scaling strictly on Fold 1 deduplicated candidates (`full, sub1, sub2, centroid`)
    f1_margins: list[float] = []
    f1_labels: list[int] = []
    f1_full_margins: list[float] = []
    f1_full_labels: list[int] = []
    f1_raw_correct = 0
    f1_total = 0

    for row in rows_out:
        if int(row["fold"]) != 1:
            continue
        f1_total += 1
        slots = row["slots"]
        f1_full_margins.append(float(slots["full"]["logit_margin"]))
        f1_full_labels.append(1 if bool(slots["full"]["in_bbox"]) else 0)

        best_raw_slot = max(("full", "sub1", "sub2"), key=lambda k: float(slots[k]["logit_margin"]))
        if bool(slots[best_raw_slot]["in_bbox"]):
            f1_raw_correct += 1

        seen_pts: dict[tuple[int, int], tuple[float, int]] = {}
        for sname in ("full", "sub1", "sub2", "centroid"):
            sdata = slots[sname]
            rkey = (int(sdata["rounded_point"][0]), int(sdata["rounded_point"][1]))
            lbl = 1 if bool(sdata["in_bbox"]) else 0
            if rkey not in seen_pts:
                seen_pts[rkey] = (float(sdata["logit_margin"]), lbl)
            elif lbl == 1:
                seen_pts[rkey] = (float(sdata["logit_margin"]), 1)
        for m_val, lbl_val in seen_pts.values():
            f1_margins.append(m_val)
            f1_labels.append(lbl_val)

    cal_fit = fit_temperature_scaling(f1_margins, f1_labels)
    t_opt = float(cal_fit["temperature"])
    cal_full_fit = fit_temperature_scaling(f1_full_margins, f1_full_labels)

    probs_before = apply_temperature_scaling(f1_margins, 1.0)
    probs_after = apply_temperature_scaling(f1_margins, t_opt)
    metrics_before = compute_binary_calibration_metrics(probs_before, f1_labels)
    metrics_after = compute_binary_calibration_metrics(probs_after, f1_labels)

    # Annotate every slot in rows_out with calibrated_prob using Fold 1 t_opt
    for row in rows_out:
        row["t_opt"] = t_opt
        for sdata in row["slots"].values():
            sdata["calibrated_prob"] = float(apply_temperature_scaling([float(sdata["logit_margin"])], t_opt)[0])
        validate_all_finite(row)

    summary = {
        "variant": variant_name,
        "model_path": model_path,
        "view_mode": view_mode,
        "fold1_samples": f1_total,
        "fold1_unique_candidates": len(f1_margins),
        "t_opt": t_opt,
        "t_opt_full_only": float(cal_full_fit["temperature"]),
        "fold1_selection_acc_raw3": float(f1_raw_correct) / float(max(1, f1_total)),
        "fold1_auroc": float(metrics_after["auroc"]),
        "fold1_auprc": float(metrics_after["auprc"]),
        "fold1_nll_before": float(metrics_before["nll"]),
        "fold1_nll_after": float(metrics_after["nll"]),
        "fold1_ece_before": float(metrics_before["ece"]),
        "fold1_ece_after": float(metrics_after["ece"]),
        "fold1_brier_before": float(metrics_before["brier"]),
        "fold1_brier_after": float(metrics_after["brier"]),
        "before_calibration": metrics_before,
        "after_calibration": metrics_after,
    }
    return rows_out, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab B2.2: seed=42 Hard-Negative LoRA Training & Fold 1 Calibration")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-qwen3-2b", action="store_true")
    args = parser.parse_args()

    write_status(args.status_file, "running", "starting B2.2 LoRA training")
    try:
        ensure_packages()
        import torch

        sys.path.insert(0, str(WORK_VSR))
        from src.train_critic import (
            LORA_ALPHA,
            LORA_R,
            build_train_val_splits,
            train_critic_lora,
            validate_no_fold2,
        )

        splits = json.loads((WORK_VSR / "configs" / "splits.json").read_text(encoding="utf-8"))
        dev_path = WORK_VSR / "artifacts" / "dev_candidates.jsonl"
        dev_records = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(dev_records) == 1061
        validate_no_fold2(dev_records, splits_path=WORK_VSR / "configs" / "splits.json")
        fold0_recs, fold1_recs = build_train_val_splits(dev_records, splits_path=WORK_VSR / "configs" / "splits.json")
        assert len(fold0_recs) == 555 and len(fold1_recs) == 506

        b3_path = WORK_VSR / "artifacts" / "dev_b3_logits.jsonl"
        if not b3_path.is_file() and args.drive_dir is not None:
            b3_path = args.drive_dir / "artifacts" / "dev_b3_logits.jsonl"
        b3_rows = [json.loads(ln) for ln in b3_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        validate_no_fold2(b3_rows, splits_path=WORK_VSR / "configs" / "splits.json")
        b3_by_id = {str(r["sample_id"]): r for r in b3_rows}

        # Load Type C recovery candidates if synced or produced in ARTIFACTS_DIR
        type_c_rec_by_id: dict[str, dict[str, Any]] = {}
        for cand_p in (
            ARTIFACTS_DIR / "dev_type_c_candidates.jsonl",
            WORK_VSR / "artifacts" / "dev_type_c_candidates.jsonl",
            (args.drive_dir / "artifacts" / "dev_type_c_candidates.jsonl") if args.drive_dir else Path("/nonexistent"),
        ):
            if cand_p.is_file():
                tc_rows = [json.loads(ln) for ln in cand_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                validate_no_fold2(tc_rows, splits_path=WORK_VSR / "configs" / "splits.json")
                type_c_rec_by_id = {str(r["sample_id"]): r for r in tc_rows}
                print(f"[b2_2] Loaded {len(type_c_rec_by_id)} Type C recovery points from {cand_p}", flush=True)
                break

        ensure_images_available(dev_records, args.drive_dir)
        image_store = LRUImageStore(DATA_DIR / "images", maxsize=64)

        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        rev_2b = download_model_with_retry(MODEL_2B_ID, dir_2b)

        variant_specs: list[dict[str, Any]] = [
            {
                "name": "gui_actor_native_crop500",
                "short_key": "native",
                "model_id": MODEL_2B_ID,
                "model_dir": dir_2b,
                "revision": rev_2b,
                "view_mode": "gui_actor_native_crop500",
                "eval_bs": 12,
                "required": True,
            },
            {
                "name": "dual_view_crosshair",
                "short_key": "dual_view",
                "model_id": MODEL_2B_ID,
                "model_dir": dir_2b,
                "revision": rev_2b,
                "view_mode": "dual_view_crosshair",
                "eval_bs": 8,
                "required": True,
            },
            {
                "name": "no_mark_centered",
                "short_key": "no_mark",
                "model_id": MODEL_2B_ID,
                "model_dir": dir_2b,
                "revision": rev_2b,
                "view_mode": "no_mark_centered",
                "eval_bs": 12,
                "required": True,
            },
        ]

        if args.include_qwen3_2b:
            dir_q3 = MODELS_DIR / "Qwen3-VL-2B-Instruct"
            try:
                rev_q3 = download_model_with_retry(MODEL_QWEN3_2B_ID, dir_q3)
                variant_specs.append(
                    {
                        "name": "qwen3_vl_2b_dual_view",
                        "short_key": "qwen3_vl_2b",
                        "model_id": MODEL_QWEN3_2B_ID,
                        "model_dir": dir_q3,
                        "revision": rev_q3,
                        "view_mode": "dual_view_crosshair",
                        "eval_bs": 8,
                        "required": False,
                    }
                )
            except Exception as exc:
                print(f"[b2_2] WARNING: Qwen3-VL-2B download failed ({exc}); skipping optional control.", flush=True)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        ckpts_root = ARTIFACTS_DIR / "checkpoints"
        ckpts_root.mkdir(parents=True, exist_ok=True)

        ablation_results: dict[str, Any] = {}
        logits_by_variant: dict[str, list[dict[str, Any]]] = {}

        for spec in variant_specs:
            vname = spec["name"]
            skey = spec["short_key"]
            ckpt_dir = ckpts_root / f"{vname}_seed{args.seed}"
            logits_out_path = ARTIFACTS_DIR / f"dev_variant_logits_{vname}.jsonl"
            summary_cache_path = ARTIFACTS_DIR / f"dev_variant_summary_{vname}.json"

            # Check Drive or local resume
            drive_ckpt_dir = (args.drive_dir / "checkpoints" / f"{vname}_seed{args.seed}") if args.drive_dir else None
            drive_logits_path = (args.drive_dir / "artifacts" / logits_out_path.name) if args.drive_dir else None
            drive_summary_path = (args.drive_dir / "artifacts" / summary_cache_path.name) if args.drive_dir else None

            if (
                not (ckpt_dir / "adapter_model.safetensors").is_file()
                and drive_ckpt_dir is not None
                and (drive_ckpt_dir / "adapter_model.safetensors").is_file()
            ):
                shutil.copytree(drive_ckpt_dir, ckpt_dir, dirs_exist_ok=True)
            if not logits_out_path.is_file() and drive_logits_path is not None and drive_logits_path.is_file():
                shutil.copy2(drive_logits_path, logits_out_path)
            if not summary_cache_path.is_file() and drive_summary_path is not None and drive_summary_path.is_file():
                shutil.copy2(drive_summary_path, summary_cache_path)

            if (
                (ckpt_dir / "adapter_config.json").is_file()
                and (ckpt_dir / "adapter_model.safetensors").is_file()
                and logits_out_path.is_file()
                and summary_cache_path.is_file()
            ):
                cached_rows = [json.loads(ln) for ln in logits_out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(cached_rows) == 1061:
                    print(f"[b2_2] Resuming completed variant {vname} from cache.", flush=True)
                    logits_by_variant[vname] = cached_rows
                    ablation_results[skey] = json.loads(summary_cache_path.read_text(encoding="utf-8"))
                    continue

            try:
                write_status(args.status_file, "running", f"Training {vname} (Fold 0)")
                print(f"[b2_2] Training variant={vname} ({spec['model_id']}, view={spec['view_mode']})", flush=True)

                def _cb(ep: int, tot_ep: int, st: int, tot_st: int, avg_loss: float) -> None:
                    write_status(
                        args.status_file,
                        "running",
                        f"Train {vname} ep {ep}/{tot_ep} step {st}/{tot_st} loss={avg_loss:.4f}",
                    )
                    print(f"[b2_2:{vname}] ep {ep}/{tot_ep} step {st}/{tot_st} loss={avg_loss:.4f}", flush=True)

                t0 = time.perf_counter()
                train_meta = train_critic_lora(
                    model_path=str(spec["model_dir"]),
                    fold0_records=fold0_recs,
                    images_by_path=image_store,
                    output_dir=ckpt_dir,
                    view_mode=spec["view_mode"],
                    b3_by_id=b3_by_id,
                    epochs=int(args.epochs),
                    batch_size=int(args.batch_size),
                    grad_accum=int(args.grad_accum),
                    lr=float(args.lr),
                    seed=int(args.seed),
                    lora_r=LORA_R,
                    lora_alpha=LORA_ALPHA,
                    progress_callback=_cb,
                )
                train_sec = time.perf_counter() - t0
                image_store.close_all()
                gc.collect()
                torch.cuda.empty_cache()

                write_status(args.status_file, "running", f"Evaluating {vname} on Dev Pool (1061)")
                rows_out, eval_summary = evaluate_dev_pool(
                    variant_name=vname,
                    model_path=str(spec["model_dir"]),
                    adapter_dir=ckpt_dir,
                    view_mode=spec["view_mode"],
                    dev_records=dev_records,
                    type_c_rec_by_id=type_c_rec_by_id,
                    batch_size=int(spec["eval_bs"]),
                )
                eval_summary["short_key"] = skey
                eval_summary["model_id"] = spec["model_id"]
                eval_summary["model_revision"] = spec["revision"]
                eval_summary["train_time_sec"] = round(train_sec, 2)
                eval_summary["train_meta"] = train_meta

                with logits_out_path.open("w", encoding="utf-8", newline="\n") as f:
                    for row in rows_out:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                summary_cache_path.write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")

                logits_by_variant[vname] = rows_out
                ablation_results[skey] = eval_summary

                if args.drive_dir:
                    (args.drive_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
                    (args.drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
                    shutil.copytree(ckpt_dir, args.drive_dir / "checkpoints" / ckpt_dir.name, dirs_exist_ok=True)
                    shutil.copy2(logits_out_path, args.drive_dir / "artifacts" / logits_out_path.name)
                    shutil.copy2(summary_cache_path, args.drive_dir / "artifacts" / summary_cache_path.name)

                print(
                    f"[b2_2:{vname}] DONE: Fold1 AUROC={eval_summary['fold1_auroc']:.4f}, "
                    f"NLL {eval_summary['fold1_nll_before']:.4f}->{eval_summary['fold1_nll_after']:.4f}, "
                    f"T_opt={eval_summary['t_opt']:.4f}",
                    flush=True,
                )
            except Exception as exc:
                if spec["required"]:
                    raise
                print(f"[b2_2] Optional variant {vname} failed cleanly: {exc}", flush=True)
                ablation_results[skey] = {
                    "variant": vname,
                    "model_id": spec["model_id"],
                    "view_mode": spec["view_mode"],
                    "status": "failed_optional",
                    "error": str(exc),
                }

        # Select winning variant strictly on Fold 1 (`native`, `dual_view`, `no_mark`, or optional `qwen3_vl_2b`)
        scored_candidates = [
            (skey, res)
            for skey, res in ablation_results.items()
            if isinstance(res, dict) and "fold1_auroc" in res and "t_opt" in res
        ]
        assert scored_candidates, "No trained variants completed successfully"
        best_skey, best_res = max(
            scored_candidates,
            key=lambda kv: (float(kv[1]["fold1_auroc"]), -float(kv[1]["fold1_nll_after"])),
        )
        winning_variant = str(best_res["variant"])
        winning_rows = logits_by_variant[winning_variant]
        assert len(winning_rows) == 1061

        # Write canonical winning Dev logits (`seed42_lora_dev_logits.jsonl`)
        win_logits_path = ARTIFACTS_DIR / "seed42_lora_dev_logits.jsonl"
        with win_logits_path.open("w", encoding="utf-8", newline="\n") as f:
            for row in winning_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Write canonical Fold 1 calibration & ablation summary (NO temperature<=0 keys!)
        cal_summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": torch.cuda.get_device_name(0),
            "seed": int(args.seed),
            "lora_r": LORA_R,
            "lora_alpha": LORA_ALPHA,
            "dtype": "bfloat16",
            "fold_0_train_samples": len(fold0_recs),
            "fold_1_val_samples": len(fold1_recs),
            "dev_total_samples": len(dev_records),
            "winning_short_key": best_skey,
            "winning_variant": winning_variant,
            "t_opt": float(best_res["t_opt"]),
            "variants": ablation_results,
            "native": ablation_results["native"],
            "dual_view": ablation_results["dual_view"],
            "no_mark": ablation_results["no_mark"],
        }
        if "qwen3_vl_2b" in ablation_results:
            cal_summary["qwen3_vl_2b"] = ablation_results["qwen3_vl_2b"]

        validate_all_finite(cal_summary)
        cal_path = ARTIFACTS_DIR / "seed42_fold1_calibration_and_ablations.json"
        cal_path.write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")

        if args.drive_dir:
            (args.drive_dir / "artifacts").mkdir(parents=True, exist_ok=True)
            shutil.copy2(win_logits_path, args.drive_dir / "artifacts" / win_logits_path.name)
            shutil.copy2(cal_path, args.drive_dir / "artifacts" / cal_path.name)

        print(
            f"[b2_2] COMPLETE: winner={winning_variant} (Fold1 AUROC={best_res['fold1_auroc']:.4f}, t_opt={best_res['t_opt']:.4f})",
            flush=True,
        )
        write_status(args.status_file, "done", f"B2.2 complete: winner={winning_variant}", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
