"""Colab Phase 2 Job 1: Train seeds 1024 & 2026 (Fold 0), Fold 1 calibration, and single-shot Fold 2 2B Holdout scoring.

Strict scientific discipline:
- Training uses ONLY Fold 0 (n=555) with identical hyperparameters to seed=42.
- Calibration (Temperature Scaling T*) uses ONLY Fold 1 (n=506).
- Holdout Fold 2 (n=520) is scored ONCE per frozen model (B3 zero-shot + seeds 42/1024/2026) with zero tuning.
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
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


WORK_VSR = Path("/content/vsr_work/projects/vsr")
DATA_DIR = Path("/content/data/screenspot-pro")
MODELS_DIR = Path("/content/models")
ARTIFACTS_DIR = Path("/content/vsr_artifacts/phase2_holdout")
MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"
VIEW_MODE = "gui_actor_native_crop500"
SEEDS_ALL = (42, 1024, 2026)
SEEDS_NEW = (1024, 2026)


class LRUImageStore:
    def __init__(self, images_root: Path, maxsize: int = 64) -> None:
        self.images_root = images_root
        self.maxsize = maxsize
        self._cache: OrderedDict[str, Any] = OrderedDict()

    def __getitem__(self, rel_path: str) -> Any:
        from PIL import Image

        if rel_path in self._cache:
            self._cache.move_to_end(rel_path)
            return self._cache[rel_path]
        full_p = self.images_root / rel_path
        if not full_p.is_file():
            raise FileNotFoundError(f"Missing required image: {full_p}")
        with Image.open(full_p) as im:
            rgb = im.convert("RGB")
        self._cache[rel_path] = rgb
        while len(self._cache) > self.maxsize:
            _, old = self._cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return rgb

    def close_all(self) -> None:
        while self._cache:
            _, old = self._cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass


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


def ensure_images_available(records: list[dict[str, Any]], drive_dir: Path | None) -> None:
    needed = sorted({str(r["img_filename"]) for r in records})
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

        print(f"[p2_1] Fetching ScreenSpot-Pro images ({len(missing)} missing) via snapshot_download...", flush=True)
        try:
            snapshot_download(
                "likaixin/ScreenSpot-Pro",
                repo_type="dataset",
                allow_patterns=["images/*.png", "images/*/*.png"],
                local_dir=str(DATA_DIR),
            )
        except Exception as exc:
            print(f"[p2_1] snapshot_download warning: {exc}; falling back to direct resolve.", flush=True)
        missing = [f for f in needed if not (img_root / f).is_file()]

    if missing:
        base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
        print(f"[p2_1] Direct-fetching {len(missing)} remaining images...", flush=True)
        wait = 5
        for idx, name in enumerate(missing, 1):
            target = img_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(8):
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
                print(f"[p2_1] Direct-fetch {idx}/{len(missing)}", flush=True)

    still_missing = [f for f in needed if not (img_root / f).is_file()]
    assert not still_missing, f"Still missing {len(still_missing)} images: {still_missing[:5]}"
    print(f"[p2_1] All {len(needed)} images verified present.", flush=True)


def download_model_with_retry(model_id: str, local_dir: Path, retries: int = 4) -> str:
    from huggingface_hub import HfApi, snapshot_download

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if not (local_dir / "config.json").is_file():
                snapshot_download(model_id, local_dir=str(local_dir))
            rev = HfApi().model_info(model_id).sha or "unknown"
            return str(rev)
        except Exception as exc:
            last_err = exc
            print(f"[p2_1] Model download retry {attempt}/{retries} for {model_id}: {exc}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"Failed downloading {model_id}: {last_err}")


def score_records(
    *,
    tag: str,
    model_path: str,
    adapter_dir: Path | None,
    records: list[dict[str, Any]],
    batch_size: int = 16,
    t_opt: float | None = None,
    status_file: Path | None = None,
) -> list[dict[str, Any]]:
    import torch
    from PIL import Image

    sys.path.insert(0, str(WORK_VSR))
    from src.critic import CriticScorer
    from src.train_critic import apply_temperature_scaling

    scorer = CriticScorer.from_pretrained(
        model_path,
        adapter_path=str(adapter_dir) if adapter_dir is not None else None,
        view_mode=VIEW_MODE,
        attn_implementation="sdpa",
        torch_dtype="bfloat16",
        device_map="cuda:0",
    )

    rows_out: list[dict[str, Any]] = []
    chunk_size = 16
    for chunk_start in range(0, len(records), chunk_size):
        chunk_recs = records[chunk_start : chunk_start + chunk_size]
        chunk_items: list[tuple[Any, tuple[int, int], str]] = []
        chunk_meta: list[dict[str, Any]] = []
        opened_imgs: list[Any] = []

        for rec in chunk_recs:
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
        scored_all = scorer.score_batch(chunk_items, batch_size=batch_size, view_mode=VIEW_MODE)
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
                entry: dict[str, Any] = {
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
                if t_opt is not None:
                    entry["calibrated_prob"] = float(apply_temperature_scaling([float(sc["margin_all"])], float(t_opt))[0])
                slot_out[sname] = entry

            row = {
                "sample_id": str(rec["sample_id"]),
                "app_group": str(rec["app_group"]),
                "fold": int(rec["fold"]),
                "split_role": str(rec["split_role"]),
                "variant": tag,
                "unique_points_evaluated": len(unique_keys),
                "latency_ms": float(chunk_ms * frac),
                "slots": slot_out,
            }
            if t_opt is not None:
                row["t_opt"] = float(t_opt)
            validate_all_finite(row)
            rows_out.append(row)

        if (chunk_start // chunk_size) % 8 == 0 or len(rows_out) == len(records):
            msg = f"{tag}: {len(rows_out)}/{len(records)}"
            print(f"[p2_1] {msg}", flush=True)
            if status_file is not None:
                write_status(status_file, "running", msg)

    del scorer
    gc.collect()
    torch.cuda.empty_cache()
    return rows_out


def fit_fold1_calibration(fold1_rows: list[dict[str, Any]]) -> dict[str, Any]:
    sys.path.insert(0, str(WORK_VSR))
    from src.train_critic import (
        apply_temperature_scaling,
        compute_binary_calibration_metrics,
        fit_temperature_scaling,
    )

    f1_margins: list[float] = []
    f1_labels: list[int] = []
    f1_raw_correct = 0
    for row in fold1_rows:
        assert int(row["fold"]) == 1
        slots = row["slots"]
        best_slot = max(("full", "sub1", "sub2"), key=lambda k: float(slots[k]["logit_margin"]))
        if bool(slots[best_slot]["in_bbox"]):
            f1_raw_correct += 1
        seen: dict[tuple[int, int], tuple[float, int]] = {}
        for sname in ("full", "sub1", "sub2", "centroid"):
            sd = slots[sname]
            rkey = (int(sd["rounded_point"][0]), int(sd["rounded_point"][1]))
            lbl = 1 if bool(sd["in_bbox"]) else 0
            if rkey not in seen:
                seen[rkey] = (float(sd["logit_margin"]), lbl)
            elif lbl == 1:
                seen[rkey] = (float(sd["logit_margin"]), 1)
        for mv, lv in seen.values():
            f1_margins.append(mv)
            f1_labels.append(lv)

    cal_fit = fit_temperature_scaling(f1_margins, f1_labels)
    t_opt = float(cal_fit["temperature"])
    probs_before = apply_temperature_scaling(f1_margins, 1.0)
    probs_after = apply_temperature_scaling(f1_margins, t_opt)
    m_before = compute_binary_calibration_metrics(probs_before, f1_labels)
    m_after = compute_binary_calibration_metrics(probs_after, f1_labels)
    for row in fold1_rows:
        row["t_opt"] = t_opt
        for sd in row["slots"].values():
            sd["calibrated_prob"] = float(apply_temperature_scaling([float(sd["logit_margin"])], t_opt)[0])
        validate_all_finite(row)

    return {
        "fold1_samples": len(fold1_rows),
        "fold1_unique_candidates": len(f1_margins),
        "t_opt": t_opt,
        "fold1_selection_acc_raw3": float(f1_raw_correct) / float(len(fold1_rows)),
        "fold1_auroc": float(m_after["auroc"]),
        "fold1_auprc": float(m_after["auprc"]),
        "fold1_nll_before": float(m_before["nll"]),
        "fold1_nll_after": float(m_after["nll"]),
        "fold1_ece_before": float(m_before["ece"]),
        "fold1_ece_after": float(m_after["ece"]),
        "fold1_brier_before": float(m_before["brier"]),
        "fold1_brier_after": float(m_after["brier"]),
    }


def save_jsonl_atomic(rows: list[dict[str, Any]], path: Path, drive_mirror: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jsonl")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            validate_all_finite(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    if drive_mirror is not None:
        drive_mirror.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, drive_mirror)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Job 1: 3-Seed LoRA Training, Fold 1 Calibration, Fold 2 2B Holdout")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    args = parser.parse_args()

    write_status(args.status_file, "running", "initializing Phase 2 Job 1")
    try:
        ensure_packages()
        import torch

        sys.path.insert(0, str(WORK_VSR))
        from src.train_critic import LORA_ALPHA, LORA_R, train_critic_lora

        all_path = WORK_VSR / "artifacts" / "all_candidates.jsonl"
        all_records = [json.loads(ln) for ln in all_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(all_records) == 1581, f"Expected 1581 records, got {len(all_records)}"

        fold0_recs = [r for r in all_records if int(r["fold"]) == 0]
        fold1_recs = [r for r in all_records if int(r["fold"]) == 1]
        fold2_recs = [r for r in all_records if int(r["fold"]) == 2]
        assert len(fold0_recs) == 555 and len(fold1_recs) == 506 and len(fold2_recs) == 520

        # Verify strict app disjointness
        g0 = {r["app_group"] for r in fold0_recs}
        g1 = {r["app_group"] for r in fold1_recs}
        g2 = {r["app_group"] for r in fold2_recs}
        assert not (g0 & g2) and not (g1 & g2) and not (g0 & g1)

        b3_dev_path = WORK_VSR / "artifacts" / "dev_b3_logits.jsonl"
        b3_by_id = {
            str(r["sample_id"]): r
            for r in (json.loads(ln) for ln in b3_dev_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }
        assert len(b3_by_id) == 1061

        write_status(args.status_file, "running", "ensuring 1581 images present")
        ensure_images_available(all_records, args.drive_dir)

        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        rev_2b = download_model_with_retry(MODEL_2B_ID, dir_2b)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        ckpts_root = ARTIFACTS_DIR / "checkpoints"
        ckpts_root.mkdir(parents=True, exist_ok=True)
        drive_p2 = (args.drive_dir / "phase2_holdout") if args.drive_dir else None

        # Copy uploaded seed=42 checkpoint into phase2_holdout/checkpoints for uniform handling
        seed42_src = WORK_VSR / "artifacts" / "checkpoints" / f"{VIEW_MODE}_seed42"
        seed42_dst = ckpts_root / f"{VIEW_MODE}_seed42"
        assert (seed42_src / "adapter_model.safetensors").is_file(), f"Missing uploaded seed42 adapter: {seed42_src}"
        shutil.copytree(seed42_src, seed42_dst, dirs_exist_ok=True)

        # Load existing seed42 Fold 1 calibration summary from uploaded Phase 1 artifact
        p1_cal_path = WORK_VSR / "artifacts" / "dev_variant_summary_gui_actor_native_crop500.json"
        p1_cal = json.loads(p1_cal_path.read_text(encoding="utf-8"))

        cal_3seed: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": torch.cuda.get_device_name(0),
            "model_id": MODEL_2B_ID,
            "model_revision": rev_2b,
            "view_mode": VIEW_MODE,
            "seeds": {},
        }
        cal_3seed["seeds"]["42"] = {
            "seed": 42,
            "t_opt": float(p1_cal["t_opt"]),
            "fold1_auroc": float(p1_cal["fold1_auroc"]),
            "fold1_auprc": float(p1_cal["fold1_auprc"]),
            "fold1_selection_acc_raw3": float(p1_cal["fold1_selection_acc_raw3"]),
            "fold1_nll_before": float(p1_cal["fold1_nll_before"]),
            "fold1_nll_after": float(p1_cal["fold1_nll_after"]),
            "fold1_ece_before": float(p1_cal["fold1_ece_before"]),
            "fold1_ece_after": float(p1_cal["fold1_ece_after"]),
            "fold1_brier_before": float(p1_cal["fold1_brier_before"]),
            "fold1_brier_after": float(p1_cal["fold1_brier_after"]),
            "train_time_sec": float(p1_cal["train_time_sec"]),
            "source": "phase1_reused",
        }

        image_store = LRUImageStore(DATA_DIR / "images", maxsize=64)

        # Step A + B: Train seeds 1024 and 2026 on Fold 0 ONLY, then calibrate independently on Fold 1 ONLY
        for seed in SEEDS_NEW:
            ckpt_dir = ckpts_root / f"{VIEW_MODE}_seed{seed}"
            drive_ckpt = (drive_p2 / "checkpoints" / ckpt_dir.name) if drive_p2 else None
            if (
                not (ckpt_dir / "adapter_model.safetensors").is_file()
                and drive_ckpt is not None
                and (drive_ckpt / "adapter_model.safetensors").is_file()
            ):
                shutil.copytree(drive_ckpt, ckpt_dir, dirs_exist_ok=True)

            if not (ckpt_dir / "adapter_model.safetensors").is_file():
                write_status(args.status_file, "running", f"Training seed={seed} on Fold 0")

                def _cb(ep: int, tot_ep: int, st: int, tot_st: int, avg_loss: float, _s: int = seed) -> None:
                    write_status(args.status_file, "running", f"Train seed={_s} ep {ep}/{tot_ep} step {st}/{tot_st} loss={avg_loss:.4f}")
                    print(f"[p2_1:seed{_s}] ep {ep}/{tot_ep} step {st}/{tot_st} loss={avg_loss:.4f}", flush=True)

                t0 = time.perf_counter()
                train_meta = train_critic_lora(
                    model_path=str(dir_2b),
                    fold0_records=fold0_recs,
                    images_by_path=image_store,
                    output_dir=ckpt_dir,
                    view_mode=VIEW_MODE,
                    b3_by_id=b3_by_id,
                    epochs=2,
                    batch_size=4,
                    grad_accum=4,
                    lr=5e-5,
                    seed=seed,
                    lora_r=LORA_R,
                    lora_alpha=LORA_ALPHA,
                    progress_callback=_cb,
                )
                train_sec = time.perf_counter() - t0
                image_store.close_all()
                gc.collect()
                torch.cuda.empty_cache()

                if drive_ckpt is not None:
                    shutil.copytree(ckpt_dir, drive_ckpt, dirs_exist_ok=True)
            else:
                train_meta = json.loads((ckpt_dir / "train_meta.json").read_text(encoding="utf-8"))
                train_sec = float(train_meta.get("train_time_sec", 0.0))
                print(f"[p2_1] Resumed existing checkpoint seed={seed}.", flush=True)

            # Evaluate on Fold 1 ONLY to fit independent T_opt
            f1_logits_path = ARTIFACTS_DIR / f"fold1_lora_seed{seed}_logits.jsonl"
            drive_f1_logits = (drive_p2 / f1_logits_path.name) if drive_p2 else None
            if not f1_logits_path.is_file() and drive_f1_logits is not None and drive_f1_logits.is_file():
                shutil.copy2(drive_f1_logits, f1_logits_path)

            if f1_logits_path.is_file():
                f1_rows = [json.loads(ln) for ln in f1_logits_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(f1_rows) != 506:
                    f1_rows = []
            else:
                f1_rows = []

            if not f1_rows:
                f1_rows = score_records(
                    tag=f"{VIEW_MODE}_seed{seed}_fold1",
                    model_path=str(dir_2b),
                    adapter_dir=ckpt_dir,
                    records=fold1_recs,
                    batch_size=args.eval_batch_size,
                    t_opt=None,
                    status_file=args.status_file,
                )

            cal_stats = fit_fold1_calibration(f1_rows)
            save_jsonl_atomic(f1_rows, f1_logits_path, drive_f1_logits)
            cal_stats["seed"] = seed
            cal_stats["train_time_sec"] = round(train_sec, 2)
            cal_stats["train_meta"] = train_meta
            cal_stats["source"] = "phase2_trained"
            cal_3seed["seeds"][str(seed)] = cal_stats
            print(
                f"[p2_1:seed{seed}] Fold1 AUROC={cal_stats['fold1_auroc']:.4f}, "
                f"Raw3={cal_stats['fold1_selection_acc_raw3']:.4f}, T_opt={cal_stats['t_opt']:.4f}, "
                f"ECE {cal_stats['fold1_ece_before']:.4f}->{cal_stats['fold1_ece_after']:.4f}",
                flush=True,
            )

        cal_path = ARTIFACTS_DIR / "fold1_calibration_3seed.json"
        cal_path.write_text(json.dumps(cal_3seed, indent=2), encoding="utf-8")
        if drive_p2 is not None:
            drive_p2.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cal_path, drive_p2 / cal_path.name)

        # Step C: Single-shot sealed Holdout (Fold 2, n=520) 2B scoring (B3 zero-shot + 3 trained seeds)
        # 1) B3 Zero-Shot Native GUI-Actor-Verifier-2B on Fold 2
        b3_h_path = ARTIFACTS_DIR / "holdout_b3_logits.jsonl"
        drive_b3_h = (drive_p2 / b3_h_path.name) if drive_p2 else None
        if not b3_h_path.is_file() and drive_b3_h is not None and drive_b3_h.is_file():
            shutil.copy2(drive_b3_h, b3_h_path)
        if not b3_h_path.is_file() or len([ln for ln in b3_h_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) != 520:
            b3_h_rows = score_records(
                tag="b3_native_zero_shot_holdout",
                model_path=str(dir_2b),
                adapter_dir=None,
                records=fold2_recs,
                batch_size=args.eval_batch_size,
                t_opt=1.0,
                status_file=args.status_file,
            )
            assert len(b3_h_rows) == 520
            save_jsonl_atomic(b3_h_rows, b3_h_path, drive_b3_h)

        # 2) Trained 3-Seed LoRA models (42, 1024, 2026) on Fold 2 using each seed's Fold 1 T_opt
        for seed in SEEDS_ALL:
            h_path = ARTIFACTS_DIR / f"holdout_lora_seed{seed}_logits.jsonl"
            drive_h = (drive_p2 / h_path.name) if drive_p2 else None
            if not h_path.is_file() and drive_h is not None and drive_h.is_file():
                shutil.copy2(drive_h, h_path)
            if h_path.is_file() and len([ln for ln in h_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) == 520:
                print(f"[p2_1] Resumed Fold 2 logits for seed={seed} (520/520).", flush=True)
                continue

            t_opt = float(cal_3seed["seeds"][str(seed)]["t_opt"])
            ckpt_dir = ckpts_root / f"{VIEW_MODE}_seed{seed}"
            h_rows = score_records(
                tag=f"{VIEW_MODE}_seed{seed}_holdout",
                model_path=str(dir_2b),
                adapter_dir=ckpt_dir,
                records=fold2_recs,
                batch_size=args.eval_batch_size,
                t_opt=t_opt,
                status_file=args.status_file,
            )
            assert len(h_rows) == 520
            save_jsonl_atomic(h_rows, h_path, drive_h)

        print("[p2_1] COMPLETE: 3-seed training, Fold 1 calibration, and Fold 2 2B holdout scoring done.", flush=True)
        write_status(args.status_file, "done", "p2_1 complete (3 seeds + Fold 2 2B 520/520)", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
