"""Colab VSR 1.5 Real GPU Suite: Live Demo Co-Residency, Stage Profiling & Zoom Ablation.

Strictly Dev-Only (`fold in (0, 1)`, `split_role == "dev"`):
  - Exp G1: Co-resident 8B + 2B (`seed42` LoRA) VRAM proof & 3 Curated Dev Cases
    (`pycharm_macos_20`, `word_macos_57`, `blender_windows_24`) via `demo.app` with
    `enable_progressive_exit=False` and `enable_progressive_exit=True`.
  - Exp G2: CUDA-synchronized fine-grained stage profiling (Preprocess, ViT, LLM Prefill,
    Autoregressive Decode, Postprocess), Layer-24 `,` hook overhead test (n=12), and true
    online pipeline wall-clock + Refinement Overhead on 24 stratified Fold 1 samples
    (3 per Fold-1 app) for `Single-View`, `MVP-Merged`, `B4+B2`, `VSR (tau=0.77)`, and
    `Progressive VSR (tau_1=0.77, tau_2=0.57)`.
  - Exp G3: Paired Crop vs. Zoom Resolution Ablation (`1.0x`, `1.5x`, `2.0x`) on 45
    stratified Fold 1 samples (15 `both_correct` + 15 `rescued_by_mvp` + 15 `both_wrong`
    with `type_c_covered=True`), reusing cached `subimage_1` & `subimage_2` crop boxes
    and scoring with the co-resident `seed42` 2B Critic (`temperature=1.391955`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.util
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
from typing import Any, Sequence

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np


WORK_VSR = Path("/content/vsr_work/projects/vsr")
WORK_MVP = Path("/content/vsr_work/18794project/third_party/MVP")
DATA_DIR = Path("/content/data/screenspot-pro")
MODELS_DIR = Path("/content/models")
ARTIFACTS_DIR = Path("/content/vsr_artifacts/v15_colab")

MODEL_8B_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"
VIEW_MODE = "gui_actor_native_crop500"

T_OPT_SEED42 = 1.391955
TAU_EXIT_FROZEN = 0.77
TAU_MID_TUNED = 0.57
TAU_MID_CONSERVATIVE = 0.77
B4_LOGPROB_THR_FROZEN = -0.167
B2_AGREE_PX = 14.0
ZOOM_LEVELS: tuple[float, ...] = (1.0, 1.5, 2.0)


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
        [sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"],
        check=False,
    )
    pkgs = [
        "transformers==4.57.1",
        "qwen-vl-utils",
        "accelerate",
        "huggingface_hub",
        "peft",
        "scipy",
    ]
    if importlib.util.find_spec("gradio") is None:
        pkgs.append("gradio")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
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


def stable_sigmoid_temp(logit: float, temperature: float) -> float:
    z = max(-60.0, min(60.0, float(logit) / float(temperature)))
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def point_in_bbox(point: Sequence[float], bbox: Sequence[float]) -> bool:
    px, py = float(point[0]), float(point[1])
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return x1 <= px <= x2 and y1 <= py <= y2


def summarize_ms(vals: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("summarize_ms received empty list")
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "mean_s": float(np.mean(arr) / 1000.0),
        "median_s": float(np.median(arr) / 1000.0),
        "p95_s": float(np.percentile(arr) / 1000.0) if arr.size == 1 else float(np.percentile(arr, 95) / 1000.0),
    }


def _sample_num_key(rec: dict[str, Any]) -> tuple[str, int, str]:
    sid = str(rec["sample_id"])
    parts = sid.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return (parts[0], int(parts[1]), sid)
    return (sid, 0, sid)


def load_strict_dev_records(vsr_root: Path = WORK_VSR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load `dev_candidates.jsonl` and strictly verify zero non-Dev leakage."""
    splits = json.loads((vsr_root / "configs" / "splits.json").read_text(encoding="utf-8"))
    dev_groups = set(splits["dev_groups"])
    expected_dev = int(splits["expected_counts"]["dev"])
    expected_f1 = int(splits["expected_counts"]["fold_1"])

    dev_path = vsr_root / "artifacts" / "dev_candidates.jsonl"
    records = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(records) == expected_dev, f"Expected {expected_dev} Dev records, got {len(records)}"

    fold1_records: list[dict[str, Any]] = []
    for rec in records:
        f_id = int(rec["fold"])
        role = str(rec["split_role"])
        grp = str(rec["app_group"])
        assert f_id in (0, 1) and role == "dev", f"Invalid split record: {rec.get('sample_id')}"
        assert grp in dev_groups, f"Unexpected app_group: {grp}"
        if f_id == 1:
            fold1_records.append(rec)

    assert len(fold1_records) == expected_f1, f"Expected {expected_f1} Fold 1 records, got {len(fold1_records)}"
    return records, fold1_records


def select_g2_stratified_24(fold1_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 24 stratified Fold 1 samples = 3 deterministic samples per Fold-1 app (8 apps)."""
    by_app: dict[str, list[dict[str, Any]]] = {}
    for rec in fold1_records:
        assert int(rec["fold"]) == 1
        by_app.setdefault(str(rec["app_group"]), []).append(rec)

    apps = sorted(by_app.keys())
    assert len(apps) == 8, f"Expected 8 Fold-1 apps, got {len(apps)}"
    picked: list[dict[str, Any]] = []
    for app in apps:
        rows = sorted(by_app[app], key=_sample_num_key)
        n = len(rows)
        for idx in (0, n // 2, n - 1):
            picked.append(rows[idx])
    assert len(picked) == 24 and len({r["sample_id"] for r in picked}) == 24
    return picked


def select_g3_stratified_45(
    fold1_records: Sequence[dict[str, Any]],
    prefer_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select 45 stratified Fold 1 samples: 15 both_correct + 15 rescued_by_mvp + 15 both_wrong (type_c_covered)."""
    prefer = prefer_ids or set()
    apps = sorted({str(r["app_group"]) for r in fold1_records})
    assert len(apps) == 8, f"Expected 8 Fold-1 apps, got {len(apps)}"

    by_app: dict[str, list[dict[str, Any]]] = {}
    for app in apps:
        app_rows = [r for r in fold1_records if str(r["app_group"]) == app]
        app_rows.sort(key=lambda r: (0 if str(r["sample_id"]) in prefer else 1, *_sample_num_key(r)))
        by_app[app] = app_rows

    def _round_robin_stratum(pred_fn: Any, target_k: int, stratum_label: str) -> list[dict[str, Any]]:
        buckets = [[r for r in by_app[app] if pred_fn(r)] for app in apps]
        total_avail = sum(len(b) for b in buckets)
        if total_avail < target_k:
            raise ValueError(f"Insufficient Fold 1 samples for {stratum_label}: need {target_k}, have {total_avail}")
        chosen: list[dict[str, Any]] = []
        cursor = 0
        while len(chosen) < target_k:
            b = buckets[cursor % len(buckets)]
            if b:
                rec = b.pop(0)
                rec_copy = dict(rec)
                rec_copy["g3_stratum"] = stratum_label
                chosen.append(rec_copy)
            cursor += 1
        return chosen

    s_bc = _round_robin_stratum(lambda r: str(r["error_type"]) == "both_correct", 15, "both_correct")
    s_rm = _round_robin_stratum(lambda r: str(r["error_type"]) == "rescued_by_mvp", 15, "rescued_by_mvp")
    s_tc = _round_robin_stratum(
        lambda r: str(r["error_type"]) == "both_wrong" and bool(r.get("type_c_covered")),
        15,
        "both_wrong_type_c_covered",
    )

    combined = s_bc + s_rm + s_tc
    assert len(combined) == 45
    assert len({r["sample_id"] for r in combined}) == 45
    assert all(int(r["fold"]) == 1 for r in combined)
    return combined


def mvp_knn_select(
    candidates: Sequence[dict[str, Any]],
    consistency_threshold: int = 14,
) -> dict[str, Any]:
    """Exact MVP mutual-L_inf (`<= 14px`) clique clustering + group size & coverage tie-break."""
    if not candidates:
        raise ValueError("mvp_knn_select requires at least one candidate")

    def _close(p1: Sequence[float], p2: Sequence[float]) -> bool:
        return abs(float(p1[0]) - float(p2[0])) <= consistency_threshold and abs(
            float(p1[1]) - float(p2[1])
        ) <= consistency_threshold

    groups: list[list[dict[str, Any]]] = []
    assigned: set[int] = set()
    for i in range(len(candidates)):
        if i in assigned:
            continue
        grp = [candidates[i]]
        grp_idx = [i]
        assigned.add(i)
        for j in range(len(candidates)):
            if j in assigned:
                continue
            if all(_close(candidates[k]["point"], candidates[j]["point"]) for k in grp_idx):
                grp.append(candidates[j])
                grp_idx.append(j)
                assigned.add(j)
        groups.append(grp)

    def _cov(c: dict[str, Any]) -> float:
        v = c.get("coverage", 0)
        return 0.0 if isinstance(v, str) else float(v or 0.0)

    groups.sort(key=lambda g: len(g), reverse=True)
    scored = [
        (idx, float(len(g)) + (sum(_cov(p) for p in g) / float(len(g))) / 1000.0, g)
        for idx, g in enumerate(groups)
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    best_group = scored[0][2]
    best_pred = max(best_group, key=_cov)
    return {
        "point": [int(round(float(best_pred["point"][0]))), int(round(float(best_pred["point"][1])))],
        "selected_stage": str(best_pred.get("stage", "unknown")),
        "largest_group_size": len(best_group),
    }


def ensure_needed_dev_images(
    rel_filenames: Sequence[str],
    drive_dir: Path | None,
) -> dict[str, Any]:
    """Fetch only the ~55 unique Dev/Fold-1 PNGs needed by G1+G2+G3 (Drive cache first, then HF direct)."""
    from PIL import Image

    t0 = time.perf_counter()
    needed = sorted({str(f) for f in rel_filenames if str(f).strip()})
    img_root = DATA_DIR / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    from_local = 0
    from_drive = 0
    from_hf = 0

    missing: list[str] = []
    for rel in needed:
        if (img_root / rel).is_file():
            from_local += 1
        else:
            missing.append(rel)

    if missing and drive_dir is not None and drive_dir.is_dir():
        drive_roots = [
            drive_dir / "screenspot_images",
            drive_dir / "images",
            drive_dir / "cache" / "images",
            drive_dir / "cache" / "screenspot_images",
        ]
        still: list[str] = []
        for rel in missing:
            copied = False
            for droot in drive_roots:
                src = droot / rel
                if src.is_file():
                    dst = img_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    from_drive += 1
                    copied = True
                    break
            if not copied:
                still.append(rel)
        missing = still

    if missing:
        base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"

        def _fetch_one(rel_name: str) -> str:
            target = img_root / rel_name
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(target.suffix + ".part")
            url = base_url + urllib.parse.quote(rel_name, safe="/")
            wait = 2.0
            for attempt in range(1, 8):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "vsr-colab-suite/1.5"})
                    with urllib.request.urlopen(req, timeout=45) as resp, part.open("wb") as out_f:
                        shutil.copyfileobj(resp, out_f)
                    with Image.open(part) as im_chk:
                        im_chk.verify()
                    os.replace(part, target)
                    if drive_dir is not None and drive_dir.is_dir():
                        try:
                            d_dst = drive_dir / "screenspot_images" / rel_name
                            d_dst.parent.mkdir(parents=True, exist_ok=True)
                            if not d_dst.is_file():
                                shutil.copy2(target, d_dst)
                        except Exception:
                            pass
                    return rel_name
                except Exception as exc:
                    if attempt == 7:
                        raise RuntimeError(f"Failed fetching {rel_name}: {exc}") from exc
                    time.sleep(wait)
                    wait = min(wait * 2.0, 30.0)
            return rel_name

        print(f"[v15_gpu] Fetching {len(missing)} Dev/Fold-1 PNGs directly from HF...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, rel) for rel in missing]
            for fut in as_completed(futs):
                _ = fut.result()
                from_hf += 1

    still_missing = [rel for rel in needed if not (img_root / rel).is_file()]
    assert not still_missing, f"Missing required Dev images: {still_missing[:5]}"
    elapsed = time.perf_counter() - t0
    print(
        f"[v15_gpu] Verified {len(needed)} unique Dev/Fold-1 images in {elapsed:.2f}s "
        f"(local={from_local}, drive={from_drive}, hf={from_hf}).",
        flush=True,
    )
    return {
        "unique_images_total": len(needed),
        "from_local_cache": from_local,
        "from_drive_cache": from_drive,
        "fetched_from_hf": from_hf,
        "fetch_elapsed_sec": round(float(elapsed), 3),
    }


def download_model_with_retry(repo_id: str, local_dir: Path) -> str:
    from huggingface_hub import HfApi, snapshot_download

    rev = "unknown"
    try:
        rev = str(HfApi().model_info(repo_id).sha)
    except Exception:
        pass

    if (local_dir / "config.json").is_file():
        existing_st = list(local_dir.glob("*.safetensors"))
        if existing_st:
            return rev

    wait = 15
    for attempt in range(1, 6):
        try:
            snapshot_download(repo_id, local_dir=str(local_dir), max_workers=4)
            return rev
        except Exception as exc:
            print(f"[v15_gpu] download {repo_id} attempt {attempt}/5 warning: {exc}", flush=True)
            if attempt == 5:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 120)
    return rev


MAX_PIXELS_CORESIDENT_L4_SAFE = 3200 * 1800  # 5,760,000 px: fits 8B+2B 100% co-resident on 22.03 GiB ECC L4


def _move_critic_device(critic: Any, target_device: str) -> None:
    """Safely move CriticScorer model across CPU/CUDA after stripping Accelerate dispatch hooks."""
    import torch

    c_mod = getattr(critic, "model", None)
    if c_mod is None:
        return
    try:
        from accelerate.hooks import remove_hook_from_submodules  # type: ignore

        remove_hook_from_submodules(c_mod)
    except Exception:
        pass
    for obj in (
        c_mod,
        getattr(c_mod, "base_model", None),
        getattr(getattr(c_mod, "base_model", None), "model", None),
    ):
        if obj is not None and hasattr(obj, "hf_device_map"):
            try:
                delattr(obj, "hf_device_map")
            except Exception:
                pass
    c_mod.to(target_device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_full_pass_coresident_safe(
    engine: Any,
    critic: Any,
    im_rgb: Any,
    instr: str,
    max_new_tokens: int = 32,
) -> tuple[dict[str, Any], float, float]:
    """Run `engine.run_full_pass` with CUDA-synced timing and 22.03 GiB ECC L4 5K/6K guard."""
    import gc
    import torch

    orig_model = engine._original_model()
    orig_model.clear_captured_states()
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
    px_count = int(im_rgb.width) * int(im_rgb.height)

    def _parked_run() -> tuple[dict[str, Any], float, float]:
        torch.cuda.synchronize()
        tp0 = time.perf_counter()
        _move_critic_device(critic, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        park_out_ms = (time.perf_counter() - tp0) * 1000.0

        t0 = time.perf_counter()
        res = engine.run_full_pass(im_rgb, instr, max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        f_ms = (time.perf_counter() - t0) * 1000.0

        tp1 = time.perf_counter()
        orig_model.clear_captured_states()
        gc.collect()
        torch.cuda.empty_cache()
        _move_critic_device(critic, "cuda:0")
        torch.cuda.synchronize()
        park_in_ms = (time.perf_counter() - tp1) * 1000.0
        return res, f_ms, park_out_ms + park_in_ms

    if total_gib < 23.5 and px_count > 5_200_000:
        return _parked_run()

    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = engine.run_full_pass(im_rgb, instr, max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        f_ms = (time.perf_counter() - t0) * 1000.0
        orig_model.clear_captured_states()
        return res, f_ms, 0.0
    except torch.OutOfMemoryError:
        orig_model.clear_captured_states()
        gc.collect()
        torch.cuda.empty_cache()
        return _parked_run()


def run_exp_g1_demo_coresidency(
    demo_app: Any,
    dir_8b: Path,
    dir_2b: Path,
    seed42_dir: Path,
) -> tuple[dict[str, Any], Any, Any]:
    """Exp G1: Co-resident 8B + 2B (`seed42` LoRA) VRAM proof & 3 Curated Dev Cases."""
    import gc
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    os.environ["SCREENSPOT_PRO_IMAGE_DIR"] = str(DATA_DIR / "images")

    t_load0 = time.perf_counter()
    preload_info = demo_app.preload_models(
        use_mock=False,
        run_warmup=True,
        grounder_model_path=str(dir_8b),
        critic_model_path=str(dir_2b),
        critic_lora_path=str(seed42_dir),
    )
    torch.cuda.synchronize()
    preload_wall_ms = (time.perf_counter() - t_load0) * 1000.0

    active_key = demo_app._ACTIVE_GPU_KEY
    backend = demo_app._CACHED_BACKENDS[active_key]
    engine = backend.grounder
    critic = backend.critic
    orig_model = engine._original_model()

    # Verify both 8B and 2B reside 100% on CUDA GPU
    grounder_devices = sorted({str(p.device) for p in engine.model.parameters()})
    critic_devices = sorted({str(p.device) for p in critic.model.parameters()})
    if any("cpu" in d or "meta" in d for d in critic_devices):
        _move_critic_device(critic, "cuda:0")
        torch.cuda.synchronize()
        critic_devices = sorted({str(p.device) for p in critic.model.parameters()})

    assert all(d.startswith("cuda") for d in grounder_devices), f"8B not fully on CUDA: {grounder_devices}"
    assert all(d.startswith("cuda") for d in critic_devices), f"2B not fully on CUDA: {critic_devices}"

    orig_model.clear_captured_states()
    gc.collect()
    torch.cuda.empty_cache()

    props = torch.cuda.get_device_properties(0)
    total_vram_bytes = int(props.total_memory)
    total_vram_gib = total_vram_bytes / (1024.0**3)
    vram_after_preload = {
        "total_gpu_vram_bytes": total_vram_bytes,
        "total_gpu_vram_mb": round(total_vram_bytes / (1024.0 * 1024.0), 2),
        "total_gpu_vram_gib": round(total_vram_gib, 3),
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2),
        "max_allocated_preload_warmup_mb": round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2),
        "preload_and_warmup_ms": round(preload_wall_ms, 2),
        "grounder_devices": grounder_devices,
        "critic_devices": critic_devices,
        "co_resident_on_single_gpu": True,
        "critic_lora_mounted": str(preload_info.get("critic_lora_path") or ""),
    }

    # Direct zero-swap co-resident forward proof on 2560x1440 (both 8B & 2B locked on cuda:0 simultaneously)
    ex_qhd = demo_app.CURATED_EXAMPLES[1]
    im_qhd, _ = demo_app.resolve_example_image(ex_qhd, image_dir=DATA_DIR / "images", max_pixels=demo_app.MAX_PIXELS_8B)
    torch.cuda.reset_peak_memory_stats()
    qhd_full = engine.run_full_pass(im_qhd, ex_qhd["instruction"], max_new_tokens=32)
    orig_model.clear_captured_states()
    _ = critic.score_candidate(im_qhd, qhd_full["point"], ex_qhd["instruction"], view_mode=VIEW_MODE)
    torch.cuda.synchronize()
    static_coresident_qhd_peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    static_coresident_qhd_reserved_mb = round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
    vram_after_preload["static_coresident_qhd_forward_peak_allocated_mb"] = static_coresident_qhd_peak_mb
    vram_after_preload["static_coresident_qhd_forward_reserved_mb"] = static_coresident_qhd_reserved_mb
    gc.collect()
    torch.cuda.empty_cache()

    torch.cuda.reset_peak_memory_stats()
    curated_runs: list[dict[str, Any]] = []
    ecc_5k_note: dict[str, Any] = {"triggered": False}

    def _exec_curated_one(ex: dict[str, Any], img_in: Any, img_source: str, prog_flag: bool, clamp_cap: int) -> dict[str, Any]:
        orig_w, orig_h = int(ex["img_size"][0]), int(ex["img_size"][1])
        clamp_w, clamp_h = img_in.size
        sx_inv = float(orig_w) / float(clamp_w)
        sy_inv = float(orig_h) / float(clamp_h)

        orig_model.clear_captured_states()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = demo_app.run_inference(
            image=img_in,
            instruction=ex["instruction"],
            enable_recover=False,
            tau_exit=demo_app.DEFAULT_TAU_EXIT,
            tau_recover=demo_app.DEFAULT_TAU_RECOVER,
            delta_rec=demo_app.DEFAULT_DELTA_REC,
            temperature=demo_app.DEFAULT_TEMPERATURE,
            enable_progressive_exit=prog_flag,
            tau_mid=demo_app.DEFAULT_TAU_MID,
            use_mock=False,
            example_meta=ex,
        )
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        peak_so_far_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        res_mb = round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
        orig_model.clear_captured_states()
        gc.collect()
        torch.cuda.empty_cache()

        pt_clamped = [int(res["final_point"][0]), int(res["final_point"][1])]
        pt_orig = [int(round(pt_clamped[0] * sx_inv)), int(round(pt_clamped[1] * sy_inv))]
        scaled_ex = demo_app._scale_example_meta(ex, (clamp_w, clamp_h))
        in_bbox_clamped = bool(point_in_bbox(pt_clamped, scaled_ex["target_bbox"]))
        in_bbox_orig = bool(point_in_bbox(pt_orig, ex["target_bbox"]))

        cand_summary = [
            {
                "stage": str(c["stage"]),
                "point_clamped": [int(c["point"][0]), int(c["point"][1])],
                "logit": round(float(c["logit"]), 4),
                "score": round(float(c["score"]), 4),
                "in_bbox": bool(c["in_bbox"]) if c["in_bbox"] is not None else None,
            }
            for c in res["candidates"]
        ]
        return {
            "sample_id": str(ex["sample_id"]),
            "app_group": str(ex["app_group"]),
            "fold": int(ex["fold"]),
            "error_type": str(ex["error_type"]),
            "instruction": str(ex["instruction"]),
            "image_source": img_source,
            "effective_max_pixels": int(clamp_cap),
            "original_size": [orig_w, orig_h],
            "clamped_size": [clamp_w, clamp_h],
            "enable_progressive_exit": prog_flag,
            "tau_exit": float(demo_app.DEFAULT_TAU_EXIT),
            "tau_mid": float(demo_app.DEFAULT_TAU_MID),
            "temperature": float(demo_app.DEFAULT_TEMPERATURE),
            "branch": str(res["branch"]),
            "calls_8b": int(res["calls_8b"]),
            "calls_2b": int(res["calls_2b"]),
            "predicted_point_clamped": pt_clamped,
            "predicted_point_orig_px": pt_orig,
            "target_bbox_clamped": list(scaled_ex["target_bbox"]),
            "target_bbox_orig_px": list(ex["target_bbox"]),
            "in_bbox": in_bbox_clamped,
            "in_bbox_orig_px": in_bbox_orig,
            "wall_clock_cuda_sync_ms": round(float(wall_ms), 2),
            "pipeline_total_latency_ms": round(float(res["total_latency_ms"]), 2),
            "refinement_overhead_ms": round(float(res["telemetry"]["refinement_overhead_ms"]), 2),
            "stage_latency_ms": {k: round(float(v), 2) for k, v in res["latency_ms"].items()},
            "candidates": cand_summary,
            "vram_max_allocated_so_far_mb": peak_so_far_mb,
            "vram_reserved_mb": res_mb,
        }

    # Run Case 2 & Case 3 first at full MAX_PIXELS_8B, then Case 1 (5K Retina) with 8.85M probe + 5.76M fallback if ECC L4
    ordered_indices = [1, 2, 0]
    temp_by_sid: dict[str, list[dict[str, Any]]] = {}

    for ex_idx in ordered_indices:
        ex = demo_app.CURATED_EXAMPLES[ex_idx]
        sid = str(ex["sample_id"])
        assert int(ex["fold"]) in (0, 1) and str(ex["split_role"]) == "dev"
        img_default, img_source = demo_app.resolve_example_image(
            ex,
            image_dir=DATA_DIR / "images",
            max_pixels=demo_app.MAX_PIXELS_8B,
        )
        assert img_source != "synthetic_dev_render", f"Curated example {sid} fell back to synthetic render!"

        active_img = img_default
        active_cap = int(demo_app.MAX_PIXELS_8B)
        rows_for_ex: list[dict[str, Any]] = []

        for prog_flag in (False, True):
            try:
                row = _exec_curated_one(ex, active_img, img_source, prog_flag, active_cap)
            except torch.OutOfMemoryError as oom_exc:
                orig_model.clear_captured_states()
                gc.collect()
                torch.cuda.empty_cache()
                ecc_5k_note = {
                    "triggered": True,
                    "sample_id": sid,
                    "default_max_pixels_attempted": int(demo_app.MAX_PIXELS_8B),
                    "safe_coresident_max_pixels": int(MAX_PIXELS_CORESIDENT_L4_SAFE),
                    "usable_vram_gib": round(total_vram_gib, 3),
                    "explanation": (
                        "GCP L4 enables ECC (~1.97 GiB reserved), exposing 22.03 GiB usable VRAM; "
                        "co-resident 8B (16.34 GiB) + 2B LoRA (4.21 GiB) leaves ~1.48 GiB for activations, "
                        "fitting <=5.76M px (3200x1800) 100% on CUDA without OOM."
                    ),
                    "oom_msg_head": str(oom_exc)[:220],
                }
                print(f"[G1] 5K {sid} hit 22.03 GiB ECC ceiling at 8.85M px; switching to 3200x1800 (5.76M px) co-resident cap...", flush=True)
                active_cap = int(MAX_PIXELS_CORESIDENT_L4_SAFE)
                active_img, _ = demo_app.resolve_example_image(
                    ex,
                    image_dir=DATA_DIR / "images",
                    max_pixels=active_cap,
                )
                row = _exec_curated_one(ex, active_img, img_source, prog_flag, active_cap)

            rows_for_ex.append(row)
            print(
                f"[G1] {sid} (prog={prog_flag}, cap={active_cap}): branch={row['branch']} "
                f"calls={row['calls_8b']}x8B+{row['calls_2b']}x2B "
                f"in_bbox={row['in_bbox']} wall={row['wall_clock_cuda_sync_ms']:.1f}ms "
                f"peak_alloc={row['vram_max_allocated_so_far_mb']:.1f}MB",
                flush=True,
            )
        temp_by_sid[sid] = rows_for_ex

    for ex in demo_app.CURATED_EXAMPLES:
        curated_runs.extend(temp_by_sid[str(ex["sample_id"])])

    # Also test Case 3 with Gate-2 Recover enabled to verify 4x8B+4x2B peak VRAM fits without OOM
    ex3 = demo_app.CURATED_EXAMPLES[2]
    img3, _ = demo_app.resolve_example_image(ex3, image_dir=DATA_DIR / "images", max_pixels=demo_app.MAX_PIXELS_8B)
    orig_model.clear_captured_states()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res_rec = demo_app.run_inference(
        image=img3,
        instruction=ex3["instruction"],
        enable_recover=True,
        enable_progressive_exit=False,
        use_mock=False,
        example_meta=ex3,
    )
    torch.cuda.synchronize()
    rec_wall_ms = (time.perf_counter() - t0) * 1000.0
    orig_model.clear_captured_states()
    gc.collect()
    torch.cuda.empty_cache()

    peak_inference_alloc_bytes = int(torch.cuda.max_memory_allocated())
    reserved_inference_bytes = int(torch.cuda.memory_reserved())

    g1_out = {
        "vram_after_preload": vram_after_preload,
        "vram_during_live_demo_inference": {
            "max_memory_allocated_bytes": peak_inference_alloc_bytes,
            "max_memory_allocated_mb": round(peak_inference_alloc_bytes / (1024.0 * 1024.0), 2),
            "max_memory_allocated_gib": round(peak_inference_alloc_bytes / (1024.0**3), 3),
            "memory_reserved_bytes": reserved_inference_bytes,
            "memory_reserved_mb": round(reserved_inference_bytes / (1024.0 * 1024.0), 2),
            "memory_reserved_gib": round(reserved_inference_bytes / (1024.0**3), 3),
            "total_gpu_vram_mb": vram_after_preload["total_gpu_vram_mb"],
            "headroom_below_total_vram_mb": round(
                vram_after_preload["total_gpu_vram_mb"] - (peak_inference_alloc_bytes / (1024.0 * 1024.0)), 2
            ),
            "fits_24gb_l4_without_oom": bool(peak_inference_alloc_bytes <= total_vram_bytes),
            "ecc_5k_resolution_ceiling_note": ecc_5k_note,
        },
        "curated_cases": curated_runs,
        "case3_gate2_recover_stress_test": {
            "sample_id": str(ex3["sample_id"]),
            "branch": str(res_rec["branch"]),
            "calls_8b": int(res_rec["calls_8b"]),
            "calls_2b": int(res_rec["calls_2b"]),
            "final_point": [int(res_rec["final_point"][0]), int(res_rec["final_point"][1])],
            "wall_clock_cuda_sync_ms": round(float(rec_wall_ms), 2),
        },
    }
    validate_all_finite(g1_out)
    if any("cpu" in str(p.device) for p in critic.model.parameters()):
        _move_critic_device(critic, "cuda:0")
        torch.cuda.synchronize()
    return g1_out, engine, critic


def run_exp_g2_stage_profiling_and_online(
    engine: Any,
    critic: Any,
    g2_samples: Sequence[dict[str, Any]],
    status_file: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Exp G2: CUDA-synced stage breakdown (n=24), hook overhead (n=12), and online pipeline wall-clock (n=24)."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import LogitsProcessor, LogitsProcessorList

    from src.mvp_engine import (
        IM_END_TOKEN_ID,
        VISION_END_TOKEN_ID,
        VISION_START_TOKEN_ID,
        compute_attention_metrics,
        extract_coordinates,
        rank_attention_regions,
        rescale_crop_point,
    )

    import gc

    orig_model = engine._original_model()
    visual_mod = orig_model.visual if hasattr(orig_model, "visual") else orig_model.model.visual
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)

    # During G2.1 & G2.2 pure-8B profiling, park 2B in host RAM on 22.03 GiB ECC L4 so 6K/5K full passes have full headroom
    parked_2b_for_g2_prof = False
    if total_vram_gib < 23.5:
        _move_critic_device(critic, "cpu")
        orig_model.clear_captured_states()
        gc.collect()
        torch.cuda.empty_cache()
        parked_2b_for_g2_prof = True

    class StepTimingLogitsProcessor(LogitsProcessor):
        def __init__(self) -> None:
            self.step_ts: list[float] = []

        def reset(self) -> None:
            self.step_ts.clear()

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            torch.cuda.synchronize()
            self.step_ts.append(time.perf_counter())
            return scores

    hook_ts: dict[str, float] = {"vit_t0": 0.0, "vit_t1": 0.0}

    def _vis_pre_hook(_mod: Any, _inp: Any) -> None:
        torch.cuda.synchronize()
        hook_ts["vit_t0"] = time.perf_counter()

    def _vis_post_hook(_mod: Any, _inp: Any, _out: Any) -> None:
        torch.cuda.synchronize()
        hook_ts["vit_t1"] = time.perf_counter()

    # ------------------------------------------------------------------
    # Part G2.1: Fine-Grained Stage Breakdown (Full Pass vs 2.0x Crop Pass)
    # ------------------------------------------------------------------
    write_status(status_file, "running", "G2.1 stage profiling (24 Fold 1 samples)")
    step_timer = StepTimingLogitsProcessor()
    h_pre = visual_mod.register_forward_pre_hook(_vis_pre_hook)
    h_post = visual_mod.register_forward_hook(_vis_post_hook)

    full_stage_rows: list[dict[str, Any]] = []
    crop_stage_rows: list[dict[str, Any]] = []

    try:
        # 1 warmup iteration with hooks installed
        with Image.open(DATA_DIR / "images" / g2_samples[0]["img_filename"]) as w_im:
            w_rgb = w_im.convert("RGB")
        step_timer.reset()
        orig_model.clear_captured_states()
        w_inp, _ = engine._prepare_inputs(w_rgb, g2_samples[0]["instruction"])
        with torch.no_grad():
            _ = orig_model.generate(
                **w_inp,
                max_new_tokens=32,
                do_sample=False,
                temperature=0.0,
                use_cache=True,
                pad_token_id=IM_END_TOKEN_ID,
                logits_processor=LogitsProcessorList([step_timer]),
            )

        for idx, rec in enumerate(g2_samples, 1):
            sid = str(rec["sample_id"])
            instr = str(rec["instruction"])
            with Image.open(DATA_DIR / "images" / rec["img_filename"]) as im:
                im_rgb = im.convert("RGB")
            width, height = im_rgb.size

            # (A) Full Pass fine-grained stages
            orig_model.clear_captured_states()
            step_timer.reset()
            hook_ts["vit_t0"] = hook_ts["vit_t1"] = 0.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            inputs, (rw, rh) = engine._prepare_inputs(im_rgb, instr)
            torch.cuda.synchronize()
            t_pre = time.perf_counter()

            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.no_grad():
                gen = orig_model.generate(
                    **inputs,
                    max_new_tokens=32,
                    do_sample=False,
                    temperature=0.0,
                    use_cache=True,
                    pad_token_id=IM_END_TOKEN_ID,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=LogitsProcessorList([step_timer]),
                )
                captured = orig_model.get_captured_states()
            torch.cuda.synchronize()
            t_gen = time.perf_counter()

            gen_ids = [gen.sequences[0, prompt_len:]]
            raw_out = engine.processor.batch_decode(
                gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )[0]
            _ = extract_coordinates(raw_out)
            _, num_gen_tok = engine._extract_mean_logprob(gen, prompt_len)
            h_grid = max(1, rh // 32)
            w_grid = max(1, rw // 32)
            q_st = captured.get("query_states")
            k_st = captured.get("key_states")
            if q_st is not None and k_st is not None:
                in_ids = inputs["input_ids"][0]
                ist = int(torch.where(in_ids.eq(VISION_START_TOKEN_ID))[0][0].item())
                ien = int(torch.where(in_ids.eq(VISION_END_TOKEN_ID))[0][0].item())
                sc = torch.matmul(q_st, k_st.transpose(-2, -1)) / math.sqrt(q_st.shape[-1])
                aw = F.softmax(sc.squeeze(2), dim=-1).max(dim=1)[0]
                vis_a = aw[0, ist + 1 : ien]
                if int(vis_a.numel()) == h_grid * w_grid:
                    grid_np = vis_a.detach().float().cpu().numpy().reshape(h_grid, w_grid).astype(np.float64)
                    _ = compute_attention_metrics(grid_np)
            torch.cuda.synchronize()
            t_end = time.perf_counter()

            pre_ms = (t_pre - t0) * 1000.0
            vit_ms = (hook_ts["vit_t1"] - hook_ts["vit_t0"]) * 1000.0
            t_first = step_timer.step_ts[0] if step_timer.step_ts else t_gen
            ttft_gen_ms = (t_first - t_pre) * 1000.0
            llm_prefill_ms = max(0.0, ttft_gen_ms - vit_ms)
            decode_ms = max(0.0, (t_gen - t_first) * 1000.0)
            post_ms = (t_end - t_gen) * 1000.0
            tot_ms = (t_end - t0) * 1000.0
            decode_steps = max(1, len(step_timer.step_ts) - 1)

            full_stage_rows.append(
                {
                    "sample_id": sid,
                    "app_group": str(rec["app_group"]),
                    "fold": int(rec["fold"]),
                    "img_size": [width, height],
                    "resized_size": [rw, rh],
                    "visual_tokens": int(h_grid * w_grid),
                    "prompt_tokens": prompt_len,
                    "generated_steps": len(step_timer.step_ts),
                    "coord_tokens": int(num_gen_tok),
                    "preprocess_ms": pre_ms,
                    "vit_ms": vit_ms,
                    "ttft_gen_ms": ttft_gen_ms,
                    "llm_prefill_ms": llm_prefill_ms,
                    "decode_ms": decode_ms,
                    "decode_ms_per_step": decode_ms / float(decode_steps),
                    "postprocess_attn_ms": post_ms,
                    "total_ms": tot_ms,
                }
            )

            # (B) 2.0x Crop Pass fine-grained stages (using subimage_1 box)
            box1 = tuple(int(v) for v in rec["candidates_raw"][1]["region"])
            step_timer.reset()
            hook_ts["vit_t0"] = hook_ts["vit_t1"] = 0.0

            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            sub = im_rgb.crop(box1)
            sub = sub.resize((sub.width * 2, sub.height * 2))
            c_inputs, (cw, ch) = engine._prepare_inputs(sub, instr)
            torch.cuda.synchronize()
            tc_pre = time.perf_counter()

            c_prompt_len = int(c_inputs["input_ids"].shape[1])
            with torch.no_grad():
                c_gen = orig_model.generate(
                    **c_inputs,
                    max_new_tokens=32,
                    do_sample=False,
                    temperature=0.0,
                    use_cache=True,
                    pad_token_id=IM_END_TOKEN_ID,
                    return_dict_in_generate=True,
                    output_scores=True,
                    logits_processor=LogitsProcessorList([step_timer]),
                )
            torch.cuda.synchronize()
            tc_gen = time.perf_counter()

            c_ids = [c_gen.sequences[0, c_prompt_len:]]
            c_raw = engine.processor.batch_decode(
                c_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
            )[0]
            cpx, cpy = extract_coordinates(c_raw)
            _ = rescale_crop_point(cpx, cpy, box1, resize_2x=True)
            _, c_num_tok = engine._extract_mean_logprob(c_gen, c_prompt_len)
            torch.cuda.synchronize()
            tc_end = time.perf_counter()

            c_pre_ms = (tc_pre - tc0) * 1000.0
            c_vit_ms = (hook_ts["vit_t1"] - hook_ts["vit_t0"]) * 1000.0
            c_t_first = step_timer.step_ts[0] if step_timer.step_ts else tc_gen
            c_ttft_gen_ms = (c_t_first - tc_pre) * 1000.0
            c_llm_prefill_ms = max(0.0, c_ttft_gen_ms - c_vit_ms)
            c_decode_ms = max(0.0, (tc_gen - c_t_first) * 1000.0)
            c_post_ms = (tc_end - tc_gen) * 1000.0
            c_tot_ms = (tc_end - tc0) * 1000.0
            c_decode_steps = max(1, len(step_timer.step_ts) - 1)

            crop_stage_rows.append(
                {
                    "sample_id": sid,
                    "app_group": str(rec["app_group"]),
                    "fold": int(rec["fold"]),
                    "crop_box": list(box1),
                    "resized_size": [cw, ch],
                    "visual_tokens": int(max(1, cw // 32) * max(1, ch // 32)),
                    "prompt_tokens": c_prompt_len,
                    "generated_steps": len(step_timer.step_ts),
                    "coord_tokens": int(c_num_tok),
                    "preprocess_ms": c_pre_ms,
                    "vit_ms": c_vit_ms,
                    "ttft_gen_ms": c_ttft_gen_ms,
                    "llm_prefill_ms": c_llm_prefill_ms,
                    "decode_ms": c_decode_ms,
                    "decode_ms_per_step": c_decode_ms / float(c_decode_steps),
                    "postprocess_ms": c_post_ms,
                    "total_ms": c_tot_ms,
                }
            )
            if idx % 6 == 0 or idx == len(g2_samples):
                write_status(status_file, "running", f"G2.1 stage profiling {idx}/{len(g2_samples)}")
                print(
                    f"[G2.1] {idx}/{len(g2_samples)} | full={tot_ms:.1f}ms (ViT={vit_ms:.1f}, prefill={llm_prefill_ms:.1f}, dec={decode_ms:.1f}) "
                    f"| crop2x={c_tot_ms:.1f}ms (ViT={c_vit_ms:.1f}, prefill={c_llm_prefill_ms:.1f}, dec={c_decode_ms:.1f})",
                    flush=True,
                )
    finally:
        h_pre.remove()
        h_post.remove()

    def _summarize_stage_table(rows: list[dict[str, Any]], post_key: str) -> dict[str, Any]:
        tot_mean = float(np.mean([r["total_ms"] for r in rows]))
        out: dict[str, Any] = {
            "n_samples": len(rows),
            "mean_visual_tokens": float(np.mean([r["visual_tokens"] for r in rows])),
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
            "mean_generated_steps": float(np.mean([r["generated_steps"] for r in rows])),
        }
        for k in ("preprocess_ms", "vit_ms", "llm_prefill_ms", "ttft_gen_ms", "decode_ms", post_key, "total_ms"):
            st = summarize_ms([float(r[k]) for r in rows])
            st["share_of_total_pct"] = float(st["mean_ms"] / tot_mean * 100.0) if tot_mean > 0 else 0.0
            out[k] = st
        out["decode_ms_per_step"] = summarize_ms([float(r["decode_ms_per_step"]) for r in rows])
        return out

    # ------------------------------------------------------------------
    # Part G2.2: Layer-24 `,` Hook Capture Overhead Test on 12 Samples
    # ------------------------------------------------------------------
    write_status(status_file, "running", "G2.2 Layer-24 hook overhead test (12 Fold 1 samples)")
    hook_test_samples = list(g2_samples[::2])  # 12 samples across all 8 Fold-1 apps
    assert len(hook_test_samples) == 12

    def _run_full_without_capture(im_rgb: Any, instr: str) -> tuple[tuple[int, int], float, bool]:
        prev_attr = orig_model.target_layer_idx
        prev_cfg = getattr(orig_model.config, "target_layer_idx", 24)
        layer24_attn = orig_model.model.language_model.layers[24].self_attn
        try:
            orig_model.config.target_layer_idx = -999
            orig_model.target_layer_idx = None
            layer24_attn.attention_hook = None
            orig_model.clear_captured_states()

            w_px, h_px = im_rgb.size
            inp, _ = engine._prepare_inputs(im_rgb, instr)
            plen = int(inp["input_ids"].shape[1])
            with torch.no_grad():
                gen_no = orig_model.generate(
                    **inp,
                    max_new_tokens=32,
                    do_sample=False,
                    temperature=0.0,
                    use_cache=True,
                    pad_token_id=IM_END_TOKEN_ID,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            cap = orig_model.get_captured_states()
            has_cap = cap.get("query_states") is not None
            txt = engine.processor.batch_decode(
                [gen_no.sequences[0, plen:]],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )[0]
            px, py = extract_coordinates(txt)
            pt = (int(px / 1000.0 * w_px), int(py / 1000.0 * h_px))
            mlp, _ = engine._extract_mean_logprob(gen_no, plen)
            return pt, mlp, has_cap
        finally:
            orig_model.target_layer_idx = prev_attr
            orig_model.config.target_layer_idx = prev_cfg

    hook_overhead_rows: list[dict[str, Any]] = []
    cached_unhooked_full: dict[str, tuple[dict[str, Any], float]] = {}

    for idx, rec in enumerate(hook_test_samples):
        sid = str(rec["sample_id"])
        instr = str(rec["instruction"])
        with Image.open(DATA_DIR / "images" / rec["img_filename"]) as im:
            im_rgb = im.convert("RGB")

        if idx % 2 == 0:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            full_res = engine.run_full_pass(im_rgb, instr, max_new_tokens=32)
            torch.cuda.synchronize()
            with_ms = (time.perf_counter() - t0) * 1000.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pt_no, _, has_cap_no = _run_full_without_capture(im_rgb, instr)
            torch.cuda.synchronize()
            without_ms = (time.perf_counter() - t0) * 1000.0
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pt_no, _, has_cap_no = _run_full_without_capture(im_rgb, instr)
            torch.cuda.synchronize()
            without_ms = (time.perf_counter() - t0) * 1000.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            full_res = engine.run_full_pass(im_rgb, instr, max_new_tokens=32)
            torch.cuda.synchronize()
            with_ms = (time.perf_counter() - t0) * 1000.0

        assert bool(full_res["captured_ok"]) is True, f"Expected captured_ok=True on {sid}"
        assert has_cap_no is False, f"Expected captured_ok=False when disabled on {sid}"
        assert tuple(full_res["point"]) == tuple(pt_no), f"Point mismatch with vs without hook on {sid}"

        cached_unhooked_full[sid] = (full_res, with_ms)
        hook_overhead_rows.append(
            {
                "sample_id": sid,
                "app_group": str(rec["app_group"]),
                "fold": int(rec["fold"]),
                "visual_tokens": int(full_res["visual_tokens"]),
                "with_capture_ms": with_ms,
                "without_capture_ms": without_ms,
                "delta_ms": with_ms - without_ms,
                "delta_pct": ((with_ms - without_ms) / without_ms * 100.0) if without_ms > 0 else 0.0,
                "point_exact_match": True,
            }
        )
    print(
        f"[G2.2] Hook overhead (n=12): with={np.mean([r['with_capture_ms'] for r in hook_overhead_rows]):.1f}ms vs "
        f"without={np.mean([r['without_capture_ms'] for r in hook_overhead_rows]):.1f}ms "
        f"(delta={np.mean([r['delta_ms'] for r in hook_overhead_rows]):+.2f}ms)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part G2.3: True Online End-to-End Wall-Clock on All 24 Fold 1 Samples
    # ------------------------------------------------------------------
    if parked_2b_for_g2_prof:
        orig_model.clear_captured_states()
        gc.collect()
        torch.cuda.empty_cache()
        _move_critic_device(critic, "cuda:0")
        torch.cuda.synchronize()
        with Image.open(DATA_DIR / "images" / g2_samples[0]["img_filename"]) as w2_im:
            _ = critic.score_candidate(w2_im.convert("RGB"), (128, 128), "warmup", view_mode=VIEW_MODE)
        torch.cuda.synchronize()

    write_status(status_file, "running", "G2.3 online pipeline wall-clock (24 Fold 1 samples)")
    online_sample_cache: dict[str, dict[str, Any]] = {}
    per_sample_online: list[dict[str, Any]] = []

    for idx, rec in enumerate(g2_samples, 1):
        sid = str(rec["sample_id"])
        instr = str(rec["instruction"])
        bbox = rec["target_bbox"]
        with Image.open(DATA_DIR / "images" / rec["img_filename"]) as im:
            im_rgb = im.convert("RGB")
        width, height = im_rgb.size

        if sid in cached_unhooked_full:
            full_out, dt_full_ms = cached_unhooked_full[sid]
        else:
            full_out, dt_full_ms, _ = _run_full_pass_coresident_safe(engine, critic, im_rgb, instr, max_new_tokens=32)

        p0 = (int(full_out["point"][0]), int(full_out["point"][1]))
        mean_lp = float(full_out["mean_logprob"])

        t0 = time.perf_counter()
        ranked = rank_attention_regions(
            full_out["visual_attention_grid"],
            (width, height),
            top_k=100,
            crop_w=1288,
            crop_h=728,
            max_regions=10,
        )
        dt_rank_ms = (time.perf_counter() - t0) * 1000.0

        box1 = tuple(int(v) for v in ranked[0]["region"])
        cov1 = float(ranked[0]["coverage"])
        box2 = tuple(int(v) for v in (ranked[1]["region"] if len(ranked) > 1 else ranked[0]["region"]))
        cov2 = float(ranked[1]["coverage"] if len(ranked) > 1 else ranked[0]["coverage"])

        # Co-resident 2B score on p0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        z0 = float(critic.score_candidate(im_rgb, p0, instr, view_mode=VIEW_MODE)["margin_all"])
        s0 = stable_sigmoid_temp(z0, T_OPT_SEED42)
        torch.cuda.synchronize()
        dt_2b_0_ms = (time.perf_counter() - t0) * 1000.0

        # Online Crop #1 (2.0x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c1_out = engine.run_crop_pass(im_rgb, box1, instr, max_new_tokens=32, resize=True)
        torch.cuda.synchronize()
        dt_crop1_ms = (time.perf_counter() - t0) * 1000.0
        p1 = (int(c1_out["point"][0]), int(c1_out["point"][1]))

        if p1 == p0:
            z1 = z0
            s1 = s0
            dt_2b_1_ms = 0.0
            c2b_after_c1 = 1
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z1 = float(critic.score_candidate(im_rgb, p1, instr, view_mode=VIEW_MODE)["margin_all"])
            s1 = stable_sigmoid_temp(z1, T_OPT_SEED42)
            torch.cuda.synchronize()
            dt_2b_1_ms = (time.perf_counter() - t0) * 1000.0
            c2b_after_c1 = 2

        # Online Crop #2 (2.0x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        c2_out = engine.run_crop_pass(im_rgb, box2, instr, max_new_tokens=32, resize=True)
        torch.cuda.synchronize()
        dt_crop2_ms = (time.perf_counter() - t0) * 1000.0
        p2 = (int(c2_out["point"][0]), int(c2_out["point"][1]))

        if p2 == p0:
            z2 = z0
            s2 = s0
            dt_2b_2_ms = 0.0
            c2b_after_c2 = c2b_after_c1
        elif p2 == p1:
            z2 = z1
            s2 = s1
            dt_2b_2_ms = 0.0
            c2b_after_c2 = c2b_after_c1
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            z2 = float(critic.score_candidate(im_rgb, p2, instr, view_mode=VIEW_MODE)["margin_all"])
            s2 = stable_sigmoid_temp(z2, T_OPT_SEED42)
            torch.cuda.synchronize()
            dt_2b_2_ms = (time.perf_counter() - t0) * 1000.0
            c2b_after_c2 = c2b_after_c1 + 1

        t0 = time.perf_counter()
        mvp_sel = mvp_knn_select(
            [
                {"stage": "full_image", "point": p0, "coverage": 0},
                {"stage": "subimage_1", "point": p1, "coverage": cov1},
                {"stage": "subimage_2", "point": p2, "coverage": cov2},
            ],
            consistency_threshold=14,
        )
        dt_cluster_ms = (time.perf_counter() - t0) * 1000.0
        p_mvp = (int(mvp_sel["point"][0]), int(mvp_sel["point"][1]))

        # Cache online Full + 2B result for reuse if sample also appears in G3
        online_sample_cache[sid] = {
            "p_full": list(p0),
            "full_in_bbox": bool(point_in_bbox(p0, bbox)),
            "z_full": z0,
            "s_full": s0,
            "full_ms": dt_full_ms,
            "critic_full_ms": dt_2b_0_ms,
            "rank_ms": dt_rank_ms,
            "visual_tokens_full": int(full_out["visual_tokens"]),
        }

        # 1. Single-View (1x 8B)
        sv_ms = dt_full_ms
        sv_ok = bool(point_in_bbox(p0, bbox))

        # 2. MVP-Merged (3x 8B)
        mvp_ms = dt_full_ms + dt_rank_ms + dt_crop1_ms + dt_crop2_ms + dt_cluster_ms
        mvp_ok = bool(point_in_bbox(p_mvp, bbox))

        # 3. B4+B2 (Frozen Fold-1 B4 thr=-0.167 for 1x skip + B2 L2<=14px for 2x skip)
        l2_01 = math.hypot(float(p0[0] - p1[0]), float(p0[1] - p1[1]))
        if mean_lp >= B4_LOGPROB_THR_FROZEN:
            b4b2_ms = dt_full_ms
            b4b2_pt = p0
            b4b2_c8 = 1
        elif l2_01 <= B2_AGREE_PX:
            b4b2_ms = dt_full_ms + dt_rank_ms + dt_crop1_ms
            b4b2_pt = p1
            b4b2_c8 = 2
        else:
            b4b2_ms = mvp_ms
            b4b2_pt = p_mvp
            b4b2_c8 = 3
        b4b2_ok = bool(point_in_bbox(b4b2_pt, bbox))

        # 4. VSR (tau=0.77, 1x or 3x)
        cands_3 = [(p0, s0), (p1, s1), (p2, s2)]
        best3_pt = max(cands_3, key=lambda x: x[1])[0]
        if s0 >= TAU_EXIT_FROZEN:
            vsr_ms = dt_full_ms + dt_2b_0_ms
            vsr_pt = p0
            vsr_c8 = 1
            vsr_c2 = 1
        else:
            vsr_ms = dt_full_ms + dt_2b_0_ms + dt_rank_ms + dt_crop1_ms + dt_2b_1_ms + dt_crop2_ms + dt_2b_2_ms
            vsr_pt = best3_pt
            vsr_c8 = 3
            vsr_c2 = c2b_after_c2
        vsr_ok = bool(point_in_bbox(vsr_pt, bbox))

        # 5. Progressive VSR (tau_1=0.77, tau_2=0.57)
        best2_pt = p0 if s0 >= s1 else p1
        if s0 >= TAU_EXIT_FROZEN:
            pvsr_ms = dt_full_ms + dt_2b_0_ms
            pvsr_pt = p0
            pvsr_c8 = 1
            pvsr_c2 = 1
        elif max(s0, s1) >= TAU_MID_TUNED:
            pvsr_ms = dt_full_ms + dt_2b_0_ms + dt_rank_ms + dt_crop1_ms + dt_2b_1_ms
            pvsr_pt = best2_pt
            pvsr_c8 = 2
            pvsr_c2 = c2b_after_c1
        else:
            pvsr_ms = dt_full_ms + dt_2b_0_ms + dt_rank_ms + dt_crop1_ms + dt_2b_1_ms + dt_crop2_ms + dt_2b_2_ms
            pvsr_pt = best3_pt
            pvsr_c8 = 3
            pvsr_c2 = c2b_after_c2
        pvsr_ok = bool(point_in_bbox(pvsr_pt, bbox))

        # 6. Progressive VSR Conservative (tau_1=0.77, tau_2=0.77)
        if s0 >= TAU_EXIT_FROZEN:
            pvsr_cons_ms = dt_full_ms + dt_2b_0_ms
            pvsr_cons_pt = p0
            pvsr_cons_c8 = 1
            pvsr_cons_c2 = 1
        elif max(s0, s1) >= TAU_MID_CONSERVATIVE:
            pvsr_cons_ms = dt_full_ms + dt_2b_0_ms + dt_rank_ms + dt_crop1_ms + dt_2b_1_ms
            pvsr_cons_pt = best2_pt
            pvsr_cons_c8 = 2
            pvsr_cons_c2 = c2b_after_c1
        else:
            pvsr_cons_ms = vsr_ms
            pvsr_cons_pt = best3_pt
            pvsr_cons_c8 = 3
            pvsr_cons_c2 = c2b_after_c2
        pvsr_cons_ok = bool(point_in_bbox(pvsr_cons_pt, bbox))

        per_sample_online.append(
            {
                "sample_id": sid,
                "app_group": str(rec["app_group"]),
                "fold": int(rec["fold"]),
                "error_type": str(rec["error_type"]),
                "atomic_ms": {
                    "full_8b_ms": dt_full_ms,
                    "rank_regions_ms": dt_rank_ms,
                    "crop1_8b_ms": dt_crop1_ms,
                    "crop2_8b_ms": dt_crop2_ms,
                    "critic_p0_ms": dt_2b_0_ms,
                    "critic_p1_ms": dt_2b_1_ms,
                    "critic_p2_ms": dt_2b_2_ms,
                    "mvp_cluster_ms": dt_cluster_ms,
                },
                "methods": {
                    "single_view": {"ms": sv_ms, "calls_8b": 1, "calls_2b": 0, "ok": sv_ok},
                    "mvp_merged": {"ms": mvp_ms, "calls_8b": 3, "calls_2b": 0, "ok": mvp_ok},
                    "b4_b2": {"ms": b4b2_ms, "calls_8b": b4b2_c8, "calls_2b": 0, "ok": b4b2_ok},
                    "vsr_tau077": {"ms": vsr_ms, "calls_8b": vsr_c8, "calls_2b": vsr_c2, "ok": vsr_ok},
                    "progressive_vsr_tau077_057": {
                        "ms": pvsr_ms,
                        "calls_8b": pvsr_c8,
                        "calls_2b": pvsr_c2,
                        "ok": pvsr_ok,
                    },
                    "progressive_vsr_conservative_077_077": {
                        "ms": pvsr_cons_ms,
                        "calls_8b": pvsr_cons_c8,
                        "calls_2b": pvsr_cons_c2,
                        "ok": pvsr_cons_ok,
                    },
                },
            }
        )
        if idx % 6 == 0 or idx == len(g2_samples):
            write_status(status_file, "running", f"G2.3 online pipeline {idx}/{len(g2_samples)}")
            print(
                f"[G2.3] {idx}/{len(g2_samples)} | SV={sv_ms:.0f}ms MVP={mvp_ms:.0f}ms "
                f"B4+B2={b4b2_ms:.0f}ms VSR={vsr_ms:.0f}ms ProgVSR={pvsr_ms:.0f}ms",
                flush=True,
            )

    sv_vec_ms = [float(r["methods"]["single_view"]["ms"]) for r in per_sample_online]
    mvp_overhead_mean = float(
        np.mean([float(r["methods"]["mvp_merged"]["ms"]) - sv_i for r, sv_i in zip(per_sample_online, sv_vec_ms)])
    )

    def _summarize_online_method(mkey: str, label: str) -> dict[str, Any]:
        lats = [float(r["methods"][mkey]["ms"]) for r in per_sample_online]
        overheads = [lat - sv_i for lat, sv_i in zip(lats, sv_vec_ms)]
        c8_list = [int(r["methods"][mkey]["calls_8b"]) for r in per_sample_online]
        c2_list = [int(r["methods"][mkey]["calls_2b"]) for r in per_sample_online]
        oks = [1 if bool(r["methods"][mkey]["ok"]) else 0 for r in per_sample_online]
        n = len(per_sample_online)
        ov_summary = summarize_ms(overheads)
        ov_saved_pct = (
            float((1.0 - ov_summary["mean_ms"] / mvp_overhead_mean) * 100.0) if mvp_overhead_mean > 0 else 0.0
        )
        return {
            "name": label,
            "n_samples": n,
            "n_correct": int(sum(oks)),
            "accuracy": float(sum(oks) / n),
            "mean_calls_8b": float(np.mean(c8_list)),
            "mean_calls_2b": float(np.mean(c2_list)),
            "exit_stage_counts": {
                "1x": sum(1 for c in c8_list if c == 1),
                "2x": sum(1 for c in c8_list if c == 2),
                "3x": sum(1 for c in c8_list if c == 3),
            },
            "exit_stage_rates": {
                "1x": float(sum(1 for c in c8_list if c == 1) / n),
                "2x": float(sum(1 for c in c8_list if c == 2) / n),
                "3x": float(sum(1 for c in c8_list if c == 3) / n),
            },
            "wall_clock": summarize_ms(lats),
            "refinement_overhead": {
                **ov_summary,
                "overhead_reduction_vs_mvp_merged_pct": ov_saved_pct,
            },
        }

    online_methods_summary = {
        "single_view": _summarize_online_method("single_view", "Single-View (1x 8B)"),
        "mvp_merged": _summarize_online_method("mvp_merged", "MVP-Merged (3x 8B)"),
        "b4_b2": _summarize_online_method("b4_b2", "B4+B2 (thr=-0.167, 14px)"),
        "vsr_tau077": _summarize_online_method("vsr_tau077", "VSR (tau=0.77)"),
        "progressive_vsr_tau077_057": _summarize_online_method(
            "progressive_vsr_tau077_057", "Progressive VSR (tau_1=0.77, tau_2=0.57)"
        ),
        "progressive_vsr_conservative_077_077": _summarize_online_method(
            "progressive_vsr_conservative_077_077", "Progressive VSR Conservative (tau_1=0.77, tau_2=0.77)"
        ),
    }

    with_vals = [float(r["with_capture_ms"]) for r in hook_overhead_rows]
    without_vals = [float(r["without_capture_ms"]) for r in hook_overhead_rows]
    delta_vals = [float(r["delta_ms"]) for r in hook_overhead_rows]

    g2_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0),
        "split_protocol": "Fold 1 strictly (n=24, 3 per Fold-1 app across 8 apps)",
        "sample_ids_24": [str(r["sample_id"]) for r in g2_samples],
        "stage_breakdown_full_pass": _summarize_stage_table(full_stage_rows, "postprocess_attn_ms"),
        "stage_breakdown_crop_2x_pass": _summarize_stage_table(crop_stage_rows, "postprocess_ms"),
        "hook_overhead_test_n12": {
            "n_samples": len(hook_overhead_rows),
            "sample_ids_12": [str(r["sample_id"]) for r in hook_overhead_rows],
            "with_layer24_comma_capture": summarize_ms(with_vals),
            "without_layer24_comma_capture": summarize_ms(without_vals),
            "overhead_delta_ms": {
                "mean_ms": float(np.mean(delta_vals)),
                "std_ms": float(np.std(delta_vals, ddof=1)),
                "median_ms": float(np.median(delta_vals)),
                "p95_ms": float(np.percentile(delta_vals, 95)),
                "relative_pct_of_without": float(np.mean(delta_vals) / np.mean(without_vals) * 100.0),
            },
            "all_points_identical": all(bool(r["point_exact_match"]) for r in hook_overhead_rows),
            "per_sample": hook_overhead_rows,
        },
        "online_pipeline_wall_clock_n24": online_methods_summary,
        "atomic_stage_timings_n24": {
            k: summarize_ms([float(r["atomic_ms"][k]) for r in per_sample_online])
            for k in (
                "full_8b_ms",
                "rank_regions_ms",
                "crop1_8b_ms",
                "crop2_8b_ms",
                "critic_p0_ms",
                "critic_p1_ms",
                "critic_p2_ms",
                "mvp_cluster_ms",
            )
        },
        "per_sample_stage_full": full_stage_rows,
        "per_sample_stage_crop_2x": crop_stage_rows,
        "per_sample_online": per_sample_online,
    }
    validate_all_finite(g2_payload)
    return g2_payload, online_sample_cache


def load_existing_zoom_rows(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return done
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            if set(row.get("zoom_results", {}).keys()) >= {"1.0", "1.5", "2.0"}:
                done[str(row["sample_id"])] = row
        except Exception:
            continue
    return done


def run_exp_g3_zoom_ablation(
    engine: Any,
    critic: Any,
    g3_samples: Sequence[dict[str, Any]],
    online_sample_cache: dict[str, dict[str, Any]],
    cached_dev_logits: dict[str, dict[str, Any]],
    out_jsonl_path: Path,
    drive_dir: Path | None,
    status_file: Path,
) -> dict[str, Any]:
    """Exp G3: Paired Crop vs. Zoom Ablation (1.0x, 1.5x, 2.0x) on 45 stratified Fold 1 samples."""
    import torch
    from PIL import Image

    from src.mvp_engine import rescale_crop_point

    out_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    drive_jsonl = (drive_dir / "v15_colab" / out_jsonl_path.name) if (drive_dir and drive_dir.is_dir()) else None

    existing = load_existing_zoom_rows(
        out_jsonl_path if out_jsonl_path.is_file() else (drive_jsonl if (drive_jsonl and drive_jsonl.is_file()) else out_jsonl_path)
    )
    todo = [r for r in g3_samples if str(r["sample_id"]) not in existing]
    print(f"[G3] Starting paired zoom ablation: {len(existing)} cached, {len(todo)} remaining of 45.", flush=True)

    ckpt_path = out_jsonl_path.with_suffix(".ckpt.jsonl")
    with ckpt_path.open("w", encoding="utf-8", newline="\n") as ckpt_f:
        for r in g3_samples:
            sid = str(r["sample_id"])
            if sid in existing:
                ckpt_f.write(json.dumps(existing[sid], ensure_ascii=False) + "\n")
        ckpt_f.flush()

        for idx, rec in enumerate(todo, 1):
            sid = str(rec["sample_id"])
            instr = str(rec["instruction"])
            bbox = [int(v) for v in rec["target_bbox"]]
            stratum = str(rec["g3_stratum"])

            box1 = tuple(int(v) for v in rec["candidates_raw"][1]["region"])
            cov1 = float(rec["candidates_raw"][1].get("coverage", 0) or 0)
            box2 = tuple(int(v) for v in rec["candidates_raw"][2]["region"])
            cov2 = float(rec["candidates_raw"][2].get("coverage", 0) or 0)

            cached_p0 = [int(rec["candidates_raw"][0]["point"][0]), int(rec["candidates_raw"][0]["point"][1])]
            cached_full_ok = bool(point_in_bbox(cached_p0, bbox))
            cached_z0 = float(cached_dev_logits[sid]["slots"]["full"]["logit_margin"]) if sid in cached_dev_logits else None

            with Image.open(DATA_DIR / "images" / rec["img_filename"]) as im:
                im_rgb = im.convert("RGB")

            if sid in online_sample_cache:
                oc = online_sample_cache[sid]
                p0 = [int(oc["p_full"][0]), int(oc["p_full"][1])]
                full_ok_online = bool(oc["full_in_bbox"])
                z0 = float(oc["z_full"])
                s0 = float(oc["s_full"])
                dt_full_ms = float(oc["full_ms"])
                dt_2b_0_ms = float(oc["critic_full_ms"])
                vis_tok_full = int(oc["visual_tokens_full"])
            else:
                full_out, dt_full_ms, _ = _run_full_pass_coresident_safe(
                    engine, critic, im_rgb, instr, max_new_tokens=32
                )

                p0 = [int(full_out["point"][0]), int(full_out["point"][1])]
                full_ok_online = bool(point_in_bbox(p0, bbox))
                vis_tok_full = int(full_out["visual_tokens"])

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                z0 = float(critic.score_candidate(im_rgb, p0, instr, view_mode=VIEW_MODE)["margin_all"])
                s0 = stable_sigmoid_temp(z0, T_OPT_SEED42)
                torch.cuda.synchronize()
                dt_2b_0_ms = (time.perf_counter() - t0) * 1000.0

            zoom_results: dict[str, Any] = {}
            for zf in ZOOM_LEVELS:
                z_key = f"{zf:.1f}"

                # sub1 at zoom_factor=zf
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sub1_out = engine.run_crop_pass(im_rgb, box1, instr, max_new_tokens=32, zoom_factor=zf)
                torch.cuda.synchronize()
                sub1_ms = (time.perf_counter() - t0) * 1000.0
                p_sub1 = [int(sub1_out["point"][0]), int(sub1_out["point"][1])]
                sub1_ok = bool(point_in_bbox(p_sub1, bbox))

                if p_sub1 == p0:
                    z_sub1 = z0
                    s_sub1 = s0
                    c2b_1_ms = 0.0
                    c2_after_1 = 1
                else:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    z_sub1 = float(critic.score_candidate(im_rgb, p_sub1, instr, view_mode=VIEW_MODE)["margin_all"])
                    s_sub1 = stable_sigmoid_temp(z_sub1, T_OPT_SEED42)
                    torch.cuda.synchronize()
                    c2b_1_ms = (time.perf_counter() - t0) * 1000.0
                    c2_after_1 = 2

                # sub2 at zoom_factor=zf
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                sub2_out = engine.run_crop_pass(im_rgb, box2, instr, max_new_tokens=32, zoom_factor=zf)
                torch.cuda.synchronize()
                sub2_ms = (time.perf_counter() - t0) * 1000.0
                p_sub2 = [int(sub2_out["point"][0]), int(sub2_out["point"][1])]
                sub2_ok = bool(point_in_bbox(p_sub2, bbox))

                if p_sub2 == p0:
                    z_sub2 = z0
                    s_sub2 = s0
                    c2b_2_ms = 0.0
                    c2_after_2 = c2_after_1
                elif p_sub2 == p_sub1:
                    z_sub2 = z_sub1
                    s_sub2 = s_sub1
                    c2b_2_ms = 0.0
                    c2_after_2 = c2_after_1
                else:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    z_sub2 = float(critic.score_candidate(im_rgb, p_sub2, instr, view_mode=VIEW_MODE)["margin_all"])
                    s_sub2 = stable_sigmoid_temp(z_sub2, T_OPT_SEED42)
                    torch.cuda.synchronize()
                    c2b_2_ms = (time.perf_counter() - t0) * 1000.0
                    c2_after_2 = c2_after_1 + 1

                oracle_online_ok = bool(full_ok_online or sub1_ok or sub2_ok)
                oracle_cached_ok = bool(cached_full_ok or sub1_ok or sub2_ok)

                mvp_z = mvp_knn_select(
                    [
                        {"stage": "full_image", "point": p0, "coverage": 0},
                        {"stage": "subimage_1", "point": p_sub1, "coverage": cov1},
                        {"stage": "subimage_2", "point": p_sub2, "coverage": cov2},
                    ],
                    consistency_threshold=14,
                )
                mvp_z_ok = bool(point_in_bbox(mvp_z["point"], bbox))
                mvp_z_ms = dt_full_ms + sub1_ms + sub2_ms

                # VSR (tau_exit=0.77)
                cands_z = [("full", p0, s0, full_ok_online), ("sub1", p_sub1, s_sub1, sub1_ok), ("sub2", p_sub2, s_sub2, sub2_ok)]
                best3 = max(cands_z, key=lambda x: x[2])
                if s0 >= TAU_EXIT_FROZEN:
                    vsr_ok = full_ok_online
                    vsr_slot = "full"
                    vsr_pt = p0
                    vsr_c8 = 1
                    vsr_c2 = 1
                    vsr_ms = dt_full_ms + dt_2b_0_ms
                else:
                    vsr_ok = bool(best3[3])
                    vsr_slot = str(best3[0])
                    vsr_pt = list(best3[1])
                    vsr_c8 = 3
                    vsr_c2 = c2_after_2
                    vsr_ms = dt_full_ms + dt_2b_0_ms + sub1_ms + c2b_1_ms + sub2_ms + c2b_2_ms

                # Progressive VSR (tau_1=0.77, tau_2=0.57)
                best2 = cands_z[0] if s0 >= s_sub1 else cands_z[1]
                if s0 >= TAU_EXIT_FROZEN:
                    pvsr_ok = full_ok_online
                    pvsr_slot = "full"
                    pvsr_pt = p0
                    pvsr_c8 = 1
                    pvsr_c2 = 1
                    pvsr_ms = dt_full_ms + dt_2b_0_ms
                elif max(s0, s_sub1) >= TAU_MID_TUNED:
                    pvsr_ok = bool(best2[3])
                    pvsr_slot = str(best2[0])
                    pvsr_pt = list(best2[1])
                    pvsr_c8 = 2
                    pvsr_c2 = c2_after_1
                    pvsr_ms = dt_full_ms + dt_2b_0_ms + sub1_ms + c2b_1_ms
                else:
                    pvsr_ok = bool(best3[3])
                    pvsr_slot = str(best3[0])
                    pvsr_pt = list(best3[1])
                    pvsr_c8 = 3
                    pvsr_c2 = c2_after_2
                    pvsr_ms = dt_full_ms + dt_2b_0_ms + sub1_ms + c2b_1_ms + sub2_ms + c2b_2_ms

                entry_z: dict[str, Any] = {
                    "zoom_factor": zf,
                    "sub1": {
                        "point": p_sub1,
                        "pred_norm": list(sub1_out["pred_norm"]),
                        "in_bbox": sub1_ok,
                        "visual_tokens": int(sub1_out["visual_tokens"]),
                        "resized_size": list(sub1_out["resized_size"]),
                        "crop_ms": sub1_ms,
                        "critic_logit": z_sub1,
                        "critic_score": s_sub1,
                        "critic_ms": c2b_1_ms,
                    },
                    "sub2": {
                        "point": p_sub2,
                        "pred_norm": list(sub2_out["pred_norm"]),
                        "in_bbox": sub2_ok,
                        "visual_tokens": int(sub2_out["visual_tokens"]),
                        "resized_size": list(sub2_out["resized_size"]),
                        "crop_ms": sub2_ms,
                        "critic_logit": z_sub2,
                        "critic_score": s_sub2,
                        "critic_ms": c2b_2_ms,
                    },
                    "oracle_3cand_online_ok": oracle_online_ok,
                    "oracle_3cand_cached_full_ok": oracle_cached_ok,
                    "mvp_merged_ok": mvp_z_ok,
                    "mvp_merged_ms": mvp_z_ms,
                    "vsr_tau077": {
                        "ok": vsr_ok,
                        "selected_slot": vsr_slot,
                        "point": vsr_pt,
                        "calls_8b": vsr_c8,
                        "calls_2b": vsr_c2,
                        "wall_clock_ms": vsr_ms,
                        "refinement_overhead_ms": vsr_ms - dt_full_ms,
                    },
                    "progressive_vsr_tau077_057": {
                        "ok": pvsr_ok,
                        "selected_slot": pvsr_slot,
                        "point": pvsr_pt,
                        "calls_8b": pvsr_c8,
                        "calls_2b": pvsr_c2,
                        "wall_clock_ms": pvsr_ms,
                        "refinement_overhead_ms": pvsr_ms - dt_full_ms,
                    },
                }
                if abs(zf - 2.0) < 1e-9:
                    leg_p1 = list(
                        rescale_crop_point(
                            sub1_out["pred_norm"][0], sub1_out["pred_norm"][1], box1, resize_2x=True, zoom_factor=None
                        )
                    )
                    leg_p2 = list(
                        rescale_crop_point(
                            sub2_out["pred_norm"][0], sub2_out["pred_norm"][1], box2, resize_2x=True, zoom_factor=None
                        )
                    )
                    entry_z["legacy_floor_sub1_in_bbox"] = bool(point_in_bbox(leg_p1, bbox))
                    entry_z["legacy_floor_sub2_in_bbox"] = bool(point_in_bbox(leg_p2, bbox))

                zoom_results[z_key] = entry_z

            row_payload: dict[str, Any] = {
                "sample_id": sid,
                "app_group": str(rec["app_group"]),
                "fold": int(rec["fold"]),
                "split_role": "dev",
                "error_type": str(rec["error_type"]),
                "type_c_covered": bool(rec.get("type_c_covered")),
                "g3_stratum": stratum,
                "img_size": [int(rec["img_size"][0]), int(rec["img_size"][1])],
                "target_bbox": bbox,
                "sub1_box": list(box1),
                "sub2_box": list(box2),
                "full_online": {
                    "point": p0,
                    "in_bbox": full_ok_online,
                    "visual_tokens": vis_tok_full,
                    "full_ms": dt_full_ms,
                    "critic_logit": z0,
                    "critic_score": s0,
                    "critic_ms": dt_2b_0_ms,
                },
                "full_cached": {
                    "point": cached_p0,
                    "in_bbox": cached_full_ok,
                    "critic_logit": cached_z0 if cached_z0 is not None else z0,
                },
                "zoom_results": zoom_results,
            }
            validate_all_finite(row_payload)
            existing[sid] = row_payload
            ckpt_f.write(json.dumps(row_payload, ensure_ascii=False) + "\n")
            ckpt_f.flush()
            os.fsync(ckpt_f.fileno())

            done_n = len(existing)
            if idx % 3 == 0 or done_n == len(g3_samples):
                write_status(status_file, "running", f"G3 zoom ablation {done_n}/45")
                print(
                    f"[G3] {done_n}/45 ({sid}, {stratum}) | "
                    f"1.0x={zoom_results['1.0']['sub1']['crop_ms']:.0f}ms({zoom_results['1.0']['sub1']['visual_tokens']}tok) "
                    f"1.5x={zoom_results['1.5']['sub1']['crop_ms']:.0f}ms({zoom_results['1.5']['sub1']['visual_tokens']}tok) "
                    f"2.0x={zoom_results['2.0']['sub1']['crop_ms']:.0f}ms({zoom_results['2.0']['sub1']['visual_tokens']}tok)",
                    flush=True,
                )
                if drive_jsonl is not None:
                    drive_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ckpt_path, drive_jsonl.with_suffix(".ckpt.jsonl"))

    assert len(existing) == 45, f"Expected 45 completed G3 rows, got {len(existing)}"
    ordered_rows = [existing[str(r["sample_id"])] for r in g3_samples]

    tmp_final = out_jsonl_path.with_suffix(".tmp.jsonl")
    with tmp_final.open("w", encoding="utf-8", newline="\n") as out_f:
        for row in ordered_rows:
            validate_all_finite(row)
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_final, out_jsonl_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    if drive_jsonl is not None:
        drive_jsonl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_jsonl_path, drive_jsonl)

    # Summarize G3 across all 45 samples and per stratum
    mean_2x_crop_ms = float(
        np.mean(
            [float(r["zoom_results"]["2.0"]["sub1"]["crop_ms"]) for r in ordered_rows]
            + [float(r["zoom_results"]["2.0"]["sub2"]["crop_ms"]) for r in ordered_rows]
        )
    )

    def _summarize_zoom_subset(subset: Sequence[dict[str, Any]], z_key: str) -> dict[str, Any]:
        n = len(subset)
        vis_toks = [int(r["zoom_results"][z_key]["sub1"]["visual_tokens"]) for r in subset] + [
            int(r["zoom_results"][z_key]["sub2"]["visual_tokens"]) for r in subset
        ]
        crop_lats = [float(r["zoom_results"][z_key]["sub1"]["crop_ms"]) for r in subset] + [
            float(r["zoom_results"][z_key]["sub2"]["crop_ms"]) for r in subset
        ]
        sub1_hits = [1 if bool(r["zoom_results"][z_key]["sub1"]["in_bbox"]) else 0 for r in subset]
        sub2_hits = [1 if bool(r["zoom_results"][z_key]["sub2"]["in_bbox"]) else 0 for r in subset]
        any_sub_hits = [1 if (s1 or s2) else 0 for s1, s2 in zip(sub1_hits, sub2_hits)]
        per_crop_hits = sub1_hits + sub2_hits

        ora_on = [1 if bool(r["zoom_results"][z_key]["oracle_3cand_online_ok"]) else 0 for r in subset]
        ora_ca = [1 if bool(r["zoom_results"][z_key]["oracle_3cand_cached_full_ok"]) else 0 for r in subset]
        mvp_ok = [1 if bool(r["zoom_results"][z_key]["mvp_merged_ok"]) else 0 for r in subset]
        mvp_ms = [float(r["zoom_results"][z_key]["mvp_merged_ms"]) for r in subset]

        vsr_ok = [1 if bool(r["zoom_results"][z_key]["vsr_tau077"]["ok"]) else 0 for r in subset]
        vsr_ms = [float(r["zoom_results"][z_key]["vsr_tau077"]["wall_clock_ms"]) for r in subset]
        vsr_ov = [float(r["zoom_results"][z_key]["vsr_tau077"]["refinement_overhead_ms"]) for r in subset]
        vsr_c8 = [int(r["zoom_results"][z_key]["vsr_tau077"]["calls_8b"]) for r in subset]
        vsr_c2 = [int(r["zoom_results"][z_key]["vsr_tau077"]["calls_2b"]) for r in subset]

        pvsr_ok = [1 if bool(r["zoom_results"][z_key]["progressive_vsr_tau077_057"]["ok"]) else 0 for r in subset]
        pvsr_ms = [float(r["zoom_results"][z_key]["progressive_vsr_tau077_057"]["wall_clock_ms"]) for r in subset]
        pvsr_ov = [float(r["zoom_results"][z_key]["progressive_vsr_tau077_057"]["refinement_overhead_ms"]) for r in subset]
        pvsr_c8 = [int(r["zoom_results"][z_key]["progressive_vsr_tau077_057"]["calls_8b"]) for r in subset]
        pvsr_c2 = [int(r["zoom_results"][z_key]["progressive_vsr_tau077_057"]["calls_2b"]) for r in subset]

        crop_stat = summarize_ms(crop_lats)
        return {
            "n_samples": n,
            "n_crops": 2 * n,
            "mean_visual_tokens": float(np.mean(vis_toks)),
            "min_visual_tokens": int(min(vis_toks)),
            "max_visual_tokens": int(max(vis_toks)),
            "crop_latency": {
                **crop_stat,
                "speedup_vs_2x": float(mean_2x_crop_ms / crop_stat["mean_ms"]) if crop_stat["mean_ms"] > 0 else 1.0,
            },
            "per_crop_hit_rate": float(np.mean(per_crop_hits)),
            "sub1_hit_rate": float(np.mean(sub1_hits)),
            "sub2_hit_rate": float(np.mean(sub2_hits)),
            "any_crop_hit_rate": float(np.mean(any_sub_hits)),
            "oracle_3cand_online": {"n_correct": int(sum(ora_on)), "accuracy": float(sum(ora_on) / n)},
            "oracle_3cand_cached_full": {"n_correct": int(sum(ora_ca)), "accuracy": float(sum(ora_ca) / n)},
            "mvp_merged": {
                "n_correct": int(sum(mvp_ok)),
                "accuracy": float(sum(mvp_ok) / n),
                "wall_clock": summarize_ms(mvp_ms),
            },
            "vsr_tau077": {
                "n_correct": int(sum(vsr_ok)),
                "accuracy": float(sum(vsr_ok) / n),
                "mean_calls_8b": float(np.mean(vsr_c8)),
                "mean_calls_2b": float(np.mean(vsr_c2)),
                "wall_clock": summarize_ms(vsr_ms),
                "refinement_overhead": summarize_ms(vsr_ov),
            },
            "progressive_vsr_tau077_057": {
                "n_correct": int(sum(pvsr_ok)),
                "accuracy": float(sum(pvsr_ok) / n),
                "mean_calls_8b": float(np.mean(pvsr_c8)),
                "mean_calls_2b": float(np.mean(pvsr_c2)),
                "exit_stage_counts": {
                    "1x": sum(1 for c in pvsr_c8 if c == 1),
                    "2x": sum(1 for c in pvsr_c8 if c == 2),
                    "3x": sum(1 for c in pvsr_c8 if c == 3),
                },
                "wall_clock": summarize_ms(pvsr_ms),
                "refinement_overhead": summarize_ms(pvsr_ov),
            },
        }

    def _paired_win_loss(za: str, zb: str) -> dict[str, Any]:
        metrics = {
            "oracle_3cand": lambda r, z: bool(r["zoom_results"][z]["oracle_3cand_online_ok"]),
            "vsr_tau077": lambda r, z: bool(r["zoom_results"][z]["vsr_tau077"]["ok"]),
            "progressive_vsr": lambda r, z: bool(r["zoom_results"][z]["progressive_vsr_tau077_057"]["ok"]),
            "mvp_merged": lambda r, z: bool(r["zoom_results"][z]["mvp_merged_ok"]),
            "sub1_hit": lambda r, z: bool(r["zoom_results"][z]["sub1"]["in_bbox"]),
        }
        res: dict[str, Any] = {}
        for mname, fn in metrics.items():
            a_wins = 0
            b_wins = 0
            both_ok = 0
            both_fail = 0
            for r in ordered_rows:
                oa = fn(r, za)
                ob = fn(r, zb)
                if oa and not ob:
                    a_wins += 1
                elif ob and not oa:
                    b_wins += 1
                elif oa and ob:
                    both_ok += 1
                else:
                    both_fail += 1
            res[mname] = {
                f"{za}x_wins": a_wins,
                f"{zb}x_wins": b_wins,
                "both_correct": both_ok,
                "both_wrong": both_fail,
                f"net_{za}x_minus_{zb}x": a_wins - b_wins,
            }
        return res

    strata_names = ("both_correct", "rescued_by_mvp", "both_wrong_type_c_covered")
    by_stratum: dict[str, Any] = {}
    for st_name in strata_names:
        sub_rows = [r for r in ordered_rows if r["g3_stratum"] == st_name]
        by_stratum[st_name] = {zk: _summarize_zoom_subset(sub_rows, zk) for zk in ("1.0", "1.5", "2.0")}

    g3_summary = {
        "n_samples": len(ordered_rows),
        "strata_counts": {st_name: sum(1 for r in ordered_rows if r["g3_stratum"] == st_name) for st_name in strata_names},
        "temperature_seed42": T_OPT_SEED42,
        "tau_exit": TAU_EXIT_FROZEN,
        "tau_mid": TAU_MID_TUNED,
        "single_view_full_baseline": {
            "n_correct_online": sum(1 for r in ordered_rows if r["full_online"]["in_bbox"]),
            "accuracy_online": float(sum(1 for r in ordered_rows if r["full_online"]["in_bbox"]) / len(ordered_rows)),
            "n_correct_cached": sum(1 for r in ordered_rows if r["full_cached"]["in_bbox"]),
            "accuracy_cached": float(sum(1 for r in ordered_rows if r["full_cached"]["in_bbox"]) / len(ordered_rows)),
            "full_online_matches_cached_point_rate": float(
                sum(1 for r in ordered_rows if r["full_online"]["point"] == r["full_cached"]["point"]) / len(ordered_rows)
            ),
            "wall_clock": summarize_ms([float(r["full_online"]["full_ms"]) for r in ordered_rows]),
        },
        "by_zoom": {zk: _summarize_zoom_subset(ordered_rows, zk) for zk in ("1.0", "1.5", "2.0")},
        "by_stratum": by_stratum,
        "paired_win_loss": {
            "1.0_vs_2.0": _paired_win_loss("1.0", "2.0"),
            "1.5_vs_2.0": _paired_win_loss("1.5", "2.0"),
            "1.0_vs_1.5": _paired_win_loss("1.0", "1.5"),
        },
    }
    validate_all_finite(g3_summary)
    return g3_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab VSR 1.5 Real GPU Suite (G1 + G2 + G3)")
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    args = parser.parse_args()

    t_suite_start = time.perf_counter()
    write_status(args.status_file, "running", "installing/checking packages")
    try:
        ensure_packages()
        import torch
        import transformers
        import peft

        sys.path.insert(0, str(WORK_VSR))
        sys.path.insert(0, str(WORK_MVP))
        import demo.app as demo_app

        assert torch.cuda.is_available(), "CUDA GPU is required for v15_gpu_suite"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[v15_gpu] Running on GPU: {gpu_name} | torch={torch.__version__}", flush=True)

        # 1. Load & guard Dev / Fold 1 manifests and select G1/G2/G3 samples
        write_status(args.status_file, "running", "selecting Dev & Fold 1 stratified samples")
        dev_records, fold1_records = load_strict_dev_records(WORK_VSR)
        g2_samples = select_g2_stratified_24(fold1_records)
        g2_ids = {str(r["sample_id"]) for r in g2_samples}
        g3_samples = select_g3_stratified_45(fold1_records, prefer_ids=g2_ids)

        needed_imgs = (
            [str(ex["img_filename"]) for ex in demo_app.CURATED_EXAMPLES]
            + [str(r["img_filename"]) for r in g2_samples]
            + [str(r["img_filename"]) for r in g3_samples]
        )

        write_status(args.status_file, "running", "fetching ~55 unique Dev/Fold-1 PNGs")
        image_fetch_stats = ensure_needed_dev_images(needed_imgs, args.drive_dir)

        cached_logits_path = WORK_VSR / "artifacts" / "seed42_lora_dev_logits.jsonl"
        cached_dev_logits: dict[str, dict[str, Any]] = {}
        if cached_logits_path.is_file():
            for ln in cached_logits_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    row = json.loads(ln)
                    if int(row.get("fold", 0)) in (0, 1):
                        cached_dev_logits[str(row["sample_id"])] = row

        # 2. Download 8B and 2B weights
        write_status(args.status_file, "running", "downloading Qwen3-VL-8B & GUI-Actor-Verifier-2B")
        dir_8b = MODELS_DIR / "Qwen3-VL-8B-Instruct"
        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        rev_8b = download_model_with_retry(MODEL_8B_ID, dir_8b)
        rev_2b = download_model_with_retry(MODEL_2B_ID, dir_2b)
        seed42_dir = WORK_VSR / "artifacts" / "checkpoints" / f"{VIEW_MODE}_seed42"
        assert (seed42_dir / "adapter_model.safetensors").is_file(), f"Missing seed42 LoRA: {seed42_dir}"

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        drive_v15 = (args.drive_dir / "v15_colab") if (args.drive_dir and args.drive_dir.is_dir()) else None
        if drive_v15 is not None:
            drive_v15.mkdir(parents=True, exist_ok=True)

        # 3. Run Exp G1: Live Demo Co-Residency & 3 Curated Cases
        write_status(args.status_file, "running", "Exp G1: Live demo 8B+2B co-residency & 3 curated cases")
        g1_results, engine, critic = run_exp_g1_demo_coresidency(demo_app, dir_8b, dir_2b, seed42_dir)

        # 4. Run Exp G2: CUDA-Synced Stage Profiling, Hook Overhead & Online Wall-Clock
        write_status(args.status_file, "running", "Exp G2: Stage profiling & online wall-clock (24 Fold 1)")
        g2_payload, online_sample_cache = run_exp_g2_stage_profiling_and_online(
            engine, critic, g2_samples, args.status_file
        )
        stage_prof_path = ARTIFACTS_DIR / "v15_stage_profiling.json"
        stage_prof_path.write_text(json.dumps(g2_payload, indent=2), encoding="utf-8")
        if drive_v15 is not None:
            shutil.copy2(stage_prof_path, drive_v15 / stage_prof_path.name)

        # 5. Run Exp G3: Paired Crop vs. Zoom Resolution Ablation (45 Fold 1 samples)
        zoom_jsonl_path = ARTIFACTS_DIR / "v15_zoom_ablation.jsonl"
        g3_summary = run_exp_g3_zoom_ablation(
            engine,
            critic,
            g3_samples,
            online_sample_cache,
            cached_dev_logits,
            zoom_jsonl_path,
            args.drive_dir,
            args.status_file,
        )

        peak_suite_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        suite_reserved_mb = round(torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
        suite_elapsed_sec = round(time.perf_counter() - t_suite_start, 2)

        summary_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "suite_elapsed_sec": suite_elapsed_sec,
            "suite_elapsed_min": round(suite_elapsed_sec / 60.0, 2),
            "environment": {
                "gpu_name": gpu_name,
                "total_gpu_vram_mb": g1_results["vram_after_preload"]["total_gpu_vram_mb"],
                "peak_suite_memory_allocated_mb": peak_suite_alloc_mb,
                "suite_memory_reserved_mb": suite_reserved_mb,
                "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "peft_version": peft.__version__,
                "grounder_model": {"id": MODEL_8B_ID, "revision": rev_8b},
                "critic_model": {"id": MODEL_2B_ID, "revision": rev_2b, "lora": f"{VIEW_MODE}_seed42"},
            },
            "anti_leakage_attestation": {
                "allowed_folds": [0, 1],
                "dev_manifest_count": len(dev_records),
                "fold_1_count": len(fold1_records),
                "g1_curated_count": len(demo_app.CURATED_EXAMPLES),
                "g2_fold1_stratified_count": len(g2_samples),
                "g3_fold1_stratified_count": len(g3_samples),
                "image_fetch": image_fetch_stats,
            },
            "exp_g1_demo_coresidency": g1_results,
            "exp_g2_stage_and_online_summary": {
                "n_samples": g2_payload["stage_breakdown_full_pass"]["n_samples"],
                "stage_breakdown_full_pass": g2_payload["stage_breakdown_full_pass"],
                "stage_breakdown_crop_2x_pass": g2_payload["stage_breakdown_crop_2x_pass"],
                "hook_overhead_test_n12": {
                    k: v for k, v in g2_payload["hook_overhead_test_n12"].items() if k != "per_sample"
                },
                "online_pipeline_wall_clock_n24": g2_payload["online_pipeline_wall_clock_n24"],
                "atomic_stage_timings_n24": g2_payload["atomic_stage_timings_n24"],
            },
            "exp_g3_zoom_ablation_summary": g3_summary,
        }
        validate_all_finite(summary_payload)

        summary_path = ARTIFACTS_DIR / "v15_gpu_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        if drive_v15 is not None:
            shutil.copy2(summary_path, drive_v15 / summary_path.name)

        print(
            f"[v15_gpu] SUITE COMPLETE in {suite_elapsed_sec / 60.0:.2f} min on {gpu_name} "
            f"(peak_alloc={peak_suite_alloc_mb:.1f} MB).",
            flush=True,
        )
        write_status(
            args.status_file,
            "done",
            f"v15_gpu_suite complete in {suite_elapsed_sec / 60.0:.1f}m on {gpu_name}",
            returncode=0,
        )
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
