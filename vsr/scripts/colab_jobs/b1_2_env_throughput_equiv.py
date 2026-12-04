"""Colab B1.2: 8B+2B coexistence, Peak VRAM, 4 real throughputs, & MVP-Merged equivalence (Dev ONLY)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np


WORK_VSR = Path("/content/vsr_work/projects/vsr")
WORK_MVP = Path("/content/vsr_work/18794project/third_party/MVP")
DATA_DIR = Path("/content/data/screenspot-pro")
MODELS_DIR = Path("/content/models")
ARTIFACTS_DIR = Path("/content/vsr_artifacts")

MODEL_8B_ID = "Qwen/Qwen3-VL-8B-Instruct"
MODEL_2B_ID = "microsoft/GUI-Actor-Verifier-2B"
LM_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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


def load_and_guard_dev_records() -> list[dict[str, Any]]:
    splits = json.loads((WORK_VSR / "configs" / "splits.json").read_text(encoding="utf-8"))
    holdout_groups = set(splits["holdout_groups"])
    dev_groups = set(splits["dev_groups"])

    dev_path = WORK_VSR / "artifacts" / "dev_candidates.jsonl"
    records = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(records) == int(splits["expected_counts"]["dev"]) == 1061
    for rec in records:
        assert int(rec["fold"]) in (0, 1)
        assert rec["split_role"] == "dev"
        assert rec["app_group"] in dev_groups
        assert rec["app_group"] not in holdout_groups
    return records


def select_stratified_dev_samples(records: list[dict[str, Any]], n_samples: int = 36, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_group[rec["app_group"]].append(rec)

    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    groups = sorted(by_group.keys())
    per_group = max(1, n_samples // len(groups))
    for grp in groups:
        pool = list(by_group[grp])
        rng.shuffle(pool)
        for rec in pool[:per_group]:
            if len(selected) < n_samples:
                selected.append(rec)
                used_ids.add(rec["sample_id"])

    remaining = [r for r in records if r["sample_id"] not in used_ids]
    rng.shuffle(remaining)
    for rec in remaining:
        if len(selected) >= n_samples:
            break
        selected.append(rec)
        used_ids.add(rec["sample_id"])

    warmup = [r for r in records if r["sample_id"] not in used_ids][:2]
    assert len(selected) == n_samples
    assert all(int(r["fold"]) in (0, 1) for r in selected + warmup)
    return warmup, selected


def download_model_with_retry(repo_id: str, local_dir: Path) -> str:
    from huggingface_hub import HfApi, snapshot_download

    rev = "unknown"
    try:
        rev = str(HfApi().model_info(repo_id).sha)
    except Exception:
        pass

    wait = 30
    for attempt in range(1, 6):
        try:
            snapshot_download(repo_id, local_dir=str(local_dir), max_workers=4)
            return rev
        except Exception as exc:
            print(f"[b1_2] download {repo_id} attempt {attempt} warning: {exc}", flush=True)
            if attempt == 5:
                raise
            time.sleep(wait)
            wait = min(wait * 2, 300)
    return rev


def stats_summary(vals_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def compute_box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def run_original_mvp_attention_grid(
    image: Any,
    instruction: str,
    processor: Any,
    model: Any,
    device: Any,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run original MVP's `get_top_attention_regions` and also return exact raw attention grid."""
    import torch
    import torch.nn.functional as F
    from mvp_sspro_qwen3vl import get_top_attention_regions

    orig_model = model.module if hasattr(model, "module") else model
    orig_model.clear_captured_states()
    ranked_regions, (rw, rh) = get_top_attention_regions(
        image,
        instruction,
        processor,
        model,
        device,
        top_k=100,
        patch_size=32,
        max_regions=2,
        subimage_width=1288,
        subimage_height=728,
    )
    captured = orig_model.get_captured_states()
    q = captured["query_states"]
    k = captured["key_states"]
    # Recompute exact visual slice using original MVP's inputs/tokens convention.
    from qwen_vl_utils import process_vision_info
    from mvp_sspro_qwen3vl import SYSTEM_PROMPT

    resized_img = image.resize((rw, rh))
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT.format(height=rh, width=rw)},
        {"role": "user", "content": [{"type": "image", "image": resized_img}, {"type": "text", "text": instruction}]},
    ]
    img_in, vid_in = process_vision_info(msgs)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = processor(text=[text], images=img_in, videos=vid_in, padding=True, return_tensors="pt")
    input_ids = inp["input_ids"][0]
    img_start = int(torch.where(input_ids.eq(151652))[0][0].item())
    img_end = int(torch.where(input_ids.eq(151653))[0][0].item())

    attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    attn_scores = attn_scores.squeeze(2)
    attn_weights = F.softmax(attn_scores, dim=-1).max(dim=1)[0]
    vis_attn = attn_weights[0, img_start + 1 : img_end]
    h_grid = max(1, rh // 32)
    w_grid = max(1, rw // 32)
    grid = vis_attn.detach().float().cpu().numpy().reshape(h_grid, w_grid).astype(np.float64)
    return grid, ranked_regions


def ensure_selected_images(samples: list[dict[str, Any]]) -> None:
    import urllib.error
    import urllib.parse
    import urllib.request

    base_url = "https://huggingface.co/datasets/likaixin/ScreenSpot-Pro/resolve/main/images/"
    images_root = DATA_DIR / "images"
    missing = sorted({str(r["img_filename"]) for r in samples if not (images_root / str(r["img_filename"])).is_file()})
    if not missing:
        return
    print(f"[b1_2] Fetching {len(missing)} selected Dev images...", flush=True)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-file", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--n-samples", type=int, default=36)
    args = parser.parse_args()

    write_status(args.status_file, "running", "installing/checking packages")
    try:
        ensure_packages()
        import torch
        import transformers
        import peft
        from peft import LoraConfig, get_peft_model
        from PIL import Image

        assert transformers.__version__ == "4.57.1", f"Expected transformers==4.57.1, got {transformers.__version__}"
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        sys.path.insert(0, str(WORK_VSR))
        sys.path.insert(0, str(WORK_MVP))
        from mvp_sspro_qwen3vl import process_single_subimage
        from src.mvp_engine import MVPMergedEngine, rank_attention_regions
        from src.critic import CriticScorer, build_critic_messages

        records = load_and_guard_dev_records()
        warmup, selected = select_stratified_dev_samples(records, n_samples=args.n_samples, seed=42)
        ensure_selected_images(warmup + selected)

        write_status(args.status_file, "running", "downloading 8B and 2B models")
        dir_8b = MODELS_DIR / "Qwen3-VL-8B-Instruct"
        dir_2b = MODELS_DIR / "GUI-Actor-Verifier-2B"
        rev_8b = download_model_with_retry(MODEL_8B_ID, dir_8b)
        rev_2b = download_model_with_retry(MODEL_2B_ID, dir_2b)

        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        full_single_gpu_coexist = total_vram_gb >= 32.0
        coexistence_mode = "single_gpu_cuda0" if full_single_gpu_coexist else "l4_24gb_coexist_8b_cuda_2b_cpu_plus_isolated_gpu_timing"

        write_status(args.status_file, "running", f"loading 8B + 2B coexistence ({coexistence_mode})")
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
        vram_after_8b_mb = torch.cuda.memory_allocated() / (1024**2)

        critic = CriticScorer.from_pretrained(
            str(dir_2b),
            view_mode="gui_actor_native_crop500",
            attn_implementation="sdpa",
            torch_dtype="bfloat16",
            device_map="cuda:0" if full_single_gpu_coexist else "cpu",
        )
        vram_after_8b_plus_2b_mb = torch.cuda.memory_allocated() / (1024**2)

        # Verify LM target modules & token IDs
        lm_linear_names = sorted(
            {
                name.split(".")[-1]
                for name, mod in critic.model.named_modules()
                if "visual" not in name.lower() and isinstance(mod, torch.nn.Linear)
            }
        )
        token_ids_verified = dict(critic.token_ids)

        # Warmup on 2 Dev samples (tests live 8B + 2B coexistence simultaneously)
        for rec in warmup:
            img_p = DATA_DIR / "images" / rec["img_filename"]
            with Image.open(img_p) as im:
                im_rgb = im.convert("RGB")
            r_full = engine.run_full_pass(im_rgb, rec["instruction"])
            cands = rank_attention_regions(r_full["visual_attention_grid"], im_rgb.size, max_regions=2)
            _ = engine.run_crop_pass(im_rgb, cands[0]["region"], rec["instruction"], resize=True)
            _ = critic.score_candidate(im_rgb, r_full["point"], rec["instruction"], view_mode="gui_actor_native_crop500")
            _ = critic.score_candidate(im_rgb, r_full["point"], rec["instruction"], view_mode="gui_actor_native_full")
        torch.cuda.synchronize()
        peak_vram_coexistence_mb = torch.cuda.max_memory_allocated() / (1024**2)

        if not full_single_gpu_coexist:
            # On 24GB L4, unload 2B during 8B equivalence/timing so 8B runs purely on CUDA without CPU offload.
            del critic
            gc.collect()
            torch.cuda.empty_cache()
            critic = None

        write_status(args.status_file, "running", f"running equivalence & throughput on {len(selected)} Dev samples")
        t_8b_full_ms: list[float] = []
        t_8b_crop_ms: list[float] = []
        t_2b_single_crop500_ms: list[float] = []
        t_2b_single_full_ms: list[float] = []
        vis_tokens_full: list[int] = []
        vis_tokens_crop: list[int] = []

        equiv_rows: list[dict[str, Any]] = []
        batch_2b_items: list[tuple[Any, tuple[int, int], str]] = []

        for idx, rec in enumerate(selected, 1):
            img_p = DATA_DIR / "images" / rec["img_filename"]
            with Image.open(img_p) as im:
                im_rgb = im.convert("RGB")
            instr = rec["instruction"]

            # 1. MVPMergedEngine full pass (timed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            merged_full = engine.run_full_pass(im_rgb, instr)
            torch.cuda.synchronize()
            t_8b_full_ms.append((time.perf_counter() - t0) * 1000.0)
            rw, rh = merged_full["resized_size"]
            vis_tokens_full.append((rw // 32) * (rh // 32))

            merged_regions = rank_attention_regions(merged_full["visual_attention_grid"], im_rgb.size, max_regions=2)
            m_box0 = tuple(merged_regions[0]["region"])
            m_box1 = tuple(merged_regions[1]["region"]) if len(merged_regions) > 1 else m_box0

            # 2. MVPMergedEngine crop pass (timed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            merged_crop0 = engine.run_crop_pass(im_rgb, m_box0, instr, resize=True)
            torch.cuda.synchronize()
            t_8b_crop_ms.append((time.perf_counter() - t0) * 1000.0)
            cw, ch = merged_crop0["resized_size"]
            vis_tokens_crop.append((cw // 32) * (ch // 32))

            # 3. Original MVP live equivalence (same GPU, same loaded weights)
            orig_model = engine._original_model()
            orig_model.clear_captured_states()
            orig_pt_full, orig_raw_full = process_single_subimage(
                im_rgb, instr, engine.processor, engine.model, engine._device()
            )
            orig_grid, orig_regions = run_original_mvp_attention_grid(
                im_rgb, instr, engine.processor, engine.model, engine._device()
            )
            o_box0 = tuple(orig_regions[0]["region"])
            o_box1 = tuple(orig_regions[1]["region"]) if len(orig_regions) > 1 else o_box0
            orig_crop0_pt, orig_crop0_raw = process_single_subimage(
                im_rgb.crop(o_box0), instr, engine.processor, engine.model, engine._device(),
                offset_x=o_box0[0], offset_y=o_box0[1], resize=True
            )

            if critic is not None:
                # 4. 2B single inference timings (on A100/H100 when co-resident)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = critic.score_candidate(im_rgb, merged_full["point"], instr, view_mode="gui_actor_native_crop500")
                torch.cuda.synchronize()
                t_2b_single_crop500_ms.append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = critic.score_candidate(im_rgb, merged_full["point"], instr, view_mode="gui_actor_native_full")
                torch.cuda.synchronize()
                t_2b_single_full_ms.append((time.perf_counter() - t0) * 1000.0)

            batch_2b_items.append((im_rgb.copy(), merged_full["point"], instr))

            # Metrics for equivalence
            g_m = merged_full["visual_attention_grid"]
            g_o = orig_grid
            max_abs_diff = float(np.max(np.abs(g_m - g_o)))
            mean_l1_diff = float(np.mean(np.abs(g_m - g_o)))
            n_m = float(np.linalg.norm(g_m))
            n_o = float(np.linalg.norm(g_o))
            cos_sim = float(np.sum(g_m * g_o) / (n_m * n_o)) if (n_m > 0 and n_o > 0) else 1.0

            equiv_rows.append(
                {
                    "sample_id": rec["sample_id"],
                    "app_group": rec["app_group"],
                    "fold": int(rec["fold"]),
                    "raw_output_match": merged_full["raw_output"] == orig_raw_full,
                    "point_full_match": tuple(merged_full["point"]) == tuple(orig_pt_full),
                    "point_full_l1_px": int(abs(merged_full["point"][0] - orig_pt_full[0]) + abs(merged_full["point"][1] - orig_pt_full[1])),
                    "captured_ok": bool(merged_full["captured_ok"]),
                    "grid_shape_match": tuple(g_m.shape) == tuple(g_o.shape),
                    "attn_max_abs_diff": max_abs_diff,
                    "attn_mean_l1_diff": mean_l1_diff,
                    "attn_cosine_sim": cos_sim,
                    "crop1_exact_match": m_box0 == o_box0,
                    "crop2_exact_match": m_box1 == o_box1,
                    "crop1_iou": compute_box_iou(m_box0, o_box0),
                    "crop2_iou": compute_box_iou(m_box1, o_box1),
                    "crop1_point_match": (tuple(merged_crop0["point"]) == tuple(orig_crop0_pt)) if m_box0 == o_box0 else None,
                    "mean_logprob": float(merged_full["mean_logprob"]),
                    "attn_entropy": float(merged_full["attn_entropy"]),
                    "attn_spread": float(merged_full["attn_spread"]),
                    "num_generated_tokens": int(merged_full["num_generated_tokens"]),
                    "signals_finite": bool(
                        math.isfinite(merged_full["mean_logprob"])
                        and math.isfinite(merged_full["attn_entropy"])
                        and math.isfinite(merged_full["attn_spread"])
                        and merged_full["num_generated_tokens"] > 0
                        and merged_full["mean_logprob"] <= 0.0
                    ),
                }
            )
            if idx % 9 == 0:
                print(f"[b1_2] Equiv progress {idx}/{len(selected)}", flush=True)

        if critic is None:
            if "orig_model" in locals() and orig_model is not None:
                orig_model.clear_captured_states()
                del orig_model
            engine._original_model().clear_captured_states()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[b1_2] VRAM after 8B unload: {torch.cuda.memory_allocated() / (1024**2):.1f} MB", flush=True)
            critic = CriticScorer.from_pretrained(
                str(dir_2b),
                view_mode="gui_actor_native_crop500",
                attn_implementation="sdpa",
                torch_dtype="bfloat16",
                device_map="cuda:0",
            )
            # Warmup 2B on cuda:0
            for im_w, pt_w, instr_w in batch_2b_items[:2]:
                _ = critic.score_candidate(im_w, pt_w, instr_w, view_mode="gui_actor_native_crop500")
            for im_2, pt_2, instr_2 in batch_2b_items:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = critic.score_candidate(im_2, pt_2, instr_2, view_mode="gui_actor_native_crop500")
                torch.cuda.synchronize()
                t_2b_single_crop500_ms.append((time.perf_counter() - t0) * 1000.0)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = critic.score_candidate(im_2, pt_2, instr_2, view_mode="gui_actor_native_full")
                torch.cuda.synchronize()
                t_2b_single_full_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            # 5. Unload 8B after 2B single/batch timing
            pass

        # 5. 2B batched throughput (batch_size=8 on crop500)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = critic.score_batch(batch_2b_items, batch_size=8, view_mode="gui_actor_native_crop500")
        torch.cuda.synchronize()
        batch_2b_total_ms = (time.perf_counter() - t0) * 1000.0
        batch_2b_per_item_ms = batch_2b_total_ms / float(len(batch_2b_items))

        if full_single_gpu_coexist:
            if "orig_model" in locals() and orig_model is not None:
                orig_model.clear_captured_states()
                del orig_model
            engine._original_model().clear_captured_states()
            del engine
            gc.collect()
            torch.cuda.empty_cache()

        write_status(args.status_file, "running", "measuring 2B LoRA forward+backward step throughput")
        from qwen_vl_utils import process_vision_info

        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LM_LORA_TARGETS,
        )
        lora_model = get_peft_model(critic.model, lora_cfg)
        lora_model.config.use_cache = False
        lora_model.enable_input_require_grads()
        lora_model.gradient_checkpointing_enable()
        lora_model.train()

        trainable_names = [n for n, p in lora_model.named_parameters() if p.requires_grad]
        assert trainable_names and all("visual" not in n.lower() for n in trainable_names), "Visual tower must stay frozen"
        trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in lora_model.parameters())

        optimizer = torch.optim.AdamW([p for p in lora_model.parameters() if p.requires_grad], lr=5e-5)
        pos_id = critic.token_ids["official_pos_ids"][0]
        neg_id = critic.token_ids["official_neg_ids"][0]

        def _measure_lora_steps(bs: int, n_steps: int) -> list[float]:
            times: list[float] = []
            for step_i in range(n_steps):
                chunk = batch_2b_items[(step_i * bs) % len(batch_2b_items) : ((step_i * bs) % len(batch_2b_items)) + bs]
                if len(chunk) < bs:
                    chunk = batch_2b_items[:bs]
                convs = [build_critic_messages(im, pt, instr, view_mode="gui_actor_native_crop500") for im, pt, instr in chunk]
                texts = [critic.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
                imgs = [process_vision_info(c)[0][0] for c in convs]
                inputs = critic.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda:0")
                labels = torch.tensor([1.0 if (k % 2 == 0) else 0.0 for k in range(len(chunk))], device="cuda:0", dtype=torch.float32)

                torch.cuda.synchronize()
                t_start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                out = lora_model(**inputs)
                logits_last = out.logits[:, -1, :]
                margin = (logits_last[:, pos_id] - logits_last[:, neg_id]).float()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(margin, labels)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t_start) * 1000.0)
            return times

        torch.cuda.reset_peak_memory_stats()
        _ = _measure_lora_steps(1, 2)  # warmup
        lora_bs1_ms = _measure_lora_steps(1, 32)
        lora_bs4_ms = _measure_lora_steps(4, 16)
        peak_lora_train_vram_mb = torch.cuda.max_memory_allocated() / (1024**2)

        env_report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_dev_samples": len(selected),
            "gpu_name": torch.cuda.get_device_name(0),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
            "versions": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
            },
            "models": {
                "grounder": {"id": MODEL_8B_ID, "revision": rev_8b, "attn_implementation": "sdpa"},
                "critic": {"id": MODEL_2B_ID, "revision": rev_2b, "attn_implementation": "sdpa"},
            },
            "coexistence": {
                "coexistence_mode": coexistence_mode,
                "vram_after_8b_mb": round(vram_after_8b_mb, 2),
                "vram_after_8b_plus_2b_mb": round(vram_after_8b_plus_2b_mb, 2),
                "peak_vram_coexistence_mb": round(peak_vram_coexistence_mb, 2),
                "lm_linear_targets": lm_linear_names,
                "token_ids": token_ids_verified,
            },
            "throughput": {
                "n_dev_samples": len(selected),
                "8b_full": {**stats_summary(t_8b_full_ms), "mean_visual_tokens": float(np.mean(vis_tokens_full))},
                "8b_crop": {**stats_summary(t_8b_crop_ms), "mean_visual_tokens": float(np.mean(vis_tokens_crop))},
                "2b_single_crop500": stats_summary(t_2b_single_crop500_ms),
                "2b_single_native_full": stats_summary(t_2b_single_full_ms),
                "2b_batch8_crop500": {
                    "total_ms": float(batch_2b_total_ms),
                    "ms_per_candidate": float(batch_2b_per_item_ms),
                },
                "2b_lora_step": {
                    "bs1": stats_summary(lora_bs1_ms),
                    "bs4": stats_summary(lora_bs4_ms),
                    "peak_train_vram_mb": round(peak_lora_train_vram_mb, 2),
                    "trainable_params": int(trainable_params),
                    "total_params": int(total_params),
                },
            },
        }

        crop_matched = [r["crop1_point_match"] for r in equiv_rows if r["crop1_point_match"] is not None]
        equiv_report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_samples": len(equiv_rows),
            "fold_counts": {
                "0": sum(1 for r in equiv_rows if r["fold"] == 0),
                "1": sum(1 for r in equiv_rows if r["fold"] == 1),
            },
            "summary": {
                "raw_output_exact_match_rate": sum(r["raw_output_match"] for r in equiv_rows) / len(equiv_rows),
                "point_full_exact_match_rate": sum(r["point_full_match"] for r in equiv_rows) / len(equiv_rows),
                "captured_ok_rate": sum(r["captured_ok"] for r in equiv_rows) / len(equiv_rows),
                "grid_shape_match_rate": sum(r["grid_shape_match"] for r in equiv_rows) / len(equiv_rows),
                "attn_max_abs_diff_max": max(r["attn_max_abs_diff"] for r in equiv_rows),
                "attn_mean_l1_diff_max": max(r["attn_mean_l1_diff"] for r in equiv_rows),
                "attn_cosine_sim_min": min(r["attn_cosine_sim"] for r in equiv_rows),
                "crop1_exact_match_rate": sum(r["crop1_exact_match"] for r in equiv_rows) / len(equiv_rows),
                "crop2_exact_match_rate": sum(r["crop2_exact_match"] for r in equiv_rows) / len(equiv_rows),
                "crop1_min_iou": min(r["crop1_iou"] for r in equiv_rows),
                "crop2_min_iou": min(r["crop2_iou"] for r in equiv_rows),
                "crop1_point_match_rate_on_matched_boxes": (sum(crop_matched) / len(crop_matched)) if crop_matched else 0.0,
                "signals_finite_rate": sum(r["signals_finite"] for r in equiv_rows) / len(equiv_rows),
            },
            "samples": equiv_rows,
        }

        env_out = ARTIFACTS_DIR / "colab_env_and_throughput.json"
        equiv_out = ARTIFACTS_DIR / "mvp_merged_equivalence.json"
        env_out.write_text(json.dumps(env_report, indent=2), encoding="utf-8")
        equiv_out.write_text(json.dumps(equiv_report, indent=2), encoding="utf-8")

        if args.drive_dir:
            drive_art = args.drive_dir / "artifacts"
            drive_art.mkdir(parents=True, exist_ok=True)
            shutil.copy2(env_out, drive_art / env_out.name)
            shutil.copy2(equiv_out, drive_art / equiv_out.name)

        print(f"[b1_2] COMPLETE: equiv summary={equiv_report['summary']}", flush=True)
        write_status(args.status_file, "done", "equivalence & throughput complete", returncode=0)
    except Exception as exc:
        print(traceback.format_exc(), flush=True)
        write_status(args.status_file, "failed", "exception", returncode=1, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
