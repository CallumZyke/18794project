"""Grounder-Specific Hard-Negative LoRA training & Fold 1 Temperature Scaling for VSR.

Top-level imports are strictly restricted to Python stdlib, NumPy, and Pillow so CPU
unit tests and offline tooling never import `torch`, `transformers`, `peft`,
`qwen_vl_utils`, or `scipy`. Heavy ML dependencies are lazy-imported inside functions.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Sequence

import numpy as np


VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src.critic import VALID_VIEW_MODES, build_critic_messages, resolve_true_false_token_ids


DEFAULT_SPLITS_PATH = VSR_ROOT / "configs" / "splits.json"
DEFAULT_MANIFEST_PATH = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
DEFAULT_B3_LOGITS_PATH = VSR_ROOT / "artifacts" / "dev_b3_logits.jsonl"

SEED = 42
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LM_LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
DTYPE = "bfloat16"
DRIVE_ROOT = "/content/drive/MyDrive/18794_vsr"
VISION_FORBIDDEN_KEYWORDS: tuple[str, ...] = ("visual", "vision", "patch_embed", "merger")


def load_splits(splits_path: Path = DEFAULT_SPLITS_PATH) -> dict[str, Any]:
    """Load frozen application-isolated split specification from `configs/splits.json`."""
    return json.loads(Path(splits_path).read_text(encoding="utf-8"))


def validate_no_fold2(
    records: Sequence[dict[str, Any]],
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> None:
    """Strictly reject any Fold 2 / sealed holdout or unknown group record."""
    splits = load_splits(splits_path)
    holdout_groups = set(splits["holdout_groups"])
    dev_groups = set(splits["dev_groups"])

    for idx, rec in enumerate(records):
        fold = rec.get("fold")
        if fold is not None and int(fold) == 2:
            raise ValueError(f"Fold 2 record forbidden in critic training/eval (index={idx}, id={rec.get('sample_id')!r})")
        role = str(rec.get("split_role", "")).strip().lower()
        if role == "holdout":
            raise ValueError(f"Holdout split_role forbidden in critic training/eval (index={idx}, id={rec.get('sample_id')!r})")
        grp = str(rec.get("app_group", "")).strip()
        if grp in holdout_groups:
            raise ValueError(f"Holdout app_group {grp!r} forbidden in critic training/eval (index={idx})")
        if grp and grp not in dev_groups:
            raise ValueError(f"Unknown app_group {grp!r} not in dev_groups (index={idx})")


def validate_train_val_disjoint(
    train_recs: Sequence[dict[str, Any]],
    val_recs: Sequence[dict[str, Any]],
) -> None:
    """Verify strict sample_id and app_group disjointness between train and validation splits."""
    train_ids = {str(r["sample_id"]) for r in train_recs if "sample_id" in r}
    val_ids = {str(r["sample_id"]) for r in val_recs if "sample_id" in r}
    overlap_ids = sorted(train_ids & val_ids)
    if overlap_ids:
        raise ValueError(f"Train/val sample_id overlap detected ({len(overlap_ids)}): {overlap_ids[:5]}")

    train_groups = {str(r["app_group"]) for r in train_recs if "app_group" in r}
    val_groups = {str(r["app_group"]) for r in val_recs if "app_group" in r}
    overlap_groups = sorted(train_groups & val_groups)
    if overlap_groups:
        raise ValueError(f"Train/val app_group overlap detected: {overlap_groups}")


def build_train_val_splits(
    records: Sequence[dict[str, Any]],
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition Dev Pool into strictly disjoint `Fold 0` (train) and `Fold 1` (val/cal)."""
    validate_no_fold2(records, splits_path=splits_path)
    splits = load_splits(splits_path)
    fold0_groups = set(splits["folds"]["0"])
    fold1_groups = set(splits["folds"]["1"])

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    for rec in records:
        fold = int(rec["fold"])
        grp = str(rec["app_group"])
        if fold == 0:
            if grp not in fold0_groups:
                raise ValueError(f"Record {rec.get('sample_id')!r} has fold=0 but group {grp!r} not in fold 0")
            train_recs.append(rec)
        elif fold == 1:
            if grp not in fold1_groups:
                raise ValueError(f"Record {rec.get('sample_id')!r} has fold=1 but group {grp!r} not in fold 1")
            val_recs.append(rec)
        else:
            raise ValueError(f"Unsupported fold={fold} for record {rec.get('sample_id')!r}")

    validate_train_val_disjoint(train_recs, val_recs)
    return train_recs, val_recs


def _extract_candidate_entries(
    rec: dict[str, Any],
    *,
    include_centroid: bool = True,
) -> list[tuple[str, list[float], bool]]:
    """Extract `(slot_name, point, in_bbox)` tuples from a manifest or synthetic record."""
    entries: list[tuple[str, list[float], bool]] = []
    if "candidates_raw" in rec:
        cands = rec["candidates_raw"]
        slot_names = ("full", "sub1", "sub2")
        for idx, slot_name in enumerate(slot_names):
            if idx < len(cands):
                c = cands[idx]
                entries.append((slot_name, [float(c["point"][0]), float(c["point"][1])], bool(c["in_bbox"])))
        if include_centroid and isinstance(rec.get("mvp_centroid_candidate"), dict):
            cent = rec["mvp_centroid_candidate"]
            entries.append(("centroid", [float(cent["point"][0]), float(cent["point"][1])], bool(cent["in_bbox"])))
    else:
        bbox = rec.get("target_bbox")
        def _in_box(pt: Sequence[float]) -> bool:
            if not bbox or len(bbox) != 4:
                return bool(rec.get("full_ok", False))
            x1, y1, x2, y2 = [float(v) for v in bbox]
            return x1 <= float(pt[0]) <= x2 and y1 <= float(pt[1]) <= y2

        if "point_full" in rec:
            pt = rec["point_full"]
            entries.append(("full", [float(pt[0]), float(pt[1])], _in_box(pt)))
        for idx, pt in enumerate(rec.get("points_sub", []), 1):
            entries.append((f"sub{idx}", [float(pt[0]), float(pt[1])], _in_box(pt)))
    return entries


def build_hard_negative_examples(
    fold0_records: Sequence[dict[str, Any]],
    b3_by_id: dict[str, dict[str, Any]] | None = None,
    *,
    seed: int = SEED,
    balance_mode: str = "balanced_1to1",
    include_centroid: bool = True,
    shared_hallucination_weight: float = 1.5,
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> list[dict[str, Any]]:
    """Build deduplicated real positives & hard negatives strictly from `Fold 0`.

    Args:
        fold0_records: Must contain ONLY `fold == 0` Dev records.
        b3_by_id: Optional `dev_b3_logits.jsonl` map keyed by `sample_id` to tag
            B3 false positives (`logit_margin > 0` on `in_bbox == False`).
        seed: Deterministic seed (`42`) for balancing.
        balance_mode: `"balanced_1to1"` (equal unique positives and negatives),
            `"oversample_1to1"` (all positives + oversampled negatives), or `"all"`.
        include_centroid: Include `mvp_centroid_candidate` when deduplicating candidates.
        shared_hallucination_weight: Sample weight for multi-view shared hallucinations.
    """
    validate_no_fold2(fold0_records, splits_path=splits_path)
    for rec in fold0_records:
        if int(rec["fold"]) != 0:
            raise ValueError(
                f"build_hard_negative_examples requires Fold 0 ONLY; got fold={rec['fold']} "
                f"for sample_id={rec.get('sample_id')!r}"
            )

    raw_positives: list[dict[str, Any]] = []
    raw_negatives: list[dict[str, Any]] = []

    for rec in fold0_records:
        sid = str(rec["sample_id"])
        img_filename = str(rec.get("img_filename", ""))
        instruction = str(rec.get("instruction", ""))
        app_group = str(rec.get("app_group", ""))
        error_type = str(rec.get("error_type", ""))

        cent = rec.get("mvp_centroid_candidate") or {}
        cent_group_size = int(cent.get("group_size", 1) or 1)
        cent_in_bbox = bool(cent.get("in_bbox", False))
        sample_shared_hallucination = (not cent_in_bbox) and (cent_group_size >= 2)
        cent_pt = cent.get("point")
        cent_rounded = (
            (int(round(float(cent_pt[0]))), int(round(float(cent_pt[1]))))
            if cent_pt is not None
            else None
        )

        entries = _extract_candidate_entries(rec, include_centroid=include_centroid)
        dedup: dict[tuple[int, int], dict[str, Any]] = {}
        for slot_name, pt, in_bbox in entries:
            rkey = (int(round(float(pt[0]))), int(round(float(pt[1]))))
            if rkey not in dedup:
                dedup[rkey] = {
                    "sample_id": sid,
                    "app_group": app_group,
                    "fold": 0,
                    "img_filename": img_filename,
                    "instruction": instruction,
                    "point": [float(pt[0]), float(pt[1])],
                    "rounded_point": [rkey[0], rkey[1]],
                    "label": 1 if in_bbox else 0,
                    "slot_tags": [slot_name],
                    "error_type": error_type,
                }
            else:
                dedup[rkey]["slot_tags"].append(slot_name)
                if in_bbox:
                    dedup[rkey]["label"] = 1

        b3_row = b3_by_id.get(sid) if b3_by_id is not None else None
        for rkey, item in dedup.items():
            label = int(item["label"])
            slots = item["slot_tags"]
            is_shared_hal = False
            if label == 0 and sample_shared_hallucination:
                if "centroid" in slots or (cent_rounded is not None and rkey == cent_rounded) or len(slots) >= 2:
                    is_shared_hal = True

            b3_margin = None
            is_b3_hard_fp = False
            if b3_row and isinstance(b3_row.get("slots"), dict):
                primary_slot = slots[0]
                slot_info = b3_row["slots"].get(primary_slot)
                if isinstance(slot_info, dict) and "logit_margin" in slot_info:
                    b3_margin = float(slot_info["logit_margin"])
                    is_b3_hard_fp = (label == 0) and (b3_margin > 0.0)

            if label == 1:
                neg_source = "positive"
            elif is_shared_hal and cent_group_size >= 3:
                neg_source = "shared_hallucination_g3"
            elif is_shared_hal:
                neg_source = "shared_hallucination_g2"
            elif error_type == "both_wrong":
                neg_source = "type_c_mistake"
            elif "full" in slots:
                neg_source = "full_mistake"
            else:
                neg_source = "crop_mistake"

            weight = float(shared_hallucination_weight) if (is_shared_hal or is_b3_hard_fp) else 1.0
            item["is_shared_hallucination"] = bool(is_shared_hal)
            item["sample_has_shared_hallucination"] = bool(sample_shared_hallucination)
            item["centroid_group_size"] = cent_group_size
            item["is_b3_hard_fp"] = bool(is_b3_hard_fp)
            item["b3_logit_margin"] = b3_margin
            item["neg_source"] = neg_source
            item["sample_weight"] = weight

            if label == 1:
                raw_positives.append(item)
            else:
                raw_negatives.append(item)

    if balance_mode == "all":
        combined = raw_positives + raw_negatives
        rng = random.Random(int(seed))
        rng.shuffle(combined)
        return combined

    rng = random.Random(int(seed))
    if balance_mode == "balanced_1to1":
        target_n = min(len(raw_positives), len(raw_negatives))
        if target_n == 0:
            raise ValueError(
                f"Cannot balance positives ({len(raw_positives)}) and negatives ({len(raw_negatives)})"
            )
        # Prioritize one positive per positive-bearing sample first so coverage across Fold 0 is maximized.
        seen_samples: set[str] = set()
        primary_pos: list[dict[str, Any]] = []
        secondary_pos: list[dict[str, Any]] = []
        for ex in raw_positives:
            if ex["sample_id"] not in seen_samples:
                seen_samples.add(ex["sample_id"])
                primary_pos.append(ex)
            else:
                secondary_pos.append(ex)

        rng.shuffle(primary_pos)
        rng.shuffle(secondary_pos)
        if len(primary_pos) >= target_n:
            selected_pos = primary_pos[:target_n]
        else:
            needed = target_n - len(primary_pos)
            selected_pos = primary_pos + secondary_pos[:needed]

        # Keep all unique negatives if target_n == len(raw_negatives), else stratified sample.
        if len(raw_negatives) <= target_n:
            selected_neg = list(raw_negatives)
        else:
            hard_negs = [n for n in raw_negatives if n["is_shared_hallucination"] or n["is_b3_hard_fp"]]
            other_negs = [n for n in raw_negatives if not (n["is_shared_hallucination"] or n["is_b3_hard_fp"])]
            rng.shuffle(hard_negs)
            rng.shuffle(other_negs)
            selected_neg = (hard_negs + other_negs)[:target_n]

        combined = selected_pos + selected_neg
        rng.shuffle(combined)
        return combined

    if balance_mode == "oversample_1to1":
        if not raw_positives or not raw_negatives:
            raise ValueError("Cannot oversample empty positives or negatives")
        pos_list = list(raw_positives)
        neg_pool = list(raw_negatives)
        hard_pool = [n for n in neg_pool if n["is_shared_hallucination"] or n["is_b3_hard_fp"]] or neg_pool
        selected_neg = list(neg_pool)
        while len(selected_neg) < len(pos_list):
            selected_neg.append(dict(rng.choice(hard_pool)))
        selected_neg = selected_neg[: len(pos_list)]
        combined = pos_list + selected_neg
        rng.shuffle(combined)
        return combined

    raise ValueError(f"Unsupported balance_mode={balance_mode!r}")


def summarize_hard_negative_stats(examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize class balance and hard-negative composition."""
    n_pos = sum(1 for ex in examples if int(ex["label"]) == 1)
    n_neg = sum(1 for ex in examples if int(ex["label"]) == 0)
    n_shared_hal = sum(1 for ex in examples if int(ex["label"]) == 0 and ex.get("is_shared_hallucination"))
    n_b3_fp = sum(1 for ex in examples if int(ex["label"]) == 0 and ex.get("is_b3_hard_fp"))
    sample_ids = {str(ex["sample_id"]) for ex in examples}
    return {
        "total_examples": len(examples),
        "unique_samples": len(sample_ids),
        "positives": n_pos,
        "negatives": n_neg,
        "pos_neg_ratio": (float(n_pos) / float(n_neg)) if n_neg > 0 else float("inf"),
        "shared_hallucination_negatives": n_shared_hal,
        "b3_hard_fp_negatives": n_b3_fp,
    }


def inspect_lm_lora_targets(
    model: Any,
    preferred_targets: Sequence[str] = LM_LORA_TARGETS,
) -> tuple[list[str], list[str]]:
    """Inspect `model.named_modules()` to return safe LM `target_modules` and vision `exclude_modules`.

    Never places `"visual"`, `"vision"`, or `"patch_embed"` in `target_modules`. Any vision
    submodule whose leaf name collides with an LM target is returned in `exclude_modules`.
    """
    import torch

    lm_leaf_names: set[str] = set()
    vision_linear_full_paths: list[str] = []
    vision_prefixes: set[str] = set()

    for name, mod in model.named_modules():
        if not name:
            continue
        low = name.lower()
        is_vis = any(kw in low for kw in VISION_FORBIDDEN_KEYWORDS)
        if is_vis:
            parts = name.split(".")
            for i, p in enumerate(parts):
                if any(kw in p.lower() for kw in VISION_FORBIDDEN_KEYWORDS):
                    vision_prefixes.add(".".join(parts[: i + 1]))
                    break
        if isinstance(mod, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf == "lm_head":
                continue
            if is_vis:
                if leaf in preferred_targets:
                    vision_linear_full_paths.append(name)
            else:
                lm_leaf_names.add(leaf)

    targets = [t for t in preferred_targets if t in lm_leaf_names]
    if not targets:
        targets = sorted(lm_leaf_names)
    exclude = sorted(set(vision_linear_full_paths) | vision_prefixes) if vision_linear_full_paths else []
    return targets, exclude


def build_lm_lora_config(
    r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT,
    target_modules: Sequence[str] | None = None,
    exclude_modules: Sequence[str] | None = None,
) -> Any:
    """Construct a `peft.LoraConfig` strictly targeting LM projections and rejecting vision modules."""
    if int(r) <= 0:
        raise ValueError(f"LoRA rank r must be > 0, got {r}")
    if int(lora_alpha) <= 0:
        raise ValueError(f"lora_alpha must be > 0, got {lora_alpha}")
    if not (0.0 <= float(lora_dropout) < 1.0):
        raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")

    targets = list(LM_LORA_TARGETS if target_modules is None else target_modules)
    if not targets:
        raise ValueError("target_modules must be non-empty")
    for t in targets:
        tl = str(t).lower()
        if any(kw in tl for kw in VISION_FORBIDDEN_KEYWORDS):
            raise ValueError(f"Vision module forbidden in LoRA target_modules: {t!r}")

    from peft import LoraConfig

    kwargs: dict[str, Any] = {
        "r": int(r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": targets,
    }
    if exclude_modules:
        kwargs["exclude_modules"] = list(exclude_modules)
    return LoraConfig(**kwargs)


def assert_vision_frozen(model: Any) -> dict[str, int]:
    """Assert that trainable parameters exist and ZERO vision parameters require gradients."""
    trainable_names: list[str] = []
    trainable_params = 0
    total_params = 0
    for name, param in model.named_parameters():
        n_el = int(param.numel())
        total_params += n_el
        if param.requires_grad:
            trainable_names.append(name)
            trainable_params += n_el
            low = name.lower()
            if any(kw in low for kw in VISION_FORBIDDEN_KEYWORDS):
                raise AssertionError(f"Vision parameter must remain frozen during LoRA training: {name!r}")

    if not trainable_names or trainable_params == 0:
        raise AssertionError("No trainable parameters found after applying LoRA")
    return {"trainable_params": trainable_params, "total_params": total_params}


def prepare_critic_training_batch(
    examples: Sequence[dict[str, Any]],
    images_by_path: dict[str, Any],
    processor: Any,
    view_mode: str = "gui_actor_native_crop500",
    *,
    device: Any = None,
) -> tuple[Any, Any, Any]:
    """Collate a batch of candidate examples with left-padding and flattened multi-image inputs."""
    import torch
    from qwen_vl_utils import process_vision_info

    if view_mode not in VALID_VIEW_MODES:
        raise ValueError(f"Unsupported view_mode={view_mode!r}")
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    convs = [
        build_critic_messages(
            images_by_path[str(ex["img_filename"])],
            ex["point"],
            str(ex["instruction"]),
            view_mode=view_mode,
        )
        for ex in examples
    ]
    texts = [
        processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
        for c in convs
    ]
    all_images: list[Any] = []
    for c in convs:
        img_inputs, _ = process_vision_info(c)
        if img_inputs:
            all_images.extend(img_inputs)

    inputs = processor(
        text=texts,
        images=all_images if all_images else None,
        padding=True,
        return_tensors="pt",
    )
    if "attention_mask" in inputs:
        mask = inputs["attention_mask"]
        if not bool(mask[:, -1].all()):
            raise AssertionError("Left-padding invariant violated: attention_mask[:, -1] must be all 1s")

    if device is not None and hasattr(inputs, "to"):
        inputs = inputs.to(device)

    labels = torch.tensor(
        [float(ex["label"]) for ex in examples],
        dtype=torch.float32,
        device=device,
    )
    weights = torch.tensor(
        [float(ex.get("sample_weight", 1.0)) for ex in examples],
        dtype=torch.float32,
        device=device,
    )
    return inputs, labels, weights


def compute_margin_bce_loss(
    logits: Any,
    pos_ids: Sequence[int],
    neg_ids: Sequence[int],
    labels: Any,
    sample_weights: Any = None,
) -> Any:
    """Compute prompt-only `BCEWithLogitsLoss` on `logsumexp(pos) - logsumexp(neg)` at `[:, -1, :]`."""
    import torch
    import torch.nn.functional as F

    pos = [int(i) for i in pos_ids]
    neg = [int(i) for i in neg_ids]
    if not pos or not neg:
        raise ValueError("pos_ids and neg_ids must both be non-empty")

    logits_last = logits[:, -1, :].float()
    pos_lse = torch.logsumexp(logits_last[:, pos], dim=-1)
    neg_lse = torch.logsumexp(logits_last[:, neg], dim=-1)
    margin = pos_lse - neg_lse

    per_item = F.binary_cross_entropy_with_logits(margin, labels.float(), reduction="none")
    if sample_weights is not None:
        w = sample_weights.float()
        denom = w.sum().clamp_min(1e-8)
        return (per_item * w).sum() / denom
    return per_item.mean()


def _binary_nll_from_margins(margins: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    scaled = margins / float(temperature)
    # Numerically stable log(1 + exp(z)) - y*z = logaddexp(0, z) - y*z
    loss = np.logaddexp(0.0, scaled) - labels * scaled
    return float(np.mean(loss))


def fit_temperature_scaling(
    margins: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
) -> dict[str, float]:
    """Fit `T > 0` minimizing binary NLL on Fold 1 validation logits (`s = sigmoid(z / T)`)."""
    m = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if m.ndim != 1 or y.ndim != 1 or m.size == 0 or m.size != y.size:
        raise ValueError(f"Invalid shapes for margins {m.shape} and labels {y.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("Non-finite margin values in fit_temperature_scaling")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("Labels must be binary 0/1")
    if min_temp <= 0.0 or max_temp <= min_temp:
        raise ValueError(f"Invalid temperature bounds: [{min_temp}, {max_temp}]")

    nll_before = _binary_nll_from_margins(m, y, 1.0)
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(
        lambda log_t: _binary_nll_from_margins(m, y, math.exp(log_t)),
        bounds=(math.log(min_temp), math.log(max_temp)),
        method="bounded",
    )
    t_opt = float(math.exp(float(res.x)))
    if t_opt <= 0.0 or not math.isfinite(t_opt):
        raise RuntimeError(f"Temperature scaling produced invalid T={t_opt}")
    nll_after = _binary_nll_from_margins(m, y, t_opt)
    return {
        "temperature": t_opt,
        "nll_before": nll_before,
        "nll_after": nll_after,
    }


def apply_temperature_scaling(
    margins: Sequence[float] | np.ndarray,
    temperature: float,
) -> np.ndarray:
    """Apply `sigmoid(margin / T)` rejecting any `T <= 0` or non-finite temperature."""
    t_val = float(temperature)
    if not math.isfinite(t_val) or t_val <= 0.0:
        raise ValueError(f"Temperature must be finite and > 0, got {temperature}")
    m = np.asarray(margins, dtype=np.float64)
    if not np.all(np.isfinite(m)):
        raise ValueError("Non-finite margin values in apply_temperature_scaling")
    z = np.clip(m / t_val, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_binary_calibration_metrics(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, NLL, ECE (10-bin), and Brier score using NumPy."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(labels, dtype=np.float64)
    n = int(y.size)
    if n == 0 or p.shape != y.shape:
        raise ValueError(f"Invalid probs/labels shapes: {p.shape} vs {y.shape}")

    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))

    # 10-bin ECE
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b == int(n_bins) - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(n)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))

    # Rank-based exact AUROC & step AUPRC
    n_pos = int(np.sum(y == 1.0))
    n_neg = int(np.sum(y == 0.0))
    if n_pos == 0 or n_neg == 0:
        auroc = 0.5
        auprc = float(n_pos / n)
    else:
        order = np.argsort(-p, kind="mergesort")
        y_sorted = y[order]
        p_sorted = p[order]
        # Average rank for ties
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and p_sorted[j] == p_sorted[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[i:j] = avg_rank
            i = j
        # Since sorted descending, reverse ranks so higher score gets higher rank
        asc_ranks = (n + 1) - ranks
        pos_rank_sum = float(np.sum(asc_ranks[y_sorted == 1.0]))
        auroc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)

        tp_cum = np.cumsum(y_sorted)
        prec = tp_cum / np.arange(1, n + 1, dtype=np.float64)
        auprc = float(np.sum(prec * y_sorted) / float(n_pos))

    return {
        "n": n,
        "base_rate": float(np.mean(y)),
        "mean_prob": float(np.mean(p)),
        "auroc": float(auroc),
        "auprc": float(auprc),
        "nll": float(nll),
        "ece": float(ece),
        "brier": float(brier),
    }


def train_critic_lora(
    *,
    model_path: str,
    fold0_records: Sequence[dict[str, Any]],
    images_by_path: dict[str, Any],
    output_dir: Path,
    view_mode: str = "gui_actor_native_crop500",
    b3_by_id: dict[str, dict[str, Any]] | None = None,
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 5e-5,
    seed: int = SEED,
    lora_r: int = LORA_R,
    lora_alpha: int = LORA_ALPHA,
    lora_dropout: float = LORA_DROPOUT,
    balance_mode: str = "balanced_1to1",
    attn_implementation: str = "sdpa",
    min_pixels: int = 3136,
    max_pixels: int = 2116800,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Train a `seed=42` Hard-Negative LoRA adapter strictly on `Fold 0`."""
    import torch
    from peft import get_peft_model
    from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration

    validate_no_fold2(fold0_records)
    examples = build_hard_negative_examples(
        fold0_records,
        b3_by_id=b3_by_id,
        seed=seed,
        balance_mode=balance_mode,
    )
    data_stats = summarize_hard_negative_stats(examples)

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    config = AutoConfig.from_pretrained(model_path)
    model_type = getattr(config, "model_type", "").lower()
    if model_type == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration

        model_cls = Qwen3VLForConditionalGeneration
    else:
        model_cls = Qwen2VLForConditionalGeneration

    base_model = model_cls.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_implementation,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    processor = AutoProcessor.from_pretrained(
        model_path,
        min_pixels=int(min_pixels),
        max_pixels=int(max_pixels),
    )
    if hasattr(processor, "image_processor") and processor.image_processor is not None:
        processor.image_processor.min_pixels = int(min_pixels)
        processor.image_processor.max_pixels = int(max_pixels)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    targets, exclude_mods = inspect_lm_lora_targets(base_model, LM_LORA_TARGETS)
    lora_cfg = build_lm_lora_config(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=targets,
        exclude_modules=exclude_mods if exclude_mods else None,
    )
    lora_model = get_peft_model(base_model, lora_cfg)
    lora_model.config.use_cache = False
    lora_model.enable_input_require_grads()
    lora_model.gradient_checkpointing_enable()
    lora_model.train()

    param_stats = assert_vision_frozen(lora_model)
    tok_ids = resolve_true_false_token_ids(processor.tokenizer)
    pos_ids = tok_ids["pos_ids"]
    neg_ids = tok_ids["neg_ids"]

    device = next(lora_model.parameters()).device
    optimizer = torch.optim.AdamW(
        [p for p in lora_model.parameters() if p.requires_grad],
        lr=float(lr),
        weight_decay=0.01,
    )

    n_micro_per_epoch = math.ceil(len(examples) / max(1, int(batch_size)))
    total_opt_steps = max(1, math.ceil((n_micro_per_epoch * int(epochs)) / max(1, int(grad_accum))))
    warmup_steps = max(1, int(round(0.05 * total_opt_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rng = random.Random(int(seed))
    epoch_losses: list[float] = []
    opt_steps_done = 0

    for epoch in range(1, int(epochs) + 1):
        epoch_items = list(examples)
        rng.shuffle(epoch_items)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step_idx, start in enumerate(range(0, len(epoch_items), int(batch_size)), 1):
            batch = epoch_items[start : start + int(batch_size)]
            inputs, labels, weights = prepare_critic_training_batch(
                batch,
                images_by_path,
                processor,
                view_mode=view_mode,
                device=device,
            )
            out = lora_model(**inputs)
            loss = compute_margin_bce_loss(
                out.logits,
                pos_ids=pos_ids,
                neg_ids=neg_ids,
                labels=labels,
                sample_weights=weights,
            )
            (loss / float(max(1, int(grad_accum)))).backward()
            running_loss += float(loss.detach().item())
            n_batches += 1

            is_accum_boundary = (step_idx % max(1, int(grad_accum)) == 0) or (
                start + int(batch_size) >= len(epoch_items)
            )
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in lora_model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps_done += 1

            if progress_callback is not None and (step_idx % 50 == 0 or start + int(batch_size) >= len(epoch_items)):
                progress_callback(epoch, epochs, step_idx, n_micro_per_epoch, running_loss / max(1, n_batches))

        epoch_losses.append(running_loss / max(1, n_batches))

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_model.save_pretrained(str(out_dir))

    # Strip any vision prefixes out of saved adapter_config.json target_modules invariant check
    cfg_path = out_dir / "adapter_config.json"
    if cfg_path.is_file():
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        mods = " ".join(cfg_data.get("target_modules", [])).lower()
        assert all(kw not in mods for kw in ("visual", "vision", "patch_embed"))

    meta = {
        "model_path": model_path,
        "model_type": model_type,
        "view_mode": view_mode,
        "seed": int(seed),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "target_modules": targets,
        "exclude_modules": exclude_mods,
        "dtype": DTYPE,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "lr": float(lr),
        "optimizer_steps": opt_steps_done,
        "epoch_losses": epoch_losses,
        "peak_vram_mb": peak_vram_mb,
        "token_ids": tok_ids,
        "data_stats": data_stats,
        **param_stats,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Release training model cleanly
    del optimizer, scheduler, lora_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VSR Hard-Negative LoRA Critic (Fold 0 train / Fold 1 val)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--b3-logits", type=Path, default=DEFAULT_B3_LOGITS_PATH)
    parser.add_argument("--splits-path", type=Path, default=DEFAULT_SPLITS_PATH)
    parser.add_argument("--model-path", type=str, default="microsoft/GUI-Actor-Verifier-2B")
    parser.add_argument(
        "--view-mode",
        type=str,
        default="gui_actor_native_crop500",
        choices=sorted(VALID_VIEW_MODES),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lora-r", type=int, default=LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    parser.add_argument("--output-dir", type=Path, default=VSR_ROOT / "artifacts" / "checkpoints" / "critic_seed42")
    parser.add_argument("--drive-dir", type=str, default=DRIVE_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")
    records = [
        json.loads(ln)
        for ln in args.manifest.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Strictly reject any Fold 2 / holdout rows right away!
    validate_no_fold2(records, splits_path=args.splits_path)
    fold0_recs, fold1_recs = build_train_val_splits(records, splits_path=args.splits_path)

    b3_by_id: dict[str, dict[str, Any]] | None = None
    if args.b3_logits and args.b3_logits.is_file():
        b3_rows = [
            json.loads(ln)
            for ln in args.b3_logits.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        validate_no_fold2(b3_rows, splits_path=args.splits_path)
        b3_by_id = {str(r["sample_id"]): r for r in b3_rows}

    examples = build_hard_negative_examples(
        fold0_recs,
        b3_by_id=b3_by_id,
        seed=args.seed,
        splits_path=args.splits_path,
    )
    stats = summarize_hard_negative_stats(examples)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "model_path": args.model_path,
                    "view_mode": args.view_mode,
                    "dtype": DTYPE,
                    "seed": int(args.seed),
                    "lora_r": int(args.lora_r),
                    "lora_alpha": int(args.lora_alpha),
                    "fold0_train_samples": len(fold0_recs),
                    "fold1_val_samples": len(fold1_recs),
                    "drive_dir": args.drive_dir,
                    "hard_negative_stats": stats,
                },
                indent=2,
            )
        )
        return 0

    raise RuntimeError(
        "Live GPU training via CLI requires preloaded image paths; run via scripts/colab_jobs/b2_2_train_lora_eval.py"
    )


if __name__ == "__main__":
    raise SystemExit(main())
