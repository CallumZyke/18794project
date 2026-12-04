"""Local CPU unit tests for `src.train_critic` (splits, hard negatives, collator, LoRA guard, Temp Scaling)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from PIL import Image


VSR_ROOT = Path(__file__).resolve().parents[1]
if str(VSR_ROOT) not in sys.path:
    sys.path.insert(0, str(VSR_ROOT))

from src import train_critic  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_cpu_import_isolation_in_subprocess() -> None:
    code = (
        f"import sys\nsys.path.insert(0, r'{VSR_ROOT}')\n"
        "import src.train_critic as tc\n"
        "for mod in ('torch', 'transformers', 'peft', 'qwen_vl_utils', 'scipy'):\n"
        "    assert mod not in sys.modules, f'{mod} imported at top level'\n"
        "print('OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_build_train_val_splits_and_fold2_rejection() -> None:
    manifest_p = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
    splits_p = VSR_ROOT / "configs" / "splits.json"
    all_recs = _load_jsonl(manifest_p)
    dev_recs = [r for r in all_recs if int(r["fold"]) in (0, 1)]
    assert len(dev_recs) == 1061

    f0, f1 = train_critic.build_train_val_splits(dev_recs, splits_path=splits_p)
    assert len(f0) == 555 and all(int(r["fold"]) == 0 for r in f0)
    assert len(f1) == 506 and all(int(r["fold"]) == 1 for r in f1)
    assert {r["app_group"] for r in f0}.isdisjoint({r["app_group"] for r in f1})

    # Injecting any Fold 2 record must raise ValueError
    fold2_rec = next(r for r in all_recs if int(r["fold"]) == 2)
    with pytest.raises(ValueError, match="Fold 2|Holdout"):
        train_critic.build_train_val_splits(dev_recs + [fold2_rec], splits_path=splits_p)

    # Disjoint validator rejects sample or group overlap
    with pytest.raises(ValueError, match="overlap"):
        train_critic.validate_train_val_disjoint(f0[:10], f0[5:15])
    fake_same_group = dict(f0[0], sample_id="synthetic_diff_id")
    with pytest.raises(ValueError, match="app_group overlap"):
        train_critic.validate_train_val_disjoint(f0[:5], [fake_same_group])


def test_hard_negative_builder_real_fold0_counts_and_balance() -> None:
    manifest_p = VSR_ROOT / "artifacts" / "all_candidates.jsonl"
    b3_p = VSR_ROOT / "artifacts" / "dev_b3_logits.jsonl"
    all_recs = _load_jsonl(manifest_p)
    f0 = [r for r in all_recs if int(r["fold"]) == 0]
    f1 = [r for r in all_recs if int(r["fold"]) == 1]

    # Must reject Fold 1 records
    with pytest.raises(ValueError, match="Fold 0 ONLY"):
        train_critic.build_hard_negative_examples(f0[:5] + f1[:1])

    b3_by_id = {str(r["sample_id"]): r for r in _load_jsonl(b3_p)}
    ex_a = train_critic.build_hard_negative_examples(f0, b3_by_id=b3_by_id, seed=42, balance_mode="balanced_1to1")
    ex_b = train_critic.build_hard_negative_examples(f0, b3_by_id=b3_by_id, seed=42, balance_mode="balanced_1to1")
    assert ex_a == ex_b, "Hard-negative builder must be deterministic for seed=42"

    stats = train_critic.summarize_hard_negative_stats(ex_a)
    assert stats["positives"] == 619
    assert stats["negatives"] == 619
    assert stats["total_examples"] == 1238
    assert stats["shared_hallucination_negatives"] > 50
    assert stats["b3_hard_fp_negatives"] > 300
    assert all(int(e["fold"]) == 0 for e in ex_a)


def test_prepare_critic_training_batch_dual_view_flattening_and_left_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import torch

    if importlib.util.find_spec("qwen_vl_utils") is None:
        qvu = ModuleType("qwen_vl_utils")

        def _process_vision_info(conversations: list[dict[str, Any]]) -> tuple[list[Any], None]:
            imgs: list[Any] = []
            for msg in conversations:
                content = msg.get("content")
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "image":
                            imgs.append(item.get("image"))
            return imgs, None

        qvu.process_vision_info = _process_vision_info
        monkeypatch.setitem(sys.modules, "qwen_vl_utils", qvu)

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.padding_side = "right"

    class _FakeProcessor:
        def __init__(self, bad_right_pad: bool = False) -> None:
            self.tokenizer = _FakeTokenizer()
            self.seen_images_count = 0
            self.seen_padding_side = ""
            self.bad_right_pad = bad_right_pad

        def apply_chat_template(self, conv: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return "prompt"

        def __call__(self, text: list[str], images: list[Any] | None = None, padding: bool = True, return_tensors: str = "pt") -> dict[str, Any]:
            self.seen_padding_side = self.tokenizer.padding_side
            self.seen_images_count = len(images or [])
            bs = len(text)
            mask = torch.ones((bs, 6), dtype=torch.long)
            if self.bad_right_pad:
                mask[0, -1] = 0
            return {"input_ids": torch.zeros((bs, 6), dtype=torch.long), "attention_mask": mask}

    img = Image.new("RGB", (640, 360), (40, 80, 120))
    images_by_path = {"a.png": img}
    examples = [
        {"img_filename": "a.png", "point": [100, 100], "instruction": "click A", "label": 1, "sample_weight": 1.0},
        {"img_filename": "a.png", "point": [200, 200], "instruction": "click B", "label": 0, "sample_weight": 1.5},
    ]

    proc = _FakeProcessor(bad_right_pad=False)
    inputs, labels, weights = train_critic.prepare_critic_training_batch(
        examples, images_by_path, proc, view_mode="dual_view_crosshair"
    )
    assert proc.seen_padding_side == "left"
    assert proc.seen_images_count == 4, f"Expected 4 flattened images (2x2), got {proc.seen_images_count}"
    assert list(labels.shape) == [2] and float(labels[0]) == 1.0 and float(labels[1]) == 0.0
    assert float(weights[1]) == pytest.approx(1.5)
    assert bool(inputs["attention_mask"][:, -1].all())

    bad_proc = _FakeProcessor(bad_right_pad=True)
    with pytest.raises(AssertionError, match="Left-padding"):
        train_critic.prepare_critic_training_batch(examples, images_by_path, bad_proc, view_mode="dual_view_crosshair")


def test_lora_guard_and_inspect_lm_targets_rejects_vision() -> None:
    import torch

    with pytest.raises(ValueError, match="Vision module forbidden"):
        train_critic.build_lm_lora_config(target_modules=["q_proj", "visual.qkv"])
    with pytest.raises(ValueError, match="Vision module forbidden"):
        train_critic.build_lm_lora_config(target_modules=["patch_embed"])
    with pytest.raises(ValueError, match="rank"):
        train_critic.build_lm_lora_config(r=0)

    class _FakeVLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4), "proj": torch.nn.Linear(4, 4)})
            self.language_model = torch.nn.ModuleDict({"q_proj": torch.nn.Linear(4, 4), "v_proj": torch.nn.Linear(4, 4)})
            self.lm_head = torch.nn.Linear(4, 8)

    m = _FakeVLM()
    targets, exclude = train_critic.inspect_lm_lora_targets(m)
    assert targets == ["q_proj", "v_proj"]
    assert "visual.q_proj" in exclude
    assert all("visual" not in t.lower() for t in targets)

    # Freeze everything except LM q_proj -> assert_vision_frozen passes
    for n, p in m.named_parameters():
        p.requires_grad = "language_model.q_proj" in n
    res = train_critic.assert_vision_frozen(m)
    assert res["trainable_params"] > 0

    # Unfreeze visual param -> assert_vision_frozen raises
    m.visual["q_proj"].weight.requires_grad = True
    with pytest.raises(AssertionError, match="Vision parameter must remain frozen"):
        train_critic.assert_vision_frozen(m)


def test_compute_margin_bce_loss_exact_and_grad_flow() -> None:
    import torch

    logits = torch.tensor(
        [
            [[0.0] * 10, [3.0, 2.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.0] * 10, [-2.0, -1.0, 2.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)
    weights = torch.tensor([1.0, 2.0], dtype=torch.float32)
    loss = train_critic.compute_margin_bce_loss(logits, pos_ids=[0, 1], neg_ids=[2, 3], labels=labels, sample_weights=weights)

    m0 = math.log(math.exp(3.0) + math.exp(2.0)) - math.log(math.exp(-1.0) + math.exp(-2.0))
    m1 = math.log(math.exp(-2.0) + math.exp(-1.0)) - math.log(math.exp(2.5) + math.exp(1.5))
    l0 = math.log1p(math.exp(-m0))
    l1 = math.log1p(math.exp(m1))
    expected = (1.0 * l0 + 2.0 * l1) / 3.0
    assert float(loss.detach()) == pytest.approx(expected, abs=1e-5)

    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
    assert float(logits.grad[:, -1, :4].abs().sum()) > 0.0


def test_temperature_scaling_fit_and_rejection() -> None:
    rng = np.random.default_rng(42)
    true_logits = rng.normal(0.0, 1.5, size=400)
    probs = 1.0 / (1.0 + np.exp(-true_logits))
    labels = (rng.random(400) < probs).astype(int)
    overconfident_margins = 3.5 * true_logits

    fit = train_critic.fit_temperature_scaling(overconfident_margins, labels)
    assert fit["temperature"] > 1.5
    assert fit["nll_after"] < fit["nll_before"]

    cal_probs = train_critic.apply_temperature_scaling(overconfident_margins, fit["temperature"])
    assert cal_probs.shape == (400,) and np.all((cal_probs > 0.0) & (cal_probs < 1.0))

    with pytest.raises(ValueError, match="Temperature"):
        train_critic.apply_temperature_scaling([1.0, -1.0], 0.0)
    with pytest.raises(ValueError, match="Temperature"):
        train_critic.apply_temperature_scaling([1.0, -1.0], -0.5)


def test_train_critic_cli_help_dry_run_and_fold2_rejection(tmp_path: Path) -> None:
    tc_path = VSR_ROOT / "src" / "train_critic.py"
    help_proc = subprocess.run(
        [sys.executable, str(tc_path), "--help"],
        cwd=str(VSR_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert help_proc.returncode == 0

    all_recs = _load_jsonl(VSR_ROOT / "artifacts" / "all_candidates.jsonl")
    dev_recs = [r for r in all_recs if int(r["fold"]) in (0, 1)]
    dev_jsonl = tmp_path / "dev_only.jsonl"
    dev_jsonl.write_text("\n".join(json.dumps(r) for r in dev_recs), encoding="utf-8")

    dry_proc = subprocess.run(
        [sys.executable, str(tc_path), "--manifest", str(dev_jsonl), "--dry-run"],
        cwd=str(VSR_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    dry_out = json.loads(dry_proc.stdout)
    assert dry_out["fold0_train_samples"] == 555
    assert dry_out["fold1_val_samples"] == 506
    assert dry_out["hard_negative_stats"]["positives"] == 619
    assert dry_out["hard_negative_stats"]["negatives"] == 619

    fold2_rec = next(r for r in all_recs if int(r["fold"]) == 2)
    bad_jsonl = tmp_path / "contaminated.jsonl"
    bad_jsonl.write_text("\n".join(json.dumps(r) for r in (dev_recs[:20] + [fold2_rec])), encoding="utf-8")
    bad_proc = subprocess.run(
        [sys.executable, str(tc_path), "--manifest", str(bad_jsonl), "--dry-run"],
        cwd=str(VSR_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_proc.returncode != 0
