"""Visual prompt renderers and logit-based 2B Critic scorer for VSR.

Top-level imports are strictly restricted to Python stdlib, NumPy, and Pillow so CPU
unit tests and offline tooling never import `torch`, `transformers`, `peft`, or
`qwen_vl_utils`. Heavy model dependencies are lazy-imported inside `CriticScorer`.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw


GUI_ACTOR_VERIFIER_PROMPT = (
    "Please observe the screenshot and exame whether the hollow red circle accurately "
    "placed on the intended position in the image: '{}'. Answer True or False."
)

DUAL_VIEW_VERIFIER_PROMPT = (
    "You are given two views of a GUI screenshot: (1) a 512x512 local crop centered on the "
    "candidate position marked by a clear-center hollow crosshair, and (2) a 640x360 global "
    "thumbnail showing the local crop bounding box. Judge whether the candidate point at the "
    "crosshair center accurately lands on the intended element: '{}'. Answer True or False."
)

NO_MARK_VERIFIER_PROMPT = (
    "Please observe the 512x512 local screenshot crop centered on the candidate position and "
    "judge whether the center pixel lands on the intended element: '{}'. Answer True or False."
)

SOLID_CIRCLE_VERIFIER_PROMPT = (
    "Please observe the screenshot and judge whether the solid red circle is accurately "
    "placed on the intended position in the image: '{}'. Answer True or False."
)

# Verified Qwen2-VL / Qwen3-VL BPE token IDs for microsoft/GUI-Actor-Verifier-2B
GUI_ACTOR_TRUE_IDS: tuple[int, ...] = (2514, 3007, 1866, 830, 20611)
GUI_ACTOR_FALSE_IDS: tuple[int, ...] = (4049, 3557, 3849, 895, 30351)
GUI_ACTOR_OFFICIAL_TRUE_IDS: tuple[int, ...] = (2514,)
GUI_ACTOR_OFFICIAL_FALSE_IDS: tuple[int, ...] = (4049,)

TRUE_TEXT_VARIANTS: tuple[str, ...] = ("True", " True", "true", " true", "TRUE")
FALSE_TEXT_VARIANTS: tuple[str, ...] = ("False", " False", "false", " false", "FALSE")

DEFAULT_MIN_PIXELS = 3136
DEFAULT_MAX_PIXELS = 2116800

VALID_VIEW_MODES = frozenset(
    {
        "gui_actor_native_crop500",
        "gui_actor_native_full",
        "dual_view_crosshair",
        "no_mark_centered",
        "solid_circle",
    }
)


def _extract_centered_patch(
    image: Image.Image,
    point_px: Sequence[float],
    crop_size: int,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Extract a fixed `(crop_size, crop_size)` RGB patch centered at `point_px`.

    Out-of-bounds areas near screenshot edges or on tiny images are symmetrically padded
    with `(0, 0, 0)` so `(int(round(px)), int(round(py)))` always maps to
    `(crop_size // 2, crop_size // 2)`. Never mutates the input `image`.
    """
    if crop_size <= 0:
        raise ValueError(f"crop_size must be positive, got {crop_size}")
    rgb = image.convert("RGB")
    width, height = rgb.size
    cx = int(round(float(point_px[0])))
    cy = int(round(float(point_px[1])))

    half = crop_size // 2
    left = cx - half
    top = cy - half
    right = left + crop_size
    bottom = top + crop_size

    src_left = max(0, left)
    src_top = max(0, top)
    src_right = min(width, right)
    src_bottom = min(height, bottom)

    canvas = Image.new("RGB", (crop_size, crop_size), (0, 0, 0))
    if src_right > src_left and src_bottom > src_top:
        patch = rgb.crop((src_left, src_top, src_right, src_bottom))
        canvas.paste(patch, (src_left - left, src_top - top))

    clamped_box = (src_left, src_top, src_right, src_bottom)
    return canvas, clamped_box


def render_gui_actor_native_crop500(
    image: Image.Image,
    point_px: Sequence[float],
    radius: int = 7,
    width: int = 3,
    crop_size: int = 500,
) -> Image.Image:
    """Render `(500, 500)` centered RGB patch with a hollow red circle at `(250, 250)`."""
    canvas, _ = _extract_centered_patch(image, point_px, crop_size=int(crop_size))
    half = int(crop_size) // 2
    r = max(1, int(radius))
    w = max(1, int(width))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([half - r, half - r, half + r, half + r], outline=(255, 0, 0), width=w)
    return canvas


def render_gui_actor_native_full(
    image: Image.Image,
    point_px: Sequence[float],
) -> Image.Image:
    """Render full-resolution RGB screenshot with official height-scaled hollow red circle."""
    out = image.convert("RGB").copy()
    _, height = out.size
    cx = int(round(float(point_px[0])))
    cy = int(round(float(point_px[1])))
    size = float(height) / 1000.0 * 1.2
    r = max(1, int(math.ceil(8.0 * size)))
    w = max(1, int(math.ceil(4.0 * size)))
    draw = ImageDraw.Draw(out)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 0), width=w)
    return out


def render_dual_view_crosshair(
    image: Image.Image,
    point_px: Sequence[float],
    local_size: int = 512,
    global_size: tuple[int, int] = (640, 360),
) -> tuple[Image.Image, Image.Image]:
    """Render `(local_512, global_640x360)` with clear-center crosshair and global bbox.

    The inner disk (`r < 14` px around `(local_size // 2, local_size // 2)`) is left
    100% unmodified so tiny icons/text under the predicted point remain unobstructed.
    """
    local_s = int(local_size)
    im_local, src_box = _extract_centered_patch(image, point_px, crop_size=local_s)
    half = local_s // 2

    # Outward hollow crosshair starting at r_clear=16 (> 14 to stay clear even with width=3).
    r_clear = 16
    r_outer = 36
    r_ring = 24
    draw_local = ImageDraw.Draw(im_local)
    red = (255, 0, 0)
    draw_local.line([(half - r_outer, half), (half - r_clear, half)], fill=red, width=3)
    draw_local.line([(half + r_clear, half), (half + r_outer, half)], fill=red, width=3)
    draw_local.line([(half, half - r_outer), (half, half - r_clear)], fill=red, width=3)
    draw_local.line([(half, half + r_clear), (half, half + r_outer)], fill=red, width=3)
    draw_local.ellipse([half - r_ring, half - r_ring, half + r_ring, half + r_ring], outline=red, width=2)

    rgb = image.convert("RGB")
    width, height = rgb.size
    gw, gh = int(global_size[0]), int(global_size[1])
    if gw <= 0 or gh <= 0:
        raise ValueError(f"global_size must be positive, got {global_size}")
    im_global = rgb.resize((gw, gh))

    sl, st, sr, sb = src_box
    if sr > sl and sb > st:
        gx1 = max(0, min(gw - 2, int(round(sl * gw / float(width)))))
        gy1 = max(0, min(gh - 2, int(round(st * gh / float(height)))))
        gx2 = max(gx1 + 1, min(gw - 1, int(round(sr * gw / float(width)))))
        gy2 = max(gy1 + 1, min(gh - 1, int(round(sb * gh / float(height)))))
    else:
        gx1, gy1, gx2, gy2 = 0, 0, max(1, gw // 8), max(1, gh // 8)
    draw_global = ImageDraw.Draw(im_global)
    draw_global.rectangle([gx1, gy1, gx2, gy2], outline=red, width=3)
    return im_local, im_global


def render_no_mark_centered(
    image: Image.Image,
    point_px: Sequence[float],
    crop_size: int = 512,
) -> Image.Image:
    """Render `(512, 512)` centered RGB patch with zero visual markers."""
    canvas, _ = _extract_centered_patch(image, point_px, crop_size=int(crop_size))
    return canvas


def render_solid_circle(
    image: Image.Image,
    point_px: Sequence[float],
    crop_size: int = 512,
    radius: int = 10,
) -> Image.Image:
    """Render `(512, 512)` centered RGB patch with a filled solid red circle at `(256, 256)`."""
    canvas, _ = _extract_centered_patch(image, point_px, crop_size=int(crop_size))
    half = int(crop_size) // 2
    r = max(1, int(radius))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([half - r, half - r, half + r, half + r], fill=(255, 0, 0), outline=(255, 0, 0))
    return canvas


def render_critic_view(
    image: Image.Image,
    point_px: Sequence[float],
    view_mode: str = "gui_actor_native_crop500",
) -> list[Image.Image]:
    """Dispatch renderer by `view_mode`, always returning a list of PIL RGB images."""
    if view_mode == "gui_actor_native_crop500":
        return [render_gui_actor_native_crop500(image, point_px)]
    if view_mode == "gui_actor_native_full":
        return [render_gui_actor_native_full(image, point_px)]
    if view_mode == "dual_view_crosshair":
        im_local, im_global = render_dual_view_crosshair(image, point_px)
        return [im_local, im_global]
    if view_mode == "no_mark_centered":
        return [render_no_mark_centered(image, point_px)]
    if view_mode == "solid_circle":
        return [render_solid_circle(image, point_px)]
    raise ValueError(f"Unsupported view_mode={view_mode!r}. Expected one of {sorted(VALID_VIEW_MODES)}")


def stable_sigmoid(x: float) -> float:
    """Overflow-safe scalar logistic sigmoid."""
    val = float(x)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite logit margin for sigmoid: {x}")
    if val >= 0.0:
        return 1.0 / (1.0 + math.exp(-val))
    exp_x = math.exp(val)
    return exp_x / (1.0 + exp_x)


def _to_1d_float64(logits_1d: Any) -> np.ndarray:
    if hasattr(logits_1d, "detach"):
        arr = logits_1d.detach().float().cpu().numpy().astype(np.float64, copy=False)
    else:
        arr = np.asarray(logits_1d, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"logits_1d must be non-empty 1D array, got shape {arr.shape}")
    return arr


def _logsumexp_1d(vals: np.ndarray) -> float:
    max_v = float(np.max(vals))
    if not math.isfinite(max_v):
        raise ValueError(f"Non-finite values in logsumexp input: {vals}")
    return max_v + math.log(float(np.sum(np.exp(vals - max_v))))


def compute_true_false_margin(
    logits_1d: Any,
    pos_ids: Sequence[int],
    neg_ids: Sequence[int],
) -> float:
    """Compute `logsumexp(logits[pos_ids]) - logsumexp(logits[neg_ids])` in `float64`."""
    arr = _to_1d_float64(logits_1d)
    pos = [int(i) for i in pos_ids]
    neg = [int(i) for i in neg_ids]
    if not pos or not neg:
        raise ValueError("pos_ids and neg_ids must both be non-empty")
    pos_lse = _logsumexp_1d(arr[pos])
    neg_lse = _logsumexp_1d(arr[neg])
    return float(pos_lse - neg_lse)


def summarize_true_false_logits(
    logits_1d: Any,
    pos_ids: Sequence[int] = GUI_ACTOR_TRUE_IDS,
    neg_ids: Sequence[int] = GUI_ACTOR_FALSE_IDS,
    official_pos_ids: Sequence[int] = GUI_ACTOR_OFFICIAL_TRUE_IDS,
    official_neg_ids: Sequence[int] = GUI_ACTOR_OFFICIAL_FALSE_IDS,
) -> dict[str, float]:
    """Compute both aggregated-variant and official single-token True/False margins & probs."""
    arr = _to_1d_float64(logits_1d)
    pos = [int(i) for i in pos_ids]
    neg = [int(i) for i in neg_ids]
    off_pos = [int(i) for i in official_pos_ids]
    off_neg = [int(i) for i in official_neg_ids]
    if not pos or not neg or not off_pos or not off_neg:
        raise ValueError("All token ID lists must be non-empty")

    pos_lse = _logsumexp_1d(arr[pos])
    neg_lse = _logsumexp_1d(arr[neg])
    margin_all = float(pos_lse - neg_lse)

    off_pos_lse = _logsumexp_1d(arr[off_pos])
    off_neg_lse = _logsumexp_1d(arr[off_neg])
    margin_official = float(off_pos_lse - off_neg_lse)

    return {
        "pos_logsumexp": float(pos_lse),
        "neg_logsumexp": float(neg_lse),
        "margin_all": margin_all,
        "prob_all": stable_sigmoid(margin_all),
        "margin_official": margin_official,
        "prob_official": stable_sigmoid(margin_official),
    }


def resolve_true_false_token_ids(tokenizer: Any) -> dict[str, list[int]]:
    """Resolve `True`/`False` case/space variant token IDs from a HuggingFace tokenizer."""
    pos_ids: list[int] = []
    neg_ids: list[int] = []

    for txt in TRUE_TEXT_VARIANTS:
        ids = [int(x) for x in tokenizer.encode(txt, add_special_tokens=False)]
        if len(ids) == 1 and ids[0] not in pos_ids:
            pos_ids.append(ids[0])
    for txt in FALSE_TEXT_VARIANTS:
        ids = [int(x) for x in tokenizer.encode(txt, add_special_tokens=False)]
        if len(ids) == 1 and ids[0] not in neg_ids:
            neg_ids.append(ids[0])

    if not pos_ids:
        pos_ids = list(GUI_ACTOR_TRUE_IDS)
    if not neg_ids:
        neg_ids = list(GUI_ACTOR_FALSE_IDS)

    off_pos = [int(x) for x in tokenizer.encode("True", add_special_tokens=False)]
    off_neg = [int(x) for x in tokenizer.encode("False", add_special_tokens=False)]
    official_pos = [off_pos[0]] if off_pos else [pos_ids[0]]
    official_neg = [off_neg[0]] if off_neg else [neg_ids[0]]

    return {
        "pos_ids": pos_ids,
        "neg_ids": neg_ids,
        "official_pos_ids": official_pos,
        "official_neg_ids": official_neg,
    }


def build_critic_messages(
    image: Image.Image,
    point_px: Sequence[float],
    instruction: str,
    view_mode: str = "gui_actor_native_crop500",
) -> list[dict[str, Any]]:
    """Build Qwen-VL chat conversation with rendered visual prompt(s) for a candidate."""
    images = render_critic_view(image, point_px, view_mode=view_mode)
    if view_mode in ("gui_actor_native_crop500", "gui_actor_native_full"):
        prompt_text = GUI_ACTOR_VERIFIER_PROMPT.format(instruction)
    elif view_mode == "dual_view_crosshair":
        prompt_text = DUAL_VIEW_VERIFIER_PROMPT.format(instruction)
    elif view_mode == "no_mark_centered":
        prompt_text = NO_MARK_VERIFIER_PROMPT.format(instruction)
    elif view_mode == "solid_circle":
        prompt_text = SOLID_CIRCLE_VERIFIER_PROMPT.format(instruction)
    else:
        raise ValueError(f"Unsupported view_mode={view_mode!r}")

    content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": prompt_text})
    return [{"role": "user", "content": content}]


class CriticScorer:
    """Lazy-loading 2B Critic wrapper supporting GUI-Actor-Verifier-2B, Qwen3-VL-2B & LoRA."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        model_path: str = "microsoft/GUI-Actor-Verifier-2B",
        view_mode: str = "gui_actor_native_crop500",
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        token_ids: dict[str, list[int]] | None = None,
    ) -> None:
        if view_mode not in VALID_VIEW_MODES:
            raise ValueError(f"Unsupported view_mode={view_mode!r}")
        self.model = model
        self.processor = processor
        self.model_path = str(model_path)
        self.view_mode = str(view_mode)
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        if token_ids is not None:
            self.token_ids = token_ids
        elif hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.token_ids = resolve_true_false_token_ids(self.processor.tokenizer)
        else:
            self.token_ids = {
                "pos_ids": list(GUI_ACTOR_TRUE_IDS),
                "neg_ids": list(GUI_ACTOR_FALSE_IDS),
                "official_pos_ids": list(GUI_ACTOR_OFFICIAL_TRUE_IDS),
                "official_neg_ids": list(GUI_ACTOR_OFFICIAL_FALSE_IDS),
            }

    @classmethod
    def from_pretrained(
        cls,
        model_path: str = "microsoft/GUI-Actor-Verifier-2B",
        adapter_path: str | None = None,
        view_mode: str = "gui_actor_native_crop500",
        attn_implementation: str = "sdpa",
        torch_dtype: str = "bfloat16",
        device_map: str = "auto",
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> "CriticScorer":
        """Lazy-load base Qwen2-VL / Qwen3-VL Critic and optional PEFT LoRA adapter."""
        import torch
        from transformers import AutoConfig, AutoProcessor, Qwen2VLForConditionalGeneration

        dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
        config = AutoConfig.from_pretrained(model_path)
        model_type = getattr(config, "model_type", "").lower()

        if model_type == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration

            model_cls = Qwen3VLForConditionalGeneration
        else:
            model_cls = Qwen2VLForConditionalGeneration

        base_model = model_cls.from_pretrained(
            model_path,
            torch_dtype=dtype,
            attn_implementation=attn_implementation,
            device_map=device_map,
        )
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            model = base_model
        model.eval()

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

        return cls(
            model=model,
            processor=processor,
            model_path=model_path,
            view_mode=view_mode,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    def _device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return "cpu"

    def score_candidate(
        self,
        image: Image.Image,
        point_px: Sequence[float],
        instruction: str,
        view_mode: str | None = None,
    ) -> dict[str, float]:
        """Score a single `(image, point_px, instruction)` candidate."""
        return self.score_batch(
            [(image, point_px, instruction)],
            batch_size=1,
            view_mode=view_mode,
        )[0]

    def score_batch(
        self,
        items: Iterable[tuple[Image.Image, Sequence[float], str] | dict[str, Any]],
        batch_size: int = 8,
        view_mode: str | None = None,
    ) -> list[dict[str, float]]:
        """Score a list of candidates with left-padded batching."""
        import torch
        from qwen_vl_utils import process_vision_info

        mode = self.view_mode if view_mode is None else str(view_mode)
        if mode not in VALID_VIEW_MODES:
            raise ValueError(f"Unsupported view_mode={mode!r}")

        normalized: list[tuple[Image.Image, Sequence[float], str]] = []
        for item in items:
            if isinstance(item, dict):
                normalized.append((item["image"], item["point_px"], str(item["instruction"])))
            else:
                img, pt, instr = item
                normalized.append((img, pt, str(instr)))

        if not normalized:
            return []

        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "left"

        bs = max(1, int(batch_size))
        results: list[dict[str, float]] = []
        device = self._device()

        for start in range(0, len(normalized), bs):
            chunk = normalized[start : start + bs]
            conversations = [
                build_critic_messages(img, pt, instr, view_mode=mode)
                for img, pt, instr in chunk
            ]
            texts = [
                self.processor.apply_chat_template(
                    conv, tokenize=False, add_generation_prompt=True
                )
                for conv in conversations
            ]
            all_images: list[Any] = []
            for conv in conversations:
                img_inputs, _ = process_vision_info(conv)
                if img_inputs:
                    all_images.extend(img_inputs)

            proc_kwargs: dict[str, Any] = {
                "text": texts,
                "images": all_images if all_images else None,
                "padding": True,
                "return_tensors": "pt",
            }
            inputs = self.processor(**proc_kwargs)
            if hasattr(inputs, "to"):
                inputs = inputs.to(device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            next_logits = outputs.logits[:, -1, :]
            for idx in range(len(chunk)):
                stats = summarize_true_false_logits(
                    next_logits[idx],
                    pos_ids=self.token_ids["pos_ids"],
                    neg_ids=self.token_ids["neg_ids"],
                    official_pos_ids=self.token_ids["official_pos_ids"],
                    official_neg_ids=self.token_ids["official_neg_ids"],
                )
                results.append(stats)

        return results
