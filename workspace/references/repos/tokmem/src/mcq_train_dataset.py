"""
MCQ-format training dataset for LoRA and TokMem experiments.

Shared between:
  - run_lora_mcq.py (no memory token prefix)
  - run_tokmem_mcq.py (memory token prefix on every sample)

The dataset produces full sequences with assistant target in MCQ format:
    ELEMENT: <letter>
    ACTION: <op>
    VALUE: <value>
Prefixed optionally by a memory token (for TokMem).

Labels are -100 for everything before the assistant turn, and the real
token ids for the assistant body (memory token + MCQ text).
"""

import io
from typing import Callable, List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from mcq_common import build_mcq_prompt


def _get_image(screenshot_data, max_pixels: int = 384 * 384):
    if screenshot_data is None:
        return None
    try:
        if isinstance(screenshot_data, dict):
            img_bytes = screenshot_data.get("bytes", b"")
        else:
            img_bytes = screenshot_data
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        if w * h > max_pixels:
            scale = (max_pixels / (w * h)) ** 0.5
            new_w = max(28, (int(w * scale) // 28) * 28)
            new_h = max(28, (int(h * scale) // 28) * 28)
            img = img.resize((new_w, new_h), Image.LANCZOS)
        return img
    except Exception:
        return None


def _build_mcq_body(sample: dict) -> str:
    """Construct the structured assistant body (no memory token prefix)."""
    op = sample["gt_operation"]
    if op == "CLICK":
        return f"ELEMENT: {sample['gt_letter']}\nACTION: CLICK\nVALUE: "
    return (
        f"ELEMENT: {sample['gt_letter']}\n"
        f"ACTION: {op}\n"
        f"VALUE: {sample['gt_value']}"
    )


class MCQTrainDataset(Dataset):
    """PyTorch Dataset for MCQ-format supervised fine-tuning.

    Args:
        mcq_samples: list of dicts from prepare_mcq_samples(), each with
            task_description, letter_map, gt_letter, gt_operation, gt_value,
            screenshot, and optionally memory_token.
        processor: Qwen2_5_VL AutoProcessor
        max_length: hard cap on sequence length (head-truncate)
        assistant_prefix_fn: optional callable sample -> str, returns a prefix
            string inserted before the assistant body. Used by TokMem to
            prepend the memory token (e.g. "<MEM_amazon_type>"). None
            (default) means no prefix (LoRA baseline).
        assistant_body_fn: optional callable sample -> str, returns the
            assistant body (appended after prefix). Defaults to the MCQ
            scaffolded body ("ELEMENT: F\\nACTION: TYPE\\nVALUE: 08817").
            Pass compact_common.build_compact_assistant_body for the
            original-paper-faithful compact format.
    """

    def __init__(
        self,
        mcq_samples: List[dict],
        processor,
        max_length: int = 2048,
        assistant_prefix_fn: Optional[Callable[[dict], str]] = None,
        assistant_body_fn: Optional[Callable[[dict], str]] = None,
    ):
        self.samples = mcq_samples
        self.processor = processor
        self.max_length = max_length
        self.prefix_fn = assistant_prefix_fn
        self.body_fn = assistant_body_fn or _build_mcq_body

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        image = _get_image(sample.get("screenshot"))

        # ---- 1) Build prompt (identical to eval time) ----
        user_text = build_mcq_prompt(sample["task_description"], sample["letter_map"])

        # ---- 2) Build assistant target ----
        prefix = self.prefix_fn(sample) if self.prefix_fn else ""
        mcq_body = self.body_fn(sample)
        assistant_text = f"{prefix}{mcq_body}"

        # ---- 3) Tokenize full sequence ----
        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        content_parts.append({"type": "text", "text": user_text})

        messages_full = [
            {"role": "user", "content": content_parts},
            {"role": "assistant", "content": assistant_text},
        ]
        text_full = self.processor.apply_chat_template(
            messages_full, tokenize=False, add_generation_prompt=False
        )
        proc_kwargs = {"text": [text_full], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]
        inputs = self.processor(**proc_kwargs)
        input_ids = inputs["input_ids"].squeeze(0)

        # ---- 4) Locate assistant start via prompt-only tokenization ----
        messages_prompt = [{"role": "user", "content": content_parts}]
        text_prompt = self.processor.apply_chat_template(
            messages_prompt, tokenize=False, add_generation_prompt=True
        )
        proc_instr = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_instr["images"] = [image]
        instr_inputs = self.processor(**proc_instr)
        instr_len = instr_inputs["input_ids"].shape[1]

        # ---- 5) Label masking: everything before assistant -> -100 ----
        labels = input_ids.clone()
        labels[:instr_len] = -100

        # ---- 6) Head-truncate to max_length (preserves image tokens at start) ----
        input_ids = input_ids[: self.max_length]
        labels = labels[: self.max_length]

        result = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            result["pixel_values"] = inputs["pixel_values"].squeeze(0)
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            thw = inputs["image_grid_thw"]
            if thw.dim() == 2 and thw.size(0) == 1:
                thw = thw.squeeze(0)
            result["image_grid_thw"] = thw
        return result


def mcq_collate_fn(batch, tokenizer):
    """Collate function matching run_baseline_lora.collate_fn semantics.

    Left-pads input_ids with pad_id, labels with -100, attention_mask with 0,
    so that the assistant targets at the right stay aligned across the batch.
    Concatenates pixel_values along the patch dimension (Qwen2.5-VL packing).
    """
    pad_id = tokenizer.pad_token_id or 0
    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids_list, mask_list, labels_list = [], [], []
    pv_list, thw_list = [], []

    for item in batch:
        pad_len = max_len - item["input_ids"].size(0)
        input_ids_list.append(
            torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), item["input_ids"]])
        )
        mask_list.append(
            torch.cat([torch.zeros(pad_len, dtype=torch.long), item["attention_mask"]])
        )
        labels_list.append(
            torch.cat([torch.full((pad_len,), -100, dtype=torch.long), item["labels"]])
        )
        if "pixel_values" in item and item["pixel_values"] is not None:
            pv_list.append(item["pixel_values"])
        if "image_grid_thw" in item and item["image_grid_thw"] is not None:
            thw = item["image_grid_thw"]
            if thw.dim() == 1:
                thw = thw.unsqueeze(0)
            thw_list.append(thw)

    result = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(mask_list),
        "labels": torch.stack(labels_list),
    }
    if pv_list and len(pv_list) == len(batch):
        result["pixel_values"] = torch.cat(pv_list, dim=0)
    if thw_list and len(thw_list) == len(batch):
        result["image_grid_thw"] = torch.cat(thw_list, dim=0)
    return result
