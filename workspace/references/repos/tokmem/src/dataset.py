"""
TokMem-GUI Dataset and DataLoader
Handles multimodal input (screenshot + text) for Qwen2.5-VL with memory tokens.
"""

import io
import json
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Optional
from PIL import Image
from qwen_vl_utils import process_vision_info

from comparison_common import JSON_ACTION_INSTRUCTION, build_action_user_text


class TokMemGUIDataset(Dataset):
    """Dataset for TokMem-GUI training/evaluation.

    Training sequence layout:
        [visual tokens] [task description] [HTML candidates] <MEM_website_op> [action output]
    Loss is only computed on:
        - <MEM> token (routing loss)
        - action output tokens (generation loss)
    """

    def __init__(
        self,
        samples: List[dict],
        processor,
        model,
        max_length: int = 2048,
        mode: str = "train",
    ):
        self.samples = samples
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model = model
        self.max_length = max_length
        self.mode = mode

    def __len__(self):
        return len(self.samples)

    def _get_image(self, screenshot_data, max_pixels: int = 384 * 384) -> Optional[Image.Image]:
        """Convert screenshot bytes to PIL Image, resize to limit visual tokens."""
        if screenshot_data is None:
            return None
        try:
            if isinstance(screenshot_data, dict):
                img_bytes = screenshot_data.get("bytes", b"")
            elif isinstance(screenshot_data, bytes):
                img_bytes = screenshot_data
            else:
                return None
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            # Resize to limit the number of visual tokens
            w, h = img.size
            if w * h > max_pixels:
                scale = (max_pixels / (w * h)) ** 0.5
                new_w, new_h = int(w * scale), int(h * scale)
                # Round to nearest multiple of 28 (Qwen2.5-VL patch requirement)
                new_w = max(28, (new_w // 28) * 28)
                new_h = max(28, (new_h // 28) * 28)
                img = img.resize((new_w, new_h), Image.LANCZOS)
            return img
        except Exception:
            return None

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return self._process_single_step(sample)

    def _process_single_step(self, sample: dict) -> dict:
        """Process a single-step sample into model inputs.

        Constructs the Qwen2.5-VL chat format with image + text,
        then appends memory token and action output.
        """
        image = self._get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        memory_token = sample["memory_token"]
        action_output = sample.get("action_output", "")

        # Build Qwen2.5-VL message format
        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})

        user_text = build_action_user_text(task_desc, html_candidates)
        content_parts.append({"type": "text", "text": user_text})

        messages = [
            {"role": "user", "content": content_parts},
        ]

        # Apply chat template to get the user part
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        if self.mode == "eval":
            # For evaluation: only encode the input (no memory token / action output)
            proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
            if image is not None:
                proc_kwargs["images"] = [image]
            inputs = self.processor(**proc_kwargs)

            input_ids = inputs["input_ids"].squeeze(0)
            attention_mask = inputs["attention_mask"].squeeze(0)
            # Hard cap at max_length to avoid OOM on extremely long HTML pages.
            # Truncate from the END (keep head) to preserve image tokens which
            # appear at the beginning of the sequence in Qwen2.5-VL.
            if input_ids.size(0) > self.max_length:
                input_ids = input_ids[:self.max_length]
                attention_mask = attention_mask[:self.max_length]

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "pixel_values": inputs.get("pixel_values"),
                "image_grid_thw": inputs.get("image_grid_thw"),
                "labels": torch.full_like(input_ids, -100),
                "raw_data": sample,
            }

        # Training mode: append memory token + action output to assistant response
        mem_token_id = self.model.get_memory_token_id(memory_token)
        if mem_token_id is None:
            raise ValueError(f"Unknown memory token: {memory_token}")

        # Encode the user message + assistant prefix (no truncation to preserve image tokens)
        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]
        inputs = self.processor(**proc_kwargs)

        input_ids = inputs["input_ids"].squeeze(0)  # [seq_len]
        instruction_len = len(input_ids)

        # Tokenize action output
        action_tokens = self.tokenizer(
            action_output, add_special_tokens=False
        )["input_ids"]

        # Build full sequence: [instruction] + [mem_token] + [action_output] + [eos]
        eos_id = self.tokenizer.eos_token_id
        tail = [mem_token_id] + action_tokens + [eos_id]
        tail_len = len(tail)

        # Reserve space for tail: truncate instruction if needed
        instr_ids = input_ids.tolist()
        max_instr = self.max_length - tail_len
        if max_instr < 1:
            max_instr = 1
        instr_ids = instr_ids[:max_instr]
        instruction_len = len(instr_ids)

        full_ids = instr_ids + tail

        # Build labels: -100 for instruction part, valid for mem token + action output + eos
        labels = [-100] * instruction_len + tail

        # Final truncate (should be no-op now)
        full_ids = full_ids[: self.max_length]
        labels = labels[: self.max_length]

        input_ids = torch.tensor(full_ids, dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "raw_data": sample,
        }

        # Add vision inputs if present
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            result["pixel_values"] = inputs["pixel_values"].squeeze(0)
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            result["image_grid_thw"] = inputs["image_grid_thw"].squeeze(0)

        return result


class TokMemMultiStepDataset(Dataset):
    """Dataset for multi-step (compositional) training.

    Chains multiple steps within the same task trajectory.
    Efficient implementation: a single processor() call per item.
    Assistant spans are located by scanning the final input_ids for the
    "<|im_start|>assistant\\n" marker token sequence.
    """

    def __init__(
        self,
        samples: List[dict],
        processor,
        model,
        max_length: int = 2048,
    ):
        self.samples = samples
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.model = model
        self.max_length = max_length

        # Cache marker token sequences (computed once)
        self.assistant_marker_ids = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )
        im_end = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self.im_end_id = im_end[0] if im_end else None

    def __len__(self):
        return len(self.samples)

    def _get_image(self, screenshot_data, max_pixels: int = 384 * 384) -> Optional[Image.Image]:
        """Load and downscale screenshot to keep token count bounded."""
        if screenshot_data is None:
            return None
        try:
            if isinstance(screenshot_data, dict):
                img_bytes = screenshot_data.get("bytes", b"")
            elif isinstance(screenshot_data, bytes):
                img_bytes = screenshot_data
            else:
                return None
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

    def _build_step_entry(self, step: dict, task_desc: str, step_idx: int) -> dict:
        image = self._get_image(step.get("screenshot"))
        html_candidates = step["html_candidates"]
        memory_token = step["memory_token"]
        action_output = step.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})

        if step_idx == 0:
            user_text = build_action_user_text(task_desc, html_candidates)
        else:
            user_text = (
                f"HTML Candidates:\n{html_candidates}\n\n"
                f"{JSON_ACTION_INSTRUCTION}"
            )
        content_parts.append({"type": "text", "text": user_text})

        return {
            "image": image,
            "user": {"role": "user", "content": content_parts},
            "assistant": {"role": "assistant", "content": f"{memory_token}{action_output}"},
        }

    def _encode_full(self, step_entries: List[dict]) -> dict:
        """Single processor() call for the entire trajectory.

        Returns input_ids, attention_mask, labels, pixel_values, image_grid_thw.
        Labels are valid only on assistant response tokens (mem token + action JSON
        + im_end), located by scanning for <|im_start|>assistant\n marker.
        """
        messages = []
        images = []
        for entry in step_entries:
            messages.append(entry["user"])
            messages.append(entry["assistant"])
            if entry["image"] is not None:
                images.append(entry["image"])

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if images:
            proc_kwargs["images"] = images
        full_inputs = self.processor(**proc_kwargs)

        input_ids = full_inputs["input_ids"].squeeze(0)
        attention_mask = full_inputs["attention_mask"].squeeze(0)
        labels = torch.full_like(input_ids, -100)

        # Locate each assistant span by scanning input_ids for the marker sequence.
        marker = self.assistant_marker_ids
        marker_len = len(marker)
        seq_len = input_ids.size(0)
        ids_list = input_ids.tolist()

        i = 0
        while i <= seq_len - marker_len:
            if ids_list[i:i + marker_len] == marker:
                start = i + marker_len  # first token of assistant content
                # Find the next im_end after start
                end = start
                while end < seq_len and ids_list[end] != self.im_end_id:
                    end += 1
                # Include im_end token in supervision
                end_inclusive = min(end + 1, seq_len)
                labels[start:end_inclusive] = input_ids[start:end_inclusive]
                i = end_inclusive
            else:
                i += 1

        encoded = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

        pixel_values = full_inputs.get("pixel_values")
        if pixel_values is not None:
            if pixel_values.dim() > 2 and pixel_values.size(0) == 1:
                pixel_values = pixel_values.squeeze(0)
            if pixel_values.dim() > 2:
                pixel_values = pixel_values.reshape(-1, pixel_values.size(-1))
            encoded["pixel_values"] = pixel_values

        image_grid_thw = full_inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            if image_grid_thw.dim() == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)
            elif image_grid_thw.dim() > 2:
                image_grid_thw = image_grid_thw.reshape(-1, image_grid_thw.size(-1))
            encoded["image_grid_thw"] = image_grid_thw

        return encoded

    def __getitem__(self, idx):
        sample = self.samples[idx]
        steps = sample["steps"]
        task_desc = sample["task_description"]
        step_entries = [
            self._build_step_entry(step, task_desc, step_idx)
            for step_idx, step in enumerate(steps)
        ]

        # Drop late steps until length fits. Each iteration is one processor call,
        # not 3*N like the previous implementation.
        kept_entries = list(step_entries)
        encoded = self._encode_full(kept_entries)
        while encoded["input_ids"].size(0) > self.max_length and len(kept_entries) > 1:
            kept_entries = kept_entries[:-1]
            encoded = self._encode_full(kept_entries)

        # If even a single step is too long, drop the image (text-only fallback).
        # This avoids head-truncation crashes from sliced image_pad tokens with
        # mismatched pixel_values.
        if encoded["input_ids"].size(0) > self.max_length:
            kept_entries[0] = {**kept_entries[0], "image": None}
            kept_entries[0]["user"] = self._strip_image_from_user(
                kept_entries[0]["user"]
            )
            encoded = self._encode_full(kept_entries)

        # Final hard cap: if still too long even text-only, take the LAST max_length
        # tokens (assistant tail is preserved because no image_pads remain).
        if encoded["input_ids"].size(0) > self.max_length:
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            labels = encoded["labels"]
            encoded["input_ids"] = input_ids[-self.max_length:]
            encoded["attention_mask"] = attention_mask[-self.max_length:]
            encoded["labels"] = labels[-self.max_length:]

        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encoded["labels"],
            "pixel_values": encoded.get("pixel_values"),
            "image_grid_thw": encoded.get("image_grid_thw"),
            "raw_data": sample,
        }

    @staticmethod
    def _strip_image_from_user(user_msg: dict) -> dict:
        """Return a copy of the user message with image content parts removed."""
        new_content = [
            part for part in user_msg.get("content", [])
            if not (isinstance(part, dict) and part.get("type") == "image")
        ]
        return {"role": user_msg["role"], "content": new_content}


def collate_fn(batch, tokenizer):
    """Collate function with left-padding for variable-length sequences."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids_list = []
    attention_mask_list = []
    labels_list = []
    raw_data_list = []
    pixel_values_list = []
    image_grid_thw_list = []

    for item in batch:
        seq_len = item["input_ids"].size(0)
        pad_len = max_len - seq_len

        # Left padding
        input_ids_list.append(
            torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), item["input_ids"]])
        )
        attention_mask_list.append(
            torch.cat([torch.zeros(pad_len, dtype=torch.long), item["attention_mask"]])
        )
        labels_list.append(
            torch.cat([torch.full((pad_len,), -100, dtype=torch.long), item["labels"]])
        )
        raw_data_list.append(item.get("raw_data"))

        if "pixel_values" in item and item["pixel_values"] is not None:
            pixel_values_list.append(item["pixel_values"])
        if "image_grid_thw" in item and item["image_grid_thw"] is not None:
            thw = item["image_grid_thw"]
            if thw.dim() == 1:
                thw = thw.unsqueeze(0)  # [3] -> [1, 3]
            image_grid_thw_list.append(thw)

    result = {
        "input_ids": torch.stack(input_ids_list),
        "attention_mask": torch.stack(attention_mask_list),
        "labels": torch.stack(labels_list),
        "raw_data": raw_data_list,
    }

    # Stack pixel values and grid info if all samples have them
    if pixel_values_list and len(pixel_values_list) == len(batch):
        result["pixel_values"] = torch.cat(pixel_values_list, dim=0)
    if image_grid_thw_list and len(image_grid_thw_list) == len(batch):
        result["image_grid_thw"] = torch.cat(image_grid_thw_list, dim=0)

    return result


def create_dataloaders(
    model,
    processor,
    train_samples: Optional[List[dict]] = None,
    val_samples: Optional[List[dict]] = None,
    test_samples: Optional[List[dict]] = None,
    batch_size: int = 4,
    eval_batch_size: int = 8,
    max_length: int = 2048,
    multi_step: bool = False,
):
    """Create DataLoaders for training and evaluation."""
    DatasetClass = TokMemMultiStepDataset if multi_step else TokMemGUIDataset

    train_loader = None
    if train_samples:
        train_dataset = DatasetClass(
            train_samples, processor, model, max_length=max_length
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, processor.tokenizer),
            num_workers=0,
        )

    val_loader = None
    if val_samples:
        # Use training mode so labels include MEM token + action output for proper validation loss
        val_dataset = TokMemGUIDataset(
            val_samples, processor, model, max_length=max_length, mode="train"
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, processor.tokenizer),
            num_workers=0,
        )

    test_loader = None
    if test_samples:
        test_dataset = TokMemGUIDataset(
            test_samples, processor, model, max_length=max_length, mode="eval"
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, processor.tokenizer),
            num_workers=0,
        )

    return train_loader, val_loader, test_loader
