"""
Baseline: LoRA Fine-tuning on Qwen2.5-VL-7B
Fine-tunes Q/V adapters (rank=8) on the same Multimodal-Mind2Web data.
Trains to predict action output directly (no memory tokens).
"""

import os
import json
import torch
import time
from peft import LoraConfig, get_peft_model, TaskType
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from PIL import Image
import io

from comparison_common import (
    MAX_LENGTH,
    SCHEDULER_NAME,
    WARMUP_RATIO,
    build_action_user_text,
    load_comparison_splits,
    save_comparison_metadata,
)


class LoRADataset(Dataset):
    """Dataset for LoRA baseline. No memory tokens - directly predict action output."""

    def __init__(self, samples, processor, max_length=MAX_LENGTH):
        self.samples = samples
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def _get_image(self, screenshot_data):
        if screenshot_data is None:
            return None
        try:
            if isinstance(screenshot_data, dict):
                img_bytes = screenshot_data.get("bytes", b"")
            else:
                img_bytes = screenshot_data
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            w, h = img.size
            max_pixels = 384 * 384
            if w * h > max_pixels:
                scale = (max_pixels / (w * h)) ** 0.5
                new_w = max(28, (int(w * scale) // 28) * 28)
                new_h = max(28, (int(h * scale) // 28) * 28)
                img = img.resize((new_w, new_h), Image.LANCZOS)
            return img
        except Exception:
            return None

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = self._get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        action_output = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = build_action_user_text(task_desc, html_candidates)
        content_parts.append({"type": "text", "text": user_text})

        messages = [
            {"role": "user", "content": content_parts},
            {"role": "assistant", "content": action_output},
        ]

        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]
        inputs = self.processor(**proc_kwargs)

        input_ids = inputs["input_ids"].squeeze(0)

        # Find where assistant response starts to mask instruction
        assistant_text = self.processor.apply_chat_template(
            [{"role": "user", "content": content_parts}],
            tokenize=False, add_generation_prompt=True
        )
        proc_instr = {"text": [assistant_text], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_instr["images"] = [image]
        instr_inputs = self.processor(**proc_instr)
        instr_len = instr_inputs["input_ids"].shape[1]

        # Labels: -100 for instruction, valid for response
        labels = input_ids.clone()
        labels[:instr_len] = -100

        # Truncate
        input_ids = input_ids[:self.max_length]
        labels = labels[:self.max_length]

        result = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": labels,
        }
        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            result["pixel_values"] = inputs["pixel_values"].squeeze(0)
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            result["image_grid_thw"] = inputs["image_grid_thw"].squeeze(0)
        return result


def collate_fn(batch, tokenizer):
    pad_id = tokenizer.pad_token_id or 0
    max_len = max(item["input_ids"].size(0) for item in batch)

    input_ids_list, mask_list, labels_list = [], [], []
    pv_list, thw_list = [], []

    for item in batch:
        pad_len = max_len - item["input_ids"].size(0)
        input_ids_list.append(torch.cat([torch.full((pad_len,), pad_id, dtype=torch.long), item["input_ids"]]))
        mask_list.append(torch.cat([torch.zeros(pad_len, dtype=torch.long), item["attention_mask"]]))
        labels_list.append(torch.cat([torch.full((pad_len,), -100, dtype=torch.long), item["labels"]]))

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


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora"
    os.makedirs(output_dir, exist_ok=True)

    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # ── Data ──
    print("Loading data...")
    splits = load_comparison_splits(data_dir)
    train_samples = splits["train_samples"]
    val_samples = splits["val_samples"]
    comparison_meta = dict(splits["metadata"])
    comparison_meta.update({
        "experiment": "baseline_lora",
        "train_target": "assistant_action_json_only",
        "loss_supervision": "assistant_response_only",
        "optimizer": "AdamW",
        "lr": 5e-5,
        "weight_decay": 1e-2,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "v_proj"],
    })
    save_comparison_metadata(output_dir, "comparison_setup.json", comparison_meta)
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    # ── Model ──
    print("Loading model with LoRA...")
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=28*28, max_pixels=384*384)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.gradient_checkpointing_enable()

    # Apply LoRA to Q/V projections
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── DataLoaders ──
    train_dataset = LoRADataset(train_samples, processor, max_length=MAX_LENGTH)
    val_dataset = LoRADataset(val_samples, processor, max_length=MAX_LENGTH)

    train_loader = DataLoader(
        train_dataset, batch_size=4, shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=4, shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )

    # ── Training ──
    print("Training...")
    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    total_steps = len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )
    print(f"Scheduler: {SCHEDULER_NAME} (warmup_ratio={WARMUP_RATIO})")

    model.train()
    t0 = time.time()
    running_loss = 0
    running_count = 0

    for batch_idx, batch in enumerate(train_loader):
        fwd_kwargs = {
            "input_ids": batch["input_ids"].to("cuda"),
            "attention_mask": batch["attention_mask"].to("cuda"),
            "labels": batch["labels"].to("cuda"),
        }
        if "pixel_values" in batch and batch["pixel_values"] is not None:
            fwd_kwargs["pixel_values"] = batch["pixel_values"].to("cuda", dtype=torch.bfloat16)
        if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
            fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"].to("cuda")

        outputs = model(**fwd_kwargs)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        running_loss += loss.item()
        running_count += 1

        if (batch_idx + 1) % 100 == 0:
            avg_loss = running_loss / running_count
            lr = scheduler.get_last_lr()[0]
            print(f"Step {batch_idx+1}/{total_steps} Loss: {avg_loss:.4f} LR: {lr:.6f}")
            running_loss = 0
            running_count = 0

    train_time = time.time() - t0
    print(f"Training time: {train_time/60:.1f} min")

    # Save
    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    print(f"LoRA adapter saved to {output_dir}/lora_adapter")

    # ── Validation loss ──
    model.eval()
    val_loss = 0
    val_count = 0
    with torch.no_grad():
        for batch in val_loader:
            fwd_kwargs = {
                "input_ids": batch["input_ids"].to("cuda"),
                "attention_mask": batch["attention_mask"].to("cuda"),
                "labels": batch["labels"].to("cuda"),
            }
            if "pixel_values" in batch and batch["pixel_values"] is not None:
                fwd_kwargs["pixel_values"] = batch["pixel_values"].to("cuda", dtype=torch.bfloat16)
            if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"].to("cuda")
            outputs = model(**fwd_kwargs)
            if outputs.loss is not None:
                val_loss += outputs.loss.item()
                val_count += 1

    avg_val_loss = val_loss / max(val_count, 1)
    print(f"Val Loss: {avg_val_loss:.4f}")

    with open(os.path.join(output_dir, "result.json"), "w") as f:
        json.dump(
            {
                "val_loss": avg_val_loss,
                "train_time_sec": train_time,
                "scheduler": SCHEDULER_NAME,
                "warmup_ratio": WARMUP_RATIO,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
            },
            f,
            indent=2,
        )

    print("LoRA baseline complete!")


if __name__ == "__main__":
    main()
