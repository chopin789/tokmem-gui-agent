"""
Fair LoRA Baseline: Train on train split, evaluate on test_task.

Standard LoRA (rank=8, q_proj+v_proj, all language layers) following the
TokMem paper's baseline setup. No parameter matching constraint.

Training data : Mind2Web train split  (same as TokMem Exp1)
Evaluation    : Mind2Web test_task    (same as TokMem Exp1)
"""

import io
import json
import os
import random
import time

import torch
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from rouge_score import rouge_scorer
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_linear_schedule_with_warmup,
)

from data_preprocessing import (
    build_procedure_map,
    load_multimodal_mind2web,
    prepare_single_step_samples,
)
from run_baseline_lora import LoRADataset, collate_fn


def get_image(screenshot_data, max_pixels=384 * 384):
    if screenshot_data is None:
        return None
    try:
        img_bytes = (
            screenshot_data.get("bytes", b"")
            if isinstance(screenshot_data, dict)
            else screenshot_data
        )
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


def safe_json_object(text):
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def evaluate(model, processor, test_samples, device="cuda"):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    results = []
    errors = 0
    t0 = time.time()

    model.eval()
    for i, sample in enumerate(test_samples):
        if i % 200 == 0:
            print(f"  [{i}/{len(test_samples)}]")

        image = get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        gt_action = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = f"Task: {task_desc}\n\nHTML Candidates:\n{html_candidates}"
        content_parts.append({"type": "text", "text": user_text})

        messages = [{"role": "user", "content": content_parts}]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

        pred_text = ""
        try:
            inputs = processor(**proc_kwargs)
            gen_kwargs = {
                "input_ids": inputs["input_ids"].to(device),
                "attention_mask": inputs["attention_mask"].to(device),
                "max_new_tokens": 128,
                "do_sample": False,
                "use_cache": True,
            }
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                gen_kwargs["pixel_values"] = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)

            with torch.no_grad():
                generated = model.generate(**gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()
            pred_text = processor.tokenizer.decode(
                [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
                skip_special_tokens=True,
            ).strip()
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  Error on sample {i}: {e}")

        pred_parsed = safe_json_object(pred_text)
        gt_parsed = safe_json_object(gt_action)
        try:
            element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
        except AttributeError:
            element_correct = False
        rouge_l = scorer.score(gt_action, pred_text)["rougeL"].fmeasure if pred_text else 0.0
        step_sr = pred_parsed == gt_parsed and bool(pred_parsed)

        results.append(
            {"element_correct": element_correct, "rouge_l": rouge_l, "step_sr": step_sr}
        )

    n = len(results)
    metrics = {
        "element_accuracy": sum(r["element_correct"] for r in results) / max(n, 1),
        "rouge_l": sum(r["rouge_l"] for r in results) / max(n, 1),
        "step_sr": sum(r["step_sr"] for r in results) / max(n, 1),
        "total": n,
        "errors_counted_as_wrong": errors,
        "eval_time_sec": time.time() - t0,
    }
    return metrics


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_fair"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    # ── LoRA config (TokMem paper standard: rank=8, all q/v layers) ──
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )

    # ── Load model ──
    print("Loading base model...")
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=28 * 28, max_pixels=384 * 384
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    base_model.gradient_checkpointing_enable()

    print("Applying LoRA...")
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {actual_params:,}")

    # ── Load train data (train split, same as TokMem Exp1) ──
    print("\nLoading train data (split='train')...")
    train_data = load_multimodal_mind2web(data_dir, split="train")
    procedure_map = build_procedure_map(train_data, min_count=5)
    all_samples = prepare_single_step_samples(
        train_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"Total train samples: {len(all_samples)}")

    rng = random.Random(42)
    indices = list(range(len(all_samples)))
    rng.shuffle(indices)
    val_size = min(500, len(all_samples) // 10)
    val_samples = [all_samples[i] for i in indices[:val_size]]
    train_samples = [all_samples[i] for i in indices[val_size:]]
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    train_dataset = LoRADataset(train_samples, processor, max_length=2048)
    val_dataset = LoRADataset(val_samples, processor, max_length=2048)
    train_loader = DataLoader(
        train_dataset, batch_size=4, shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=4, shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0,
    )

    # ── Train ──
    print("\nTraining...")
    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    total_steps = len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    model.train()
    t0 = time.time()
    running_loss = 0.0
    running_count = 0

    for batch_idx, batch in enumerate(train_loader):
        fwd = {
            "input_ids": batch["input_ids"].to("cuda"),
            "attention_mask": batch["attention_mask"].to("cuda"),
            "labels": batch["labels"].to("cuda"),
        }
        if "pixel_values" in batch and batch["pixel_values"] is not None:
            fwd["pixel_values"] = batch["pixel_values"].to("cuda", dtype=torch.bfloat16)
        if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
            fwd["image_grid_thw"] = batch["image_grid_thw"].to("cuda")

        outputs = model(**fwd)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

        running_loss += loss.item()
        running_count += 1
        if (batch_idx + 1) % 100 == 0:
            avg_loss = running_loss / running_count
            print(f"Step {batch_idx+1}/{total_steps} Loss: {avg_loss:.4f} LR: {scheduler.get_last_lr()[0]:.6f}")
            running_loss = 0.0
            running_count = 0

    train_time = time.time() - t0
    print(f"Training time: {train_time/60:.1f} min")
    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))

    # Val loss
    model.eval()
    val_loss, val_count = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            fwd = {
                "input_ids": batch["input_ids"].to("cuda"),
                "attention_mask": batch["attention_mask"].to("cuda"),
                "labels": batch["labels"].to("cuda"),
            }
            if "pixel_values" in batch and batch["pixel_values"] is not None:
                fwd["pixel_values"] = batch["pixel_values"].to("cuda", dtype=torch.bfloat16)
            if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                fwd["image_grid_thw"] = batch["image_grid_thw"].to("cuda")
            out = model(**fwd)
            if out.loss is not None:
                val_loss += out.loss.item()
                val_count += 1
    avg_val_loss = val_loss / max(val_count, 1)
    print(f"Val Loss: {avg_val_loss:.4f}")

    train_stats = {
        "lora_rank": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "trainable_params": actual_params,
        "train_split": "train",
        "val_loss": avg_val_loss,
        "train_time_sec": train_time,
    }
    with open(os.path.join(output_dir, "train_result.json"), "w") as f:
        json.dump(train_stats, f, indent=2)

    # ── Evaluate on test_task ──
    print("\nEvaluating on test_task...")
    test_data = load_multimodal_mind2web(data_dir, split="test_task")
    test_samples = prepare_single_step_samples(
        test_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"test_task samples: {len(test_samples)}")

    metrics = evaluate(model, processor, test_samples)
    metrics["trainable_params"] = actual_params
    metrics["train_split"] = "train"

    print(f"\n{'='*60}")
    print(f"Fair LoRA Baseline Results (train→test_task, {metrics['total']} samples):")
    print(f"  Trainable params: {actual_params:,}")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L:          {metrics['rouge_l']:.4f}")
    print(f"  Step SR:          {metrics['step_sr']:.4f}")
    print(f"  Errors:           {metrics['errors_counted_as_wrong']}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()
