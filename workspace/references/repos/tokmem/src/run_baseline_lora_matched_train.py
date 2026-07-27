"""
Train + eval the parameter-matched LoRA baseline.
Loads the matched LoraConfig saved by run_baseline_lora_matched.py and trains
on the same single-step data as the original LoRA baseline.
"""

import os
import json
import time
import io
import torch
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    get_linear_schedule_with_warmup,
)
from torch.utils.data import DataLoader
from torch.optim import AdamW
from PIL import Image
from rouge_score import rouge_scorer

from data_preprocessing import (
    load_multimodal_mind2web,
    build_procedure_map,
    prepare_single_step_samples,
)
from run_baseline_lora import LoRADataset, collate_fn


def get_image(screenshot_data, max_pixels=384*384):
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


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_matched"
    matched_dir = os.path.join(output_dir, "lora_adapter_config")
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    # Load matched config
    with open(os.path.join(output_dir, "matched_lora_stats.json")) as f:
        stats = json.load(f)
    print(f"Matched LoRA: rank={stats['rank']}, "
          f"params={stats['trainable_params']:,}, "
          f"target_modules={stats['num_target_modules']}")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=stats["rank"],
        lora_alpha=stats["lora_alpha"],
        lora_dropout=stats["lora_dropout"],
        bias="none",
        target_modules=stats["target_modules"],
    )

    # Data
    print("Loading data...")
    train_data = load_multimodal_mind2web(data_dir, split="train")
    procedure_map = build_procedure_map(train_data, min_count=5)
    all_samples = prepare_single_step_samples(
        train_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    import random
    rng = random.Random(42)
    indices = list(range(len(all_samples)))
    rng.shuffle(indices)
    val_size = min(500, len(all_samples) // 10)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    val_samples = [all_samples[i] for i in val_idx]
    train_samples = [all_samples[i] for i in train_idx]
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    # Model
    print("Loading base model + matched LoRA...")
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=28*28, max_pixels=384*384
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    base_model.gradient_checkpointing_enable()

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    # DataLoaders
    train_dataset = LoRADataset(train_samples, processor, max_length=2048)
    val_dataset = LoRADataset(val_samples, processor, max_length=2048)
    train_loader = DataLoader(
        train_dataset, batch_size=4, shuffle=True,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=4, shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )

    # Train
    print("Training matched LoRA...")
    optimizer = AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    total_steps = len(train_loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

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

    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    print(f"Saved adapter to {output_dir}/lora_adapter")

    # Val loss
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

    with open(os.path.join(output_dir, "train_result.json"), "w") as f:
        json.dump({
            "val_loss": avg_val_loss,
            "train_time_sec": train_time,
            "trainable_params": stats["trainable_params"],
            "rank": stats["rank"],
            "num_target_modules": stats["num_target_modules"],
        }, f, indent=2)

    # ── Eval on test_task ──
    print("\nEvaluating on test_task...")
    test_data = load_multimodal_mind2web(data_dir, split="test_task")
    test_samples = prepare_single_step_samples(
        test_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"test_task valid samples: {len(test_samples)}")

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    results = []
    errors = 0
    t_eval = time.time()

    for i, sample in enumerate(test_samples):
        if i % 200 == 0:
            print(f"  {i}/{len(test_samples)}")

        image = get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        gt_action = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = (
            f"Task: {task_desc}\n\nHTML Candidates:\n{html_candidates}\n\n"
            f"Select the target element and output the action as JSON with keys "
            f"\"element\" (the element id) and optionally \"value\" (for TYPE/SELECT)."
        )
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
                "input_ids": inputs["input_ids"].to("cuda"),
                "attention_mask": inputs["attention_mask"].to("cuda"),
                "max_new_tokens": 128,
                "do_sample": False,
                "use_cache": True,
            }
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                gen_kwargs["pixel_values"] = inputs["pixel_values"].to("cuda", dtype=torch.bfloat16)
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to("cuda")

            with torch.no_grad():
                generated = model.generate(**gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()
            pred_text = processor.tokenizer.decode(
                [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
                skip_special_tokens=True
            ).strip()
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  Error on sample {i}: {e}")

        try:
            pred_parsed = json.loads(pred_text) if pred_text else {}
            if not isinstance(pred_parsed, dict):
                pred_parsed = {}
        except (json.JSONDecodeError, TypeError):
            pred_parsed = {}
        try:
            gt_parsed = json.loads(gt_action) if gt_action else {}
            if not isinstance(gt_parsed, dict):
                gt_parsed = {}
        except (json.JSONDecodeError, TypeError):
            gt_parsed = {}

        element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
        rouge_l = scorer.score(gt_action, pred_text)["rougeL"].fmeasure if pred_text else 0.0
        step_sr = pred_parsed == gt_parsed and bool(pred_parsed)

        results.append({
            "element_correct": element_correct,
            "rouge_l": rouge_l,
            "step_sr": step_sr,
        })

    eval_time = time.time() - t_eval
    n = len(results)
    metrics = {
        "element_accuracy": sum(r["element_correct"] for r in results) / max(n, 1),
        "rouge_l": sum(r["rouge_l"] for r in results) / max(n, 1),
        "step_sr": sum(r["step_sr"] for r in results) / max(n, 1),
        "total": n,
        "errors_counted_as_wrong": errors,
        "eval_time_sec": eval_time,
        "trainable_params": stats["trainable_params"],
    }

    print(f"\nMatched LoRA Results (test_task, {n} samples):")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L:          {metrics['rouge_l']:.4f}")
    print(f"  Step SR:          {metrics['step_sr']:.4f}")
    print(f"  Errors counted as wrong: {errors}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Matched LoRA training+eval complete!")


if __name__ == "__main__":
    main()
