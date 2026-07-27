"""
Sane parameter-matched LoRA baseline (rank=8 on last K language layers).

Unlike run_baseline_lora_matched.py which scattered LoRA across 116 vision
encoder modules at rank=1 to hit the param budget, this script picks a more
practitioner-friendly configuration: rank=8 LoRA on q_proj + v_proj of the
LAST K language model self-attention layers, where K is chosen so the total
trainable params land within 10% of TokMem's 551,936.

Architecture facts (Qwen2.5-VL-7B):
  text hidden_size = 3584
  num_attention_heads = 28, num_key_value_heads = 4 (GQA)
  q_proj out = 3584, v_proj out = 3584/28*4 = 512
  rank=8 q_proj LoRA params: (3584+3584)*8 = 57,344
  rank=8 v_proj LoRA params: (3584+512)*8  = 32,768
  per layer (q + v):                          90,112
  551,000 / 90,112 ≈ 6.12 → use last 6 layers, total ≈ 540,672 (1.9% under)
"""

import os
import json
import time
import io
import random
import torch
from peft import LoraConfig, get_peft_model, TaskType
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


TARGET_TRAINABLE_PARAMS = 551_936
TOLERANCE = 0.10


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


def safe_json_object(text):
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def select_target_modules(num_layers_total=28):
    """Pick K (last K layers) so trainable params is within 10% of target."""
    per_layer_params = 90_112  # rank=8 q_proj + v_proj for Qwen2.5-VL-7B GQA
    best_k = None
    best_gap = None
    for k in range(2, num_layers_total + 1):
        params = k * per_layer_params
        gap = abs(params - TARGET_TRAINABLE_PARAMS)
        if best_gap is None or gap < best_gap:
            best_k = k
            best_gap = gap
    expected = best_k * per_layer_params
    print(f"Selected K={best_k} → expected {expected:,} trainable params "
          f"(target {TARGET_TRAINABLE_PARAMS:,}, gap {best_gap:,})")
    return best_k, expected


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_sane_matched"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    # Pick K
    K, expected_params = select_target_modules(num_layers_total=28)

    # Build target_modules list (last K language model layers)
    layer_start = 28 - K
    target_modules = []
    for i in range(layer_start, 28):
        target_modules.append(f"model.language_model.layers.{i}.self_attn.q_proj")
        target_modules.append(f"model.language_model.layers.{i}.self_attn.v_proj")
    print(f"Target modules ({len(target_modules)}): "
          f"layers {layer_start}-{27} q_proj + v_proj")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )

    # Load model
    print("\nLoading base model...")
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=28*28, max_pixels=384*384
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    base_model.gradient_checkpointing_enable()

    print("Applying LoRA...")
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    delta_pct = abs(actual_params - TARGET_TRAINABLE_PARAMS) / TARGET_TRAINABLE_PARAMS
    print(f"Actual trainable params: {actual_params:,} "
          f"({delta_pct*100:.2f}% from target)")
    if delta_pct > TOLERANCE:
        raise RuntimeError(
            f"Sane matched LoRA outside tolerance: {actual_params} params"
        )

    # Load data
    print("\nLoading data...")
    train_data = load_multimodal_mind2web(data_dir, split="train")
    procedure_map = build_procedure_map(train_data, min_count=5)
    all_samples = prepare_single_step_samples(
        train_data, procedure_map, k_candidates=20, validate_screenshots=True
    )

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
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=4, shuffle=False,
        collate_fn=lambda b: collate_fn(b, processor.tokenizer), num_workers=0
    )

    # Train
    print("\nTraining sane matched LoRA...")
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
            lr = scheduler.get_last_lr()[0]
            print(f"Step {batch_idx+1}/{total_steps} Loss: {avg_loss:.4f} LR: {lr:.6f}")
            running_loss = 0.0
            running_count = 0

    train_time = time.time() - t0
    print(f"Training time: {train_time/60:.1f} min")
    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    print(f"Saved adapter to {output_dir}/lora_adapter")

    # Val loss
    model.eval()
    val_loss = 0.0
    val_count = 0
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
            outputs = model(**fwd)
            if outputs.loss is not None:
                val_loss += outputs.loss.item()
                val_count += 1
    avg_val_loss = val_loss / max(val_count, 1)
    print(f"Val Loss: {avg_val_loss:.4f}")

    train_stats = {
        "K_layers": K,
        "expected_params": expected_params,
        "actual_trainable_params": actual_params,
        "val_loss": avg_val_loss,
        "train_time_sec": train_time,
        "lora_rank": 8,
        "lora_alpha": 16,
        "target_modules_count": len(target_modules),
    }
    with open(os.path.join(output_dir, "train_result.json"), "w") as f:
        json.dump(train_stats, f, indent=2)

    # Eval on test_task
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

        pred_parsed = safe_json_object(pred_text)
        gt_parsed = safe_json_object(gt_action)
        try:
            element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
        except AttributeError:
            element_correct = False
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
        "K_layers": K,
        "trainable_params": actual_params,
    }

    print(f"\n{'='*60}")
    print(f"Sane Matched LoRA Results (test_task, {n} samples):")
    print(f"  K layers:         {K} (last {K} of 28)")
    print(f"  Trainable params: {actual_params:,}")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L:          {metrics['rouge_l']:.4f}")
    print(f"  Step SR:          {metrics['step_sr']:.4f}")
    print(f"  Errors counted as wrong: {errors}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Sane matched LoRA train+eval complete!")


if __name__ == "__main__":
    main()
