"""
LoRA Baseline Evaluation Script
Evaluates the fine-tuned LoRA adapter on test_task.
Processes samples one-by-one to avoid pixel_values batching issues.
"""

import os
import json
import torch
import time
import io
from PIL import Image
from rouge_score import rouge_scorer
from peft import PeftModel
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from comparison_common import (
    build_action_user_text,
    load_comparison_splits,
)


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
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    lora_adapter_dir = os.path.join(output_dir, "lora_adapter")

    # Load data
    print("Loading test data...")
    splits = load_comparison_splits(data_dir)
    test_samples = splits["test_samples"]
    print(f"test_task valid samples: {len(test_samples)}")

    if not test_samples:
        print("No valid test samples!")
        return

    # Load model with LoRA adapter on GPU 1
    print("Loading model + LoRA adapter...")
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=28*28, max_pixels=384*384)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    model = PeftModel.from_pretrained(base_model, lora_adapter_dir)
    model.eval()
    print("Model loaded.")

    # Evaluate
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    results = []
    errors = 0

    t0 = time.time()
    for i, sample in enumerate(test_samples):
        if i % 100 == 0:
            print(f"  {i}/{len(test_samples)}")

        image = get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        gt_action = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = build_action_user_text(task_desc, html_candidates)
        content_parts.append({"type": "text", "text": user_text})

        messages = [{"role": "user", "content": content_parts}]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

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

            # Parse JSON
            try:
                pred_parsed = json.loads(pred_text) if pred_text else {}
            except json.JSONDecodeError:
                pred_parsed = {}
            try:
                gt_parsed = json.loads(gt_action) if gt_action else {}
            except json.JSONDecodeError:
                gt_parsed = {}

            element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
            rouge_scores = scorer.score(gt_action, pred_text)
            rouge_l = rouge_scores["rougeL"].fmeasure
            step_sr = pred_parsed == gt_parsed

            results.append({
                "element_correct": element_correct,
                "rouge_l": rouge_l,
                "step_sr": step_sr,
                "website": sample.get("website", ""),
                "pred": pred_text[:200],
                "gt": gt_action,
            })

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  Error on sample {i}: {e}")
            continue

    eval_time = time.time() - t0
    n = len(results)

    if n == 0:
        print("No samples evaluated!")
        return

    metrics = {
        "element_accuracy": sum(r["element_correct"] for r in results) / n,
        "rouge_l": sum(r["rouge_l"] for r in results) / n,
        "step_sr": sum(r["step_sr"] for r in results) / n,
        "total": n,
        "errors": errors,
        "eval_time_sec": eval_time,
    }

    print(f"\n{'='*50}")
    print(f"LoRA Results (test_task, {n} samples, {eval_time/60:.1f} min)")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L:          {metrics['rouge_l']:.4f}")
    print(f"  Step SR:          {metrics['step_sr']:.4f}")
    print(f"  Errors skipped:   {errors}")
    print(f"{'='*50}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(output_dir, "eval_predictions_sample.json"), "w") as f:
        json.dump(results[:50], f, indent=2, ensure_ascii=False)

    print("LoRA evaluation complete!")


if __name__ == "__main__":
    main()
