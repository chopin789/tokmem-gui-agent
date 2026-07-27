"""
Evaluate the trained LoRA model on all three Mind2Web test splits.
Mirrors Exp3 generalization analysis but for the LoRA baseline.

Adapter: outputs/baseline_lora_fair/lora_adapter
Splits : test_task, test_website, test_domain
"""

import io
import json
import os
import time

import torch
from PIL import Image
from peft import PeftModel
from rouge_score import rouge_scorer
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from data_preprocessing import build_procedure_map, load_multimodal_mind2web, prepare_single_step_samples

output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_lora_fair"
data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
adapter_dir = os.path.join(output_dir, "lora_adapter")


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


def evaluate_split(model, processor, split, data_dir, device="cuda"):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    t0 = time.time()

    print(f"\nLoading {split}...")
    raw_data = load_multimodal_mind2web(data_dir, split=split)
    # Build proc_map from this split's own data (min_count=1) so no samples are filtered
    proc_map = build_procedure_map(raw_data, min_count=1)
    samples = prepare_single_step_samples(raw_data, proc_map, k_candidates=20, validate_screenshots=True)
    print(f"  {len(samples)} samples")

    results = []
    errors = 0

    model.eval()
    for idx, sample in enumerate(samples):
        if idx % 200 == 0:
            print(f"  [{split}] {idx}/{len(samples)}")

        image = get_image(sample.get("screenshot"))
        task_desc = sample.get("task_description", "")
        html_candidates = sample.get("html_candidates", "")
        gt_action = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        content_parts.append({"type": "text", "text": f"Task: {task_desc}\n\nHTML Candidates:\n{html_candidates}"})
        messages = [{"role": "user", "content": content_parts}]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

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
                print(f"  Error on sample {idx}: {e}")

        pred_parsed = safe_json_object(pred_text)
        gt_parsed = safe_json_object(gt_action)
        element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
        rouge_l = scorer.score(gt_action, pred_text)["rougeL"].fmeasure if pred_text else 0.0
        step_sr = pred_parsed == gt_parsed and bool(pred_parsed)
        results.append({"element_correct": element_correct, "rouge_l": rouge_l, "step_sr": step_sr})

    n = len(results)
    metrics = {
        "element_accuracy": sum(r["element_correct"] for r in results) / max(n, 1),
        "rouge_l": sum(r["rouge_l"] for r in results) / max(n, 1),
        "step_sr": sum(r["step_sr"] for r in results) / max(n, 1),
        "total": n,
        "errors": errors,
        "eval_time_sec": time.time() - t0,
    }
    print(f"  Ele.Acc={metrics['element_accuracy']:.4f}  ROUGE-L={metrics['rouge_l']:.4f}  Step SR={metrics['step_sr']:.4f}  (n={n})")
    return metrics


def main():
    print("Loading LoRA model...")
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=28 * 28, max_pixels=384 * 384)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    print("Model loaded.")

    all_results = {}
    for split in ["test_task", "test_website", "test_domain"]:
        metrics = evaluate_split(model, processor, split, data_dir)
        all_results[split] = metrics

    out_path = os.path.join(output_dir, "generalization_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"{'Split':<15} {'Ele.Acc':>10} {'ROUGE-L':>10} {'Step SR':>10} {'N':>8}")
    print(f"{'='*60}")
    for split in ["test_task", "test_website", "test_domain"]:
        r = all_results[split]
        print(f"{split:<15} {r['element_accuracy']:>10.4f} {r['rouge_l']:>10.4f} {r['step_sr']:>10.4f} {r['total']:>8}")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
