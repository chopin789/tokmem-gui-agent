"""
TokMem Evaluation Script (standalone, robust)
Evaluates routing accuracy and generation quality on test_task.
Processes samples one-by-one to avoid pixel_values batching issues.
"""

import os
import json
import torch
import time
import io
from PIL import Image
from rouge_score import rouge_scorer

from comparison_common import (
    build_action_user_text,
    load_comparison_splits,
)
from model import TokMemGUIModel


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
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def build_wrong_result(sample):
    return {
        "routing_correct": False,
        "element_correct": False,
        "rouge_l": 0.0,
        "step_sr": False,
        "website": sample.get("website", ""),
        "op_type": sample.get("op_type", ""),
    }


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    checkpoint = os.path.join(output_dir, "checkpoints")

    # Find best checkpoint
    ckpt_files = [f for f in os.listdir(checkpoint) if f.endswith(".pt")]
    best_ckpt = None
    for f in ckpt_files:
        if "best" in f:
            best_ckpt = os.path.join(checkpoint, f)
            break
    if best_ckpt is None and ckpt_files:
        best_ckpt = os.path.join(checkpoint, sorted(ckpt_files)[-1])
    print(f"Using checkpoint: {best_ckpt}")

    # Load procedure map
    with open(os.path.join(output_dir, "procedure_map.json")) as f:
        procedure_map = json.load(f)
    procedure_tokens = sorted(procedure_map.keys())

    # Load model
    model = TokMemGUIModel(
        model_name="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b",
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )
    if best_ckpt:
        model.load_memory_bank(best_ckpt)
    model.eval()

    # Load test data
    splits = load_comparison_splits(data_dir)
    test_samples = splits["test_samples"]
    print(f"test_task: {len(test_samples)} valid samples")

    # Evaluate
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    results = []
    routing_correct = 0
    total = 0
    errors = 0

    t0 = time.time()
    for i, sample in enumerate(test_samples):
        if i % 100 == 0:
            print(f"  {i}/{len(test_samples)}")

        image = get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        gt_mem_token = sample["memory_token"]
        gt_action = sample.get("action_output", "")

        # Build input
        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = build_action_user_text(task_desc, html_candidates)
        content_parts.append({"type": "text", "text": user_text})

        messages = [{"role": "user", "content": content_parts}]
        text_prompt = model.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

        try:
            inputs = model.processor(**proc_kwargs)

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
                generated = model.model.generate(**gen_kwargs)

            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()

            pred_mem_token = None
            pred_response = ""
            if gen_ids:
                first_name = model.get_memory_token_name(gen_ids[0])
                if first_name is not None:
                    pred_mem_token = first_name
                    response_ids = [t for t in gen_ids[1:] if t != model.tokenizer.eos_token_id]
                    pred_response = model.tokenizer.decode(response_ids, skip_special_tokens=True).strip()
                else:
                    pred_response = model.tokenizer.decode(
                        [t for t in gen_ids if t != model.tokenizer.eos_token_id],
                        skip_special_tokens=True
                    ).strip()

            is_routing_correct = pred_mem_token == gt_mem_token
            if is_routing_correct:
                routing_correct += 1

            pred_parsed = safe_json_object(pred_response)
            gt_parsed = safe_json_object(gt_action)

            try:
                element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
            except AttributeError:
                element_correct = False
            rouge_scores = scorer.score(gt_action, pred_response)
            rouge_l = rouge_scores["rougeL"].fmeasure
            step_sr = pred_parsed == gt_parsed

            results.append({
                "routing_correct": is_routing_correct,
                "element_correct": element_correct,
                "rouge_l": rouge_l,
                "step_sr": step_sr,
                "website": sample.get("website", ""),
                "op_type": sample.get("op_type", ""),
            })

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  Error on sample {i}: {e}")
            results.append(build_wrong_result(sample))
        total += 1

    eval_time = time.time() - t0
    n = total

    if n == 0:
        print("No samples evaluated!")
        return

    metrics = {
        "routing_accuracy": routing_correct / n,
        "element_accuracy": sum(r["element_correct"] for r in results) / n,
        "rouge_l": sum(r["rouge_l"] for r in results) / n,
        "step_sr": sum(r["step_sr"] for r in results) / n,
        "total": n,
        "errors": errors,
        "eval_time_sec": eval_time,
    }

    print(f"\n{'='*50}")
    print(f"TokMem Results (test_task, {n} samples, {eval_time/60:.1f} min)")
    print(f"  Routing Accuracy: {metrics['routing_accuracy']:.4f}")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L:          {metrics['rouge_l']:.4f}")
    print(f"  Step SR:          {metrics['step_sr']:.4f}")
    print(f"  Errors counted as wrong: {errors}")
    print(f"{'='*50}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation complete!")


if __name__ == "__main__":
    main()
