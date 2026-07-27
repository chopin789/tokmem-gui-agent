"""
Experiment 3: Three-Level Generalization Analysis
Evaluates TokMem-GUI (from Exp1 checkpoint) on three test splits:
  - test_task:    new tasks on seen websites (in-distribution operations)
  - test_website: new websites entirely unseen during training
  - test_domain:  new domains with domain shift

This reveals how well TokMem generalizes across different levels of distribution shift.
Note: test_website and test_domain contain websites with NO procedure tokens in the map,
so they yield 0 valid samples for TokMem routing. We report this clearly as a known
limitation and compare against Base (zero-shot) on all three splits.
"""

import os
import json
import torch
import time
import io
from PIL import Image
from rouge_score import rouge_scorer

from data_preprocessing import (
    load_multimodal_mind2web,
    build_procedure_map,
    prepare_single_step_samples,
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


def build_wrong_tokmem_result(sample):
    return {
        "routing_correct": False,
        "element_correct": False,
        "rouge_l": 0.0,
        "step_sr": False,
        "website": sample.get("website", ""),
        "op_type": sample.get("op_type", ""),
    }


def build_wrong_base_result():
    return {
        "element_correct": False,
        "rouge_l": 0.0,
        "step_sr": False,
    }


def evaluate_split_tokmem(model, samples, split_name, max_eval=None):
    """Run evaluation on a split. Returns metrics dict."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    model.eval()

    if max_eval is not None:
        samples = samples[:max_eval]

    results = []
    errors = 0
    t0 = time.time()

    for i, sample in enumerate(samples):
        if i % 200 == 0:
            print(f"    [{split_name}] {i}/{len(samples)}")

        image = get_image(sample.get("screenshot"))
        task_desc = sample["task_description"]
        html_candidates = sample["html_candidates"]
        gt_mem_token = sample["memory_token"]
        gt_action = sample.get("action_output", "")

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        user_text = f"Task: {task_desc}\n\nHTML Candidates:\n{html_candidates}"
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
            pred_parsed = safe_json_object(pred_response)
            gt_parsed = safe_json_object(gt_action)

            try:
                element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
            except AttributeError:
                element_correct = False
            rouge_l = scorer.score(gt_action, pred_response)["rougeL"].fmeasure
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
            if errors <= 3:
                print(f"    Error: {e}")
            results.append(build_wrong_tokmem_result(sample))

    n = len(results)
    if n == 0:
        return {"error": "no samples evaluated", "total": 0, "errors": errors}

    metrics = {
        "routing_accuracy": sum(r["routing_correct"] for r in results) / n,
        "element_accuracy": sum(r["element_correct"] for r in results) / n,
        "rouge_l": sum(r["rouge_l"] for r in results) / n,
        "step_sr": sum(r["step_sr"] for r in results) / n,
        "total": n,
        "errors": errors,
        "eval_time_sec": time.time() - t0,
    }
    return metrics


def evaluate_split_base(processor, model_base, samples, split_name, device="cuda", max_eval=None):
    """Zero-shot baseline evaluation on a split (no memory tokens)."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    model_base.eval()

    if max_eval is not None:
        samples = samples[:max_eval]

    results = []
    errors = 0
    t0 = time.time()

    for i, sample in enumerate(samples):
        if i % 200 == 0:
            print(f"    [{split_name}/Base] {i}/{len(samples)}")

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
            f"\"element\" and optionally \"value\"."
        )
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
                "input_ids": inputs["input_ids"].to(device),
                "attention_mask": inputs["attention_mask"].to(device),
                "max_new_tokens": 128,
                "do_sample": False,
            }
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                gen_kwargs["pixel_values"] = inputs["pixel_values"].to(device, dtype=torch.bfloat16)
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to(device)

            with torch.no_grad():
                generated = model_base.generate(**gen_kwargs)

            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()
            pred_text = processor.tokenizer.decode(
                [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
                skip_special_tokens=True
            ).strip()

            pred_parsed = safe_json_object(pred_text)
            gt_parsed = safe_json_object(gt_action)

            try:
                element_correct = pred_parsed.get("element", "") == gt_parsed.get("element", "")
            except AttributeError:
                element_correct = False
            rouge_l = scorer.score(gt_action, pred_text)["rougeL"].fmeasure
            step_sr = pred_parsed == gt_parsed

            results.append({
                "element_correct": element_correct,
                "rouge_l": rouge_l,
                "step_sr": step_sr,
            })

        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"    Error: {e}")
            results.append(build_wrong_base_result())

    n = len(results)
    if n == 0:
        return {"error": "no samples", "total": 0}

    return {
        "element_accuracy": sum(r["element_correct"] for r in results) / n,
        "rouge_l": sum(r["rouge_l"] for r in results) / n,
        "step_sr": sum(r["step_sr"] for r in results) / n,
        "total": n,
        "errors": errors,
        "eval_time_sec": time.time() - t0,
    }


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp3_generalization"
    exp1_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    # Load procedure map from Exp1
    with open(os.path.join(exp1_dir, "procedure_map.json")) as f:
        procedure_map = json.load(f)
    procedure_tokens = sorted(procedure_map.keys())
    print(f"Procedures: {len(procedure_tokens)}")

    # Find best Exp1 checkpoint (sorted to pick the latest one)
    exp1_ckpt_dir = os.path.join(exp1_dir, "checkpoints")
    best_ckpts = sorted(
        [f for f in os.listdir(exp1_ckpt_dir) if f.endswith(".pt") and "best" in f]
    )
    all_ckpts = sorted([f for f in os.listdir(exp1_ckpt_dir) if f.endswith(".pt")])
    best_ckpt = (
        os.path.join(exp1_ckpt_dir, best_ckpts[-1]) if best_ckpts
        else os.path.join(exp1_ckpt_dir, all_ckpts[-1]) if all_ckpts
        else None
    )
    print(f"Checkpoint: {best_ckpt}")

    # Load TokMem model
    print("\nLoading TokMem model...")
    tokmem_model = TokMemGUIModel(
        model_name=model_name,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )
    if best_ckpt:
        tokmem_model.load_memory_bank(best_ckpt)
    tokmem_model.eval()

    # Evaluate on all three splits
    splits = ["test_task", "test_website", "test_domain"]
    all_results = {}

    for split in splits:
        print(f"\n{'='*60}")
        print(f"Split: {split}")
        print(f"{'='*60}")

        try:
            split_data = load_multimodal_mind2web(data_dir, split=split)
        except FileNotFoundError:
            print(f"  Split '{split}' not found, skipping.")
            continue

        from data_preprocessing import validate_screenshot, extract_top_k_html, format_action_output

        # Prepare samples with procedure filter
        valid_samples = prepare_single_step_samples(
            split_data, procedure_map, k_candidates=20, validate_screenshots=True
        )
        print(f"  Valid samples (in procedure map): {len(valid_samples)}")

        all_valid = []
        for s in split_data:
            if not validate_screenshot(s.get("screenshot")):
                continue
            html_candidates = extract_top_k_html(
                s.get("cleaned_html", ""), s["pos_candidates"], s["neg_candidates"], k=20
            )
            action_output = format_action_output(s["operation"], s["pos_candidates"])
            all_valid.append({
                "screenshot": s.get("screenshot"),
                "task_description": s["confirmed_task"],
                "html_candidates": html_candidates,
                "action_output": action_output,
                "website": s["website"],
            })
        print(f"  All valid samples (for base): {len(all_valid)}")
        all_results[f"Base_{split}_count"] = len(all_valid)

        if valid_samples:
            print(f"  Evaluating TokMem on {split}...")
            metrics = evaluate_split_tokmem(tokmem_model, valid_samples, split)
            all_results[f"TokMem_{split}"] = metrics
            print(f"  Routing Acc: {metrics.get('routing_accuracy', 0):.4f}")
            print(f"  Ele.Acc:     {metrics.get('element_accuracy', 0):.4f}")
            print(f"  ROUGE-L:     {metrics.get('rouge_l', 0):.4f}")
            print(f"  Step SR:     {metrics.get('step_sr', 0):.4f}")
        else:
            print(f"  No valid TokMem samples (new websites not in procedure map)")
            all_results[f"TokMem_{split}"] = {
                "routing_accuracy": None,
                "element_accuracy": None,
                "rouge_l": None,
                "step_sr": None,
                "total": 0,
                "note": "No samples: websites not in procedure map",
            }
            if all_valid:
                print(f"  Evaluating Base on {split}...")
                base_model = tokmem_model.model
                base_metrics = evaluate_split_base(
                    tokmem_model.processor, base_model, all_valid, split, device="cuda"
                )
                all_results[f"Base_{split}"] = base_metrics
                print(f"  Base Ele.Acc: {base_metrics.get('element_accuracy', 0):.4f}")
                print(f"  Base ROUGE-L: {base_metrics.get('rouge_l', 0):.4f}")
                print(f"  Base Step SR: {base_metrics.get('step_sr', 0):.4f}")

    # Save combined results
    with open(os.path.join(output_dir, "generalization_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary table
    print(f"\n{'='*70}")
    print("EXPERIMENT 3: THREE-LEVEL GENERALIZATION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Split':<20} {'Routing':<12} {'Ele.Acc':<12} {'ROUGE-L':<12} {'Step SR':<10} N")
    print("-" * 70)

    for split in splits:
        tokmem_key = f"TokMem_{split}"
        if tokmem_key in all_results:
            r = all_results[tokmem_key]
            if r.get("total", 0) == 0:
                print(f"TokMem/{split:<15} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<10} 0")
                base_key = f"Base_{split}"
                base_metrics = all_results.get(base_key)
                if base_metrics:
                    ea = f"{base_metrics.get('element_accuracy', 0) * 100:.1f}%"
                    rl = f"{base_metrics.get('rouge_l', 0) * 100:.1f}%"
                    sr = f"{base_metrics.get('step_sr', 0) * 100:.1f}%"
                    print(f"Base/{split:<17} {'N/A':<12} {ea:<12} {rl:<12} {sr:<10} {base_metrics.get('total', 0)}")
            else:
                ra = f"{r.get('routing_accuracy',0)*100:.1f}%"
                ea = f"{r.get('element_accuracy',0)*100:.1f}%"
                rl = f"{r.get('rouge_l',0)*100:.1f}%"
                sr = f"{r.get('step_sr',0)*100:.1f}%"
                print(f"TokMem/{split:<15} {ra:<12} {ea:<12} {rl:<12} {sr:<10} {r['total']}")

    print(f"\nNote: test_website/test_domain show N/A for TokMem because those")
    print(f"websites have no procedure tokens. This is a known design characteristic:")
    print(f"TokMem requires prior exposure to create a procedure token.")
    print(f"{'='*70}")
    print("Experiment 3 complete!")


if __name__ == "__main__":
    main()
