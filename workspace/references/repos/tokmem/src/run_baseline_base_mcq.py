"""
MCQ-style Base (zero-shot) evaluation on Multimodal-Mind2Web test_task.

Aligned with SeeAct (ICML 2024) / MindAct (NeurIPS 2023) offline protocol:
  - Top-20 HTML candidates labeled A..T (GT guaranteed in candidates)
  - Model outputs ELEMENT / ACTION / VALUE as structured text
  - Metrics: Element Accuracy (exact match on backend_node_id),
             Op F1 (Mind2Web token-level F1 on operation string),
             Step Success Rate = Ele correct AND Op F1 == 1.0
  - Parse failures are counted as fully wrong (ele=0, op_f1=0, sr=0)
"""

import io
import json
import os
import time

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from data_preprocessing import load_multimodal_mind2web
from mcq_common import (
    aggregate_macro,
    aggregate_micro,
    build_mcq_prompt,
    parse_mcq_output,
    prepare_mcq_samples,
    score_mcq_sample,
)


def get_image(screenshot_data, max_pixels: int = 384 * 384):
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
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_base_mcq"
    os.makedirs(output_dir, exist_ok=True)

    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # 1. Load and prepare MCQ samples
    print("Loading test_task...")
    raw_test = load_multimodal_mind2web(data_dir, split="test_task")
    print(f"Raw test_task samples: {len(raw_test)}")

    mcq_samples = prepare_mcq_samples(raw_test, k=20, validate_screenshots=True, seed=42)
    if not mcq_samples:
        print("No valid MCQ samples!")
        return

    # 2. Save setup metadata
    setup = {
        "protocol": "MCQ-textual-choice (SeeAct/MindAct aligned)",
        "split": "test_task",
        "k_candidates": 20,
        "letters": "A-T",
        "seed": 42,
        "model": "qwen2.5-vl-7b (zero-shot)",
        "max_new_tokens": 64,
        "do_sample": False,
        "n_raw": len(raw_test),
        "n_prepared": len(mcq_samples),
        "element_id_space": "backend_node_id (exact match)",
        "op_f1_metric": "mind2web_token_level_f1",
        "parse_failure_policy": "counted_as_fully_wrong",
    }
    with open(os.path.join(output_dir, "comparison_setup.json"), "w") as f:
        json.dump(setup, f, indent=2)
    print(f"Prepared {len(mcq_samples)} MCQ samples")

    # 3. Load model
    print("Loading Qwen2.5-VL-7B...")
    processor = AutoProcessor.from_pretrained(
        model_name, min_pixels=28 * 28, max_pixels=384 * 384
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
    print("Model loaded.")

    # 4. Run inference
    results = []
    parse_failures = []
    predictions_path = os.path.join(output_dir, "predictions_full.jsonl")
    pred_file = open(predictions_path, "w", encoding="utf-8")

    t0 = time.time()
    n_total = len(mcq_samples)

    for i, sample in enumerate(mcq_samples):
        if i % 50 == 0:
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (n_total - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{n_total}] elapsed={elapsed/60:.1f}m "
                f"rate={rate:.2f}/s eta={eta/60:.1f}m",
                flush=True,
            )

        image = get_image(sample.get("screenshot"))
        user_text = build_mcq_prompt(sample["task_description"], sample["letter_map"])

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})
        content_parts.append({"type": "text", "text": user_text})
        messages = [{"role": "user", "content": content_parts}]

        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]

        raw_text = ""
        try:
            inputs = processor(**proc_kwargs)
            gen_kwargs = {
                "input_ids": inputs["input_ids"].to("cuda"),
                "attention_mask": inputs["attention_mask"].to("cuda"),
                "max_new_tokens": 64,
                "do_sample": False,
                "use_cache": True,
            }
            if "pixel_values" in inputs and inputs["pixel_values"] is not None:
                gen_kwargs["pixel_values"] = inputs["pixel_values"].to(
                    "cuda", dtype=torch.bfloat16
                )
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                gen_kwargs["image_grid_thw"] = inputs["image_grid_thw"].to("cuda")

            with torch.no_grad():
                generated = model.generate(**gen_kwargs)

            input_len = inputs["input_ids"].shape[1]
            gen_ids = generated[0, input_len:].tolist()
            raw_text = processor.tokenizer.decode(
                [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
                skip_special_tokens=True,
            ).strip()
        except Exception as e:
            # Treat inference errors as parse failures
            raw_text = f"[ERROR: {type(e).__name__}: {str(e)[:100]}]"

        pred = parse_mcq_output(raw_text)
        scores = score_mcq_sample(pred, sample)

        record = {
            "annotation_id": sample["annotation_id"],
            "action_uid": sample["action_uid"],
            "website": sample["website"],
            "gt_letter": sample["gt_letter"],
            "gt_bni": sample["gt_bni"],
            "gt_operation": sample["gt_operation"],
            "gt_value": sample["gt_value"],
            "pred_letter": pred["letter"],
            "pred_operation": pred["operation"],
            "pred_value": pred["value"],
            "pred_bni": scores["pred_bni"],
            "ele_correct": scores["ele_correct"],
            "op_f1": scores["op_f1"],
            "step_sr": scores["step_sr"],
            "parse_failed": scores["parse_failed"],
            "raw_text": raw_text,
        }
        pred_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        pred_file.flush()
        results.append(record)

        if scores["parse_failed"] and len(parse_failures) < 100:
            parse_failures.append({"idx": i, "raw_text": raw_text})

    pred_file.close()
    eval_time = time.time() - t0

    # 5. Aggregate metrics
    micro = aggregate_micro(results)
    macro = aggregate_macro(results)

    parse_fail_count = sum(1 for r in results if r["parse_failed"])
    micro["parse_fail_count"] = parse_fail_count
    micro["parse_fail_rate"] = parse_fail_count / len(results) if results else 0.0
    micro["eval_time_sec"] = eval_time

    # Per-op_type breakdown
    from collections import defaultdict
    by_op = defaultdict(list)
    for r in results:
        by_op[r["gt_operation"]].append(r)
    by_op_stats = {}
    for op, rs in by_op.items():
        by_op_stats[op] = {
            "n": len(rs),
            "ele_acc": sum(1 for r in rs if r["ele_correct"]) / len(rs),
            "op_f1": sum(r["op_f1"] for r in rs) / len(rs),
            "step_sr": sum(1 for r in rs if r["step_sr"]) / len(rs),
        }

    print(f"\n{'='*60}")
    print(f"Base MCQ Results on test_task ({len(results)} samples, {eval_time/60:.1f} min)")
    print(f"{'='*60}")
    print(f"[Micro]")
    print(f"  Element Accuracy: {micro['ele_acc']:.4f}")
    print(f"  Op F1:            {micro['op_f1']:.4f}")
    print(f"  Step SR:          {micro['step_sr']:.4f}")
    print(f"  Parse fail rate:  {micro['parse_fail_rate']:.4f} ({parse_fail_count}/{len(results)})")
    print()
    print(f"[Macro] ({macro['n_tasks']} tasks)")
    print(f"  Element Accuracy: {macro['ele_acc']:.4f}")
    print(f"  Op F1:            {macro['op_f1']:.4f}")
    print(f"  Step SR:          {macro['step_sr']:.4f}")
    print()
    print(f"[By op_type]")
    for op in ("CLICK", "TYPE", "SELECT"):
        if op in by_op_stats:
            s = by_op_stats[op]
            print(
                f"  {op:<7}  n={s['n']:<5}  "
                f"Ele={s['ele_acc']:.4f}  Op F1={s['op_f1']:.4f}  SR={s['step_sr']:.4f}"
            )
    print(f"{'='*60}")

    # 6. Save outputs
    with open(os.path.join(output_dir, "results_micro.json"), "w") as f:
        json.dump(micro, f, indent=2)
    with open(os.path.join(output_dir, "results_macro.json"), "w") as f:
        json.dump(macro, f, indent=2)
    with open(os.path.join(output_dir, "by_op_type.json"), "w") as f:
        json.dump(by_op_stats, f, indent=2)
    with open(os.path.join(output_dir, "parse_failures.json"), "w") as f:
        json.dump(parse_failures, f, indent=2, ensure_ascii=False)

    # Per-task summary
    from collections import defaultdict
    per_task = defaultdict(list)
    for r in results:
        per_task[r["annotation_id"]].append(r)
    per_task_metrics = {}
    for aid, steps in per_task.items():
        m = len(steps)
        per_task_metrics[aid] = {
            "n_steps": m,
            "ele_acc": sum(1 for s in steps if s["ele_correct"]) / m,
            "op_f1": sum(s["op_f1"] for s in steps) / m,
            "step_sr": sum(1 for s in steps if s["step_sr"]) / m,
        }
    with open(os.path.join(output_dir, "per_task_metrics.json"), "w") as f:
        json.dump(per_task_metrics, f, indent=2)

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    main()
