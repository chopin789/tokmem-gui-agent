"""
Baseline: Base (Zero-shot) Evaluation
Qwen2.5-VL-7B direct inference without any fine-tuning.
Input: screenshot + task description + HTML candidates → model generates action output.
"""

import os
import json
import torch
import time
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from torch.utils.data import DataLoader
from PIL import Image
import io

from comparison_common import (
    build_action_user_text,
    load_comparison_splits,
    save_comparison_metadata,
)


class BaseEvalDataset:
    """Dataset for base (zero-shot) evaluation."""

    def __init__(self, samples, processor, max_length=2048):
        self.samples = samples
        self.processor = processor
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

        content_parts = []
        if image is not None:
            content_parts.append({"type": "image", "image": image})

        user_text = build_action_user_text(task_desc, html_candidates)
        content_parts.append({"type": "text", "text": user_text})

        messages = [{"role": "user", "content": content_parts}]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        proc_kwargs = {"text": [text_prompt], "padding": False, "return_tensors": "pt"}
        if image is not None:
            proc_kwargs["images"] = [image]
        inputs = self.processor(**proc_kwargs)

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "pixel_values": inputs.get("pixel_values"),
            "image_grid_thw": inputs.get("image_grid_thw"),
            "raw_data": sample,
        }


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/baseline_base"
    os.makedirs(output_dir, exist_ok=True)

    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # ── Data (same filtered test set as LoRA / Exp1) ──
    print("Loading test data...")
    splits = load_comparison_splits(data_dir)
    test_samples = splits["test_samples"]
    comparison_meta = dict(splits["metadata"])
    comparison_meta.update({
        "experiment": "baseline_base",
        "train_target": "none_zero_shot_eval_only",
    })
    save_comparison_metadata(output_dir, "comparison_setup.json", comparison_meta)
    print(f"test_task valid samples: {len(test_samples)}")

    if not test_samples:
        print("No valid test samples!")
        return

    # ── Model ──
    print("Loading model...")
    processor = AutoProcessor.from_pretrained(model_name, min_pixels=28*28, max_pixels=384*384)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()

    # ── Evaluate ──
    print("Evaluating...")
    dataset = BaseEvalDataset(test_samples, processor)
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    results = []
    t0 = time.time()

    for i in range(len(dataset)):
        if i % 50 == 0:
            print(f"  {i}/{len(dataset)}")

        sample = dataset[i]
        raw = sample["raw_data"]

        gen_kwargs = {
            "input_ids": sample["input_ids"].unsqueeze(0).to("cuda"),
            "attention_mask": sample["attention_mask"].unsqueeze(0).to("cuda"),
            "max_new_tokens": 128,
            "do_sample": False,
        }
        if sample["pixel_values"] is not None:
            pv = sample["pixel_values"]
            if pv.dim() == 2:
                pv = pv.unsqueeze(0)
            gen_kwargs["pixel_values"] = pv.to("cuda", dtype=torch.bfloat16)
        if sample["image_grid_thw"] is not None:
            thw = sample["image_grid_thw"]
            if thw.dim() == 1:
                thw = thw.unsqueeze(0)
            gen_kwargs["image_grid_thw"] = thw.to("cuda")

        with torch.no_grad():
            generated = model.generate(**gen_kwargs, use_cache=True)

        gen_ids = generated[0, sample["input_ids"].shape[0]:].tolist()
        pred_text = processor.tokenizer.decode(
            [t for t in gen_ids if t != processor.tokenizer.eos_token_id],
            skip_special_tokens=True
        ).strip()

        gt_action = raw.get("action_output", "")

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
            "website": raw.get("website", ""),
            "pred": pred_text[:200],
            "gt": gt_action,
        })

    eval_time = time.time() - t0
    n = len(results)

    metrics = {
        "element_accuracy": sum(r["element_correct"] for r in results) / n,
        "rouge_l": sum(r["rouge_l"] for r in results) / n,
        "step_sr": sum(r["step_sr"] for r in results) / n,
        "total": n,
        "eval_time_sec": eval_time,
    }

    print(f"\nBase Results ({n} samples, {eval_time/60:.1f} min):")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  ROUGE-L: {metrics['rouge_l']:.4f}")
    print(f"  Step SR: {metrics['step_sr']:.4f}")

    with open(os.path.join(output_dir, "results_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save some predictions for inspection
    with open(os.path.join(output_dir, "predictions_sample.json"), "w") as f:
        json.dump(results[:50], f, indent=2, ensure_ascii=False)

    print("Base baseline complete!")


if __name__ == "__main__":
    main()
