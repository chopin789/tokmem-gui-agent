"""
TokMem-GUI Evaluation Pipeline
Metrics: Routing Accuracy, Element Accuracy (Ele.Acc), Operation F1 (Op.F1), Step Success Rate (Step SR)
"""

import json
import torch
import torch.nn.functional as F
from collections import defaultdict
from typing import List, Dict, Optional
from rouge_score import rouge_scorer


def compute_routing_accuracy(predicted_tokens: List[str], ground_truth_tokens: List[str]) -> float:
    """Compute memory token routing accuracy."""
    if not ground_truth_tokens:
        return 0.0
    correct = sum(1 for p, g in zip(predicted_tokens, ground_truth_tokens) if p == g)
    return correct / len(ground_truth_tokens)


def compute_element_accuracy(predicted_elements: List[str], ground_truth_elements: List[str]) -> float:
    """Compute element selection accuracy (exact match)."""
    if not ground_truth_elements:
        return 0.0
    correct = sum(1 for p, g in zip(predicted_elements, ground_truth_elements) if p == g)
    return correct / len(ground_truth_elements)


def compute_operation_f1(predicted_output: str, ground_truth_output: str) -> float:
    """Compute operation F1 using ROUGE-L on the action output."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = scorer.score(ground_truth_output, predicted_output)
    return scores["rougeL"].fmeasure


def compute_step_success_rate(
    predicted_element: str, predicted_output: str,
    ground_truth_element: str, ground_truth_output: str,
) -> bool:
    """Check if both element and operation are correct for a step."""
    element_correct = predicted_element == ground_truth_element
    # For operation, check if the action output matches
    try:
        pred = json.loads(predicted_output) if isinstance(predicted_output, str) else predicted_output
        gt = json.loads(ground_truth_output) if isinstance(ground_truth_output, str) else ground_truth_output
        output_correct = pred == gt
    except (json.JSONDecodeError, TypeError):
        output_correct = predicted_output.strip() == ground_truth_output.strip()
    return element_correct and output_correct


@torch.no_grad()
def evaluate_routing(model, test_loader, device="cuda") -> Dict:
    """Evaluate memory token routing accuracy."""
    model.eval()

    total = 0
    correct = 0
    per_token_stats = defaultdict(lambda: {"total": 0, "correct": 0})

    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        forward_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "pixel_values" in batch and batch["pixel_values"] is not None:
            forward_kwargs["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
        if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
            forward_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device)

        outputs = model(**forward_kwargs)
        logits = outputs.logits

        for i in range(len(batch["raw_data"])):
            raw = batch["raw_data"][i]
            if raw is None:
                continue
            gt_token_name = raw["memory_token"]
            gt_token_id = model.get_memory_token_id(gt_token_name)
            if gt_token_id is None:
                continue

            # Get the logit at the last real token position.
            # With left-padding, the last real token is at the rightmost position
            # where attention_mask == 1 (i.e., the last column for the longest seq,
            # but we need to find it per-sample).
            mask_i = attention_mask[i]  # [seq_len]
            # Last non-pad position index
            last_pos = mask_i.nonzero(as_tuple=False)[-1].item()
            last_logits = logits[i, last_pos, :]

            # Get prediction among memory tokens only
            mem_logits = last_logits[model.procedure_token_tensor]
            pred_idx = mem_logits.argmax().item()
            pred_token_id = model.procedure_token_ids[pred_idx]

            total += 1
            if pred_token_id == gt_token_id:
                correct += 1

            per_token_stats[gt_token_name]["total"] += 1
            if pred_token_id == gt_token_id:
                per_token_stats[gt_token_name]["correct"] += 1

    accuracy = correct / max(total, 1)
    print(f"Routing Accuracy: {accuracy:.4f} ({correct}/{total})")

    return {
        "routing_accuracy": accuracy,
        "total": total,
        "correct": correct,
        "per_token": dict(per_token_stats),
    }


@torch.no_grad()
def evaluate_generation(model, test_loader, device="cuda", max_new_tokens=128) -> Dict:
    """Evaluate full generation: routing + element accuracy + operation F1 + step SR."""
    model.eval()

    all_results = []
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

    for batch in test_loader:
        # Pre-split pixel_values per sample: Qwen2.5-VL packs all image patches
        # from the whole batch into one tensor [total_patches, D]. We must split
        # it using image_grid_thw (T*H*W patches per image, 1 image per sample).
        pixel_values_split = None
        if (
            "pixel_values" in batch and batch["pixel_values"] is not None
            and "image_grid_thw" in batch and batch["image_grid_thw"] is not None
        ):
            grids = batch["image_grid_thw"]  # [B, 3]
            patch_counts = (grids[:, 0] * grids[:, 1] * grids[:, 2]).long().tolist()
            pixel_values_split = torch.split(batch["pixel_values"], patch_counts, dim=0)

        for i in range(len(batch["raw_data"])):
            raw = batch["raw_data"][i]
            if raw is None:
                continue

            # Prepare single input
            input_ids = batch["input_ids"][i : i + 1].to(device)
            attention_mask = batch["attention_mask"][i : i + 1].to(device)

            gen_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
            }
            if pixel_values_split is not None and i < len(pixel_values_split):
                gen_kwargs["pixel_values"] = pixel_values_split[i].to(device, dtype=model.dtype)
                gen_kwargs["image_grid_thw"] = batch["image_grid_thw"][i : i + 1].to(device)
            elif "pixel_values" in batch and batch["pixel_values"] is not None:
                # Fallback: batch_size=1, pixel_values are already for this sample
                gen_kwargs["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
                if "image_grid_thw" in batch and batch["image_grid_thw"] is not None:
                    gen_kwargs["image_grid_thw"] = batch["image_grid_thw"].to(device)

            # Generate
            try:
                generated = model.model.generate(**gen_kwargs, use_cache=True)
            except Exception as e:
                print(f"  [eval] Generation error (skipped): {e}")
                all_results.append({
                    "routing_correct": False, "element_correct": False,
                    "rouge_l": 0.0, "step_sr": False,
                    "website": raw.get("website", ""), "op_type": raw.get("op_type", ""),
                    "pred_mem_token": None, "gt_mem_token": raw.get("memory_token", ""),
                })
                continue
            gen_ids = generated[0, input_ids.shape[1] :].tolist()

            # Parse generated tokens: routing = first token must be the memory token
            pred_mem_token = None
            pred_response = ""

            if gen_ids:
                first_token_name = model.get_memory_token_name(gen_ids[0])
                if first_token_name is not None:
                    pred_mem_token = first_token_name
                    response_ids = [
                        t for t in gen_ids[1:]
                        if t != model.tokenizer.eos_token_id
                    ]
                    pred_response = model.tokenizer.decode(
                        response_ids, skip_special_tokens=True
                    ).strip()
                else:
                    # First token is not a memory token
                    pred_response = model.tokenizer.decode(
                        [t for t in gen_ids if t != model.tokenizer.eos_token_id],
                        skip_special_tokens=True,
                    ).strip()

            gt_mem_token = raw["memory_token"]
            gt_action = raw.get("action_output", "")

            # Compute metrics
            routing_correct = pred_mem_token == gt_mem_token

            # Parse element from action output (JSON-aware comparison)
            try:
                pred_parsed = json.loads(pred_response) if pred_response else {}
                if not isinstance(pred_parsed, dict):
                    pred_parsed = {}
            except json.JSONDecodeError:
                pred_parsed = {}
            try:
                gt_parsed = json.loads(gt_action) if gt_action else {}
                if not isinstance(gt_parsed, dict):
                    gt_parsed = {}
            except json.JSONDecodeError:
                gt_parsed = {}

            pred_element = pred_parsed.get("element", "")
            gt_element = gt_parsed.get("element", "")
            element_correct = pred_element == gt_element

            # ROUGE-L on full action output
            rouge_scores = scorer.score(gt_action, pred_response)
            rouge_l = rouge_scores["rougeL"].fmeasure

            # Step SR: element correct AND action output matches (JSON-aware)
            step_sr = element_correct and pred_parsed == gt_parsed

            all_results.append({
                "routing_correct": routing_correct,
                "element_correct": element_correct,
                "rouge_l": rouge_l,
                "step_sr": step_sr,
                "website": raw.get("website", ""),
                "op_type": raw.get("op_type", ""),
                "pred_mem_token": pred_mem_token,
                "gt_mem_token": gt_mem_token,
            })

    # Aggregate metrics
    n = len(all_results)
    if n == 0:
        return {"error": "No samples evaluated"}

    metrics = {
        "routing_accuracy": sum(r["routing_correct"] for r in all_results) / n,
        "element_accuracy": sum(r["element_correct"] for r in all_results) / n,
        "rouge_l": sum(r["rouge_l"] for r in all_results) / n,
        "step_sr": sum(r["step_sr"] for r in all_results) / n,
        "total": n,
    }

    # Per-website breakdown
    per_website = defaultdict(list)
    for r in all_results:
        per_website[r["website"]].append(r)

    metrics["per_website"] = {}
    for website, results in sorted(per_website.items()):
        wn = len(results)
        metrics["per_website"][website] = {
            "routing_accuracy": sum(r["routing_correct"] for r in results) / wn,
            "element_accuracy": sum(r["element_correct"] for r in results) / wn,
            "rouge_l": sum(r["rouge_l"] for r in results) / wn,
            "step_sr": sum(r["step_sr"] for r in results) / wn,
            "count": wn,
        }

    print(f"\nEvaluation Results ({n} samples):")
    print(f"  Routing Accuracy: {metrics['routing_accuracy']:.4f}")
    print(f"  Element Accuracy: {metrics['element_accuracy']:.4f}")
    print(f"  Operation F1 (ROUGE-L): {metrics['rouge_l']:.4f}")
    print(f"  Step Success Rate: {metrics['step_sr']:.4f}")

    return metrics


def evaluate_three_splits(model, data_dir, processor, device="cuda", **kwargs):
    """Evaluate on all three Mind2Web test splits for generalization analysis."""
    from data_preprocessing import load_multimodal_mind2web, prepare_single_step_samples
    from dataset import TokMemGUIDataset, collate_fn
    from torch.utils.data import DataLoader

    results = {}
    for split in ["test_task", "test_website", "test_domain"]:
        print(f"\n{'='*40} {split} {'='*40}")
        try:
            test_data = load_multimodal_mind2web(data_dir, split=split)
            # Use model's procedure map for filtering
            procedure_map = {
                name: 0 for name in model.procedure_tokens
            }
            test_samples = prepare_single_step_samples(
                test_data, procedure_map, validate_screenshots=True
            )

            if not test_samples:
                print(f"No valid samples for {split}")
                continue

            test_dataset = TokMemGUIDataset(
                test_samples, processor, model, mode="eval"
            )
            test_loader = DataLoader(
                test_dataset, batch_size=8, shuffle=False,
                collate_fn=lambda b: collate_fn(b, processor.tokenizer),
            )

            split_results = evaluate_generation(model, test_loader, device=device, **kwargs)
            results[split] = split_results
        except Exception as e:
            print(f"Error evaluating {split}: {e}")
            results[split] = {"error": str(e)}

    # Summary table
    print(f"\n{'='*60}")
    print(f"{'Split':<15} {'Routing':>10} {'Ele.Acc':>10} {'Op.F1':>10} {'Step SR':>10}")
    print(f"{'='*60}")
    for split in ["test_task", "test_website", "test_domain"]:
        if split in results and "error" not in results[split]:
            r = results[split]
            print(
                f"{split:<15} "
                f"{r['routing_accuracy']:>10.4f} "
                f"{r['element_accuracy']:>10.4f} "
                f"{r['rouge_l']:>10.4f} "
                f"{r['step_sr']:>10.4f}"
            )
        else:
            print(f"{split:<15} {'ERROR':>10}")

    return results
