"""
Experiment 2: Multi-Step Compositional Recall
TokMem-GUI fine-tuned on multi-step trajectories from Multimodal-Mind2Web.

Starting from Exp1 checkpoint, continues training on chained action trajectories.
Evaluates trajectory-level success rate (all steps in a task must be correct).
"""

import os
import json
import torch
import time
import io
import random
from PIL import Image
from rouge_score import rouge_scorer
from collections import defaultdict

from data_preprocessing import (
    load_multimodal_mind2web,
    build_procedure_map,
    prepare_single_step_samples,
    prepare_multi_step_samples,
    save_procedure_map,
)
from model import TokMemGUIModel
from dataset import TokMemMultiStepDataset, collate_fn, create_dataloaders
from training import train_tokmem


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


def build_wrong_step_result(step):
    return {
        "routing_correct": False,
        "element_correct": False,
        "rouge_l": 0.0,
        "step_sr": False,
        "website": step.get("website", ""),
        "op_type": step.get("op_type", ""),
    }


def evaluate_multistep(model, test_samples, procedure_map, valid_annotation_ids=None):
    """Evaluate on multi-step trajectories.

    Args:
        model: TokMemGUIModel (loaded checkpoint)
        test_samples: Output of prepare_single_step_samples (flat list, with annotation_id)
        procedure_map: Dict of token_name -> count

    Returns:
        metrics dict with per-step and per-trajectory metrics
    """
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    model.eval()

    # Group samples by annotation_id (trajectory)
    trajs = defaultdict(list)
    for sample in test_samples:
        if valid_annotation_ids is not None and sample["annotation_id"] not in valid_annotation_ids:
            continue
        trajs[sample["annotation_id"]].append(sample)

    # Sort steps within each trajectory by the original target action index.
    for aid in trajs:
        trajs[aid] = sorted(
            trajs[aid], key=lambda x: int(x.get("target_action_index", 0))
        )

    step_results = []
    traj_results = []
    errors = 0

    t0 = time.time()
    traj_list = list(trajs.items())

    for traj_idx, (annotation_id, steps) in enumerate(traj_list):
        if traj_idx % 50 == 0:
            print(f"  Trajectory {traj_idx}/{len(traj_list)} ({len(steps)} steps each avg)")

        traj_step_results = []

        for step in steps:
            image = get_image(step.get("screenshot"))
            task_desc = step["task_description"]
            html_candidates = step["html_candidates"]
            gt_mem_token = step["memory_token"]
            gt_action = step.get("action_output", "")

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

                # Parse: first token should be memory token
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
                rouge_scores = scorer.score(gt_action, pred_response)
                rouge_l = rouge_scores["rougeL"].fmeasure
                step_sr = pred_parsed == gt_parsed

                step_result = {
                    "routing_correct": is_routing_correct,
                    "element_correct": element_correct,
                    "rouge_l": rouge_l,
                    "step_sr": step_sr,
                    "website": step.get("website", ""),
                    "op_type": step.get("op_type", ""),
                }
                step_results.append(step_result)
                traj_step_results.append(step_result)

            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  Error on step: {e}")
                failed_result = build_wrong_step_result(step)
                step_results.append(failed_result)
                traj_step_results.append(failed_result)

        # Trajectory-level: all steps must be correct
        if traj_step_results:
            traj_routing_acc = sum(s["routing_correct"] for s in traj_step_results) / len(traj_step_results)
            traj_element_acc = sum(s["element_correct"] for s in traj_step_results) / len(traj_step_results)
            traj_rouge = sum(s["rouge_l"] for s in traj_step_results) / len(traj_step_results)
            traj_sr = all(s["step_sr"] for s in traj_step_results)  # ALL steps correct
            traj_routing_perfect = all(s["routing_correct"] for s in traj_step_results)

            traj_results.append({
                "annotation_id": annotation_id,
                "num_steps": len(steps),
                "traj_routing_acc": traj_routing_acc,
                "traj_element_acc": traj_element_acc,
                "traj_rouge_l": traj_rouge,
                "traj_sr": traj_sr,
                "traj_routing_perfect": traj_routing_perfect,
            })

    eval_time = time.time() - t0
    n_steps = len(step_results)
    n_trajs = len(traj_results)

    metrics = {
        # Step-level metrics
        "step_routing_accuracy": sum(r["routing_correct"] for r in step_results) / max(n_steps, 1),
        "step_element_accuracy": sum(r["element_correct"] for r in step_results) / max(n_steps, 1),
        "step_rouge_l": sum(r["rouge_l"] for r in step_results) / max(n_steps, 1),
        "step_sr": sum(r["step_sr"] for r in step_results) / max(n_steps, 1),
        # Trajectory-level metrics
        "traj_sr": sum(r["traj_sr"] for r in traj_results) / max(n_trajs, 1),
        "traj_routing_perfect": sum(r["traj_routing_perfect"] for r in traj_results) / max(n_trajs, 1),
        "traj_avg_routing_acc": sum(r["traj_routing_acc"] for r in traj_results) / max(n_trajs, 1),
        "traj_avg_element_acc": sum(r["traj_element_acc"] for r in traj_results) / max(n_trajs, 1),
        # Counts
        "total_steps": n_steps,
        "total_trajectories": n_trajs,
        "errors": errors,
        "eval_time_sec": eval_time,
    }

    return metrics, traj_results


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp2_multistep"
    exp1_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
    os.makedirs(output_dir, exist_ok=True)

    # Find Exp1 best checkpoint to start from (sorted to pick the latest)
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
    print(f"Starting from Exp1 checkpoint: {best_ckpt}")

    # Load procedure map from Exp1
    with open(os.path.join(exp1_dir, "procedure_map.json")) as f:
        procedure_map = json.load(f)
    procedure_tokens = sorted(procedure_map.keys())
    print(f"Procedures: {len(procedure_tokens)}")

    # Load model
    print("\nLoading TokMem model...")
    model = TokMemGUIModel(
        model_name=model_name,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )
    if best_ckpt:
        model.load_memory_bank(best_ckpt)

    # ── Step 1: Prepare multi-step training data ──
    print("\n" + "=" * 60)
    print("Step 1: Loading multi-step training data")
    print("=" * 60)

    train_data = load_multimodal_mind2web(data_dir, split="train")
    multi_step_samples = prepare_multi_step_samples(
        train_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"Multi-step trajectories: {len(multi_step_samples)}")

    if not multi_step_samples:
        print("No multi-step samples available! Exiting.")
        return

    # Train/val split (90/10)
    rng = random.Random(42)
    indices = list(range(len(multi_step_samples)))
    rng.shuffle(indices)
    val_size = min(100, len(multi_step_samples) // 10)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    val_ms_samples = [multi_step_samples[i] for i in val_idx]
    train_ms_samples = [multi_step_samples[i] for i in train_idx]
    print(f"Train trajectories: {len(train_ms_samples)}, Val: {len(val_ms_samples)}")

    # ── Step 2: Fine-tune on multi-step data ──
    print("\n" + "=" * 60)
    print("Step 2: Fine-tuning on multi-step trajectories")
    print("=" * 60)

    from torch.utils.data import DataLoader

    # 16384 fits ~24-step trajectories with full HTML+image tokens.
    train_dataset = TokMemMultiStepDataset(
        train_ms_samples, model.processor, model, max_length=16384
    )
    val_dataset = TokMemMultiStepDataset(
        val_ms_samples, model.processor, model, max_length=16384
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,  # bs=1 because trajectories can be 8K tokens
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, model.processor.tokenizer),
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, model.processor.tokenizer),
        num_workers=0,
    )

    t0 = time.time()
    result = train_tokmem(
        model, train_loader, val_loader,
        num_epochs=1,
        lr=5e-3,
        weight_decay=0.0,
        gradient_accumulation_steps=4,  # effective bs=4
        device="cuda",
        save_dir=os.path.join(output_dir, "checkpoints"),
        log_interval=50,
        val_interval=200,
    )
    train_time = time.time() - t0
    print(f"Multi-step fine-tuning time: {train_time/60:.1f} min")

    with open(os.path.join(output_dir, "train_result.json"), "w") as f:
        json.dump({**result, "train_time_sec": train_time}, f, indent=2, default=str)

    # ── Step 3: Evaluate on test_task (multi-step) ──
    print("\n" + "=" * 60)
    print("Step 3: Evaluating on test_task (trajectory-level)")
    print("=" * 60)

    test_data = load_multimodal_mind2web(data_dir, split="test_task")
    test_samples = prepare_single_step_samples(
        test_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"test_task flat samples: {len(test_samples)}")

    # Check coverage of trajectories (filter to trajectories where ALL steps have valid procedure tokens)
    # Use prepare_multi_step_samples to get valid trajectories, then evaluate step-by-step
    test_ms_samples = prepare_multi_step_samples(
        test_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"test_task valid multi-step trajectories: {len(test_ms_samples)}")
    valid_annotation_ids = {sample["annotation_id"] for sample in test_ms_samples}

    model.eval()

    # Evaluate using flat single-step samples grouped by annotation_id
    print("\nRunning trajectory evaluation...")
    metrics, traj_results = evaluate_multistep(
        model,
        test_samples,
        procedure_map,
        valid_annotation_ids=valid_annotation_ids,
    )

    print(f"\n{'='*60}")
    print(f"Exp2 Multi-Step Results (test_task)")
    print(f"  Trajectories evaluated:  {metrics['total_trajectories']}")
    print(f"  Total steps:             {metrics['total_steps']}")
    print(f"  --- Step-level ---")
    print(f"  Step Routing Acc:        {metrics['step_routing_accuracy']:.4f}")
    print(f"  Step Element Acc:        {metrics['step_element_accuracy']:.4f}")
    print(f"  Step ROUGE-L:            {metrics['step_rouge_l']:.4f}")
    print(f"  Step SR:                 {metrics['step_sr']:.4f}")
    print(f"  --- Trajectory-level ---")
    print(f"  Traj Routing Perfect:    {metrics['traj_routing_perfect']:.4f}")
    print(f"  Traj Avg Element Acc:    {metrics['traj_avg_element_acc']:.4f}")
    print(f"  Traj SR (all correct):   {metrics['traj_sr']:.4f}")
    print(f"  Errors counted as wrong: {metrics['errors']}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "eval_test_task.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(output_dir, "traj_results_sample.json"), "w") as f:
        json.dump(traj_results[:50], f, indent=2, ensure_ascii=False)

    print("\nExperiment 2 complete!")


if __name__ == "__main__":
    main()
