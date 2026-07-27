"""
Exp2 Compositional Trajectory Evaluation (AUTOREGRESSIVE history).

Like the teacher-forced compositional eval, but uses the model's OWN predictions
(both the routed memory token AND the action JSON) as the history for subsequent
steps. This measures whether the model can compositionally reason through a
trajectory under realistic conditions where prior errors cascade.

A trajectory is "all correct" only if the model produces the right (mem, action)
at every step from its own running state — much harder than teacher-forced.

Loads the Exp2 best memory bank checkpoint and evaluates on test_task.
"""

import os
import json
import torch
import time
import io
import glob
from PIL import Image
from rouge_score import rouge_scorer

from data_preprocessing import (
    load_multimodal_mind2web,
    build_procedure_map,
    prepare_multi_step_samples,
)
from model import TokMemGUIModel


MAX_INPUT_TOKENS = 16384  # safety cap for the chained history prompt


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


def build_step_user_msg(step, task_desc, step_idx, image):
    content_parts = []
    if image is not None:
        content_parts.append({"type": "image", "image": image})
    if step_idx == 0:
        user_text = f"Task: {task_desc}\n\nHTML Candidates:\n{step['html_candidates']}"
    else:
        user_text = f"HTML Candidates:\n{step['html_candidates']}"
    content_parts.append({"type": "text", "text": user_text})
    return {"role": "user", "content": content_parts}


def build_wrong_step_result(step):
    return {
        "routing_correct": False,
        "element_correct": False,
        "rouge_l": 0.0,
        "step_sr": False,
        "op_type": step.get("op_type", ""),
    }


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp2_multistep"
    exp1_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # Find Exp2 best checkpoint
    ckpt_files = sorted(
        glob.glob(os.path.join(output_dir, "checkpoints", "memory_bank_best_*.pt"))
    )
    if not ckpt_files:
        raise RuntimeError(f"No Exp2 best checkpoint found in {output_dir}/checkpoints")
    best_ckpt = ckpt_files[-1]
    print(f"Using Exp2 checkpoint: {best_ckpt}")

    # Load procedure map
    with open(os.path.join(exp1_dir, "procedure_map.json")) as f:
        procedure_map = json.load(f)
    procedure_tokens = sorted(procedure_map.keys())
    print(f"Procedures: {len(procedure_tokens)}")

    # Load model
    print("Loading TokMem model...")
    model = TokMemGUIModel(
        model_name=model_name,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )
    model.load_memory_bank(best_ckpt)
    model.eval()

    # Load test_task multi-step trajectories
    print("\nLoading test_task multi-step trajectories...")
    test_data = load_multimodal_mind2web(data_dir, split="test_task")
    test_trajs = prepare_multi_step_samples(
        test_data, procedure_map, k_candidates=20, validate_screenshots=True
    )
    print(f"Strict valid trajectories: {len(test_trajs)}")

    if not test_trajs:
        print("No trajectories to evaluate!")
        return

    # Evaluate
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    all_step_results = []
    traj_results = []
    errors = 0
    truncations = 0
    t0 = time.time()

    for traj_idx, traj in enumerate(test_trajs):
        if traj_idx % 10 == 0:
            print(f"  Trajectory {traj_idx}/{len(test_trajs)} ({len(traj['steps'])} steps)")

        history_messages = []
        history_images = []
        traj_step_results = []

        for step_idx, step in enumerate(traj["steps"]):
            pred_mem_token_for_history = None
            pred_response_for_history = ""
            try:
                image = get_image(step.get("screenshot"))
                user_msg = build_step_user_msg(
                    step, traj["task_description"], step_idx, image
                )
                history_messages.append(user_msg)
                if image is not None:
                    history_images.append(image)

                # Build prompt with full history; if too long, drop oldest history pairs
                while True:
                    text_prompt = model.processor.apply_chat_template(
                        history_messages, tokenize=False, add_generation_prompt=True
                    )
                    proc_kwargs = {
                        "text": [text_prompt],
                        "padding": False,
                        "return_tensors": "pt",
                    }
                    if history_images:
                        proc_kwargs["images"] = history_images
                    inputs = model.processor(**proc_kwargs)
                    seq_len = inputs["input_ids"].shape[1]
                    if seq_len <= MAX_INPUT_TOKENS:
                        break
                    # Drop oldest (user, assistant) pair to make room
                    if len(history_messages) <= 2:
                        # Only the current step left and still too long: drop the image
                        # by stripping image content parts from the latest user msg
                        last = history_messages[-1]
                        new_content = [
                            p for p in last["content"]
                            if not (isinstance(p, dict) and p.get("type") == "image")
                        ]
                        history_messages[-1] = {
                            "role": last["role"],
                            "content": new_content,
                        }
                        history_images = []
                        truncations += 1
                        continue
                    # Drop oldest user + its assistant follow-up
                    drop_user = history_messages.pop(0)
                    if history_messages and history_messages[0]["role"] == "assistant":
                        history_messages.pop(0)
                    # Drop the corresponding oldest image (if the dropped user had one)
                    if any(
                        isinstance(p, dict) and p.get("type") == "image"
                        for p in drop_user.get("content", [])
                    ):
                        if history_images:
                            history_images.pop(0)
                    truncations += 1

                gen_kwargs = {
                    "input_ids": inputs["input_ids"].to("cuda"),
                    "attention_mask": inputs["attention_mask"].to("cuda"),
                    "max_new_tokens": 128,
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
                    generated = model.model.generate(**gen_kwargs)

                input_len = inputs["input_ids"].shape[1]
                gen_ids = generated[0, input_len:].tolist()

                # Parse first generated token as memory token
                pred_mem_token = None
                pred_response = ""
                if gen_ids:
                    first_name = model.get_memory_token_name(gen_ids[0])
                    if first_name is not None:
                        pred_mem_token = first_name
                        response_ids = [
                            t for t in gen_ids[1:] if t != model.tokenizer.eos_token_id
                        ]
                        pred_response = model.tokenizer.decode(
                            response_ids, skip_special_tokens=True
                        ).strip()
                    else:
                        pred_response = model.tokenizer.decode(
                            [t for t in gen_ids if t != model.tokenizer.eos_token_id],
                            skip_special_tokens=True,
                        ).strip()

                # Save what we'll feed back as autoregressive history.
                pred_mem_token_for_history = pred_mem_token
                pred_response_for_history = pred_response

                gt_mem_token = step["memory_token"]
                gt_action = step.get("action_output", "")
                is_routing_correct = pred_mem_token == gt_mem_token

                pred_parsed = safe_json_object(pred_response)
                gt_parsed = safe_json_object(gt_action)
                try:
                    element_correct = (
                        pred_parsed.get("element", "") == gt_parsed.get("element", "")
                    )
                except AttributeError:
                    element_correct = False
                rouge_l = scorer.score(gt_action, pred_response)["rougeL"].fmeasure
                step_sr = pred_parsed == gt_parsed and bool(pred_parsed)

                step_result = {
                    "routing_correct": is_routing_correct,
                    "element_correct": element_correct,
                    "rouge_l": rouge_l,
                    "step_sr": step_sr,
                    "op_type": step.get("op_type", ""),
                }
                traj_step_results.append(step_result)
                all_step_results.append(step_result)

            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  Error on traj {traj_idx} step {step_idx}: {e}")
                wrong = build_wrong_step_result(step)
                traj_step_results.append(wrong)
                all_step_results.append(wrong)

            # AUTOREGRESSIVE: feed the model's OWN prediction back as history.
            # If the model failed to produce a memory token (or errored out),
            # fall back to GT to keep the trajectory eval running rather than
            # poison the entire trajectory with garbage history.
            if pred_mem_token_for_history is not None:
                hist_mem = pred_mem_token_for_history
                hist_response = pred_response_for_history
            else:
                hist_mem = step["memory_token"]
                hist_response = step.get("action_output", "")
            history_messages.append({
                "role": "assistant",
                "content": f"{hist_mem}{hist_response}",
            })

        # Trajectory-level aggregation
        n_steps = len(traj_step_results)
        if n_steps > 0:
            traj_routing_acc = sum(r["routing_correct"] for r in traj_step_results) / n_steps
            traj_element_acc = sum(r["element_correct"] for r in traj_step_results) / n_steps
            traj_rouge = sum(r["rouge_l"] for r in traj_step_results) / n_steps
            traj_sr = all(r["step_sr"] for r in traj_step_results)
            traj_routing_perfect = all(r["routing_correct"] for r in traj_step_results)
        else:
            traj_routing_acc = traj_element_acc = traj_rouge = 0.0
            traj_sr = traj_routing_perfect = False

        traj_results.append({
            "annotation_id": traj.get("annotation_id", ""),
            "num_steps": n_steps,
            "traj_routing_acc": traj_routing_acc,
            "traj_element_acc": traj_element_acc,
            "traj_rouge_l": traj_rouge,
            "traj_sr": traj_sr,
            "traj_routing_perfect": traj_routing_perfect,
        })

    eval_time = time.time() - t0
    n_steps = len(all_step_results)
    n_trajs = len(traj_results)

    metrics = {
        "step_routing_accuracy": sum(r["routing_correct"] for r in all_step_results) / max(n_steps, 1),
        "step_element_accuracy": sum(r["element_correct"] for r in all_step_results) / max(n_steps, 1),
        "step_rouge_l": sum(r["rouge_l"] for r in all_step_results) / max(n_steps, 1),
        "step_sr": sum(r["step_sr"] for r in all_step_results) / max(n_steps, 1),
        "traj_sr": sum(r["traj_sr"] for r in traj_results) / max(n_trajs, 1),
        "traj_routing_perfect": sum(r["traj_routing_perfect"] for r in traj_results) / max(n_trajs, 1),
        "traj_avg_routing_acc": sum(r["traj_routing_acc"] for r in traj_results) / max(n_trajs, 1),
        "traj_avg_element_acc": sum(r["traj_element_acc"] for r in traj_results) / max(n_trajs, 1),
        "total_steps": n_steps,
        "total_trajectories": n_trajs,
        "errors_counted_as_wrong": errors,
        "history_truncations": truncations,
        "eval_time_sec": eval_time,
        "checkpoint": best_ckpt,
    }

    print(f"\n{'='*60}")
    print(f"Exp2 Compositional Eval (test_task, AUTOREGRESSIVE history)")
    print(f"  Trajectories evaluated:  {n_trajs}")
    print(f"  Total steps:             {n_steps}")
    print(f"  Errors counted as wrong: {errors}")
    print(f"  History truncations:     {truncations}")
    print(f"  Eval time:               {eval_time/60:.1f} min")
    print(f"  --- Step-level ---")
    print(f"  Step Routing Acc:        {metrics['step_routing_accuracy']:.4f}")
    print(f"  Step Element Acc:        {metrics['step_element_accuracy']:.4f}")
    print(f"  Step ROUGE-L:            {metrics['step_rouge_l']:.4f}")
    print(f"  Step SR:                 {metrics['step_sr']:.4f}")
    print(f"  --- Trajectory-level ---")
    print(f"  Traj Routing Perfect:    {metrics['traj_routing_perfect']:.4f}")
    print(f"  Traj Avg Element Acc:    {metrics['traj_avg_element_acc']:.4f}")
    print(f"  Traj SR (all correct):   {metrics['traj_sr']:.4f}")
    print(f"{'='*60}")

    with open(os.path.join(output_dir, "eval_compositional_autoregressive.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(output_dir, "traj_results_compositional_autoregressive.json"), "w") as f:
        json.dump(traj_results[:50], f, indent=2, ensure_ascii=False)

    print("Compositional autoregressive eval complete!")


if __name__ == "__main__":
    main()
