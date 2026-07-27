#!/usr/bin/env python3
"""
RecoverAgent M4: Replanning Baseline.

Tests whether the BASE Qwen2.5-VL-7B model (no LoRA, no fine-tuning) can
recover from mistakes when explicitly prompted about the error. This is a
stronger baseline than equal_data_sft at 0% — it isolates whether
*prompting alone* is sufficient vs. requiring fine-tuned recovery behaviour.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python recover_agent/scripts/run_m4_replanning_baseline.py \
        --test_data ./data/repairbench/repairbench_test_with_demos.jsonl \
        --output_dir ./outputs/m4_replanning \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --seed 42
"""

import argparse
import json
import logging
import random
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Reuse evaluation helpers from M2
from recover_agent.scripts.run_m2_eval_sft import (
    parse_recovery_actions,
    evaluate_recovery,
    compute_action_match,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m4_replanning")

# GUI action keywords the model might mention in free-form text
_ACTION_KEYWORDS = [
    "click", "tap", "type", "enter", "scroll", "swipe", "press",
    "navigate", "select", "input", "open", "close", "back", "submit",
    "search", "long_press", "long press", "drag",
]
_ACTION_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:\d+[\.\)]\s*\*{0,2})?"  # optional numbered list prefix
    r"(?:(" + "|".join(_ACTION_KEYWORDS) + r")\b)"  # action verb
    r"[:\s]*(.{3,80}?)(?:\n|$)",  # target description
    re.IGNORECASE,
)


def parse_recovery_actions_lenient(text: str) -> list[dict]:
    """
    Lenient parser: try the strict format first, then fall back to
    extracting action verbs from free-form text. Gives the base model
    the best possible chance.
    """
    # Try strict parser first
    actions = parse_recovery_actions(text)
    if actions:
        return actions

    # Fallback: extract action-like phrases from free-form text
    actions = []
    for m in _ACTION_PATTERN.finditer(text):
        verb = m.group(1).strip().upper()
        target = m.group(2).strip().rstrip(".*,;:")
        # Normalize common verbs to evaluation action types
        if verb in ("TAP", "PRESS", "SELECT", "OPEN"):
            verb = "CLICK"
        elif verb in ("ENTER", "INPUT", "SEARCH"):
            verb = "TYPE"
        elif verb in ("NAVIGATE", "BACK"):
            verb = "CLICK"
        elif verb in ("SWIPE",):
            verb = "SCROLL"
        actions.append({"type": verb, "target": target})
        if len(actions) >= 10:
            break

    return actions


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_base_model(model_path: str):
    """Load base Qwen2.5-VL-7B — NO LoRA, NO fine-tuning."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

    logger.info(f"Loading BASE model from {model_path} (no LoRA)")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    return model, processor


def build_replanning_prompt(state: dict) -> str:
    """
    Build a replanning prompt that explicitly informs the base model
    about the mistake and asks it to plan recovery actions.

    This is deliberately more informative than the SFT training prompt
    to give the base model its best chance — making the baseline as
    strong as possible.
    """
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-5:]
    action_text = "\n".join(
        f"  Step {a.get('step', '?')}: {a.get('type', '?')} {a.get('target', '')}"
        for a in recent
    )
    mistake = state.get("mistake_action", {})
    mistake_text = f"{mistake.get('type', '?')} on {mistake.get('target', '?')}"

    return (
        f"[SYSTEM] The previous agent made a mistake. "
        f"Analyze the error and plan recovery actions.\n\n"
        f"Task: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Mistake: {mistake_text}\n"
        f"Plan your recovery step by step:\n"
    )


def run_replanning(args):
    set_seed(args.seed)

    # Load test states (repairable only)
    states = []
    with open(args.test_data) as f:
        for line in f:
            item = json.loads(line)
            if item.get("label") == "repairable":
                states.append(item)
    logger.info(f"Loaded {len(states)} repairable test states")

    if not states:
        logger.error("No repairable states found. Exiting.")
        return {}

    # Load base model (NO LoRA)
    model, processor = load_base_model(args.model_path)
    tokenizer = processor.tokenizer

    budgets = [int(k) for k in args.budgets.split(",")]
    all_results = []

    for idx, state in enumerate(states):
        prompt = build_replanning_prompt(state)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        generated_actions = parse_recovery_actions_lenient(generated_text)

        # Evaluate at each budget
        for budget in budgets:
            result = evaluate_recovery(state, generated_actions, budget)
            result["state_id"] = state["state_id"]
            result["budget"] = budget
            result["mistake_type"] = state.get("mistake_type", "unknown")
            result["generated_text"] = generated_text[:500]
            result["num_actions_generated"] = len(generated_actions)
            all_results.append(result)

        if (idx + 1) % 5 == 0 or idx == len(states) - 1:
            logger.info(f"Evaluated {idx+1}/{len(states)} states")

    # Compute aggregate metrics
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    for budget in budgets:
        budget_results = [r for r in all_results if r["budget"] == budget]
        n = len(budget_results)
        if n == 0:
            continue
        successes = sum(1 for r in budget_results if r["success"])
        metrics[f"recovery_at_{budget}"] = successes / n * 100
        metrics[f"progress_retained_at_{budget}"] = (
            sum(r["progress_retained"] for r in budget_results) / n
        )

    # Overall metrics at max budget
    max_budget = max(budgets)
    max_results = [r for r in all_results if r["budget"] == max_budget]
    if max_results:
        metrics["recovery_success"] = (
            sum(1 for r in max_results if r["success"]) / len(max_results) * 100
        )
        metrics["progress_retained"] = (
            sum(r["progress_retained"] for r in max_results) / len(max_results)
        )
        successful = [r for r in max_results if r["success"]]
        metrics["extra_steps_mean"] = (
            sum(r["steps_taken"] for r in successful) / len(successful)
            if successful
            else float("inf")
        )

    # Save results
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump(
            {
                "method": "replanning_baseline",
                "description": "Base Qwen2.5-VL-7B with explicit mistake prompt, NO LoRA",
                "metrics": metrics,
                "budgets": budgets,
                "num_states": len(states),
            },
            f,
            indent=2,
        )

    with open(output_dir / "eval_details.jsonl", "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Print summary table
    logger.info("\n=== M4 Replanning Baseline Results ===")
    logger.info(f"Model: BASE Qwen2.5-VL-7B (no LoRA, no fine-tuning)")
    logger.info(f"States evaluated: {len(states)}")
    header = "| Metric | " + " | ".join(f"K={k}" for k in budgets) + " |"
    sep = "| --- | " + " | ".join("---" for _ in budgets) + " |"
    rec_row = (
        "| Recovery@K | "
        + " | ".join(f"{metrics.get(f'recovery_at_{k}', 0):.1f}%" for k in budgets)
        + " |"
    )
    prog_row = (
        "| Progress | "
        + " | ".join(
            f"{metrics.get(f'progress_retained_at_{k}', 0):.2f}" for k in budgets
        )
        + " |"
    )
    logger.info(f"\n{header}\n{sep}\n{rec_row}\n{prog_row}")

    # Interpretation for paper
    rec5 = metrics.get("recovery_at_5", 0)
    rec8 = metrics.get("recovery_at_8", 0)
    logger.info(f"\nReplanning baseline: Recovery@5={rec5:.1f}%, Recovery@8={rec8:.1f}%")
    logger.info(
        "This tests whether explicit mistake prompting of the base model "
        "(without fine-tuning) is sufficient for recovery."
    )

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="M4 Replanning Baseline: base model + explicit mistake prompt"
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="./data/repairbench/repairbench_test_with_demos.jsonl",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs/m4_replanning")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b",
    )
    parser.add_argument("--budgets", type=str, default="5,8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_replanning(args)


if __name__ == "__main__":
    main()
