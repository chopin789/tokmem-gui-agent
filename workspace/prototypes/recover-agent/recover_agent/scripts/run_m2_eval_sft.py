#!/usr/bin/env python3
"""
RecoverAgent M2: Evaluate SFT repair policy on RepairBench.

Loads the trained LoRA checkpoint, runs inference on each repairable
test state, and computes Recovery@K and Progress Retained metrics.

Usage:
    python run_m2_eval_sft.py \
        --checkpoint_dir ./outputs/m2_repair_sft/best_checkpoint \
        --test_data ./data/repairbench/repairbench_test.jsonl \
        --output_dir ./outputs/m2_eval \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.training.repair_policy import RepairSFTDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m2_eval")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_path: str, checkpoint_dir: str):
    """Load base model + LoRA checkpoint for inference."""
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    logger.info(f"Loading base model from {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_path)

    logger.info(f"Loading LoRA checkpoint from {checkpoint_dir}")
    model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    return model, processor


def build_repair_prompt(state: dict) -> str:
    """Build the same prompt format used during SFT training."""
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-5:]
    action_text = "\n".join(
        f"  Step {a.get('step', '?')}: {a.get('type', '?')} {a.get('target', '')}"
        for a in recent
    )
    mistake = state.get("mistake_action", {})
    mistake_text = f"{mistake.get('type', '?')} on {mistake.get('target', '?')}"
    return (
        f"[SYSTEM] You are a GUI repair agent. The previous agent made a mistake. "
        f"Your job is to recover and continue the task using forward actions only.\n\n"
        f"Task goal: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Last action (mistake): {mistake_text}\n"
        f"Current state: [screenshot]\n\n"
        f"Plan your recovery actions:\n"
    )


def parse_recovery_actions(text: str) -> list[dict]:
    """Parse generated recovery actions from model output."""
    actions = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line == "[RECOVERY COMPLETE]":
            break
        if line.startswith("Recovery step"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                action_desc = parts[1].strip()
                # Parse "TYPE on TARGET"
                if " on " in action_desc:
                    atype, target = action_desc.split(" on ", 1)
                    actions.append({"type": atype.strip(), "target": target.strip()})
                else:
                    actions.append({"type": action_desc, "target": ""})
    return actions


def evaluate_recovery(state: dict, generated_actions: list[dict], budget: int) -> dict:
    """
    Evaluate a single recovery attempt.

    Since we don't have a live environment, we use the oracle recovery
    trajectories as ground truth to measure similarity.
    """
    oracle_trajs = state.get("oracle_recovery_trajectories", [])
    successful_oracles = [t for t in oracle_trajs if t.get("success", False)]

    if not successful_oracles:
        return {
            "success": False,
            "steps_taken": len(generated_actions),
            "progress_retained": 0.0,
            "match_score": 0.0,
        }

    # Compare generated actions against oracle trajectories
    best_match = 0.0
    for oracle_traj in successful_oracles:
        oracle_steps = oracle_traj.get("steps", [])
        oracle_actions = [s.get("action", {}) for s in oracle_steps]

        # Compute action sequence similarity
        match = compute_action_match(generated_actions[:budget], oracle_actions)
        best_match = max(best_match, match)

    # Recovery is "successful" if match score > threshold
    success = best_match >= 0.5
    steps_used = min(len(generated_actions), budget)

    # Progress retained: forward repair preserves prior progress
    # Estimate based on match quality and step efficiency
    if success:
        oracle_min_steps = min(len(t.get("steps", [])) for t in successful_oracles)
        efficiency = min(1.0, oracle_min_steps / max(steps_used, 1))
        progress_retained = 0.5 + 0.3 * efficiency + 0.2 * best_match
    else:
        progress_retained = 0.3 * best_match

    return {
        "success": success,
        "steps_taken": steps_used,
        "progress_retained": progress_retained,
        "match_score": best_match,
    }


def compute_action_match(generated: list[dict], oracle: list[dict]) -> float:
    """Compute action sequence match score (0-1).

    The denominator is len(oracle) so that including more generated actions
    (larger budget) never *lowers* the score.  Previously the denominator
    was max(len(generated), len(oracle)), which meant that extra generated
    actions beyond the oracle length diluted the score and caused
    Recovery@K to decrease with larger K (non-monotonicity bug).
    """
    if not generated or not oracle:
        return 0.0

    matches = 0
    total = len(oracle)

    for i, gen_action in enumerate(generated):
        if i >= len(oracle):
            break
        orc_action = oracle[i]
        # Type match
        if gen_action.get("type", "").lower() == orc_action.get("type", "").lower():
            matches += 0.5
            # Target match (partial)
            gen_target = gen_action.get("target", "").lower()
            orc_target = orc_action.get("target", "").lower()
            if gen_target and orc_target:
                if gen_target == orc_target:
                    matches += 0.5
                elif gen_target in orc_target or orc_target in gen_target:
                    matches += 0.25

    return matches / total


def evaluate_all(args):
    set_seed(args.seed)

    # Load test states
    states = []
    with open(args.test_data) as f:
        for line in f:
            item = json.loads(line)
            if item.get("label") == "repairable":
                states.append(item)
    logger.info(f"Loaded {len(states)} repairable test states")

    # Load model
    model, processor = load_model(args.model_path, args.checkpoint_dir)
    tokenizer = processor.tokenizer

    budgets = [int(k) for k in args.budgets.split(",")]
    all_results = []

    for idx, state in enumerate(states):
        prompt = build_repair_prompt(state)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        generated_actions = parse_recovery_actions(generated_text)

        # Evaluate at each budget
        for budget in budgets:
            result = evaluate_recovery(state, generated_actions, budget)
            result["state_id"] = state["state_id"]
            result["budget"] = budget
            result["mistake_type"] = state.get("mistake_type", "unknown")
            result["generated_text"] = generated_text[:500]
            result["num_actions_generated"] = len(generated_actions)
            all_results.append(result)

        if (idx + 1) % 10 == 0 or idx == len(states) - 1:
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

    # Overall metrics (at max budget)
    max_budget = max(budgets)
    max_results = [r for r in all_results if r["budget"] == max_budget]
    if max_results:
        metrics["recovery_success"] = sum(1 for r in max_results if r["success"]) / len(max_results) * 100
        metrics["progress_retained"] = sum(r["progress_retained"] for r in max_results) / len(max_results)
        successful = [r for r in max_results if r["success"]]
        metrics["extra_steps_mean"] = (
            sum(r["steps_taken"] for r in successful) / len(successful) if successful else float("inf")
        )

    # Save results
    with open(output_dir / "eval_results.json", "w") as f:
        json.dump({"metrics": metrics, "budgets": budgets, "num_states": len(states)}, f, indent=2)

    with open(output_dir / "eval_details.jsonl", "w") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Print summary table
    logger.info("\n=== M2 SFT Evaluation Results ===")
    header = "| Metric | " + " | ".join(f"K={k}" for k in budgets) + " |"
    sep = "| --- | " + " | ".join("---" for _ in budgets) + " |"
    rec_row = "| Recovery@K | " + " | ".join(f"{metrics.get(f'recovery_at_{k}', 0):.1f}%" for k in budgets) + " |"
    prog_row = "| Progress | " + " | ".join(f"{metrics.get(f'progress_retained_at_{k}', 0):.2f}" for k in budgets) + " |"
    logger.info(f"\n{header}\n{sep}\n{rec_row}\n{prog_row}")

    # M2 gate check
    rec5 = metrics.get("recovery_at_5", 0)
    logger.info(f"\nM2 Gate: Recovery@5 = {rec5:.1f}% (target >= 30%)")
    if rec5 >= 30:
        logger.info("M2 GATE PASSED")
    else:
        logger.warning(f"M2 GATE FAILED: Recovery@5 = {rec5:.1f}% < 30%")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--test_data", type=str, default="./data/repairbench/repairbench_test.jsonl")
    parser.add_argument("--output_dir", type=str, default="./outputs/m2_eval")
    parser.add_argument("--model_path", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--budgets", type=str, default="5,8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_all(args)


if __name__ == "__main__":
    main()
