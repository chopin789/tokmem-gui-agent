#!/usr/bin/env python3
"""
R009: Oracle-trigger upper bound evaluation.

Uses GROUND TRUTH labels to route each state:
  - nominal     → base_continuation proxy (base_continuation_success_rate)
  - repairable  → repair_sft policy
  - irrecoverable → abstain (failure)

This represents the ceiling if triage were perfect.
Compare to R007 (imperfect triage) to measure the triage gap.

Usage:
    python run_m4_eval_oracle_trigger.py \
        --repair_checkpoint ./outputs/m2_repair_sft/best_checkpoint \
        --test_data ./data/mined_states/mind2web_test_with_demos.jsonl \
        --output_dir ./outputs/m4_oracle_trigger \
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m4_oracle_trigger")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_repair_model(model_path, checkpoint_dir):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    logger.info("Loading repair model...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model = PeftModel.from_pretrained(base, checkpoint_dir)
    model.eval()
    return model, processor


def build_repair_prompt(state):
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-5:]
    action_text = "\n".join(
        f"  Step {a.get('step','?')}: {a.get('type','?')} {a.get('target','')}"
        for a in recent
    )
    mistake = state.get("mistake_action", {})
    return (
        f"[SYSTEM] You are a GUI repair agent. The previous agent made a mistake. "
        f"Your job is to recover and continue the task using forward actions only.\n\n"
        f"Task goal: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Last action (mistake): {mistake.get('type','?')} on {mistake.get('target','?')}\n"
        f"Current state: [screenshot]\n\n"
        f"Plan your recovery actions:\n"
    )


def parse_recovery_actions(text):
    actions = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("["):
            continue
        action_type = "CLICK"
        for kw in ["click", "type", "scroll", "navigate", "clear"]:
            if kw in line.lower():
                action_type = kw.upper()
                break
        actions.append({"type": action_type, "target": line})
    return actions


def compute_action_match(generated, oracle):
    if not oracle:
        return 0.0
    oracle_types = [str(a.get("type", "")).lower() for a in oracle]
    gen_types = [str(a.get("type", "")).lower() for a in generated[:len(oracle)]]
    matches = sum(g == o for g, o in zip(gen_types, oracle_types))
    return matches / len(oracle_types)


def evaluate_recovery(state, generated_actions, budget):
    oracle_trajs = [t for t in state.get("oracle_recovery_trajectories", []) if t.get("success", False)]
    if not oracle_trajs:
        return {"success": False, "progress_retained": 0.0, "match_score": 0.0}
    best_match = max(
        compute_action_match(generated_actions[:budget], [s.get("action", {}) for s in t.get("steps", [])])
        for t in oracle_trajs
    )
    success = best_match >= 0.5
    if success:
        oracle_min = min(len(t.get("steps", [])) for t in oracle_trajs)
        eff = min(1.0, oracle_min / max(min(len(generated_actions), budget), 1))
        progress = 0.5 + 0.3 * eff + 0.2 * best_match
    else:
        progress = 0.3 * best_match
    return {"success": success, "progress_retained": progress, "match_score": best_match}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair_checkpoint", default="./outputs/m2_repair_sft/best_checkpoint")
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--output_dir", default="./outputs/m4_oracle_trigger")
    parser.add_argument("--model_path",
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--budgets", default="5,8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    budgets = [int(k) for k in args.budgets.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    states = []
    with open(args.test_data) as f:
        for line in f:
            states.append(json.loads(line))
    logger.info(f"Loaded {len(states)} states")

    from collections import Counter
    label_dist = Counter(s.get("label") for s in states)
    logger.info(f"Label distribution: {dict(label_dist)}")

    # Load repair model
    model, processor = load_repair_model(args.model_path, args.repair_checkpoint)
    tokenizer = processor.tokenizer

    all_results = []
    repairable_states = [s for s in states if s.get("label") == "repairable"]

    # Run repair model on repairable states
    repair_outputs = {}
    for idx, state in enumerate(repairable_states):
        prompt = build_repair_prompt(state)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=256, temperature=0.3,
                do_sample=True, top_p=0.9,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        repair_outputs[state["state_id"]] = parse_recovery_actions(gen_text)
        if (idx + 1) % 10 == 0:
            logger.info(f"Repaired {idx+1}/{len(repairable_states)} states")

    # Route all states using GROUND TRUTH labels (oracle trigger)
    for state in states:
        label = state.get("label", "irrecoverable")
        state_id = state["state_id"]

        if label == "irrecoverable":
            for budget in budgets:
                all_results.append({
                    "state_id": state_id, "budget": budget, "gt_label": label,
                    "success": False, "progress_retained": 0.0,
                    "match_score": 0.0, "routed_to": "abstain",
                })
        elif label == "nominal":
            proxy = state.get("base_continuation_success_rate", 0.5)
            success = proxy > 0.5
            for budget in budgets:
                all_results.append({
                    "state_id": state_id, "budget": budget, "gt_label": label,
                    "success": success, "progress_retained": proxy,
                    "match_score": 0.0, "routed_to": "base_continuation",
                })
        else:  # repairable
            gen_actions = repair_outputs.get(state_id, [])
            for budget in budgets:
                result = evaluate_recovery(state, gen_actions, budget)
                result.update({"state_id": state_id, "budget": budget,
                               "gt_label": label, "routed_to": "repair_sft"})
                all_results.append(result)

    # Summary
    summary = {}
    for budget in budgets:
        br = [r for r in all_results if r["budget"] == budget]
        recovery = sum(1 for r in br if r["success"]) / len(br)
        progress = sum(r["progress_retained"] for r in br) / len(br)
        summary[f"Recovery@{budget}"] = round(recovery * 100, 1)
        summary[f"Progress@{budget}"] = round(progress, 3)

    logger.info("\n=== R009 Oracle Trigger Results (Upper Bound) ===")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    # By label breakdown
    for label in ["nominal", "repairable", "irrecoverable"]:
        subset = [r for r in all_results if r["gt_label"] == label and r["budget"] == 5]
        if subset:
            rec = sum(1 for r in subset if r["success"]) / len(subset)
            logger.info(f"  {label}: n={len(subset)}, Recovery@5={rec:.1%}")

    with open(output_dir / "oracle_trigger_results.json", "w") as f:
        json.dump({"summary": summary, "label_dist": dict(label_dist),
                   "per_state": all_results}, f, indent=2)
    logger.info(f"Results saved to {output_dir}/oracle_trigger_results.json")


if __name__ == "__main__":
    main()
