#!/usr/bin/env python3
"""
RecoverAgent M3: Evaluate full system (triage + repair) on RepairBench.

Pipeline:
  1. Triage: classify each state as nominal / repairable / irrecoverable
  2. Repairable → run repair policy, compute Recovery@K
  3. Nominal → use base_continuation_success_rate as proxy for success
  4. Irrecoverable → abstain (system-level: counted as failure)

Usage:
    python run_m3_eval_full_system.py \
        --repair_checkpoint ./outputs/m2_repair_sft/best_checkpoint \
        --triage_checkpoint ./outputs/m3_triage/best_checkpoint \
        --test_data ./data/repairbench/repairbench_test_with_demos.jsonl \
        --output_dir ./outputs/m3_full_system \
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
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m3_full_system")

LABEL_NAMES = ["nominal", "repairable", "irrecoverable"]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_triage_model(model_path: str, checkpoint_dir: str):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    logger.info("Loading triage model...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    model = PeftModel.from_pretrained(base, checkpoint_dir)

    hidden_size = getattr(model.config, "hidden_size", None) or model.config.text_config.hidden_size
    classifier = nn.Linear(hidden_size, 3).to(torch.bfloat16)
    clf_path = Path(checkpoint_dir) / "classifier.pt"
    classifier.load_state_dict(torch.load(clf_path, map_location="cpu"))
    classifier = classifier.cuda()
    model.eval()
    classifier.eval()
    return model, classifier, processor


def load_repair_model(model_path: str, checkpoint_dir: str):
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


def build_triage_prompt(state: dict) -> str:
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-3:]
    action_text = "\n".join(
        f"  Step {a.get('step','?')}: {a.get('type','?')} on {a.get('target','?')}"
        for a in recent
    )
    return (
        f"Task: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Current state: [screenshot]\n"
        f"Classify this state as: nominal, repairable, or irrecoverable."
    )


def build_repair_prompt(state: dict) -> str:
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-5:]
    action_text = "\n".join(
        f"  Step {a.get('step','?')}: {a.get('type','?')} {a.get('target','')}"
        for a in recent
    )
    mistake = state.get("mistake_action", {})
    mistake_text = f"{mistake.get('type','?')} on {mistake.get('target','?')}"
    return (
        f"[SYSTEM] You are a GUI repair agent. The previous agent made a mistake. "
        f"Your job is to recover and continue the task using forward actions only.\n\n"
        f"Task goal: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Last action (mistake): {mistake_text}\n"
        f"Current state: [screenshot]\n\n"
        f"Plan your recovery actions:\n"
    )


def compute_action_match(generated: list, oracle: list) -> float:
    if not oracle:
        return 0.0
    oracle_types = [str(a.get("type", "")).lower() for a in oracle]
    gen_types = [str(a.get("type", "")).lower() for a in generated[: len(oracle)]]
    matches = sum(g == o for g, o in zip(gen_types, oracle_types))
    return matches / len(oracle_types) if oracle_types else 0.0


def parse_recovery_actions(text: str) -> list:
    actions = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line or line.startswith("["):
            continue
        action_type = "CLICK"
        target = line
        for kw in ["click", "type", "scroll", "navigate", "clear"]:
            if kw in line.lower():
                action_type = kw.upper()
                break
        actions.append({"type": action_type, "target": target})
    return actions


def evaluate_recovery(state: dict, generated_actions: list, budget: int) -> dict:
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
        efficiency = min(1.0, oracle_min / max(min(len(generated_actions), budget), 1))
        progress = 0.5 + 0.3 * efficiency + 0.2 * best_match
    else:
        progress = 0.3 * best_match
    return {"success": success, "progress_retained": progress, "match_score": best_match}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair_checkpoint", required=True)
    parser.add_argument("--triage_checkpoint", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--output_dir", default="./outputs/m3_full_system")
    parser.add_argument("--model_path",
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--budgets", default="5,8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    budgets = [int(k) for k in args.budgets.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load test data
    states = []
    with open(args.test_data) as f:
        for line in f:
            states.append(json.loads(line))
    logger.info(f"Loaded {len(states)} test states")

    # Load triage model
    t_model, t_clf, t_proc = load_triage_model(args.model_path, args.triage_checkpoint)
    t_tok = t_proc.tokenizer

    # Phase 1: Triage all states
    triage_results = {}
    for state in states:
        prompt = build_triage_prompt(state)
        enc = t_tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(t_model.device)
        with torch.no_grad():
            out = t_model(**enc, output_hidden_states=True)
            last_h = out.hidden_states[-1][:, -1, :].float()
            logits = t_clf(last_h.to(torch.bfloat16))
            pred = logits.argmax(dim=-1).item()
        triage_results[state["state_id"]] = LABEL_NAMES[pred]

    triage_counts = {k: sum(1 for v in triage_results.values() if v == k) for k in LABEL_NAMES}
    logger.info(f"Triage: {triage_counts}")

    # Evaluate triage accuracy (test set is all repairable)
    triage_correct = sum(1 for v in triage_results.values() if v == "repairable")
    triage_acc = triage_correct / len(states)
    logger.info(f"Triage repairable recall: {triage_correct}/{len(states)} = {triage_acc:.3f}")

    # Unload triage model
    del t_model, t_clf
    torch.cuda.empty_cache()

    # Load repair model
    r_model, r_proc = load_repair_model(args.model_path, args.repair_checkpoint)
    r_tok = r_proc.tokenizer

    # Phase 2: For each state, route to repair or fallback
    all_results = []
    for idx, state in enumerate(states):
        state_id = state["state_id"]
        triage_label = triage_results[state_id]

        if triage_label == "irrecoverable":
            # Abstain: full failure
            for budget in budgets:
                all_results.append({
                    "state_id": state_id, "budget": budget,
                    "triage": triage_label, "success": False,
                    "progress_retained": 0.0, "match_score": 0.0,
                    "routed_to": "abstain",
                })
        elif triage_label == "nominal":
            # Base continuation: use proxy from data
            proxy_success_rate = state.get("base_continuation_success_rate", 0.5)
            success = proxy_success_rate > 0.5
            for budget in budgets:
                all_results.append({
                    "state_id": state_id, "budget": budget,
                    "triage": triage_label, "success": success,
                    "progress_retained": proxy_success_rate,
                    "match_score": 0.0, "routed_to": "base_continuation",
                })
        else:
            # Repairable: run repair policy
            prompt = build_repair_prompt(state)
            enc = r_tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            enc = {k: v.to(r_model.device) for k, v in enc.items()}
            with torch.no_grad():
                out = r_model.generate(
                    **enc, max_new_tokens=256, temperature=0.3,
                    do_sample=True, top_p=0.9,
                    pad_token_id=r_tok.pad_token_id or r_tok.eos_token_id,
                )
            gen_ids = out[0][enc["input_ids"].shape[1]:]
            gen_text = r_tok.decode(gen_ids, skip_special_tokens=True)
            gen_actions = parse_recovery_actions(gen_text)

            for budget in budgets:
                result = evaluate_recovery(state, gen_actions, budget)
                result.update({
                    "state_id": state_id, "budget": budget,
                    "triage": triage_label, "routed_to": "repair_sft",
                })
                all_results.append(result)

        if (idx + 1) % 10 == 0 or idx == len(states) - 1:
            logger.info(f"Processed {idx+1}/{len(states)}")

    # Compute summary metrics
    summary = {}
    for budget in budgets:
        br = [r for r in all_results if r["budget"] == budget]
        recovery = sum(1 for r in br if r["success"]) / len(br)
        progress = sum(r["progress_retained"] for r in br) / len(br)
        summary[f"Recovery@{budget}"] = round(recovery * 100, 1)
        summary[f"Progress@{budget}"] = round(progress, 3)

    logger.info("\n=== M3 Full System Results ===")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    # Compare with M1 baselines
    m1_path = Path("./outputs/m1_baselines/comparison.json")
    if m1_path.exists():
        with open(m1_path) as f:
            m1 = json.load(f)
        logger.info("\nComparison vs M1 baselines (from outputs/m1_baselines/comparison.json):")
        logger.info(json.dumps(m1, indent=2)[:500])

    # Gate check
    r5 = summary.get("Recovery@5", 0)
    logger.info(f"\nM3 Gate: Recovery@5 = {r5}% (target >= 35%)")
    if r5 >= 35.0:
        logger.info("M3 FULL SYSTEM GATE PASSED")
    else:
        logger.warning(f"M3 FULL SYSTEM GATE FAILED: {r5}% < 35%")

    # Save
    with open(output_dir / "full_system_results.json", "w") as f:
        json.dump({"summary": summary, "triage_counts": triage_counts,
                   "triage_recall": triage_acc, "per_state": all_results}, f, indent=2)
    logger.info(f"Results saved to {output_dir}/full_system_results.json")


if __name__ == "__main__":
    main()
