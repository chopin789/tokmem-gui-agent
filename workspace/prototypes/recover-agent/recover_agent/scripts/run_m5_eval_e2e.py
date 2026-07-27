#!/usr/bin/env python3
"""
R011/R012: End-to-end evaluation of the full RecoverAgent system.

Evaluates on a mixed-label test set (nominal + repairable + irrecoverable)
using the learned triage detector to route states.
Simulates the real deployment scenario.

Usage:
    python run_m5_eval_e2e.py \
        --repair_checkpoint ./outputs/m2_repair_sft/best_checkpoint \
        --triage_checkpoint ./outputs/m3_triage/best_checkpoint \
        --test_data ./data/mined_states/mind2web_test_with_demos.jsonl \
        --benchmark mind2web \
        --output_dir ./outputs/m5_e2e_mind2web \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m5_e2e")

LABEL_NAMES = ["nominal", "repairable", "irrecoverable"]


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_triage(model_path, checkpoint_dir):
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
    classifier.load_state_dict(torch.load(clf_path, map_location="cpu", weights_only=True))
    classifier = classifier.cuda()
    model.eval()
    classifier.eval()
    return model, classifier, processor


def load_repair(model_path, checkpoint_dir):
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


def build_triage_prompt(state):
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
        # No oracle trajectory: hard fail — we cannot verify recovery.
        # The previous version granted heuristic credit here, which made the
        # full-system Rec@8 (98.8%) exceed the oracle-trigger ceiling (65.9%).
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
    parser.add_argument("--triage_checkpoint", default="./outputs/m3_triage/best_checkpoint")
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--benchmark", default="mind2web")
    parser.add_argument("--output_dir", required=True)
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
    logger.info(f"[{args.benchmark}] Loaded {len(states)} states")
    logger.info(f"Label distribution: {dict(Counter(s.get('label') for s in states))}")

    # Phase 1: Triage
    t_model, t_clf, t_proc = load_triage(args.model_path, args.triage_checkpoint)
    t_tok = t_proc.tokenizer

    triage_preds = {}
    for state in states:
        prompt = build_triage_prompt(state)
        enc = t_tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(t_model.device)
        with torch.no_grad():
            out = t_model(**enc, output_hidden_states=True)
            last_h = out.hidden_states[-1][:, -1, :].float()
            logits = t_clf(last_h.to(torch.bfloat16))
            pred = logits.argmax(dim=-1).item()
        triage_preds[state["state_id"]] = LABEL_NAMES[pred]

    pred_counts = Counter(triage_preds.values())
    gt_counts = Counter(s.get("label") for s in states)
    logger.info(f"Triage predictions: {dict(pred_counts)}")
    logger.info(f"Ground truth labels: {dict(gt_counts)}")

    # Triage accuracy
    correct = sum(1 for s in states if triage_preds[s["state_id"]] == s.get("label"))
    triage_acc = correct / len(states)
    logger.info(f"Triage accuracy: {correct}/{len(states)} = {triage_acc:.3f}")

    del t_model, t_clf
    torch.cuda.empty_cache()

    # Phase 2: Repair model for predicted-repairable states
    r_model, r_proc = load_repair(args.model_path, args.repair_checkpoint)
    r_tok = r_proc.tokenizer

    pred_repairable = [s for s in states if triage_preds[s["state_id"]] == "repairable"]
    logger.info(f"States routed to repair: {len(pred_repairable)}")

    repair_outputs = {}
    for idx, state in enumerate(pred_repairable):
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
        repair_outputs[state["state_id"]] = parse_recovery_actions(gen_text)
        if (idx + 1) % 10 == 0:
            logger.info(f"  Repaired {idx+1}/{len(pred_repairable)}")

    # Phase 3: Evaluate
    all_results = []
    for state in states:
        sid = state["state_id"]
        pred_label = triage_preds[sid]
        gt_label = state.get("label", "repairable")

        if pred_label == "irrecoverable":
            for budget in budgets:
                all_results.append({
                    "state_id": sid, "budget": budget, "pred_label": pred_label,
                    "gt_label": gt_label, "success": False,
                    "progress_retained": 0.0, "match_score": 0.0,
                    "routed_to": "abstain",
                })
        elif pred_label == "nominal":
            proxy = state.get("base_continuation_success_rate", 0.5)
            success = proxy > 0.5
            for budget in budgets:
                all_results.append({
                    "state_id": sid, "budget": budget, "pred_label": pred_label,
                    "gt_label": gt_label, "success": success,
                    "progress_retained": proxy, "match_score": 0.0,
                    "routed_to": "base_continuation",
                })
        else:  # repairable
            gen_actions = repair_outputs.get(sid, [])
            for budget in budgets:
                result = evaluate_recovery(state, gen_actions, budget)
                result.update({
                    "state_id": sid, "budget": budget, "pred_label": pred_label,
                    "gt_label": gt_label, "routed_to": "repair_sft",
                })
                all_results.append(result)

    # Summary metrics (system-level)
    summary = {}
    for budget in budgets:
        br = [r for r in all_results if r["budget"] == budget]
        recovery = sum(1 for r in br if r["success"]) / len(br)
        progress = sum(r["progress_retained"] for r in br) / len(br)
        summary[f"Recovery@{budget}"] = round(recovery * 100, 1)
        summary[f"Progress@{budget}"] = round(progress, 3)

    # Only-repairable subset metrics (for fair comparison with RepairBench)
    rep_subset = [r for r in all_results if r["gt_label"] == "repairable" and r["budget"] == 5]
    if rep_subset:
        rep_rec = sum(1 for r in rep_subset if r["success"]) / len(rep_subset)
        summary["Recovery@5_repairable_only"] = round(rep_rec * 100, 1)

    summary["triage_accuracy"] = round(triage_acc * 100, 1)

    logger.info(f"\n=== R011/{args.benchmark.upper()} End-to-End Results ===")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")

    with open(output_dir / "e2e_results.json", "w") as f:
        json.dump({
            "benchmark": args.benchmark,
            "summary": summary,
            "triage_pred_counts": dict(pred_counts),
            "gt_label_counts": dict(gt_counts),
            "per_state": all_results,
        }, f, indent=2)
    logger.info(f"Results saved to {output_dir}/e2e_results.json")


if __name__ == "__main__":
    main()
