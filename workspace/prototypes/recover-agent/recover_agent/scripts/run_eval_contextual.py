#!/usr/bin/env python3
"""
Run inference with the contextually-trained SFT checkpoint, then score outputs
against the contextual oracle trajectories under the strict metric.

Usage:
    python run_eval_contextual.py \
        --checkpoint_dir ./outputs/m2_repair_sft_contextual/best_checkpoint \
        --test_data ./data/repairbench/repairbench_test_contextual.jsonl \
        --output_dir ./outputs/m2_eval_contextual \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from recover_agent.scripts.run_strict_reeval import (
    parse_actions, score_against_oracle, target_match,  # type: ignore  # noqa
)
from recover_agent.training.repair_policy import RepairSFTDataset  # noqa: F401

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("eval_contextual")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(model_path: str, checkpoint_dir: str):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    log.info(f"Loading base model from {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto"
    )
    proc = AutoProcessor.from_pretrained(model_path)
    log.info(f"Loading LoRA checkpoint from {checkpoint_dir}")
    model = PeftModel.from_pretrained(model, checkpoint_dir)
    model.eval()
    return model, proc


def build_prompt(state: dict) -> str:
    goal = state.get("task_goal", "")
    recent = state.get("action_history", [])[-5:]
    action_text = "\n".join(
        f"  Step {a.get('step', '?')}: {a.get('type', '?')} {a.get('target', '')}"
        for a in recent
    )
    mistake = state.get("mistake_action", {})
    mistake_text = f"{mistake.get('type', '?')} on {mistake.get('target', '?')}"
    return (
        "[SYSTEM] You are a GUI repair agent. The previous agent made a mistake. "
        "Your job is to recover and continue the task using forward actions only.\n\n"
        f"Task goal: {goal}\n"
        f"Recent actions:\n{action_text}\n"
        f"Last action (mistake): {mistake_text}\n"
        "Current state: [screenshot]\n\n"
        "Plan your recovery actions:\n"
    )


def build_oracle(state: dict):
    trajs = [t for t in state.get("oracle_recovery_trajectories", []) if t.get("success", False)]
    if not trajs:
        return []
    trajs = sorted(trajs, key=lambda t: len(t.get("steps", [])))
    return [s.get("action", {}) for s in trajs[0].get("steps", [])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--test_data", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--budgets", default="5,8")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]

    states = []
    with open(args.test_data) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") == "repairable":
                states.append(d)
    log.info(f"Loaded {len(states)} repairable test states from {args.test_data}")

    model, proc = load_model(args.model_path, args.checkpoint_dir)
    tok = proc.tokenizer

    details = []
    summary = {b: {"success_strict": [], "first_match": [], "key2_match": [],
                   "target_overlap": [], "seq_match": []} for b in budgets}

    for idx, state in enumerate(states):
        prompt = build_prompt(state)
        oracle = build_oracle(state)
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=2048)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=256, temperature=0.3, do_sample=True,
                top_p=0.9, pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:]
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        actions = parse_actions(gen_text)
        for b in budgets:
            scores = score_against_oracle(actions, oracle, b)
            scores.update(state_id=state["state_id"], budget=b,
                          generated_text=gen_text[:500],
                          mistake_type=state.get("mistake_type", "unknown"),
                          oracle_targets=[a.get("target", "") for a in oracle[:b]],
                          gen_targets=[a.get("target", "") for a in actions[:b]])
            details.append(scores)
            for k in summary[b]:
                summary[b][k].append(scores[k])
        if (idx + 1) % 10 == 0 or idx == len(states) - 1:
            log.info(f"  evaluated {idx+1}/{len(states)}")

    final = {}
    for b in budgets:
        n = len(summary[b]["success_strict"])
        for k, vs in summary[b].items():
            final[f"{k}@{b}"] = round(sum(vs) / n, 3)
        final[f"n@{b}"] = n

    with open(out_dir / "eval_results.json", "w") as f:
        json.dump({"summary": final, "test_data": args.test_data,
                   "checkpoint_dir": args.checkpoint_dir, "budgets": budgets,
                   "num_states": len(states)}, f, indent=2)
    with open(out_dir / "eval_details.jsonl", "w") as f:
        for r in details:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n## Contextual SFT Evaluation\n")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
