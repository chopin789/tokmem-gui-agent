"""AC evaluation for the trained CoMEM (24 episodic-token) model.

For each AC eval step (ac_high / ac_low) we retrieve top-3 trajectories from the AC
trajectory DB, compress them to 24 memory tokens, prefix-inject, and greedily generate
an action (KV-cache). Predictions are scored with the SAME logic as scripts/eval.py
(`full_matches` == the table's Step-SR; `type_matches` == Type-SR), so numbers are
directly comparable to base / bank-12 / LoRA.

Outputs predictions to experiments/comem/predictions/{split}_predictions.jsonl and a
metrics json to experiments/comem/eval/{split}_metrics.json.

Usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/comem_eval.py \
        --ckpt experiments/comem/checkpoint/final --split ac_high [--limit N]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor

import data_utils as du
from comem_encoder import CoMEMEncoder
from comem_train import CoMEMModel, build_query_inputs, build_trajectory_inputs, configure_image_budget
from retrieval import TrajectoryRetriever

AC_ACTION_TYPES = du.AC_ACTION_TYPES


# ---- scoring (verbatim from scripts/eval.py so numbers match the existing table) ----
def calculate_f1(predicted: str, ground_truth: str) -> float:
    pred_tokens = set((predicted or "").lower().split())
    gt_tokens = set((ground_truth or "").lower().split())
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = pred_tokens.intersection(gt_tokens)
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def parse_gt_action(gt_record):
    target = gt_record["conversations"][1]["value"]
    return json.loads(target.split("actions:\n", 1)[1])


def type_matches(gt_action, pred_action) -> bool:
    gt_type = gt_action.get("action_type")
    pred_type = pred_action.get("action_type")
    return gt_type == pred_type or (gt_type == "type" and pred_type == "input_text")


def full_matches(prompt, gt_action, pred_action) -> bool:
    gt_type = gt_action.get("action_type")
    pred_type = pred_action.get("action_type")
    if not type_matches(gt_action, pred_action):
        return False
    if gt_type in {"click", "long_press"}:
        try:
            pred_x, pred_y = int(pred_action["x"]), int(pred_action["y"])
            gt_x, gt_y = int(gt_action["x"]), int(gt_action["y"])
        except Exception:
            return False
        threshold = math.sqrt((1080 * 0.14) ** 2 + (2400 * 0.14) ** 2)
        return math.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2) <= threshold
    if gt_type == "type" and pred_type in {"type", "input_text"}:
        return gt_action.get("text") == pred_action.get("text") or \
            calculate_f1(str(pred_action.get("text", "")), str(gt_action.get("text", ""))) > 0.5
    if gt_type == "scroll":
        if "Scroll up" in prompt and pred_action.get("direction") == "up":
            return True
        if "Scroll down" in prompt and pred_action.get("direction") == "down":
            return True
        return pred_action == gt_action
    return pred_action == gt_action


def _instruction(sample: du.ACSample) -> str:
    m = re.search(r"High-level instruction:\s*(.*)", sample.prompt)
    if m:
        return m.group(1).split("\n")[0].strip()
    m = re.search(r"Goal:\s*(.*)", sample.prompt)
    return m.group(1).split("\n")[0].strip() if m else ""


@torch.no_grad()
def eval_split(model, processor, retriever, trajectories, split, limit, max_new_tokens, max_traj_steps):
    eval_jsonl = du.AC_HIGH_JSONL if split == "ac_high" else du.AC_LOW_JSONL
    samples = du.load_ac_samples(eval_jsonl, image_root="eval", limit=limit, require_images=False)
    gt_records = list(du.read_jsonl(du.AC_GT_JSONL))[: len(samples)]

    pred_dir = du.EXPERIMENTS_DIR / "comem" / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"{split}_predictions.jsonl"

    totals = type_match = full_match = parse_valid = used_mem = 0
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    records = []
    mem_cache = {}     # instruction -> precomputed 24-token memory (episodes share instructions)
    has_mem = {}       # instruction -> whether >=1 trajectory was retrieved

    for i, (sample, gt) in enumerate(zip(samples, gt_records)):
        if not sample.image_path.exists():
            continue
        instr = _instruction(sample)
        # memory depends only on the instruction's retrieved trajectories -> cache per instruction
        if instr not in mem_cache:
            hits = retriever.retrieve(instr, top_k=3, exclude_exact=True) if instr else []
            exp = []
            for h in hits:
                ti = build_trajectory_inputs(processor, trajectories[h["traj_id"]], du.TRAIN_IMAGE_DIR, max_traj_steps)
                if ti is not None:
                    exp.append(ti)
            mem_cache[instr] = model.build_memory(exp)
            has_mem[instr] = bool(exp)
        mem = mem_cache[instr]
        if has_mem[instr]:
            used_mem += 1

        q = build_query_inputs(processor, sample, with_target=False)
        raw = model.generate_action(processor, q, mem=mem, max_new_tokens=max_new_tokens, use_cache=True)
        pred_text, pred_action = du.normalize_pred_for_ac_eval(raw)

        gt_action = parse_gt_action(gt)
        gt_type = gt_action.get("action_type")
        totals += 1
        per_action[gt_type]["total"] += 1
        if pred_action is not None:
            parse_valid += 1
            if type_matches(gt_action, pred_action):
                type_match += 1
            if full_matches(sample.prompt, gt_action, pred_action):
                full_match += 1
                per_action[gt_type]["full"] += 1

        records.append({
            "question_id": sample.item_id, "image_id": str(sample.image),
            "pred": pred_text, "raw_pred": raw, "instruction": instr,
            "has_memory": has_mem.get(instr, False),
        })
        if (i + 1) % 50 == 0:
            print(f"  [{split}] {i+1}/{len(samples)}  "
                  f"SR={full_match/totals*100:.2f}  Type={type_match/totals*100:.2f}  "
                  f"parse={parse_valid/totals*100:.1f}  mem={used_mem}", flush=True)

    du.write_jsonl(pred_path, records)
    metrics = {
        "split": split, "n": totals,
        "step_SR": round(full_match / totals * 100, 2) if totals else 0.0,
        "type_SR": round(type_match / totals * 100, 2) if totals else 0.0,
        "parse_valid_rate": round(parse_valid / totals * 100, 2) if totals else 0.0,
        "samples_with_memory": used_mem,
        "per_action": {k: {"n": v["total"], "SR": round(v["full"] / v["total"] * 100, 2) if v["total"] else 0.0}
                       for k, v in sorted(per_action.items())},
        "predictions": str(pred_path),
    }
    eval_dir = du.EXPERIMENTS_DIR / "comem" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with open(eval_dir / f"{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(du.EXPERIMENTS_DIR / "comem" / "checkpoint" / "final"))
    ap.add_argument("--split", choices=["ac_high", "ac_low", "both"], default="both")
    ap.add_argument("--trajectory-db", type=str, default=str(du.ROOT / "data" / "trajectory_db" / "ac_traj"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--max-traj-steps", type=int, default=5)
    ap.add_argument("--num-mem-tokens", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(du.BACKBONE_PATH))
    configure_image_budget(processor)

    encoder = CoMEMEncoder(str(du.BACKBONE_PATH), num_mem_tokens=args.num_mem_tokens).to(device)
    encoder.load_trained(args.ckpt)
    encoder.eval()
    model = CoMEMModel(encoder, max_mem_tokens=args.num_mem_tokens * 3).to(device)
    model.eval()

    retriever = TrajectoryRetriever.load(args.trajectory_db)
    trajectories = json.load(open(f"{args.trajectory_db}.trajectories.json"))

    splits = ["ac_high", "ac_low"] if args.split == "both" else [args.split]
    results = {}
    for sp in splits:
        print(f"\n=== Evaluating {sp} ===")
        results[sp] = eval_split(model, processor, retriever, trajectories, sp,
                                 args.limit, args.max_new_tokens, args.max_traj_steps)

    print("\n================ CoMEM AC results ================")
    for sp, m in results.items():
        print(f"{sp}: Step-SR={m['step_SR']}  Type-SR={m['type_SR']}  "
              f"parse_valid={m['parse_valid_rate']}%  mem_cov={m['samples_with_memory']}/{m['n']}")
    print("\n-- comparison (existing) --")
    print("  base    : AC-HL 12.60 / AC-LL 32.85")
    print("  bank-12 : AC-HL 48.08 / AC-LL 74.03")
    print("  lora    : AC-HL 56.97 / AC-LL 78.20")
    print(f"  CoMEM   : AC-HL {results.get('ac_high',{}).get('step_SR','?')} / "
          f"AC-LL {results.get('ac_low',{}).get('step_SR','?')}")


if __name__ == "__main__":
    main()
