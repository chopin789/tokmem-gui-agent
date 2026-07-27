"""AC evaluation for the CoMEM + bank-12 FUSION model (Scheme A).

Same retrieval + 24 episodic-token prefix as comem_eval.py, but:
  * the processor registers the 13 bank-12 tokens and the encoder loads the trained
    procedural embeddings, so the model can emit <ACT_x>[<ROLE_y>] routing tokens;
  * generation keeps special tokens (skip_special_tokens=False) so we can score routing;
  * extra stats: family/role/pair routing accuracy and coord accuracy within type-correct.

Step-SR / Type-SR use the SAME scoring as scripts/eval.py (imported from comem_eval).

Multi-GPU: shard samples across N processes (one per GPU) with --shard i --num-shards N,
each writes partial counts; then merge with --merge.

Usage (single GPU):
    CUDA_VISIBLE_DEVICES=0 python comem_bank12_eval.py --ckpt <ckpt>/final --split both
Usage (4-GPU sharded, per split):
    for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i python comem_bank12_eval.py \
        --ckpt <ckpt>/final --split ac_high --shard $i --num-shards 4 & done; wait
    python comem_bank12_eval.py --merge --split ac_high --num-shards 4 --out-tag <tag>
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import torch

import data_utils as du
from comem_encoder import CoMEMEncoder
from comem_train import CoMEMModel, build_query_inputs, build_trajectory_inputs, configure_image_budget
from comem_eval import type_matches, full_matches, parse_gt_action, _instruction
from comem_bank12_train import build_bank12_processor, load_bank12_embeddings
from retrieval import TrajectoryRetriever
from auto_label import consecutive_scroll_lengths, next_context, route_label_for_record


def route_labels_for_records(records):
    """gold RouteLabel per record (family/role) — same logic as scripts/eval.py."""
    scroll_lengths = consecutive_scroll_lengths(records)
    labels = []
    for index, record in enumerate(records):
        action_type, same_instruction = next_context(records, index)
        labels.append(route_label_for_record(
            record, next_action_type=action_type,
            next_same_instruction=same_instruction,
            consecutive_scroll_count=scroll_lengths.get(index, 1),
        ))
    return labels


def _metrics_from_counts(c):
    t = max(1, c["totals"])
    return {
        "split": c["split"], "n": c["totals"],
        "step_SR": round(c["full_match"] / t * 100, 2),
        "type_SR": round(c["type_match"] / t * 100, 2),
        "parse_valid_rate": round(c["parse_valid"] / t * 100, 2),
        "family_routing_acc": round(c["fam_correct"] / c["fam_total"] * 100, 2) if c["fam_total"] else 0.0,
        "role_routing_acc": round(c["role_correct"] / c["role_total"] * 100, 2) if c["role_total"] else 0.0,
        "pair_routing_acc": round(c["pair_correct"] / c["pair_total"] * 100, 2) if c["pair_total"] else 0.0,
        "act_emit_rate": round(c["fam_total"] / t * 100, 2),
        "coord_acc_within_type": round(c["coord_hit"] / c["coord_type_ok"] * 100, 2) if c["coord_type_ok"] else 0.0,
        "samples_with_memory": c["used_mem"],
        "per_action": {k: {"n": v["total"], "SR": round(v["full"] / v["total"] * 100, 2) if v["total"] else 0.0}
                       for k, v in sorted(c["per_action"].items())},
    }


@torch.no_grad()
def eval_split(model, processor, retriever, trajectories, split, limit, max_new_tokens,
               max_traj_steps, out_tag="comem_bank12", shard=0, num_shards=1):
    eval_jsonl = du.AC_HIGH_JSONL if split == "ac_high" else du.AC_LOW_JSONL
    samples = du.load_ac_samples(eval_jsonl, image_root="eval", limit=limit, require_images=False)
    gt_records = list(du.read_jsonl(du.AC_GT_JSONL))[: len(samples)]
    route_records = list(du.read_jsonl(eval_jsonl))[: len(samples)]   # full-context for routing labels
    route_labels = route_labels_for_records(route_records)            # computed on FULL list

    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    pred_dir = du.EXPERIMENTS_DIR / out_tag / "predictions"
    eval_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)
    sh_suffix = f".shard{shard}of{num_shards}" if num_shards > 1 else ""
    pred_path = pred_dir / f"{split}_predictions{sh_suffix}.jsonl"

    totals = type_match = full_match = parse_valid = used_mem = 0
    fam_total = fam_correct = role_total = role_correct = pair_total = pair_correct = 0
    coord_type_ok = coord_hit = 0
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    records = []
    mem_cache, has_mem = {}, {}

    for i, (sample, gt) in enumerate(zip(samples, gt_records)):
        if num_shards > 1 and i % num_shards != shard:
            continue
        if not sample.image_path.exists():
            continue
        instr = _instruction(sample)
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
        raw = model.generate_action(processor, q, mem=mem, max_new_tokens=max_new_tokens,
                                    use_cache=True, skip_special_tokens=False)
        pred_text, pred_action = du.normalize_pred_for_ac_eval(raw)

        gt_action = parse_gt_action(gt)
        gt_type = gt_action.get("action_type")
        totals += 1
        per_action[gt_type]["total"] += 1

        label = route_labels[i] if i < len(route_labels) else None
        gold_family = label.family if label is not None else gt_type
        gold_role = label.role if label is not None else None
        pred_family = du.extract_mem_action(raw)
        pred_role = du.extract_mem_role(raw)
        if pred_family is not None:
            fam_total += 1
            if pred_family == gold_family:
                fam_correct += 1
        if gold_role is not None:
            role_total += 1
            pair_total += 1
            if pred_role == gold_role:
                role_correct += 1
            if pred_family == gold_family and pred_role == gold_role:
                pair_correct += 1

        is_type_ok = False
        if pred_action is not None:
            parse_valid += 1
            if type_matches(gt_action, pred_action):
                type_match += 1
                is_type_ok = True
            if full_matches(sample.prompt, gt_action, pred_action):
                full_match += 1
                per_action[gt_type]["full"] += 1
        if gt_type in {"click", "long_press"} and is_type_ok:
            coord_type_ok += 1
            if full_matches(sample.prompt, gt_action, pred_action):
                coord_hit += 1

        records.append({
            "question_id": sample.item_id, "image_id": str(sample.image),
            "pred": pred_text, "raw_pred": raw, "instruction": instr,
            "pred_act": pred_family, "pred_role": pred_role,
            "gold_act": gold_family, "gold_role": gold_role,
            "has_memory": has_mem.get(instr, False),
        })
        if totals % 50 == 0:
            print(f"  [{split} sh{shard}/{num_shards}] done={totals}  SR={full_match/totals*100:.2f}  "
                  f"Type={type_match/totals*100:.2f}  parse={parse_valid/totals*100:.1f}  mem={used_mem}", flush=True)

    du.write_jsonl(pred_path, records)
    counts = {
        "split": split, "totals": totals, "type_match": type_match, "full_match": full_match,
        "parse_valid": parse_valid, "used_mem": used_mem,
        "fam_total": fam_total, "fam_correct": fam_correct,
        "role_total": role_total, "role_correct": role_correct,
        "pair_total": pair_total, "pair_correct": pair_correct,
        "coord_type_ok": coord_type_ok, "coord_hit": coord_hit,
        "per_action": {k: dict(v) for k, v in per_action.items()},
    }
    if num_shards > 1:
        cpath = eval_dir / f"{split}_shard{shard}of{num_shards}.counts.json"
        with open(cpath, "w") as f:
            json.dump(counts, f)
        print(f"  [shard {shard}] wrote counts {cpath} (n={totals})")
        return counts
    metrics = _metrics_from_counts(counts)
    metrics["predictions"] = str(pred_path)
    with open(eval_dir / f"{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def merge_counts(out_tag, split, num_shards):
    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    agg = {k: 0 for k in ["totals", "type_match", "full_match", "parse_valid", "used_mem",
                          "fam_total", "fam_correct", "role_total", "role_correct",
                          "pair_total", "pair_correct", "coord_type_ok", "coord_hit"]}
    agg["split"] = split
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    for s in range(num_shards):
        c = json.load(open(eval_dir / f"{split}_shard{s}of{num_shards}.counts.json"))
        for k in agg:
            if k != "split":
                agg[k] += c[k]
        for k, v in c["per_action"].items():
            per_action[k]["total"] += v["total"]
            per_action[k]["full"] += v["full"]
    agg["per_action"] = {k: dict(v) for k, v in per_action.items()}
    metrics = _metrics_from_counts(agg)
    with open(eval_dir / f"{split}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def _load_model(args, device):
    processor, token_ids, _ = build_bank12_processor()
    emb = load_bank12_embeddings(token_ids)
    encoder = CoMEMEncoder(
        str(du.BACKBONE_PATH), num_mem_tokens=args.num_mem_tokens,
        extra_vocab_size=len(processor.tokenizer), extra_token_ids=token_ids,
        extra_token_embeddings=emb, train_extra_embeddings=False,
    ).to(device)
    encoder.load_trained(args.ckpt)
    tok_pt = os.path.join(args.ckpt, "token_embeddings.pt")
    if os.path.exists(tok_pt):
        encoder.load_token_embeddings(tok_pt)
        print(f"loaded trained token embeddings from {tok_pt}")
    else:
        print("no token_embeddings.pt (bank-12 frozen) -> using seeded bank-12 ckpt rows")
    encoder.eval()
    model = CoMEMModel(encoder, max_mem_tokens=args.num_mem_tokens * 3).to(device)
    model.eval()
    retriever = TrajectoryRetriever.load(args.trajectory_db)
    trajectories = json.load(open(f"{args.trajectory_db}.trajectories.json"))
    return processor, model, retriever, trajectories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(du.EXPERIMENTS_DIR / "comem_bank12" / "checkpoint" / "final"))
    ap.add_argument("--split", choices=["ac_high", "ac_low", "both"], default="both")
    ap.add_argument("--trajectory-db", type=str, default=str(du.ROOT / "data" / "trajectory_db" / "ac_train"))
    ap.add_argument("--out-tag", type=str, default="comem_bank12")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-traj-steps", type=int, default=6)
    ap.add_argument("--num-mem-tokens", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="merge shard counts -> final metrics (no model load)")
    args = ap.parse_args()
    splits = ["ac_high", "ac_low"] if args.split == "both" else [args.split]

    if args.merge:
        results = {sp: merge_counts(args.out_tag, sp, args.num_shards) for sp in splits}
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor, model, retriever, trajectories = _load_model(args, device)
        results = {}
        for sp in splits:
            print(f"\n=== Evaluating {sp} (shard {args.shard}/{args.num_shards}) ===")
            results[sp] = eval_split(model, processor, retriever, trajectories, sp,
                                     args.limit, args.max_new_tokens, args.max_traj_steps,
                                     out_tag=args.out_tag, shard=args.shard, num_shards=args.num_shards)
        if args.num_shards > 1:
            print(f"shard {args.shard} done; run --merge to aggregate.")
            return

    print("\n================ CoMEM+bank-12 AC results ================")
    for sp, m in results.items():
        print(f"{sp}: Step-SR={m['step_SR']} Type-SR={m['type_SR']} parse={m['parse_valid_rate']}% "
              f"famRoute={m['family_routing_acc']} roleRoute={m['role_routing_acc']} "
              f"pairRoute={m['pair_routing_acc']} coordAcc={m['coord_acc_within_type']}")
    print("\n-- comparison --")
    print("  base    : AC-HL 12.60 / AC-LL 32.85")
    print("  CoMEM   : AC-HL 23.77 / AC-LL 38.74")
    print("  bank-12 : AC-HL 48.08 / AC-LL 74.03")
    print("  FUSE(A,oldDB) : AC-HL 48.73 / AC-LL 65.74")
    print("  lora    : AC-HL 56.97 / AC-LL 78.20")
    print(f"  FUSE(A,AC-train): AC-HL {results.get('ac_high',{}).get('step_SR','?')} / "
          f"AC-LL {results.get('ac_low',{}).get('step_SR','?')}")


if __name__ == "__main__":
    main()
