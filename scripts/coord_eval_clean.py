"""Coordinate-method evaluation restricted to the clean subset, for fair comparison vs SoM.

Reads the ORIGINAL coordinate-format eval prompts (ac_low/ac_high_processing.jsonl: a11y tree,
model emits {action_type, x, y}), generates, and scores with full_matches against the native gold
(click/long_press gold xy from the clean mask; non-click gold parsed from the original target).
Only steps in the clean subset (clean_subset.build_mask) are scored. Sharded like som_eval.

Usage:
  CUDA_VISIBLE_DEVICES=0 python coord_eval_clean.py --mode bank12 \
      --checkpoint /.../bank12_checkpoint/checkpoint --split ac_low \
      --shard 0 --num-shards 3 --out-tag coord_bank12
  python coord_eval_clean.py --merge --split ac_low --num-shards 3 --out-tag coord_bank12
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils as du
from data_utils import load_ac_samples, extract_action_json
from som_eval import load_runtime, generate
from clean_subset import build_mask, type_ok, full_ok

ELEM = {"click", "long_press"}
EVAL_JSONL = {"ac_low": du.AC_LOW_JSONL, "ac_high": du.AC_HIGH_JSONL}


def gold_for(sample, minfo):
    """Native gold action. click/long_press -> mask xy; else parse the original target."""
    at = minfo["atype"]
    if at in ELEM and minfo.get("gold_xy"):
        return {"action_type": at, "x": minfo["gold_xy"][0], "y": minfo["gold_xy"][1]}
    a, _ = extract_action_json(sample.target or "")
    return a or {"action_type": at}


def eval_split(processor, model, mode, split, limit, max_new_tokens, shard, num_shards, out_tag):
    mask = build_mask(split)
    samples = load_ac_samples(EVAL_JSONL[split], image_root="eval", limit=limit, require_images=False)
    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    C = defaultdict(int)
    per = defaultdict(lambda: {"total": 0, "full": 0})
    idx = 0
    for s in samples:
        img = Path(str(s.image)).name
        minfo = mask.get(img)
        if minfo is None or not minfo["in_clean"]:
            continue
        if not s.image_path.exists():
            continue
        idx += 1
        if num_shards > 1 and idx % num_shards != shard:
            continue
        gt = gold_for(s, minfo)
        gt_t = gt.get("action_type", "?")
        raw = generate(processor, model, s, max_new_tokens)
        pred, _ = extract_action_json(raw)
        C["total"] += 1
        per[gt_t]["total"] += 1
        if pred and "action_type" in pred:
            C["parse_valid"] += 1
            if type_ok(gt, pred):
                C["type_match"] += 1
            if full_ok(s.prompt, gt, pred):
                C["full_match"] += 1
                per[gt_t]["full"] += 1
        if C["total"] % 50 == 0:
            print(f"  [{split} sh{shard}] n={C['total']} SR={C['full_match']/C['total']*100:.2f}", flush=True)

    counts = {"split": split, "mode": mode, **{k: C[k] for k in C},
              "per_action": {k: dict(v) for k, v in per.items()}}
    if num_shards > 1:
        json.dump(counts, open(eval_dir / f"{split}_shard{shard}of{num_shards}.counts.json", "w"))
        print(f"  [shard {shard}] n={C['total']} done")
        return
    _print(metrics(counts))


def metrics(c):
    n = max(1, c.get("total", 0))
    return {"split": c.get("split"), "mode": c.get("mode"), "n": c.get("total", 0),
            "Step_SR": round(c.get("full_match", 0) / n * 100, 2),
            "Type_SR": round(c.get("type_match", 0) / n * 100, 2),
            "parse": round(c.get("parse_valid", 0) / n * 100, 2),
            "per_action": {k: {"total": v["total"], "SR": round(v["full"] / max(1, v["total"]) * 100, 1)}
                           for k, v in c.get("per_action", {}).items()}}


def _print(m):
    print(f"\n==== {m['split']} [{m['mode']}] clean-subset n={m['n']} ====")
    print(f"  Step-SR={m['Step_SR']}  Type-SR={m['Type_SR']}  parse={m['parse']}")
    print(f"  per-action: {m['per_action']}")


def merge(out_tag, split, num_shards):
    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    agg = defaultdict(int); per = defaultdict(lambda: {"total": 0, "full": 0}); mode = None
    for sh in range(num_shards):
        c = json.load(open(eval_dir / f"{split}_shard{sh}of{num_shards}.counts.json"))
        mode = c.get("mode")
        for k, v in c.items():
            if isinstance(v, int):
                agg[k] += v
        for a, d in c.get("per_action", {}).items():
            per[a]["total"] += d["total"]; per[a]["full"] += d["full"]
    agg["split"] = split; agg["mode"] = mode
    agg["per_action"] = {k: dict(v) for k, v in per.items()}
    m = metrics(agg)
    json.dump(m, open(eval_dir / f"{split}_metrics.json", "w"), indent=2, ensure_ascii=False)
    _print(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "bank12", "lora"], default="base")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--model-path", type=str, default=str(du.BACKBONE_PATH))
    ap.add_argument("--split", choices=["ac_low", "ac_high"], default="ac_low")
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge(args.out_tag, args.split, args.num_shards); return
    processor, model = load_runtime(args.mode, args.model_path, args.checkpoint)
    eval_split(processor, model, args.mode, args.split, args.limit, args.max_new_tokens,
               args.shard, args.num_shards, args.out_tag)


if __name__ == "__main__":
    main()
