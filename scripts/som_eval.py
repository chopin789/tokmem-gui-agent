"""Step 2+4: unified element-hit evaluation for the SoM (Set-of-Marks) experiment.

Each model emits, for click/long_press, an element_id index into the prompt's candidate
list (built by build_som_data.py). We map element_id -> that candidate's center (x,y) and
score with the SAME AndroidControl coordinate criterion used by the coordinate baselines
(full_matches, 14%-screen threshold). Non-element actions (scroll/open_app/input_text/wait/
navigate_back) are scored exactly as before. This makes coord-method and SoM-method directly
comparable ("did the predicted point land on the gold element / within tolerance") and keeps
the published bank-12 numbers (74.03 / 48.08) as the reference.

Supported model configs (the 2x2 of the experiment):
  base         A : frozen backbone, no checkpoint
  lora         C : LoRA q/v
  bank12       B : 13 bank-12 procedural-token embeddings
  bank12_lora  D : bank-12 tokens + LoRA

Sharded over GPUs like comem_bank12_eval: run --num-shards 4 with --shard 0..3, then --merge.

Usage:
  CUDA_VISIBLE_DEVICES=0 python som_eval.py --mode bank12 \
      --checkpoint experiments/som/bank12/checkpoint --split ac_low \
      --shard 0 --num-shards 4 --out-tag som_bank12
  python som_eval.py --merge --split ac_low --num-shards 4 --out-tag som_bank12
"""
from __future__ import annotations
import argparse, json, math, sys
from collections import defaultdict
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for model_utils' `scripts.` imports
import data_utils as du
from data_utils import (load_ac_samples, extract_action_json, extract_mem_action,
                        extract_mem_role, build_generation_messages)
from model_utils import (load_base_model, load_processor, load_lora_checkpoint,
                         load_tokmem_checkpoint)
from comem_eval import type_matches, full_matches

ROOT = du.ROOT
SOM_DIR = ROOT / "experiments" / "som"
SPLIT_FILE = {"ac_low": SOM_DIR / "ac_low_som.jsonl", "ac_high": SOM_DIR / "ac_high_som.jsonl"}
SPLIT_FILE_G = {"ac_low": SOM_DIR / "ac_low_som_g.jsonl", "ac_high": SOM_DIR / "ac_high_som_g.jsonl"}
CLEAN_PX = 20.0          # gold_dist <= this  -> "clean" subset (target really is a listed element)


# ----------------------------------------------------------------------------- model
def load_runtime(mode, model_path, checkpoint):
    proc_path = model_path
    if checkpoint and (Path(checkpoint) / "processor").exists():
        proc_path = Path(checkpoint) / "processor"
    processor = load_processor(proc_path, max_pixels=1024 * 1024)
    tok = getattr(processor, "tokenizer", processor)
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    model = load_base_model(model_path, dtype=torch.bfloat16)
    if mode == "lora":
        load_lora_checkpoint(model, Path(checkpoint))
    elif mode == "bank12":
        load_tokmem_checkpoint(model, processor, Path(checkpoint))
    elif mode == "bank12_lora":
        load_lora_checkpoint(model, Path(checkpoint))
        load_tokmem_checkpoint(model, processor, Path(checkpoint))
    elif mode != "base":
        raise ValueError(f"unknown mode {mode}")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return processor, model


@torch.no_grad()
def generate(processor, model, sample, max_new_tokens):
    from qwen_vl_utils import process_vision_info
    messages = build_generation_messages(sample.prompt, sample.image_path)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(messages)
    inputs = processor(text=[text], images=imgs or None, videos=vids or None,
                       padding=True, return_tensors="pt").to(model.device)
    tok = getattr(processor, "tokenizer", processor)
    kw = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if getattr(tok, "eos_token_id", None) is not None:
        kw["pad_token_id"] = tok.eos_token_id
    out = model.generate(**inputs, **kw)
    out = out[:, int(inputs["input_ids"].shape[-1]):]
    return processor.batch_decode(out, skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False)[0]


# ----------------------------------------------------------------------------- scoring
def to_xy_action(action, centers):
    """If a click/long_press action carries element_id, resolve it to (x,y) via candidate
    centers. Return (resolved_action_or_None, in_range_bool). Non-element actions pass through."""
    if action is None:
        return None, True
    at = action.get("action_type")
    if at in {"click", "long_press"} and "element_id" in action:
        try:
            eid = int(action["element_id"])
        except Exception:
            return action, False
        if 0 <= eid < len(centers):
            cx, cy = centers[eid]
            return {"action_type": at, "x": cx, "y": cy}, True
        return action, False          # out-of-range id -> parsed but unscoreable as a hit
    return action, True


def gold_action(meta, target_action):
    """Native-space gold. Element actions -> (x,y) from som_meta.gold_xy; else the target action."""
    at = meta.get("atype")
    if at in {"click", "long_press"} and meta.get("gold_xy"):
        return {"action_type": at, "x": meta["gold_xy"][0], "y": meta["gold_xy"][1]}
    return target_action


def eval_split(processor, model, mode, split, limit, max_new_tokens, shard, num_shards, out_tag, guided=False):
    sf = (SPLIT_FILE_G if guided else SPLIT_FILE)[split]
    samples = load_ac_samples(sf, image_root="eval", limit=limit, require_images=False)
    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    C = defaultdict(int)            # flat counters, merged across shards
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    records = []
    for i, s in enumerate(samples):
        if num_shards > 1 and i % num_shards != shard:
            continue
        if not s.image_path.exists():
            continue
        meta = (s.raw or {}).get("som_meta") or {}
        centers = meta.get("cand_centers") or []
        g_action, _ = extract_action_json(s.target or "")
        g = gold_action(meta, g_action)
        gt_type = g.get("action_type") if g else "?"
        is_elem = gt_type in {"click", "long_press"}
        clean = is_elem and (meta.get("gold_dist") is not None) and meta["gold_dist"] <= CLEAN_PX

        raw = generate(processor, model, s, max_new_tokens)
        p_action, _ = extract_action_json(raw)
        p_action, in_range = to_xy_action(p_action, centers)

        C["total"] += 1
        per_action[gt_type]["total"] += 1
        if is_elem:
            C["elem_total"] += 1
            if clean:
                C["clean_total"] += 1
        # routing (bank-12 families/roles) when tokens are present
        pred_fam, pred_role = extract_mem_action(raw), extract_mem_role(raw)
        if mode in {"bank12", "bank12_lora"} and pred_fam is not None:
            C["fam_total"] += 1
            if pred_fam == gt_type or (gt_type == "type" and pred_fam in {"type", "input_text"}):
                C["fam_correct"] += 1

        type_ok = full_ok = False
        if p_action is not None and "action_type" in p_action:
            C["parse_valid"] += 1
            if type_matches(g, p_action):
                C["type_match"] += 1
                type_ok = True
            if full_matches(s.prompt, g, p_action):
                C["full_match"] += 1
                full_ok = True
                per_action[gt_type]["full"] += 1
        if is_elem and type_ok:
            C["elem_type_ok"] += 1                  # denom for "selection | type correct"
            if full_ok:
                C["elem_sel_hit"] += 1
        if clean and type_ok:
            C["clean_type_ok"] += 1
            if full_ok:
                C["clean_sel_hit"] += 1

        records.append({"id": s.item_id, "image": str(s.image), "gt_type": gt_type,
                        "clean": clean, "raw": raw[:300], "pred": p_action, "gold": g})
        if C["total"] % 50 == 0:
            print(f"  [{split} sh{shard}] n={C['total']} SR={C['full_match']/C['total']*100:.2f} "
                  f"Type={C['type_match']/C['total']*100:.2f} parse={C['parse_valid']/C['total']*100:.1f}",
                  flush=True)

    counts = {"split": split, "mode": mode, **{k: C[k] for k in C},
              "per_action": {k: dict(v) for k, v in per_action.items()}}
    if num_shards > 1:
        p = eval_dir / f"{split}_shard{shard}of{num_shards}.counts.json"
        json.dump(counts, open(p, "w"))
        du.write_jsonl(eval_dir / f"{split}_sh{shard}.preds.jsonl", records)
        print(f"  [shard {shard}] wrote {p} (n={C['total']})")
        return counts
    m = metrics_from_counts(counts)
    json.dump(m, open(eval_dir / f"{split}_metrics.json", "w"), indent=2, ensure_ascii=False)
    du.write_jsonl(eval_dir / f"{split}.preds.jsonl", records)
    print_metrics(m)
    return m


def metrics_from_counts(c):
    g = lambda k: c.get(k, 0)
    n = max(1, g("total"))
    def pct(a, b):
        return round(g(a) / max(1, g(b)) * 100, 2)
    return {
        "split": c.get("split"), "mode": c.get("mode"), "n": g("total"),
        "Step_SR": round(g("full_match") / n * 100, 2),
        "Type_SR": round(g("type_match") / n * 100, 2),
        "parse": round(g("parse_valid") / n * 100, 2),
        "elem_n": g("elem_total"),
        "sel_acc_given_type": pct("elem_sel_hit", "elem_type_ok"),   # selection | action_type correct
        "sel_acc_overall": pct("elem_sel_hit", "elem_total"),         # selection over all element steps
        "clean_n": g("clean_total"),
        "clean_Step_SR": pct("clean_sel_hit", "clean_total"),         # SR on clean (gold<=20px) subset
        "clean_sel_given_type": pct("clean_sel_hit", "clean_type_ok"),
        "fam_route_acc": pct("fam_correct", "fam_total"),
        "per_action": {k: {"total": v["total"], "SR": round(v["full"] / max(1, v["total"]) * 100, 1)}
                       for k, v in c.get("per_action", {}).items()},
    }


def print_metrics(m):
    print(f"\n==== {m['split']} [{m['mode']}] n={m['n']} ====")
    print(f"  Step-SR={m['Step_SR']}  Type-SR={m['Type_SR']}  parse={m['parse']}")
    print(f"  element steps={m['elem_n']}  selection-acc|type={m['sel_acc_given_type']}  "
          f"selection-acc(all elem)={m['sel_acc_overall']}")
    print(f"  CLEAN subset(<=20px) n={m['clean_n']}  Step-SR={m['clean_Step_SR']}  "
          f"sel|type={m['clean_sel_given_type']}")
    if m["fam_route_acc"]:
        print(f"  family-routing acc={m['fam_route_acc']}")
    print(f"  per-action: {m['per_action']}")


def merge(out_tag, split, num_shards):
    eval_dir = du.EXPERIMENTS_DIR / out_tag / "eval"
    agg = defaultdict(int)
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    mode = None
    for sh in range(num_shards):
        c = json.load(open(eval_dir / f"{split}_shard{sh}of{num_shards}.counts.json"))
        mode = c.get("mode")
        for k, v in c.items():
            if isinstance(v, int):
                agg[k] += v
        for a, d in c.get("per_action", {}).items():
            per_action[a]["total"] += d["total"]; per_action[a]["full"] += d["full"]
    agg["split"] = split; agg["mode"] = mode
    agg["per_action"] = {k: dict(v) for k, v in per_action.items()}
    m = metrics_from_counts(agg)
    json.dump(m, open(eval_dir / f"{split}_metrics.json", "w"), indent=2, ensure_ascii=False)
    print_metrics(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "lora", "bank12", "bank12_lora"], default="base")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--model-path", type=str, default=str(du.BACKBONE_PATH))
    ap.add_argument("--split", choices=["ac_low", "ac_high"], default="ac_low")
    ap.add_argument("--out-tag", type=str, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--guided", action="store_true", help="read the guided eval prompts (ac_*_som_g)")
    args = ap.parse_args()
    if args.merge:
        merge(args.out_tag, args.split, args.num_shards)
        return
    processor, model = load_runtime(args.mode, args.model_path, args.checkpoint)
    eval_split(processor, model, args.mode, args.split, args.limit, args.max_new_tokens,
               args.shard, args.num_shards, args.out_tag, guided=args.guided)


if __name__ == "__main__":
    main()
