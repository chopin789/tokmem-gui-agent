"""Clean-subset definition + SoM re-scoring on it, and a coord scorer hook.

Clean subset (per split): keep a step iff
  - it is NOT click/long_press (scroll/type/open_app/navigate_back/wait — unaffected by SoM), OR
  - it is click/long_press AND its gold maps to a listed element within 20px (representable).
Drop only the click/long_press whose target isn't in the a11y tree (>20px) — the steps SoM
structurally cannot express. This makes coord-vs-SoM comparison fair on the same steps.

Provides:
  build_mask(split) -> {image: dict(in_clean, atype, gold_xy, gold_dist)}
  score_som(tag, split) using stored SoM preds (free, no GPU)
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils as du
from comem_eval import full_matches as _full, calculate_f1

EXP = du.EXPERIMENTS_DIR
SOM = du.ROOT / "experiments" / "som"
SPLIT_JSONL = {"ac_low": SOM / "ac_low_som.jsonl", "ac_high": SOM / "ac_high_som.jsonl"}
CLEAN_PX = 20.0
ELEM = {"click", "long_press"}
TYPE_SET = {"type", "input_text"}


def build_mask(split):
    mask = {}
    for r in du.read_jsonl(SPLIT_JSONL[split]):
        m = r.get("som_meta") or {}
        at = m.get("atype", "?")
        gd = m.get("gold_dist")
        if at in ELEM:
            in_clean = gd is not None and gd <= CLEAN_PX
        else:
            in_clean = True
        img = Path(r["image"]).name
        mask[img] = {"in_clean": in_clean, "atype": at, "gold_xy": m.get("gold_xy"), "gold_dist": gd}
    return mask


def type_ok(gt, pred):
    a, b = gt.get("action_type"), pred.get("action_type")
    return a == b or (a in TYPE_SET and b in TYPE_SET)


def full_ok(prompt, gt, pred):
    if not type_ok(gt, pred):
        return False
    if gt.get("action_type") in TYPE_SET:
        return gt.get("text") == pred.get("text") or \
            calculate_f1(str(pred.get("text", "")), str(gt.get("text", ""))) > 0.5
    return _full(prompt, gt, pred)


def prompt_map(split):
    return {r.get("id"): r["conversations"][0]["value"] for r in du.read_jsonl(SPLIT_JSONL[split])}


def score_som(tag, split):
    eval_dir = EXP / tag / "eval"
    preds = []
    for f in sorted(eval_dir.glob(f"{split}_sh*.preds.jsonl")):
        preds += list(du.read_jsonl(f))
    if not preds:
        return None
    pmap = prompt_map(split)
    n = full = type_m = 0
    per = defaultdict(lambda: {"t": 0, "f": 0})
    for r in preds:
        gt_t = (r.get("gold") or {}).get("action_type", "?")
        # clean-subset membership: clean flag for element steps, else always in
        keep = r.get("clean") if gt_t in ELEM else True
        if not keep:
            continue
        n += 1
        per[gt_t]["t"] += 1
        gt, pred = r.get("gold"), r.get("pred")
        if pred and "action_type" in pred:
            if type_ok(gt, pred):
                type_m += 1
            if full_ok(pmap.get(r.get("id"), ""), gt, pred):
                full += 1
                per[gt_t]["f"] += 1
    return {"n": n, "Step_SR": round(full / max(1, n) * 100, 2),
            "Type_SR": round(type_m / max(1, n) * 100, 2),
            "per_action": {k: {"total": v["t"], "SR": round(v["f"] / max(1, v["t"]) * 100, 1)} for k, v in per.items()}}


if __name__ == "__main__":
    print("===== clean subset 规模 =====")
    masks = {}
    for sp in ("ac_low", "ac_high"):
        masks[sp] = build_mask(sp)
        tot = len(masks[sp]); clean = sum(1 for v in masks[sp].values() if v["in_clean"])
        elem = sum(1 for v in masks[sp].values() if v["atype"] in ELEM)
        elem_clean = sum(1 for v in masks[sp].values() if v["atype"] in ELEM and v["in_clean"])
        print(f"  {sp}: 全量 {tot} | clean {clean} ({clean/tot*100:.1f}%) | "
              f"丢弃(>20px click/lp) {tot-clean} | 元素步 {elem}->{elem_clean} clean")
    print("\n===== SoM 在 clean subset 上的 Step-SR (用户定义: clean clicks + 全部非click) =====")
    CFG = [("A base", "som_A_base"), ("B bank-12", "som_B_bank12"),
           ("C LoRA", "som_C_lora"), ("D bank12+LoRA", "som_D_bank12_lora")]
    print(f"{'config':15s}{'LL n':>7}{'LL SR':>8}{'HL n':>7}{'HL SR':>8}")
    for name, tag in CFG:
        lo, hi = score_som(tag, "ac_low"), score_som(tag, "ac_high")
        print(f"{name:15s}{lo['n']:>7}{lo['Step_SR']:>8}{hi['n']:>7}{hi['Step_SR']:>8}")
