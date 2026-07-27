"""Re-score SoM eval predictions offline (no GPU) with a FIXED type matcher.

Bug in the original run: comem_eval.type_matches only normalizes gt="type"/pred="input_text",
not the reverse. The bank-12 models emit action_type "type" (from <ACT_type>) while the AC gold
uses "input_text", so all 569 input_text steps were scored wrong. Here we recompute every metric
from the stored per-shard preds (which hold gold + resolved pred), joining back to the SoM eval
jsonl by id to recover the prompt for the scroll rule. Generation is NOT re-run.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data_utils as du
from comem_eval import full_matches as _full_matches, calculate_f1

EXP = du.EXPERIMENTS_DIR
SOM = du.ROOT / "experiments" / "som"
SPLIT_JSONL = {"ac_low": SOM / "ac_low_som.jsonl", "ac_high": SOM / "ac_high_som.jsonl"}
CLEAN_PX = 20.0
CONFIGS = [("A base", "som_A_base"), ("B bank-12", "som_B_bank12"),
           ("C LoRA", "som_C_lora"), ("D bank12+LoRA", "som_D_bank12_lora")]
TYPE_SET = {"type", "input_text"}


def type_ok(gt, pred):
    gt_t, p_t = gt.get("action_type"), pred.get("action_type")
    return gt_t == p_t or (gt_t in TYPE_SET and p_t in TYPE_SET)   # symmetric fix


def full_ok(prompt, gt, pred):
    """Same as comem_eval.full_matches but with the symmetric type matcher."""
    if not type_ok(gt, pred):
        return False
    gt_t = gt.get("action_type")
    if gt_t in TYPE_SET:        # text compare (handles input_text<->type both ways)
        return gt.get("text") == pred.get("text") or \
            calculate_f1(str(pred.get("text", "")), str(gt.get("text", ""))) > 0.5
    return _full_matches(prompt, gt, pred)   # click/long_press/scroll/etc unchanged


def prompt_map(split):
    m = {}
    for r in du.read_jsonl(SPLIT_JSONL[split]):
        m[r.get("id")] = r["conversations"][0]["value"]
    return m


def rescore(tag, split):
    eval_dir = EXP / tag / "eval"
    preds = []
    for f in sorted(eval_dir.glob(f"{split}_sh*.preds.jsonl")):
        preds += list(du.read_jsonl(f))
    if not preds:
        return None
    pmap = prompt_map(split)
    C = defaultdict(int)
    per_action = defaultdict(lambda: {"total": 0, "full": 0})
    for r in preds:
        gt, pred = r.get("gold"), r.get("pred")
        gt_t = (gt or {}).get("action_type", "?")
        is_elem = gt_t in {"click", "long_press"}
        clean = bool(r.get("clean"))
        prompt = pmap.get(r.get("id"), "")
        C["total"] += 1
        per_action[gt_t]["total"] += 1
        if is_elem:
            C["elem_total"] += 1
            if clean:
                C["clean_total"] += 1
        t_ok = f_ok = False
        if pred and "action_type" in pred:
            C["parse_valid"] += 1
            if type_ok(gt, pred):
                C["type_match"] += 1; t_ok = True
            if full_ok(prompt, gt, pred):
                C["full_match"] += 1; f_ok = True; per_action[gt_t]["full"] += 1
        if is_elem and t_ok:
            C["elem_type_ok"] += 1
            if f_ok:
                C["elem_sel_hit"] += 1
        if clean and t_ok:
            C["clean_type_ok"] += 1
            if f_ok:
                C["clean_sel_hit"] += 1
    n = max(1, C["total"])
    pct = lambda a, b: round(C[a] / max(1, C[b]) * 100, 2)
    return {"split": split, "n": C["total"],
            "Step_SR": round(C["full_match"] / n * 100, 2),
            "Type_SR": round(C["type_match"] / n * 100, 2),
            "parse": round(C["parse_valid"] / n * 100, 2),
            "elem_n": C["elem_total"], "clean_n": C["clean_total"],
            "sel_acc_given_type": pct("elem_sel_hit", "elem_type_ok"),
            "sel_acc_overall": pct("elem_sel_hit", "elem_total"),
            "clean_Step_SR": pct("clean_sel_hit", "clean_total"),
            "per_action": {k: {"total": v["total"], "SR": round(v["full"] / max(1, v["total"]) * 100, 1)}
                           for k, v in per_action.items()}}


def main():
    table = {}
    for name, tag in CONFIGS:
        for sp in ("ac_low", "ac_high"):
            m = rescore(tag, sp)
            if m:
                json.dump(m, open(EXP / tag / "eval" / f"{sp}_metrics_fixed.json", "w"), indent=2)
                table[(tag, sp)] = m
    print(f"\n{'config':15s}{'LL SR':>7}{'LL clean':>9}{'HL SR':>7}{'HL clean':>9}{'sel|type':>9}{'parse':>7}")
    for name, tag in CONFIGS:
        lo, hi = table.get((tag, "ac_low"), {}), table.get((tag, "ac_high"), {})
        print(f"{name:15s}{lo.get('Step_SR','-'):>7}{lo.get('clean_Step_SR','-'):>9}"
              f"{hi.get('Step_SR','-'):>7}{hi.get('clean_Step_SR','-'):>9}"
              f"{lo.get('sel_acc_given_type','-'):>9}{lo.get('parse','-'):>7}")
    print("\ncoord baseline: bank-12 LL74.03/HL48.08 | LoRA LL78.20/HL56.97")
    for name, tag in CONFIGS:
        lo = table.get((tag, "ac_low"), {})
        if lo:
            print(f"  {name} LL per-action:", {k: v["SR"] for k, v in lo["per_action"].items()})


if __name__ == "__main__":
    main()
