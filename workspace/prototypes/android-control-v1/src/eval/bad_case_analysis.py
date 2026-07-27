"""
Bad-case analysis: LoRA-only vs TokMem-Adapt soft on Qwen3-VL-4B.

Per-sample correctness is computed with the SAME rules as
OS-Genesis/evaluation/android_control/ac_eval.py Full-LL metric:
  - parse action from pred["pred"] (split on "action: " first, else extract
    first {...} JSON)
  - action_type must equal GT (or input_text≡type)
  - click/long_press: euclidean distance <= 14% of screen diagonal
  - type/input_text: exact text or F1>0.5
  - scroll: direction matches prompt "Scroll up/down" clause or full match
  - other (open_app/navigate_back/wait): dict equality

Also:
  - routing accuracy of Adapt (metadata.routing_prediction vs GT action_type)
  - confusion matrix of mem-token emission
"""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
GT_PATH = ROOT / "OS-Genesis-main/evaluation/eval_json_files/android_control_test_data.jsonl"

JSON_RE = re.compile(r"\{.*?\}")
MEM_TO_AT = {
    "<MEM_click>":         "click",
    "<MEM_type>":          "type",
    "<MEM_scroll>":        "scroll",
    "<MEM_open_app>":      "open_app",
    "<MEM_navigate_back>": "navigate_back",
    "<MEM_long_press>":    "long_press",
    "<MEM_wait>":          "wait",
}

def parse_pred_action(pred_str):
    parts = pred_str.split("action: ")
    if len(parts) == 2:
        try:
            return json.loads(parts[1])
        except json.JSONDecodeError:
            pass
    m = JSON_RE.search(pred_str)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None

def f1(pred_text, gt_text):
    p = pred_text.split()
    g = gt_text.split()
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    nc = sum(common.values())
    if nc == 0:
        return 0.0
    prec = nc / len(p)
    rec  = nc / len(g)
    return 2 * prec * rec / (prec + rec)

def score_sample(pred_rec, gt_rec):
    """Return (correct: bool, type_match: bool, gt_at: str, pred_at: str|None, reason: str)."""
    gt_action = json.loads(gt_rec["conversations"][1]["value"].split("actions:\n")[1])
    gt_at = gt_action["action_type"]

    pred_action = parse_pred_action(pred_rec["pred"])
    if pred_action is None or not isinstance(pred_action, dict):
        return False, False, gt_at, None, "parse_fail"
    pred_at = pred_action.get("action_type")
    if pred_at is None:
        return False, False, gt_at, None, "no_action_type"

    type_match = (pred_at == gt_at) or (gt_at == "type" and pred_at == "input_text")
    if not type_match:
        return False, False, gt_at, pred_at, "wrong_type"

    if gt_at in ("click", "long_press"):
        try:
            px, py = int(pred_action["x"]), int(pred_action["y"])
        except Exception:
            return False, True, gt_at, pred_at, "bad_coords"
        gx, gy = int(gt_action["x"]), int(gt_action["y"])
        thresh = math.sqrt((1080 * 0.14) ** 2 + (2400 * 0.14) ** 2)
        if math.sqrt((px - gx) ** 2 + (py - gy) ** 2) <= thresh:
            return True, True, gt_at, pred_at, "ok"
        return False, True, gt_at, pred_at, "coords_miss"

    if gt_at == "type":
        pt = pred_action.get("text", "")
        gt_t = gt_action["text"]
        if pt == gt_t or f1(pt, gt_t) > 0.5:
            return True, True, gt_at, pred_at, "ok"
        return False, True, gt_at, pred_at, "text_miss"

    if gt_at == "scroll":
        dirn = pred_action.get("direction")
        prompt = pred_rec["prompt"]
        if "Scroll up" in prompt and dirn == "up":
            return True, True, gt_at, pred_at, "ok"
        if "Scroll down" in prompt and dirn == "down":
            return True, True, gt_at, pred_at, "ok"
        if pred_action == gt_action:
            return True, True, gt_at, pred_at, "ok"
        return False, True, gt_at, pred_at, "scroll_dir"

    if gt_action == pred_action:
        return True, True, gt_at, pred_at, "ok"
    return False, True, gt_at, pred_at, "dict_mismatch"


def load_preds(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def analyze(lora_path, adapt_path, label, show_k=5, brief=False):
    lora = load_preds(lora_path)
    adapt = load_preds(adapt_path)
    with open(GT_PATH) as f:
        gt = [json.loads(l) for l in f]
    assert len(lora) == len(adapt) == len(gt), (len(lora), len(adapt), len(gt))

    lora_ok, adapt_ok = [], []
    for i in range(len(gt)):
        lo_c, _, gt_at, lo_at, lo_r = score_sample(lora[i], gt[i])
        ad_c, _, _,    ad_at, ad_r = score_sample(adapt[i], gt[i])
        lora_ok.append((lo_c, gt_at, lo_at, lo_r))
        adapt_ok.append((ad_c, gt_at, ad_at, ad_r))

    lora_wins  = [i for i in range(len(gt)) if lora_ok[i][0] and not adapt_ok[i][0]]
    adapt_wins = [i for i in range(len(gt)) if adapt_ok[i][0] and not lora_ok[i][0]]
    both_ok    = sum(1 for i in range(len(gt)) if lora_ok[i][0] and adapt_ok[i][0])
    both_bad   = sum(1 for i in range(len(gt)) if not lora_ok[i][0] and not adapt_ok[i][0])

    print(f"\n{'#'*70}\n# {label}\n{'#'*70}")
    print(f"Total: {len(gt)}")
    print(f"  Both correct:  {both_ok} ({both_ok/len(gt)*100:.2f}%)")
    print(f"  Both wrong:    {both_bad} ({both_bad/len(gt)*100:.2f}%)")
    print(f"  LoRA✓ Adapt✗:  {len(lora_wins)} ({len(lora_wins)/len(gt)*100:.2f}%)")
    print(f"  LoRA✗ Adapt✓:  {len(adapt_wins)} ({len(adapt_wins)/len(gt)*100:.2f}%)")
    print(f"  Net (Adapt−LoRA): {len(adapt_wins) - len(lora_wins):+d}")

    for name, idxs, mine, other in [
        ("LoRA✓ Adapt✗ (LoRA wins)",  lora_wins, lora_ok, adapt_ok),
        ("LoRA✗ Adapt✓ (Adapt wins)", adapt_wins, adapt_ok, lora_ok),
    ]:
        print(f"\n--- {name}: action_type distribution (GT) ---")
        dist = Counter(lora_ok[i][1] for i in idxs)
        for at, c in dist.most_common():
            print(f"  {at:<16} {c:>4}  ({c/max(1,len(idxs))*100:.1f}%)")

        if brief:
            continue
        print(f"\n--- {name}: {show_k} example cases ---")
        seen_types = set()
        shown = 0
        for i in idxs:
            gt_at = lora_ok[i][1]
            if gt_at in seen_types and shown >= show_k - 2:
                continue
            seen_types.add(gt_at)
            gt_action = json.loads(gt[i]["conversations"][1]["value"].split("actions:\n")[1])
            print(f"\n[case {shown+1}]  qid={lora[i]['question_id']}  GT action_type={gt_at}")
            print(f"  GT action:   {json.dumps(gt_action, ensure_ascii=False)}")
            print(f"  LoRA pred:   {repr(lora[i]['pred'][:250])}")
            print(f"  Adapt pred:  {repr(adapt[i]['pred'][:250])}")
            print(f"  LoRA reason/action_type: {lora_ok[i][3]} / {lora_ok[i][2]}")
            print(f"  Adapt reason/action_type: {adapt_ok[i][3]} / {adapt_ok[i][2]}")
            print(f"  Adapt routing (emitted mem): {adapt[i].get('metadata', {}).get('routing_prediction')}")
            shown += 1
            if shown >= show_k:
                break


def routing_analysis(adapt_path, label):
    print(f"\n{'#'*70}\n# Routing analysis: {label}\n{'#'*70}")
    preds = load_preds(adapt_path)
    with open(GT_PATH) as f:
        gt = [json.loads(l) for l in f]

    confusion = defaultdict(lambda: defaultdict(int))
    emitted = 0
    correct = 0
    no_emit = 0
    for p, g in zip(preds, gt):
        gt_at = json.loads(g["conversations"][1]["value"].split("actions:\n")[1])["action_type"]
        if gt_at == "type":
            gt_norm = "type"  # GT uses input_text sometimes; training converts to type
        else:
            gt_norm = gt_at
        mem_tok = p.get("metadata", {}).get("routing_prediction")
        if mem_tok is None:
            no_emit += 1
            confusion[gt_norm]["(no_emit)"] += 1
            continue
        emitted += 1
        pred_at = MEM_TO_AT.get(mem_tok, "(unknown)")
        confusion[gt_norm][pred_at] += 1
        if pred_at == gt_norm or (gt_norm == "type" and pred_at == "type"):
            correct += 1

    total = len(preds)
    print(f"Total samples:  {total}")
    print(f"Mem emitted:    {emitted} ({emitted/total*100:.2f}%)")
    print(f"No emit:        {no_emit} ({no_emit/total*100:.2f}%)")
    if emitted:
        print(f"Routing acc (| emitted): {correct}/{emitted} = {correct/emitted*100:.2f}%")
    print(f"Routing acc (| all):     {correct}/{total} = {correct/total*100:.2f}%")

    ats = ["click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait"]
    cols = ats + ["(no_emit)", "(unknown)"]
    print(f"\nConfusion (rows=GT, cols=emitted mem token → action_type):")
    header = " " * 16 + "".join(f"{c:>14}" for c in cols)
    print(header)
    for gt_at in ats:
        row = f"  {gt_at:<14}" + "".join(f"{confusion[gt_at].get(c, 0):>14}" for c in cols)
        print(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--show-k", type=int, default=5)
    p.add_argument("--variant", choices=["v1", "v2"], default="v1",
                   help="v1 = Adapt is v1 train_ac_tokmem; v2 = Adapt is v2 mem-before-action.")
    args = p.parse_args()

    BASE = ROOT / "outputs/eval"
    if args.variant == "v1":
        adapt_dir = BASE / "adapt_phase2_qwen3vl"
        adapt_label = "v1 Adapt"
    else:
        adapt_dir = BASE / "adapt_phase2_qwen3vl_v2"
        adapt_label = "v2 Adapt"

    analyze(
        BASE / "lora_only_qwen3vl/hl_soft/predictions.jsonl",
        adapt_dir / "hl_soft/predictions.jsonl",
        f"HL (ac_high) — LoRA-only vs {adapt_label}",
        show_k=args.show_k, brief=False,
    )
    analyze(
        BASE / "lora_only_qwen3vl/ll_soft/predictions.jsonl",
        adapt_dir / "ll_soft/predictions.jsonl",
        f"LL (ac_low) — LoRA-only vs {adapt_label} (brief)",
        show_k=args.show_k, brief=True,
    )
    routing_analysis(
        adapt_dir / "hl_soft/predictions.jsonl",
        f"{adapt_label} soft HL",
    )
    routing_analysis(
        adapt_dir / "ll_soft/predictions.jsonl",
        f"{adapt_label} soft LL",
    )


if __name__ == "__main__":
    main()
