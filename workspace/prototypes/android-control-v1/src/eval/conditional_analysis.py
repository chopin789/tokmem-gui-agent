"""
Phase B conditional analysis — TokMem-specific diagnostics.

For each prediction:
  * GT action_type           ← parsed from android_control_test_data.jsonl
  * Predicted routing (mem_token stripped)  ← metadata.routing_prediction
  * Ground-truth routing     ← mem token derived from GT action_type
  * Grounding correct        ← Full-LL criterion (reuses trajectory_sr.step_correct)

Reports:
  * Routing accuracy (vs. 1/7 = 14.3% random baseline)
  * Grounding accuracy conditional on route_correct vs. route_wrong vs. route_missing
  * Conditional delta = grounding(route_ok) - grounding(route_wrong)
  * Routing confusion matrix (predicted × GT action_type)

Conditional delta >> 0 means the mem token is a meaningful control signal.
Delta ≈ 0 means mem token degenerated into a no-op.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory_sr import (
    GT_FILE, parse_pred_action, step_correct,
)


ACTION_TYPES = [
    "click", "type", "scroll", "open_app",
    "navigate_back", "long_press", "wait",
]
TYPE_TO_MEM = {t: f"<MEM_{t}>" for t in ACTION_TYPES}
MEM_TO_TYPE = {v: k for k, v in TYPE_TO_MEM.items()}

# AC test uses "input_text" for what training calls "type"; normalise for
# routing analysis so a GT of input_text is considered supported.
GT_TYPE_ALIAS = {"input_text": "type"}

RANDOM_BASELINE = 1.0 / len(ACTION_TYPES)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="stripped predictions.jsonl")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with open(GT_FILE) as f:
        gt = [json.loads(line) for line in f]
    with open(args.pred) as f:
        preds = [json.loads(line) for line in f]
    if len(preds) != len(gt):
        print(f"WARN: pred={len(preds)} gt={len(gt)}")

    # Per-sample analysis.
    counts = {
        "total":            0,
        "gt_supported":     0,   # GT action_type is in the 7 supported set
        "route_pred_any":   0,   # model emitted a mem token at all
        "route_correct":    0,   # emitted mem token matches GT action_type
        "route_wrong":      0,   # emitted mem token, but wrong type
        "route_missing":    0,   # emitted no mem token (among supported GTs)
        "full_match_given_route_ok":     0,
        "full_match_given_route_wrong":  0,
        "full_match_given_route_miss":   0,
        "full_match_given_route_skipped":0,
    }
    confusion = defaultdict(lambda: defaultdict(int))
    # Per GT type sizes (for normalisation)
    gt_type_count = defaultdict(int)

    for pred, g in zip(preds, gt):
        counts["total"] += 1
        # GT action_type
        try:
            gt_action = json.loads(g["conversations"][1]["value"].split("actions:\n")[1])
            gt_type = gt_action.get("action_type")
        except Exception:
            gt_type = None

        # Normalise test alias → training vocab
        gt_type = GT_TYPE_ALIAS.get(gt_type, gt_type)
        supported = gt_type in ACTION_TYPES
        if supported:
            counts["gt_supported"] += 1
            gt_type_count[gt_type] += 1

        pred_mem = pred.get("metadata", {}).get("routing_prediction")  # '<MEM_X>' or None
        pred_type_from_mem = MEM_TO_TYPE.get(pred_mem) if pred_mem else None

        # Grounding correctness (Full-LL criterion).
        pred_action = parse_pred_action(pred.get("pred", ""))
        gt_action_or_none = gt_action if supported else None
        is_full_match = step_correct(pred_action, gt_action_or_none, pred.get("prompt", ""))

        if not supported:
            # Skip routing analysis for unsupported GT types (e.g. "answer")
            counts["full_match_given_route_skipped"] += int(is_full_match)
            continue

        confusion[gt_type][pred_type_from_mem or "(no mem)"] += 1

        if pred_mem is not None:
            counts["route_pred_any"] += 1
            if pred_type_from_mem == gt_type:
                counts["route_correct"] += 1
                counts["full_match_given_route_ok"] += int(is_full_match)
            else:
                counts["route_wrong"] += 1
                counts["full_match_given_route_wrong"] += int(is_full_match)
        else:
            counts["route_missing"] += 1
            counts["full_match_given_route_miss"] += int(is_full_match)

    def safe_pct(a, b):
        return 100.0 * a / b if b else 0.0

    n = counts["gt_supported"]
    routing_acc = safe_pct(counts["route_correct"], n)
    grounding_route_ok     = safe_pct(counts["full_match_given_route_ok"],    counts["route_correct"])
    grounding_route_wrong  = safe_pct(counts["full_match_given_route_wrong"], counts["route_wrong"])
    grounding_route_miss   = safe_pct(counts["full_match_given_route_miss"],  counts["route_missing"])
    conditional_delta      = grounding_route_ok - grounding_route_wrong

    summary = {
        "pred_file": str(Path(args.pred).resolve()),
        "counts": counts,
        "gt_type_count": dict(gt_type_count),
        "routing_accuracy_pct":        routing_acc,
        "random_baseline_pct":         RANDOM_BASELINE * 100,
        "emit_rate_pct":               safe_pct(counts["route_pred_any"], n),
        "grounding_route_correct_pct": grounding_route_ok,
        "grounding_route_wrong_pct":   grounding_route_wrong,
        "grounding_route_missing_pct": grounding_route_miss,
        "conditional_delta_pct":       conditional_delta,
        "confusion_matrix":            {k: dict(v) for k, v in confusion.items()},
    }

    # ── Print ──
    print(f"Conditional analysis — {args.pred}")
    print(f"  total records:              {counts['total']}")
    print(f"  GT in supported 7 types:    {n}")
    print(f"  emit-mem-token rate:        {safe_pct(counts['route_pred_any'], n):.2f}%")
    print(f"  routing accuracy:           {routing_acc:.2f}%  "
          f"(random 14.29%)")
    print(f"  grounding | route correct:  {grounding_route_ok:.2f}%")
    print(f"  grounding | route wrong:    {grounding_route_wrong:.2f}%")
    print(f"  grounding | route missing:  {grounding_route_miss:.2f}%")
    print(f"  conditional delta:          {conditional_delta:+.2f} pp")
    print("\n  confusion (GT action_type → predicted action_type from mem):")
    pred_cols = ACTION_TYPES + ["(no mem)"]
    hdr = "    " + f"{'GT':<16}" + "".join(f"{c:>16}" for c in pred_cols)
    print(hdr)
    for gt_t in ACTION_TYPES:
        row = f"    {gt_t:<16}"
        for col in pred_cols:
            c = confusion.get(gt_t, {}).get(col, 0)
            row += f"{c:>16}"
        print(row)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as fout:
            json.dump(summary, fout, indent=2)
        print(f"\nSaved summary: {out_path}")


if __name__ == "__main__":
    main()
