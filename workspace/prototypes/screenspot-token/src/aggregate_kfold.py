"""
Aggregate k-fold metrics produced by screenspot_kfold.py and print
mean ± std per (method × subset).

Usage:  python aggregate_kfold.py [--methods base lora tokmem] [--n-folds 5]
"""

import argparse
import json
import os
from collections import defaultdict
from statistics import mean, stdev


KFOLD_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "kfold")

TRAINED_SUBSETS = ["web_text", "web_icon", "mobile_text", "mobile_icon"]
DESKTOP_SUBSETS = ["desktop_text", "desktop_icon"]


def _load_fold(method, fold_idx):
    path = os.path.join(KFOLD_DIR, f"{method}_fold{fold_idx}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _fmt(values):
    if not values:
        return "       N/A"
    if len(values) == 1:
        return f"{values[0]*100:6.1f}%       "
    return f"{mean(values)*100:6.1f}% ± {stdev(values)*100:4.1f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["base", "lora", "tokmem"])
    parser.add_argument("--n-folds", type=int, default=5)
    args = parser.parse_args()

    # method → subset → list of per-fold acc
    grounding = defaultdict(lambda: defaultdict(list))
    routing   = defaultdict(list)
    cond_ok   = defaultdict(list)
    cond_bad  = defaultdict(list)

    for m in args.methods:
        for fi in range(args.n_folds):
            d = _load_fold(m, fi)
            if d is None:
                print(f"  (missing: {m}_fold{fi}.json)")
                continue
            for sk in TRAINED_SUBSETS + DESKTOP_SUBSETS + ["overall", "overall_desktop"]:
                v = (d.get(sk) or {}).get("grounding_acc")
                if v is not None:
                    grounding[m][sk].append(v)
            ov = d.get("overall") or {}
            if ov.get("routing_acc") is not None:
                routing[m].append(ov["routing_acc"])
            if ov.get("grounding_if_route_ok") is not None:
                cond_ok[m].append(ov["grounding_if_route_ok"])
            if ov.get("grounding_if_route_bad") is not None:
                cond_bad[m].append(ov["grounding_if_route_bad"])

    # ── Print main table ─────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"ScreenSpot {args.n_folds}-fold cross-validation  (mean ± std, %)")
    print("=" * 80)
    header = f"{'Subset':<22}"
    for m in args.methods:
        header += f"  {m:>16}"
    print(header)
    print("-" * 80)

    for sk in TRAINED_SUBSETS:
        row = f"{sk:<22}"
        for m in args.methods:
            row += f"  {_fmt(grounding[m][sk]):>16}"
        print(row)

    print("-" * 80)
    row = f"{'web+mobile overall':<22}"
    for m in args.methods:
        row += f"  {_fmt(grounding[m]['overall']):>16}"
    print(row)

    print("-" * 80)
    print("Desktop (Base reference only — LoRA/TokMem not trained on desktop):")
    for sk in DESKTOP_SUBSETS:
        row = f"{sk:<22}"
        for m in args.methods:
            vals = grounding[m][sk]
            row += f"  {_fmt(vals):>16}" if vals else f"  {'excluded':>16}"
        print(row)
    print("=" * 80)

    # ── TokMem-specific routing analysis ─────────────────────────────────
    if routing.get("tokmem"):
        print(f"\nTokMem Routing Accuracy (4 tokens, random=25%): "
              f"{_fmt(routing['tokmem']).strip()}")
        if cond_ok.get("tokmem") and cond_bad.get("tokmem"):
            ok_m  = mean(cond_ok["tokmem"])  * 100
            bad_m = mean(cond_bad["tokmem"]) * 100
            print(f"TokMem Conditional Grounding (overall): "
                  f"route_ok={ok_m:.1f}%  route_wrong={bad_m:.1f}%  "
                  f"Δ={ok_m-bad_m:+.1f} pp")


if __name__ == "__main__":
    main()
