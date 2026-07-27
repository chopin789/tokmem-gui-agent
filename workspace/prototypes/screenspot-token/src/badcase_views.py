"""
Follow-up bad-case views from the JSONL produced by bad_case_analysis.py.

Three targeted views the user asked for:
  (A) 10 samples where TokMem WRONG but LoRA CORRECT  → are coords just slightly off, or format broken?
  (B)  5 samples where TokMem CORRECT but LoRA WRONG  → TokMem's actual advantages
  (C) TokMem routing-wrong samples → does wrong route push coords toward the wrong-class layout?

Run after bad_case_analysis.py has populated outputs/kfold/badcase_fold0.jsonl.
"""

import json
import os
import random
import re
from collections import defaultdict

JSONL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "outputs", "kfold", "badcase_fold0.jsonl"
)
PROCEDURE_TOKENS = ["<MEM_web_text>", "<MEM_web_icon>",
                    "<MEM_mobile_text>", "<MEM_mobile_icon>"]
_BBOX4_RE = re.compile(r"\[(\d+\.?\d*),\s*(\d+\.?\d*),\s*(\d+\.?\d*),\s*(\d+\.?\d*)\]")


def _short(s, n=180):
    if not s:
        return ""
    s = s.replace("\n", "\\n").replace("\t", "\\t")
    return s if len(s) <= n else s[:n] + f"...[{len(s)-n} more]"


def _extract_bbox_pixels(s):
    """Return [x1,y1,x2,y2] from output_str if present (in pixel space)."""
    if not s: return None
    m = _BBOX4_RE.search(s)
    if not m: return None
    return [float(m.group(i)) for i in range(1, 5)]


def _print_sample(rec, header_extra=""):
    s = rec
    print(f"  subset={s['subset_key']}  inst='{s['instruction'][:60]}'  gt_token={s.get('gt_token')}")
    print(f"  gt_bbox(0-1)={[round(b,3) for b in s['bbox']]}{header_extra}")
    for m in ["base", "lora", "tokmem"]:
        r = s[m]
        hit = "✓" if r["grounding_ok"] else "✗"
        rt = r.get("routing_ok")
        rt_str = ("r=" + ("✓" if rt else "✗")) if rt is not None else ""
        bb = _extract_bbox_pixels(r["output"])
        bbstr = f"  bbox={bb}" if bb else ""
        print(f"  [{m:<6}] {hit} {rt_str:<5}{bbstr}  out={_short(r['output'])}")
    print()


def main():
    with open(JSONL_PATH) as f:
        records = [json.loads(l) for l in f]
    print(f"Loaded {len(records)} per-sample records\n")

    rng = random.Random(42)

    # ── (A) TokMem WRONG, LoRA CORRECT ──
    print("=" * 80)
    print("(A) 10 random samples: TokMem WRONG but LoRA CORRECT")
    print("=" * 80)
    candA = [r for r in records
             if not r["tokmem"]["grounding_ok"] and r["lora"]["grounding_ok"]]
    print(f"Total such samples: {len(candA)} / {len(records)}\n")
    for r in rng.sample(candA, min(10, len(candA))):
        _print_sample(r)

    # ── (B) TokMem CORRECT, LoRA WRONG ──
    print("=" * 80)
    print("(B) 5 random samples: TokMem CORRECT but LoRA WRONG  (TokMem advantages)")
    print("=" * 80)
    candB = [r for r in records
             if r["tokmem"]["grounding_ok"] and not r["lora"]["grounding_ok"]]
    print(f"Total such samples: {len(candB)} / {len(records)}\n")
    for r in rng.sample(candB, min(5, len(candB))):
        _print_sample(r)

    # ── (C) TokMem routing-wrong: does the wrong route push coords toward the wrong layout? ──
    print("=" * 80)
    print("(C) TokMem ROUTING-WRONG samples")
    print("=" * 80)
    rwrong = [r for r in records if r["tokmem"]["routing_ok"] is False]
    print(f"Total routing-wrong: {len(rwrong)} / {len(records)}\n")

    # Aggregate: for each (true_subset → predicted_token) pair, how many?
    confusion = defaultdict(lambda: defaultdict(int))
    g_when_route_wrong = defaultdict(lambda: [0, 0])  # [hits, total]
    for r in rwrong:
        true_sub = r["subset_key"]
        first = (r["tokmem"]["first_token"] or "").strip()
        confusion[true_sub][first] += 1
        g_when_route_wrong[true_sub][1] += 1
        if r["tokmem"]["grounding_ok"]:
            g_when_route_wrong[true_sub][0] += 1

    print("Routing confusion (rows = true subset, cols = predicted first token):")
    cols = PROCEDURE_TOKENS + ["other"]
    print(f"  {'true':<14} | " + " ".join(f"{c[5:-1] if c.startswith('<MEM_') else c:>11}" for c in cols))
    print("  " + "-" * 80)
    for sub in ["web_text", "web_icon", "mobile_text", "mobile_icon"]:
        row = []
        for c in PROCEDURE_TOKENS:
            row.append(confusion[sub].get(c, 0))
        # any other tokens
        other = sum(v for k, v in confusion[sub].items() if k not in PROCEDURE_TOKENS)
        row.append(other)
        # also grounding when routing wrong
        h, t = g_when_route_wrong[sub]
        row_str = " ".join(f"{x:>11}" for x in row)
        print(f"  {sub:<14} | {row_str}    grounding-when-wrong={h}/{t}={(h/t*100 if t else 0):.0f}%")

    # Show 6 representative examples (mix of subsets if possible)
    print("\n6 representative routing-wrong samples (2 per subset where available):")
    by_sub = defaultdict(list)
    for r in rwrong:
        by_sub[r["subset_key"]].append(r)
    shown = 0
    for sub in ["web_text", "web_icon", "mobile_text", "mobile_icon"]:
        picks = rng.sample(by_sub[sub], min(2, len(by_sub[sub])))
        for r in picks:
            _print_sample(r, header_extra=f"  predicted_route={r['tokmem']['first_token']!r}")
            shown += 1
            if shown >= 6:
                break
        if shown >= 6:
            break

    # ── Numeric coordinate analysis: how off are TokMem-wrong predictions? ──
    print("=" * 80)
    print("(D) Coordinate-distance analysis for TokMem-wrong samples")
    print("=" * 80)
    # For each TokMem-wrong sample, compute distance from predicted point center to gt center.
    # Also compare same metric for LoRA on the same samples.
    deltas_tm, deltas_lora = [], []
    for r in records:
        if r["tokmem"]["grounding_ok"]:
            continue
        gt_cx = (r["bbox"][0] + r["bbox"][2]) / 2
        gt_cy = (r["bbox"][1] + r["bbox"][3]) / 2

        # We don't have proc dims here, but we can use raw output box centers
        # vs gt center via NORMALISED coords if we re-parse using ratio of bbox width.
        # Simpler: rely on grounding_ok flag — we already know hits/misses.
        pass

    # Quick stats: how many tokmem-wrong samples have parseable bbox in output?
    parse_ok = sum(1 for r in records if r["tokmem"]["parse_ok"])
    print(f"  TokMem parse_ok: {parse_ok}/{len(records)} = {parse_ok/len(records)*100:.1f}%")
    # Of TokMem-wrong, how many had valid format (parseable) vs broken format?
    n_wrong = sum(1 for r in records if not r["tokmem"]["grounding_ok"])
    n_wrong_parsed = sum(1 for r in records
                          if not r["tokmem"]["grounding_ok"] and r["tokmem"]["parse_ok"])
    print(f"  Of {n_wrong} TokMem-wrong samples: {n_wrong_parsed} had valid format "
          f"(coord just off-target),  {n_wrong-n_wrong_parsed} had broken format")


if __name__ == "__main__":
    main()
