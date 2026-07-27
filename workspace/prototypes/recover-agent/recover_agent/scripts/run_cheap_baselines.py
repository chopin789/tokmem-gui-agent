#!/usr/bin/env python3
"""
Cheap-baseline ablations of `run_trivial_heuristic.py`.

Decomposes what drives the heuristic's strength on clean101:
  - history_only : drop Back + nav fallbacks; only ranked action_history elements
  - freq_only    : drop Back + history; only top-frequency nav fallbacks
  - bm25_history : Back + BM25(history|goal) + nav fallbacks
  - back_only    : single-step Back, then pad with empty actions

Each writes an `eval_details.jsonl` compatible with `run_strict_reeval_robust.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

NAV_FALLBACK = [
    "[button] Cancel", "[button] Search", "[link] Home",
    "[link] Return", "[button] Clear", "[link] Menu",
]


def normalize(name: str) -> str:
    if not name:
        return ""
    n = name.lower().strip()
    n = re.sub(r"^\[\w+\]\s*", "", n)
    n = re.sub(r"\s*->\s*\w+.*$", "", n)
    return n.strip()


def tokenize(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(t) > 2]


def history_targets(state: dict) -> list[str]:
    return [a.get("target", "") for a in (state.get("action_history") or []) if a.get("target")]


def rank_history_overlap(state: dict) -> list[str]:
    """Token-overlap ranking — same scorer used by trivial_heuristic but returns a full ranked list."""
    goal_tokens = set(tokenize(state.get("task_goal", "")))
    scored = []
    for t in history_targets(state):
        n = normalize(t)
        toks = set(tokenize(n))
        scored.append((len(toks & goal_tokens), t))
    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored]


def rank_history_bm25(state: dict, k1: float = 1.5, b: float = 0.75) -> list[str]:
    """BM25 ranking of history element-strings against the task goal as query."""
    docs = [tokenize(normalize(t)) for t in history_targets(state)]
    if not docs:
        return []
    query = tokenize(state.get("task_goal", ""))
    if not query:
        return history_targets(state)
    avgdl = sum(len(d) for d in docs) / len(docs)
    df = Counter()
    for d in docs:
        for tok in set(d):
            df[tok] += 1
    n_docs = len(docs)
    scored = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        score = 0.0
        dl = len(d)
        for q in query:
            if q not in tf:
                continue
            idf = math.log(1 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
            num = tf[q] * (k1 + 1)
            den = tf[q] + k1 * (1 - b + b * dl / max(avgdl, 1e-9))
            score += idf * num / max(den, 1e-9)
        scored.append((score, history_targets(state)[i]))
    scored.sort(key=lambda x: -x[0])
    return [t for _, t in scored]


def history_only_plan(state: dict, budget: int) -> list[dict]:
    targets = rank_history_overlap(state)
    if not targets:
        targets = ["[link] Home"]
    plan = []
    i = 0
    while len(plan) < budget:
        plan.append({"type": "CLICK", "target": targets[i % len(targets)]})
        i += 1
    return plan


def freq_only_plan(_: dict, budget: int) -> list[dict]:
    plan = []
    i = 0
    while len(plan) < budget:
        plan.append({"type": "CLICK", "target": NAV_FALLBACK[i % len(NAV_FALLBACK)]})
        i += 1
    return plan


def bm25_plan(state: dict, budget: int) -> list[dict]:
    plan = [{"type": "CLICK", "target": "[button] Back"}]
    bm25 = rank_history_bm25(state)
    if bm25:
        plan.append({"type": "CLICK", "target": bm25[0]})
    for fb in NAV_FALLBACK:
        if len(plan) >= budget:
            break
        plan.append({"type": "CLICK", "target": fb})
    return plan[:budget]


def back_only_plan(_: dict, budget: int) -> list[dict]:
    plan = [{"type": "CLICK", "target": "[button] Back"}]
    while len(plan) < budget:
        plan.append({"type": "CLICK", "target": "[button] Back"})
    return plan


VARIANTS = {
    "history_only": history_only_plan,
    "freq_only": freq_only_plan,
    "bm25_history": bm25_plan,
    "back_only": back_only_plan,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_data", required=True)
    p.add_argument("--output_root", required=True,
                   help="Each variant writes to <root>/<variant>/eval_details.jsonl")
    p.add_argument("--budgets", default="5,8")
    p.add_argument("--variants", default=",".join(VARIANTS.keys()))
    args = p.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    states = []
    with open(args.test_data) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") == "repairable":
                states.append(d)

    for variant in variants:
        if variant not in VARIANTS:
            print(f"skip unknown variant: {variant}")
            continue
        plan_fn = VARIANTS[variant]
        out_dir = out_root / variant
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for state in states:
            for b in budgets:
                plan = plan_fn(state, b)
                text = "\n".join(
                    f"Recovery step {i+1}: {a['type']} on {a['target']}"
                    for i, a in enumerate(plan)
                )
                rows.append({
                    "state_id": state["state_id"],
                    "budget": b,
                    "generated_text": text,
                    "num_actions_generated": len(plan),
                })
        with open(out_dir / "eval_details.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[{variant}] wrote {len(rows)} rows -> {out_dir}/eval_details.jsonl")


if __name__ == "__main__":
    main()
