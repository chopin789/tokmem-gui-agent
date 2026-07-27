#!/usr/bin/env python3
"""
Trivial no-training heuristic baseline.

Recovery plan for any repairable state:
  step 1: "[button] Back"
  step 2: highest-overlap target from the state's action_history
          (the element name that shares the most tokens with the
           task_goal)
  step 3+: top-frequency NAV elements (Cancel, Search, Home, ...)

Reads test states and emits an `eval_details.jsonl` compatible with
`run_strict_reeval_robust.py`. No GPU, no model.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import re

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


def best_history_target(state: dict) -> str:
    """Pick history target with most token overlap with task_goal."""
    history = state.get("action_history", []) or []
    goal = (state.get("task_goal", "") or "").lower()
    goal_tokens = {t for t in goal.split() if len(t) > 3}

    best, best_score = None, -1
    for a in history:
        t = a.get("target", "")
        n = normalize(t)
        if not n:
            continue
        toks = {x for x in n.split() if len(x) > 3}
        score = len(toks & goal_tokens)
        if score > best_score:
            best_score = score
            best = t
    return best or "[link] Home"


def heuristic_plan(state: dict, budget: int) -> list[dict]:
    plan: list[dict] = [{"type": "CLICK", "target": "[button] Back"}]
    plan.append({"type": "CLICK", "target": best_history_target(state)})
    for i, fb in enumerate(NAV_FALLBACK):
        if len(plan) >= budget:
            break
        plan.append({"type": "CLICK", "target": fb})
    return plan[:budget]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_data", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--budgets", default="5,8")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]

    states = []
    with open(args.test_data) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") == "repairable":
                states.append(d)

    rows = []
    for state in states:
        for b in budgets:
            plan = heuristic_plan(state, b)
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
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {out_dir/'eval_details.jsonl'}")


if __name__ == "__main__":
    main()
