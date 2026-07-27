#!/usr/bin/env python3
"""
Programmatic audit of contextual oracle demo quality.

For each demonstration step in the contextual training set, classify the
target as one of:
  - history_derived: the element name appears in this state's action history
  - goal_derived: a token from the task_goal appears in the target
  - boilerplate: matches one of the NAV/SEARCH/FORM stock pools
  - other: novel string not derivable from state context

Reports per-class fractions across all 492 contextual demos.

Usage:
    python audit_contextual_demos.py \
        --input data/mined_states/mind2web_train_reduced_contextual.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import re


NAV_POOL = {
    "back", "go back", "previous", "home", "cancel", "return", "close",
    "menu", "undo", "clear", "reset", "dismiss",
}
SEARCH_POOL = {"search", "filter", "apply", "category", "keywords"}
FORM_POOL = {"text field", "submit", "dropdown", "email", "agree", "next"}


def normalize(name: str) -> str:
    if not name:
        return ""
    n = name.lower().strip()
    n = re.sub(r"^\[\w+\]\s*", "", n)
    n = re.sub(r"\s*->\s*\w+.*$", "", n)
    return n.strip()


def history_names(state: dict) -> set:
    hist = state.get("action_history", []) or []
    return {normalize(a.get("target", "")) for a in hist if a.get("target")}


def classify_target(target: str, state: dict) -> str:
    n = normalize(target)
    if not n:
        return "empty"
    if n in NAV_POOL:
        return "boilerplate_nav"
    if n in SEARCH_POOL:
        return "boilerplate_search"
    if n in FORM_POOL:
        return "boilerplate_form"
    if n in history_names(state):
        return "history_derived"
    goal = (state.get("task_goal", "") or "").lower()
    if any(token in goal for token in n.split() if len(token) > 3):
        return "goal_derived"
    return "other"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--sample_size", type=int, default=50,
                   help="Per-state sample size for written audit lines")
    args = p.parse_args()

    classes = Counter()
    type_dist = Counter()
    per_state_first_step_class = Counter()
    examples = {"history_derived": [], "goal_derived": [], "boilerplate_nav": [],
                "boilerplate_search": [], "boilerplate_form": [], "other": []}

    with open(args.input) as f:
        for line in f:
            state = json.loads(line)
            if state.get("label") != "repairable":
                continue
            for traj in state.get("oracle_recovery_trajectories", []):
                steps = traj.get("steps", [])
                if not steps:
                    continue
                # Audit first 2 key steps; reviewer flagged these as the
                # only ones that matter for grounding.
                for idx, step in enumerate(steps[:2]):
                    action = step.get("action", {})
                    cls = classify_target(action.get("target", ""), state)
                    classes[cls] += 1
                    type_dist[action.get("type", "?")] += 1
                    if idx == 0:
                        per_state_first_step_class[cls] += 1
                    if cls in examples and len(examples[cls]) < 3:
                        examples[cls].append({
                            "state_id": state.get("state_id"),
                            "step_idx": idx,
                            "target": action.get("target", ""),
                            "task_goal": (state.get("task_goal", "") or "")[:80],
                        })

    total_keysteps = sum(classes.values())
    out = {
        "total_keysteps_audited": total_keysteps,
        "class_distribution": {k: round(v / total_keysteps, 3) for k, v in classes.items()},
        "first_step_class": {k: round(v / max(sum(per_state_first_step_class.values()), 1), 3)
                             for k, v in per_state_first_step_class.items()},
        "action_type_distribution": dict(type_dist),
        "click_fraction": round(type_dist.get("CLICK", 0) / max(total_keysteps, 1), 3),
        "examples": examples,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
