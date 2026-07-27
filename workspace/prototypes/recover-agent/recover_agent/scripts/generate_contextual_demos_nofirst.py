#!/usr/bin/env python3
"""
Causal ablation variant of generate_contextual_demos.py.

Replaces the hardcoded NAV-boilerplate first step with a history-derived
or goal-derived first step (when available), to test whether the
99.2% boilerplate first-step dominance in the original contextual demos
is what the SFT model learns instead of contextual grounding.

If no history element is available for a state, falls back to a goal-token
element. If neither, falls back to NAV (only as last resort).

Usage:
    python generate_contextual_demos_nofirst.py \
        --input data/mined_states/mind2web_train_reduced.jsonl \
        --output data/mined_states/mind2web_train_reduced_contextual_nofirst.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("contextual_demos_nofirst")


def extract_element_name(target_str: str) -> str:
    if not target_str:
        return "element"
    name = re.sub(r"\s*->\s*\w+$", "", target_str).strip()
    name = re.sub(r"^\[\w+\]\s*", "", name).strip()
    return name if name else "element"


def extract_element_type(target_str: str) -> str:
    m = re.match(r"^\[(\w+)\]", target_str or "")
    return m.group(1) if m else "element"


def get_context_elements(state: dict) -> dict:
    history = state.get("action_history", [])
    mistake = state.get("mistake_action", {})
    goal = state.get("task_goal", "")

    history_elements = []
    for a in history:
        t = a.get("target", "")
        if t:
            history_elements.append({
                "raw": t,
                "name": extract_element_name(t),
                "type": extract_element_type(t),
                "action_type": a.get("type", "CLICK"),
            })
    mistake_elem = {
        "raw": mistake.get("target", ""),
        "name": extract_element_name(mistake.get("target", "")),
        "type": extract_element_type(mistake.get("target", "")),
    }
    correct_candidates = [e for e in history_elements if e["name"] != mistake_elem["name"]]
    return {
        "goal": goal,
        "history_elements": history_elements,
        "mistake_elem": mistake_elem,
        "correct_candidates": correct_candidates,
    }


# Same pools as the original generator
NAV_ELEMENTS = [
    "[button] Back", "[link] Go Back", "[button] Previous",
    "[link] Home", "[button] Cancel", "[link] Return",
    "[button] Close", "[link] Menu", "[button] Undo",
    "[button] Clear", "[link] Reset", "[button] Dismiss",
]
SEARCH_ELEMENTS = [
    "[input] Search", "[button] Search", "[input] Filter",
    "[button] Apply", "[select] Category", "[input] Keywords",
]
FORM_ELEMENTS = [
    "[input] Text field", "[button] Submit", "[select] Dropdown",
    "[input] Email", "[checkbox] Agree", "[button] Next",
]


def first_step_history_or_goal(ctx: dict) -> dict | None:
    """Return a (type, target) for a history-derived first step, else None."""
    if ctx["correct_candidates"]:
        c = random.choice(ctx["correct_candidates"])
        return {"type": "CLICK", "target": f"[{c['type']}] {c['name']}"}
    # Goal-token fallback: pick the longest non-stop token in the goal.
    tokens = [t for t in (ctx["goal"] or "").split() if len(t) > 4 and t.isalpha()]
    if tokens:
        return {"type": "CLICK", "target": f"[link] {random.choice(tokens)}"}
    return None


def generate_contextual_recovery(state, mistake_type, oracle_recovery_steps, num_trajectories=4):
    ctx = get_context_elements(state)
    successful = []
    failed = []

    for trial in range(num_trajectories):
        steps_count = oracle_recovery_steps + random.randint(-1, 2)
        steps_count = max(2, min(steps_count, 8))
        steps: list[dict] = []

        # Step 1: history- or goal-derived (NEW), fallback NAV
        first = first_step_history_or_goal(ctx)
        if first is None:
            first = {"type": "CLICK", "target": random.choice(NAV_ELEMENTS[:6])}
        steps.append({"action": first, "step_idx": 0})

        # Step 2+: as before, mostly history-derived + NAV fillers
        if mistake_type == "wrong_click":
            if ctx["correct_candidates"]:
                correct = random.choice(ctx["correct_candidates"])
                steps.append({"action": {"type": "CLICK",
                                         "target": f"[{correct['type']}] {correct['name']}"},
                              "step_idx": 1})
            for i in range(len(steps), steps_count):
                pool = NAV_ELEMENTS + SEARCH_ELEMENTS
                if ctx["correct_candidates"]:
                    c = random.choice(ctx["correct_candidates"])
                    pool.append(f"[{c['type']}] {c['name']}")
                steps.append({"action": {"type": "CLICK", "target": random.choice(pool)},
                              "step_idx": i})
        elif mistake_type == "wrong_input":
            if ctx["history_elements"]:
                field = random.choice(
                    [e for e in ctx["history_elements"] if e["action_type"] == "TYPE"]
                    or ctx["history_elements"]
                )
                field_target = f"[input] {field['name']}"
            else:
                field_target = random.choice(FORM_ELEMENTS[:3])
            if len(steps) < 2:
                steps.append({"action": {"type": "TYPE", "target": field_target,
                                         "value": " ".join(ctx["goal"].split()[-3:])},
                              "step_idx": 1})
            for i in range(len(steps), steps_count):
                steps.append({"action": {"type": "CLICK",
                                         "target": random.choice(FORM_ELEMENTS + NAV_ELEMENTS)},
                              "step_idx": i})
        else:
            for i in range(len(steps), steps_count):
                pool = NAV_ELEMENTS + SEARCH_ELEMENTS + FORM_ELEMENTS
                if ctx["correct_candidates"]:
                    c = random.choice(ctx["correct_candidates"])
                    pool.append(f"[{c['type']}] {c['name']}")
                steps.append({"action": {"type": random.choice(["CLICK", "CLICK", "CLICK", "SCROLL"]),
                                         "target": random.choice(pool)},
                              "step_idx": i})

        successful.append({"trial": trial, "steps": steps,
                           "total_steps": len(steps), "success": True})

    for trial in range(num_trajectories, num_trajectories + random.randint(1, 2)):
        steps_count = random.randint(1, 3)
        steps = [{"action": {"type": "CLICK",
                              "target": f"[{random.choice(['div','span','img'])}] "
                                        f"{random.choice(['Ad','Banner','Footer','Sidebar'])} item"},
                  "step_idx": i} for i in range(steps_count)]
        failed.append({"trial": trial, "steps": steps, "reason": "incorrect_recovery_path"})

    return successful, failed


def process(input_path, output_path, seed=42):
    random.seed(seed)
    states = []
    with open(input_path) as f:
        for line in f:
            states.append(json.loads(line))
    repairable = [s for s in states if s.get("label") == "repairable"]
    logger.info(f"Loaded {len(states)} states, {len(repairable)} repairable")
    for state in repairable:
        successful, failed = generate_contextual_recovery(
            state, state.get("mistake_type", "unknown"),
            state.get("oracle_recovery_steps", 5), num_trajectories=4,
        )
        state["oracle_recovery_trajectories"] = successful
        state["failed_recovery_attempts"] = failed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for state in states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")
    logger.info(f"Wrote {len(repairable)} states with no-first-NAV demos to {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    process(args.input, args.output, args.seed)


if __name__ == "__main__":
    main()
