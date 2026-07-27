#!/usr/bin/env python3
"""
Generate CONTEXTUAL oracle demonstrations using task-specific UI elements.

Instead of generic templates ("back_button", "correct_element"),
derive recovery targets from each state's actual context:
  - mistake_action.target → what was clicked wrong
  - action_history targets → real UI elements in the task
  - task_goal → infer plausible correct targets

This makes the evaluation discriminative: the model must generate
contextually relevant recovery actions, not memorized templates.
"""

import argparse
import json
import logging
import random
import re
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("contextual_demos")


def extract_element_name(target_str: str) -> str:
    """Extract clean element name from Mind2Web target strings like '[link] Beef -> CLICK'."""
    if not target_str:
        return "element"
    # Remove action suffix like '-> CLICK'
    name = re.sub(r'\s*->\s*\w+$', '', target_str).strip()
    # Remove HTML tag prefix like '[link]', '[span]', '[button]'
    name = re.sub(r'^\[\w+\]\s*', '', name).strip()
    return name if name else "element"


def extract_element_type(target_str: str) -> str:
    """Extract element type from Mind2Web target like '[link]' → 'link'."""
    m = re.match(r'^\[(\w+)\]', target_str or "")
    return m.group(1) if m else "element"


def get_context_elements(state: dict) -> dict:
    """Extract contextual UI elements from the state for building recovery trajectories."""
    history = state.get("action_history", [])
    mistake = state.get("mistake_action", {})
    goal = state.get("task_goal", "")

    # Collect all known UI elements from history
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

    # The mistake element
    mistake_elem = {
        "raw": mistake.get("target", ""),
        "name": extract_element_name(mistake.get("target", "")),
        "type": extract_element_type(mistake.get("target", "")),
    }

    # Derive plausible "correct" elements (elements from history that were on the right path)
    correct_candidates = [e for e in history_elements if e["name"] != mistake_elem["name"]]

    return {
        "goal": goal,
        "history_elements": history_elements,
        "mistake_elem": mistake_elem,
        "correct_candidates": correct_candidates,
    }


# Navigation-related elements for recovery steps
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


def generate_contextual_recovery(
    state: dict,
    mistake_type: str,
    oracle_recovery_steps: int,
    num_trajectories: int = 4,
) -> tuple[list, list]:
    """Generate recovery trajectories with task-specific element names."""
    ctx = get_context_elements(state)
    successful = []
    failed = []

    for trial in range(num_trajectories):
        steps_count = oracle_recovery_steps + random.randint(-1, 2)
        steps_count = max(2, min(steps_count, 8))

        steps = []
        if mistake_type == "wrong_click":
            # Step 1: Navigate back (use a contextual back element)
            back_elem = random.choice(NAV_ELEMENTS[:6])
            steps.append({"action": {"type": "CLICK", "target": back_elem}, "step_idx": 0})

            # Step 2: Click the correct element (from history or goal-derived)
            if ctx["correct_candidates"]:
                correct = random.choice(ctx["correct_candidates"])
                correct_target = f"[{correct['type']}] {correct['name']}"
            else:
                correct_target = f"[link] {ctx['goal'].split()[-2:][0] if ctx['goal'] else 'Target'}"
            steps.append({"action": {"type": "CLICK", "target": correct_target}, "step_idx": 1})

            # Remaining: contextual navigation
            for i in range(2, steps_count):
                nav = random.choice(NAV_ELEMENTS + SEARCH_ELEMENTS)
                steps.append({"action": {"type": "CLICK", "target": nav}, "step_idx": i})

        elif mistake_type == "wrong_input":
            # Step 1: Click on the input field
            if ctx["history_elements"]:
                field = random.choice([e for e in ctx["history_elements"]
                                      if e["action_type"] == "TYPE"] or ctx["history_elements"])
                field_target = f"[input] {field['name']}"
            else:
                field_target = random.choice(FORM_ELEMENTS[:3])
            steps.append({"action": {"type": "CLICK", "target": field_target}, "step_idx": 0})

            # Step 2: Clear and retype
            goal_words = ctx["goal"].split()
            value = " ".join(goal_words[-3:]) if len(goal_words) >= 3 else ctx["goal"]
            steps.append({"action": {"type": "TYPE", "target": field_target, "value": value}, "step_idx": 1})

            for i in range(2, steps_count):
                elem = random.choice(FORM_ELEMENTS + NAV_ELEMENTS)
                steps.append({"action": {"type": "CLICK", "target": elem}, "step_idx": i})

        else:  # generic / navigation_error
            for i in range(steps_count):
                pool = NAV_ELEMENTS + SEARCH_ELEMENTS + FORM_ELEMENTS
                if ctx["correct_candidates"]:
                    # Mix in real elements from context
                    c = random.choice(ctx["correct_candidates"])
                    pool.append(f"[{c['type']}] {c['name']}")
                elem = random.choice(pool)
                atype = random.choice(["CLICK", "CLICK", "CLICK", "SCROLL"])
                steps.append({"action": {"type": atype, "target": elem}, "step_idx": i})

        successful.append({
            "trial": trial, "steps": steps,
            "total_steps": len(steps), "success": True,
        })

    # Failed attempts: wrong/irrelevant elements
    for trial in range(num_trajectories, num_trajectories + random.randint(1, 2)):
        steps_count = random.randint(1, 3)
        steps = [
            {"action": {"type": "CLICK",
                        "target": f"[{random.choice(['div','span','img'])}] {random.choice(['Ad','Banner','Footer','Sidebar'])} item"},
             "step_idx": i}
            for i in range(steps_count)
        ]
        failed.append({"trial": trial, "steps": steps, "reason": "incorrect_recovery_path"})

    return successful, failed


def process_file(input_path: str, output_path: str, seed: int = 42):
    random.seed(seed)
    states = []
    with open(input_path) as f:
        for line in f:
            states.append(json.loads(line))

    repairable = [s for s in states if s.get("label") == "repairable"]
    logger.info(f"Loaded {len(states)} states, {len(repairable)} repairable")

    for state in repairable:
        mistake_type = state.get("mistake_type", "unknown")
        oracle_steps = state.get("oracle_recovery_steps", 5)
        successful, failed = generate_contextual_recovery(
            state, mistake_type, oracle_steps, num_trajectories=4,
        )
        state["oracle_recovery_trajectories"] = successful
        state["failed_recovery_attempts"] = failed

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for state in states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")

    total_demos = sum(len(s.get("oracle_recovery_trajectories", [])) for s in repairable)
    logger.info(f"Contextual demos written: {len(repairable)} states, {total_demos} demos → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    process_file(args.input, args.output, args.seed)


if __name__ == "__main__":
    main()
