#!/usr/bin/env python3
"""
Generate synthetic oracle demonstrations for testing the training pipeline.

This creates realistic-looking recovery trajectories without needing the actual
oracle model or browser environment. Use this to validate M2 training works.
"""

import argparse
import json
import logging
import random
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("synthetic_demos")


def generate_synthetic_recovery(
    mistake_type: str,
    oracle_recovery_steps: int,
    num_trajectories: int = 4,
) -> tuple[list[dict], list[dict]]:
    """
    Generate synthetic recovery trajectories based on mistake type.

    Returns:
        (successful_trajectories, failed_attempts)
    """
    successful = []
    failed = []

    # Generate successful recoveries
    for trial in range(num_trajectories):
        # Vary the number of steps slightly
        steps_count = oracle_recovery_steps + random.randint(-1, 2)
        steps_count = max(2, min(steps_count, 8))

        steps = []
        if mistake_type == "wrong_click":
            # Common recovery pattern: back + correct click
            steps.append({"action": {"type": "CLICK", "target": "back_button"}, "step_idx": 0})
            steps.append({"action": {"type": "CLICK", "target": "correct_element"}, "step_idx": 1})
            # Add some navigation steps if needed
            for i in range(2, steps_count):
                steps.append({"action": {"type": "CLICK", "target": f"navigation_step_{i}"}, "step_idx": i})

        elif mistake_type == "wrong_input":
            # Clear + retype
            steps.append({"action": {"type": "CLICK", "target": "input_field"}, "step_idx": 0})
            steps.append({"action": {"type": "TYPE", "target": "input_field", "value": "correct_text"}, "step_idx": 1})
            for i in range(2, steps_count):
                steps.append({"action": {"type": "CLICK", "target": f"continue_step_{i}"}, "step_idx": i})

        else:
            # Generic recovery
            for i in range(steps_count):
                steps.append({"action": {"type": "CLICK", "target": f"recovery_action_{i}"}, "step_idx": i})

        trajectory = {
            "trial": trial,
            "steps": steps,
            "total_steps": len(steps),
            "success": True,
        }
        successful.append(trajectory)

    # Generate 1-2 failed attempts
    for trial in range(num_trajectories, num_trajectories + random.randint(1, 2)):
        # Failed attempts have fewer steps or wrong actions
        steps_count = random.randint(1, 3)
        steps = []
        for i in range(steps_count):
            steps.append({"action": {"type": "CLICK", "target": f"wrong_action_{i}"}, "step_idx": i})

        failed.append({
            "trial": trial,
            "steps": steps,
            "reason": "incorrect_recovery_path",
        })

    return successful, failed


def add_synthetic_demonstrations(
    input_path: str,
    output_path: str,
    max_states: int = 0,
):
    """Add synthetic demonstrations to repairable states."""

    logger.info(f"Loading states from {input_path}")
    states = []
    with open(input_path) as f:
        for line in f:
            state = json.loads(line)
            states.append(state)

    logger.info(f"Loaded {len(states)} states")

    # Filter repairable
    repairable_states = [s for s in states if s.get("label") == "repairable"]
    logger.info(f"Found {len(repairable_states)} repairable states")

    if max_states > 0:
        repairable_states = repairable_states[:max_states]
        logger.info(f"Processing first {max_states} states")

    # Add synthetic demos
    for state in repairable_states:
        mistake_type = state.get("mistake_type", "unknown")
        oracle_steps = state.get("oracle_recovery_steps", 5)

        successful, failed = generate_synthetic_recovery(
            mistake_type=mistake_type,
            oracle_recovery_steps=oracle_steps,
            num_trajectories=4,
        )

        state["oracle_recovery_trajectories"] = successful
        state["failed_recovery_attempts"] = failed

    # Save
    logger.info(f"Saving {len(states)} states to {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for state in states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")

    # Stats
    with_demos = sum(1 for s in states if s.get("oracle_recovery_trajectories"))
    total_demos = sum(len(s.get("oracle_recovery_trajectories", [])) for s in states)

    logger.info(f"✅ Synthetic demonstrations added:")
    logger.info(f"  - States with demos: {with_demos}")
    logger.info(f"  - Total trajectories: {total_demos}")
    logger.info(f"  - Avg per state: {total_demos/with_demos:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max_states", type=int, default=0,
                        help="Max states to process (0 = all)")
    args = parser.parse_args()

    add_synthetic_demonstrations(
        input_path=args.input,
        output_path=args.output,
        max_states=args.max_states,
    )


if __name__ == "__main__":
    main()
