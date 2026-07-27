#!/usr/bin/env python3
"""
R008: Generate equal-data control demonstrations.

Produces 752 training samples with the SAME number as repair_sft,
but using GENERIC (non-oracle-guided) recovery trajectories.
This ablates whether oracle demonstrations specifically help,
or whether any additional data of the same volume helps.
"""

import argparse
import json
import logging
import random
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("equal_data_control")


def generate_generic_recovery(oracle_recovery_steps: int, num_trajectories: int = 4) -> list:
    """
    Generic recovery: random forward actions, NOT conditioned on mistake type.
    This is the control: same data volume, no oracle guidance.
    """
    trajs = []
    for trial in range(num_trajectories):
        steps_count = oracle_recovery_steps + random.randint(-1, 2)
        steps_count = max(2, min(steps_count, 8))
        steps = []
        for i in range(steps_count):
            # Generic actions with no mistake-type knowledge
            action_type = random.choice(["CLICK", "TYPE", "SCROLL"])
            steps.append({
                "action": {"type": action_type, "target": f"generic_element_{i}"},
                "step_idx": i,
            })
        trajs.append({"trial": trial, "steps": steps, "total_steps": len(steps), "success": True})
    return trajs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Source data (with oracle demos)")
    parser.add_argument("--output", required=True, help="Output path for control data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    states = []
    with open(args.input) as f:
        for line in f:
            states.append(json.loads(line))

    repairable = [s for s in states if s.get("label") == "repairable"]
    logger.info(f"Loaded {len(states)} states, {len(repairable)} repairable")

    # Replace oracle trajectories with generic ones (same count per state)
    for state in repairable:
        oracle_steps = state.get("oracle_recovery_steps", 4)
        # Keep same number of trajectories as original for fair comparison
        original_count = len(state.get("oracle_recovery_trajectories", [])) or 4
        state["oracle_recovery_trajectories"] = generate_generic_recovery(
            oracle_recovery_steps=oracle_steps,
            num_trajectories=original_count,
        )
        state["failed_recovery_attempts"] = []

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for state in states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")

    total_demos = sum(len(s.get("oracle_recovery_trajectories", [])) for s in repairable)
    logger.info(f"Control data written: {len(repairable)} states, {total_demos} demos → {args.output}")


if __name__ == "__main__":
    main()
