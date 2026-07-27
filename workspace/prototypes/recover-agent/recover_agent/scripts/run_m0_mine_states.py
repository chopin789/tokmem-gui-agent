#!/usr/bin/env python3
"""
RecoverAgent Pilot: Mine mistake states from Mind2Web trajectories.

This is the M0 sanity experiment — mine ~100 repairable states from
Mind2Web evaluation data to verify the pipeline works.

Usage:
    python run_m0_mine_states.py \
        --benchmark mind2web \
        --data_path /gfs/space/private/xb/gui-agent/workspace/references/repos/comem-agent/CoMEM-Agent-Inference/Mind2Web/evaluation_data \
        --output_dir ./data/mined_states \
        --target_states 100 \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recover_agent.mining import (
    MistakeStateMiner,
    MistakeState,
    MistakeType,
    RepairabilityLabel,
    DifferentialSolvabilityFilter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("m0_mine")


def load_mind2web_tasks(data_path: str) -> list[dict]:
    """Load Mind2Web evaluation tasks."""
    tasks = []
    data_dir = Path(data_path)
    for json_file in sorted(data_dir.glob("*.json")):
        with open(json_file) as f:
            task = json.load(f)
            tasks.append(task)
    if not tasks:
        # Try JSONL format
        for jsonl_file in sorted(data_dir.glob("*.jsonl")):
            with open(jsonl_file) as f:
                for line in f:
                    tasks.append(json.loads(line))
    logger.info(f"Loaded {len(tasks)} Mind2Web tasks from {data_path}")
    return tasks


def simulate_base_agent_continuation(task: dict, step_index: int, n_trials: int = 3) -> float:
    """
    Simulate base agent continuation from a given step.

    In the full pipeline, this runs the actual base agent on a cloned environment.
    For the M0 pilot, we use a proxy: if the remaining trajectory has errors
    (based on ground truth), the base agent likely fails.

    Returns: estimated success rate
    """
    steps = task.get("actions", task.get("steps", []))
    remaining = len(steps) - step_index
    if remaining <= 0:
        return 1.0

    # Proxy: longer remaining = lower success probability
    # This is a placeholder — real implementation uses actual agent rollouts
    base_success_rate = max(0.1, 1.0 - remaining * 0.08)
    return base_success_rate


def simulate_oracle_recovery(task: dict, step_index: int, beam_width: int = 4) -> dict:
    """
    Simulate oracle recovery from a mistake state.

    In the full pipeline, this runs a stronger model with best-of-N search.
    For M0, we use a proxy based on task structure.

    Returns: dict with success_rate, shortest_recovery_steps, trajectories
    """
    steps = task.get("actions", task.get("steps", []))
    remaining = len(steps) - step_index

    # Proxy: oracle is stronger, so higher success rate
    oracle_success_rate = max(0.2, 1.0 - remaining * 0.04)
    recovery_steps = min(remaining, random.randint(2, 6))

    return {
        "success_rate": oracle_success_rate,
        "shortest_recovery_steps": recovery_steps,
        "successful_trajectories": [{"steps": [{"action": {"type": "recovery", "target": f"step_{i}"}} for i in range(recovery_steps)]}] if oracle_success_rate > 0.5 else [],
        "failed_trajectories": [],
    }


def mine_from_task(
    task: dict,
    benchmark: str,
    dsf: DifferentialSolvabilityFilter,
    branch_every_n: int = 3,
    seed: int = 42,
) -> list[MistakeState]:
    """Mine mistake states from a single task."""
    random.seed(seed)
    states = []

    task_id = task.get("annotation_id", task.get("task_id", "unknown"))
    goal = task.get("confirmed_task", task.get("goal", ""))
    steps = task.get("actions", task.get("steps", []))

    if not steps or not goal:
        return states

    for i in range(0, len(steps), branch_every_n):
        if i == 0:
            continue  # skip first step

        base_rate = simulate_base_agent_continuation(task, i)
        oracle_result = simulate_oracle_recovery(task, i)
        oracle_rate = oracle_result["success_rate"]

        label = dsf.label_state(base_rate, oracle_rate)

        # Determine mistake type from the action at this step
        action = steps[i] if isinstance(steps[i], dict) else {"type": "unknown"}
        action_type = action.get("operation", action.get("type", "")).lower()

        if "click" in action_type:
            mistake_type = MistakeType.WRONG_CLICK
        elif "type" in action_type or "input" in action_type:
            mistake_type = MistakeType.WRONG_INPUT
        elif "select" in action_type:
            mistake_type = MistakeType.WRONG_CLICK
        else:
            mistake_type = MistakeType.NAVIGATION_ERROR

        state = MistakeState(
            state_id=f"{task_id}_step{i}",
            benchmark=benchmark,
            task_id=task_id,
            task_goal=goal,
            step_index=i,
            total_steps=len(steps),
            screenshot_path="",
            action_history=[{"step": j, "action": steps[j] if isinstance(steps[j], dict) else {}} for j in range(i)],
            mistake_action=action if isinstance(action, dict) else {},
            mistake_type=mistake_type,
            source="counterfactual",
            base_continuation_success_rate=base_rate,
            oracle_recovery_success_rate=oracle_rate,
            label=label,
            oracle_recovery_trajectories=oracle_result.get("successful_trajectories", []),
            oracle_recovery_steps=oracle_result.get("shortest_recovery_steps"),
            failed_recovery_attempts=oracle_result.get("failed_trajectories", []),
            error_depth=1,
            remaining_budget=len(steps) - i,
        )
        states.append(state)

    return states


def main():
    parser = argparse.ArgumentParser(description="M0: Mine mistake states for RecoverAgent")
    parser.add_argument("--benchmark", type=str, default="mind2web")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./data/mined_states")
    parser.add_argument("--target_states", type=int, default=100)
    parser.add_argument("--branch_every_n", type=int, default=3)
    parser.add_argument("--base_fail_threshold", type=float, default=0.67)
    parser.add_argument("--oracle_success_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Load tasks
    tasks = load_mind2web_tasks(args.data_path)
    if not tasks:
        logger.error(f"No tasks found at {args.data_path}")
        sys.exit(1)

    # Initialize filter
    dsf = DifferentialSolvabilityFilter(
        base_fail_threshold=args.base_fail_threshold,
        oracle_success_threshold=args.oracle_success_threshold,
    )

    # Mine states
    all_states = []
    for task in tasks:
        states = mine_from_task(task, args.benchmark, dsf, args.branch_every_n, args.seed)
        all_states.extend(states)
        if len([s for s in all_states if s.label == RepairabilityLabel.REPAIRABLE]) >= args.target_states:
            break

    # Statistics
    nominal = sum(1 for s in all_states if s.label == RepairabilityLabel.NOMINAL)
    repairable = sum(1 for s in all_states if s.label == RepairabilityLabel.REPAIRABLE)
    irrecoverable = sum(1 for s in all_states if s.label == RepairabilityLabel.IRRECOVERABLE)

    logger.info(f"Mined {len(all_states)} total states:")
    logger.info(f"  nominal: {nominal}")
    logger.info(f"  repairable: {repairable}")
    logger.info(f"  irrecoverable: {irrecoverable}")

    # Save
    output_path = Path(args.output_dir) / f"{args.benchmark}_mined_states.jsonl"
    miner = MistakeStateMiner({"mining": vars(args)})
    miner.save_states(all_states, str(output_path))

    # Save summary
    summary = {
        "benchmark": args.benchmark,
        "total_tasks_scanned": len(tasks),
        "total_states_mined": len(all_states),
        "nominal": nominal,
        "repairable": repairable,
        "irrecoverable": irrecoverable,
        "target": args.target_states,
        "seed": args.seed,
    }
    summary_path = Path(args.output_dir) / f"{args.benchmark}_mining_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Summary saved to {summary_path}")

    # M0 gate check
    if repairable >= args.target_states * 0.5:
        logger.info("✅ M0 GATE PASSED: sufficient repairable states mined")
    else:
        logger.warning(f"⚠️ M0 GATE WARNING: only {repairable} repairable states "
                       f"(target: {args.target_states})")


if __name__ == "__main__":
    main()
