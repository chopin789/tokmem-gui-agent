#!/usr/bin/env python3
"""
RecoverAgent: Evaluate recovery methods on RepairBench.

Runs all baselines and the repair policy on RepairBench states,
computes metrics, and outputs comparison tables.

Usage:
    python run_eval_repairbench.py \
        --repairbench_path ./data/repairbench/repairbench.jsonl \
        --methods base_continuation,reflection,backtracking,replanning,repair_sft,repair_dpo \
        --output_dir ./outputs/repairbench_eval \
        --seed 42
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recover_agent.evaluation import RecoveryResult, RecoveryEvaluator
from recover_agent.mining import MistakeStateMiner, RepairabilityLabel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("eval_repairbench")


# ---- Baseline method stubs ----
# In the full implementation, each method wraps an actual agent.
# Here we define the interface; real implementations plug in via --method_config.

def run_base_continuation(state, config) -> RecoveryResult:
    """Baseline B1: frozen base agent continues from mistake state."""
    # Placeholder — real implementation runs base agent on cloned env
    return RecoveryResult(
        state_id=state["state_id"],
        method="base_continuation",
        success=False,  # placeholder
        steps_taken=state.get("remaining_budget", 10),
        budget=config.get("budget", 8),
        progress_retained=0.82,
        mistake_type=state.get("mistake_type", "unknown"),
        error_depth=state.get("error_depth", 1),
        benchmark=state.get("benchmark", "unknown"),
    )


def run_reflection_retry(state, config) -> RecoveryResult:
    """Baseline B4: Reflexion-style text critique + replan."""
    return RecoveryResult(
        state_id=state["state_id"],
        method="reflection_retry",
        success=False,
        steps_taken=state.get("remaining_budget", 10),
        budget=config.get("budget", 8),
        progress_retained=0.15,  # reflection restarts, loses progress
        mistake_type=state.get("mistake_type", "unknown"),
        error_depth=state.get("error_depth", 1),
        benchmark=state.get("benchmark", "unknown"),
    )


def run_backtracking(state, config) -> RecoveryResult:
    """Baseline B3: undo last N actions."""
    return RecoveryResult(
        state_id=state["state_id"],
        method="backtracking",
        success=False,
        steps_taken=state.get("remaining_budget", 10),
        budget=config.get("budget", 8),
        progress_retained=0.0,  # backtracking loses all post-checkpoint progress
        mistake_type=state.get("mistake_type", "unknown"),
        error_depth=state.get("error_depth", 1),
        benchmark=state.get("benchmark", "unknown"),
    )


def run_replanning(state, config) -> RecoveryResult:
    """Baseline B5: re-prompt base agent with larger budget."""
    return RecoveryResult(
        state_id=state["state_id"],
        method="replanning",
        success=False,
        steps_taken=state.get("remaining_budget", 10),
        budget=config.get("budget", 8),
        progress_retained=0.25,
        mistake_type=state.get("mistake_type", "unknown"),
        error_depth=state.get("error_depth", 1),
        benchmark=state.get("benchmark", "unknown"),
    )


METHOD_REGISTRY = {
    "base_continuation": run_base_continuation,
    "reflection": run_reflection_retry,
    "backtracking": run_backtracking,
    "replanning": run_replanning,
    # repair_sft and repair_dpo are loaded dynamically from checkpoints
}


def main():
    parser = argparse.ArgumentParser(description="Evaluate recovery methods on RepairBench")
    parser.add_argument("--repairbench_path", type=str, required=True)
    parser.add_argument("--methods", type=str, default="base_continuation,reflection,backtracking,replanning")
    parser.add_argument("--output_dir", type=str, default="./outputs/repairbench_eval")
    parser.add_argument("--recovery_budgets", type=str, default="3,5,8")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    budgets = [int(k) for k in args.recovery_budgets.split(",")]
    methods = args.methods.split(",")

    # Load RepairBench states
    states = []
    with open(args.repairbench_path) as f:
        for line in f:
            states.append(json.loads(line))
    logger.info(f"Loaded {len(states)} RepairBench states")

    # Run each method
    all_results = {}
    for method_name in methods:
        if method_name not in METHOD_REGISTRY:
            logger.warning(f"Method {method_name} not in registry, skipping")
            continue

        method_fn = METHOD_REGISTRY[method_name]
        results = []
        for state in states:
            for budget in budgets:
                result = method_fn(state, {"budget": budget, "seed": args.seed})
                result.budget = budget
                results.append(result)
        all_results[method_name] = results
        logger.info(f"  {method_name}: {len(results)} evaluations")

    # Compute metrics
    evaluator = RecoveryEvaluator(recovery_budgets=budgets)
    comparison = evaluator.compare_methods(all_results)

    # Output table
    table = evaluator.format_table(comparison, budgets)
    logger.info(f"\n{table}")

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    with open(output_dir / "comparison_table.md", "w") as f:
        f.write("# RepairBench Results\n\n")
        f.write(table)
        f.write("\n")

    # Save per-method detailed results
    for method_name, results in all_results.items():
        with open(output_dir / f"{method_name}_results.jsonl", "w") as f:
            for r in results:
                f.write(json.dumps({
                    "state_id": r.state_id,
                    "method": r.method,
                    "success": r.success,
                    "steps_taken": r.steps_taken,
                    "budget": r.budget,
                    "progress_retained": r.progress_retained,
                    "mistake_type": r.mistake_type,
                    "error_depth": r.error_depth,
                    "benchmark": r.benchmark,
                }) + "\n")

    logger.info(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
