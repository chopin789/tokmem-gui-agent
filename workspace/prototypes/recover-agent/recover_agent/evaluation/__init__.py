"""
RecoverAgent: Evaluation Module
=================================
RepairBench construction + evaluation metrics.
"""

import json
import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RecoveryResult:
    """Result of a single recovery attempt."""
    state_id: str
    method: str
    success: bool
    steps_taken: int
    budget: int
    progress_retained: float  # fraction of pre-mistake subgoals still completed
    mistake_type: str
    error_depth: int
    benchmark: str


class RepairBenchBuilder:
    """
    Builds RepairBench from mined mistake states.

    RepairBench = a controlled evaluation suite of repairable states,
    stratified by error type and depth, with fixed budgets.
    """

    def __init__(self, config: dict):
        rb_cfg = config.get("repairbench", {})
        self.recovery_budgets = rb_cfg.get("recovery_budgets", [3, 5, 8])
        self.num_eval_states = rb_cfg.get("num_eval_states", 500)
        self.stratify_by_type = rb_cfg.get("stratify_by_error_type", True)
        self.stratify_by_depth = rb_cfg.get("stratify_by_error_depth", True)

    def build(self, mined_states_path: str, output_path: str) -> dict:
        """
        Build RepairBench from mined states JSONL.
        Returns statistics about the benchmark.
        """
        from recover_agent.mining import MistakeStateMiner, RepairabilityLabel

        states = MistakeStateMiner.load_states(mined_states_path)
        repairable = [s for s in states if s.label == RepairabilityLabel.REPAIRABLE]

        if len(repairable) < self.num_eval_states:
            logger.warning(
                f"Only {len(repairable)} repairable states available, "
                f"target was {self.num_eval_states}"
            )
            eval_states = repairable
        else:
            eval_states = self._stratified_sample(repairable, self.num_eval_states)

        # Save benchmark
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for state in eval_states:
                f.write(json.dumps(asdict(state), ensure_ascii=False) + "\n")

        stats = self._compute_stats(eval_states)
        stats_path = path.with_suffix(".stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Built RepairBench: {len(eval_states)} states -> {path}")
        return stats

    def _stratified_sample(self, states, n: int):
        """Stratified sampling by mistake type and error depth."""
        import random
        random.seed(42)

        by_type = defaultdict(list)
        for s in states:
            by_type[s.mistake_type.value].append(s)

        per_type = max(1, n // len(by_type))
        sampled = []
        for typ, group in by_type.items():
            k = min(per_type, len(group))
            sampled.extend(random.sample(group, k))

        # Fill remaining quota
        remaining = n - len(sampled)
        if remaining > 0:
            pool = [s for s in states if s not in sampled]
            sampled.extend(random.sample(pool, min(remaining, len(pool))))

        return sampled[:n]

    def _compute_stats(self, states) -> dict:
        by_type = defaultdict(int)
        by_depth = defaultdict(int)
        by_benchmark = defaultdict(int)
        recovery_steps = []

        for s in states:
            by_type[s.mistake_type.value] += 1
            by_depth[s.error_depth] += 1
            by_benchmark[s.benchmark] += 1
            if s.oracle_recovery_steps is not None:
                recovery_steps.append(s.oracle_recovery_steps)

        return {
            "total_states": len(states),
            "by_mistake_type": dict(by_type),
            "by_error_depth": dict(by_depth),
            "by_benchmark": dict(by_benchmark),
            "oracle_recovery_steps": {
                "mean": statistics.mean(recovery_steps) if recovery_steps else 0,
                "median": statistics.median(recovery_steps) if recovery_steps else 0,
                "min": min(recovery_steps) if recovery_steps else 0,
                "max": max(recovery_steps) if recovery_steps else 0,
            },
        }


class RecoveryEvaluator:
    """
    Evaluates recovery methods on RepairBench.

    Metrics:
    - Recovery@K: success rate within K steps
    - Progress Retained: fraction of pre-mistake subgoals preserved
    - Extra Steps: additional steps needed after mistake
    - Triage Precision/Recall (for methods with detectors)
    """

    def __init__(self, recovery_budgets: list[int] = None):
        self.recovery_budgets = recovery_budgets or [3, 5, 8]

    def evaluate(self, results: list[RecoveryResult]) -> dict:
        """Compute all metrics from a list of recovery results.

        Expects one result per state at the max budget. Recovery@K is derived
        by checking if the agent succeeded within K steps from that single run.
        """
        metrics = {}

        # Recovery@K — derived from single max-budget runs
        for k in self.recovery_budgets:
            if not results:
                metrics[f"recovery_at_{k}"] = 0.0
                continue
            successes = sum(1 for r in results if r.success and r.steps_taken <= k)
            metrics[f"recovery_at_{k}"] = successes / len(results) * 100

        # Overall recovery success
        if results:
            metrics["recovery_success"] = sum(1 for r in results if r.success) / len(results) * 100
        else:
            metrics["recovery_success"] = 0.0

        # Progress retained (mean)
        if results:
            metrics["progress_retained"] = statistics.mean(r.progress_retained for r in results)
        else:
            metrics["progress_retained"] = 0.0

        # Extra steps (mean, only for successful recoveries)
        successful = [r for r in results if r.success]
        if successful:
            metrics["extra_steps_mean"] = statistics.mean(r.steps_taken for r in successful)
        else:
            metrics["extra_steps_mean"] = float("inf")

        # Breakdown by mistake type
        by_type = defaultdict(list)
        for r in results:
            by_type[r.mistake_type].append(r)
        metrics["by_mistake_type"] = {
            typ: {
                "count": len(group),
                "recovery_success": sum(1 for r in group if r.success) / len(group) * 100,
                "progress_retained": statistics.mean(r.progress_retained for r in group),
            }
            for typ, group in by_type.items()
        }

        # Breakdown by error depth
        by_depth = defaultdict(list)
        for r in results:
            by_depth[r.error_depth].append(r)
        metrics["by_error_depth"] = {
            depth: {
                "count": len(group),
                "recovery_success": sum(1 for r in group if r.success) / len(group) * 100,
            }
            for depth, group in sorted(by_depth.items())
        }

        return metrics

    def compare_methods(self, all_results: dict[str, list[RecoveryResult]]) -> dict:
        """
        Compare multiple methods side by side.
        all_results: {method_name: [RecoveryResult, ...]}
        """
        comparison = {}
        for method, results in all_results.items():
            comparison[method] = self.evaluate(results)
        return comparison

    def format_table(self, comparison: dict, budgets: list[int] = None) -> str:
        """Format comparison as a markdown table."""
        budgets = budgets or self.recovery_budgets
        header_cols = ["Method"] + [f"Rec@{k}" for k in budgets] + ["Progress", "Steps"]
        header = "| " + " | ".join(header_cols) + " |"
        sep = "| " + " | ".join("---" for _ in header_cols) + " |"

        rows = [header, sep]
        for method, metrics in comparison.items():
            cols = [method]
            for k in budgets:
                cols.append(f"{metrics.get(f'recovery_at_{k}', 0):.1f}")
            cols.append(f"{metrics.get('progress_retained', 0):.2f}")
            cols.append(f"{metrics.get('extra_steps_mean', 0):.1f}")
            rows.append("| " + " | ".join(cols) + " |")

        return "\n".join(rows)
