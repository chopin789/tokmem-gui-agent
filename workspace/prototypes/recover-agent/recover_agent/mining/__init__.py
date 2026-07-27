"""
RecoverAgent: Forward Repair Policy for GUI Agents
====================================================
Mistake State Mining Module

Automatically mines repairable GUI mistake states from three sources:
1. Weak agent natural errors
2. Counterfactual action branching
3. Environment perturbations

Each mined state is filtered by differential solvability:
  - base agent continuation fails (>= base_fail_threshold)
  - oracle recovery succeeds (>= oracle_success_threshold)
"""

import json
import logging
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MistakeType(str, Enum):
    WRONG_CLICK = "wrong_click"
    WRONG_INPUT = "wrong_input"
    NAVIGATION_ERROR = "navigation_error"
    PREMATURE_SUBMIT = "premature_submit"
    SETTINGS_MISCONFIG = "settings_misconfiguration"
    ENV_PERTURBATION = "env_perturbation"
    UNKNOWN = "unknown"


class RepairabilityLabel(str, Enum):
    NOMINAL = "nominal"
    REPAIRABLE = "repairable"
    IRRECOVERABLE = "irrecoverable"


@dataclass
class MistakeState:
    """A mined mistake state with repairability label."""
    state_id: str
    benchmark: str                    # mind2web, mmina, osworld, etc.
    task_id: str
    task_goal: str
    step_index: int                   # which step the mistake occurred at
    total_steps: int                  # total steps in the original trajectory
    screenshot_path: str              # path to screenshot at mistake state
    action_history: list[dict]        # actions taken before this state
    mistake_action: dict              # the action that caused the mistake
    mistake_type: MistakeType
    source: str                       # "weak_agent" | "counterfactual" | "perturbation"

    # Differential solvability labels
    base_continuation_success_rate: float   # P(success | base agent continues)
    oracle_recovery_success_rate: float     # P(success | oracle recovers)
    label: RepairabilityLabel

    # Oracle recovery data (populated if repairable)
    oracle_recovery_trajectories: list[dict] = field(default_factory=list)
    oracle_recovery_steps: Optional[int] = None  # shortest successful recovery
    failed_recovery_attempts: list[dict] = field(default_factory=list)

    # Metadata
    error_depth: int = 1              # how many steps deep the error is
    remaining_budget: int = 0


class DifferentialSolvabilityFilter:
    """
    Core filter: keep a state only if base agent fails but oracle succeeds.
    This is the anti-leakage mechanism — removes trivially recoverable and
    truly irrecoverable states.
    """

    def __init__(
        self,
        nominal_success_threshold: float = 0.7,
        oracle_success_threshold: float = 0.5,
    ):
        self.nominal_success_threshold = nominal_success_threshold
        self.oracle_success_threshold = oracle_success_threshold

    def label_state(
        self,
        base_success_rate: float,
        oracle_success_rate: float,
    ) -> RepairabilityLabel:
        # Nominal: base agent still succeeds with high probability
        if base_success_rate >= self.nominal_success_threshold:
            return RepairabilityLabel.NOMINAL
        # Repairable: base fails but oracle can recover
        if oracle_success_rate >= self.oracle_success_threshold:
            return RepairabilityLabel.REPAIRABLE
        # Irrecoverable: even oracle fails
        return RepairabilityLabel.IRRECOVERABLE


class MistakeStateMiner:
    """
    Orchestrates mistake state mining from multiple sources.

    Usage:
        miner = MistakeStateMiner(config)
        states = miner.mine_from_trajectories(trajectories)
        repairable = [s for s in states if s.label == RepairabilityLabel.REPAIRABLE]
    """

    def __init__(self, config: dict):
        self.config = config
        mining_cfg = config.get("mining", {})
        self.filter = DifferentialSolvabilityFilter(
            nominal_success_threshold=mining_cfg.get("nominal_success_threshold", 0.7),
            oracle_success_threshold=mining_cfg.get("oracle_success_threshold", 0.5),
        )
        self.top_k = mining_cfg.get("top_k_alternatives", 4)
        self.branch_every_n = mining_cfg.get("branch_every_n_steps", 3)
        self.base_trials = mining_cfg.get("base_continuation_trials", 3)

    def mine_weak_agent_errors(
        self,
        failed_trajectories: list[dict],
        base_agent_fn,
        oracle_fn,
        env_clone_fn,
    ) -> list[MistakeState]:
        """
        Source 1: Natural errors from a weak/base agent.

        For each failed trajectory, identify the first divergence point
        (where the agent deviated from any successful path), then test
        differential solvability.
        """
        states = []
        for traj in failed_trajectories:
            task_id = traj["task_id"]
            task_goal = traj["goal"]
            steps = traj["steps"]

            for i, step in enumerate(steps):
                if i % self.branch_every_n != 0:
                    continue

                # Clone environment at this state
                env = env_clone_fn(traj, step_index=i)
                if env is None:
                    continue

                # Test base continuation
                base_successes = 0
                for _ in range(self.base_trials):
                    result = base_agent_fn(env.clone(), task_goal, remaining_steps=len(steps) - i)
                    if result["success"]:
                        base_successes += 1
                base_rate = base_successes / self.base_trials

                # Test oracle recovery
                oracle_results = oracle_fn(
                    env.clone(), task_goal,
                    beam_width=self.config.get("oracle", {}).get("beam_width", 4),
                    max_steps=self.config.get("oracle", {}).get("max_recovery_steps", 8),
                )
                oracle_rate = oracle_results["success_rate"]

                label = self.filter.label_state(base_rate, oracle_rate)

                state = MistakeState(
                    state_id=f"{task_id}_step{i}_weak",
                    benchmark=traj.get("benchmark", "unknown"),
                    task_id=task_id,
                    task_goal=task_goal,
                    step_index=i,
                    total_steps=len(steps),
                    screenshot_path=step.get("screenshot", ""),
                    action_history=steps[:i],
                    mistake_action=step.get("action", {}),
                    mistake_type=self._classify_mistake(step),
                    source="weak_agent",
                    base_continuation_success_rate=base_rate,
                    oracle_recovery_success_rate=oracle_rate,
                    label=label,
                    oracle_recovery_trajectories=oracle_results.get("successful_trajectories", []),
                    oracle_recovery_steps=oracle_results.get("shortest_recovery_steps"),
                    failed_recovery_attempts=oracle_results.get("failed_trajectories", []),
                    error_depth=1,
                    remaining_budget=len(steps) - i,
                )
                states.append(state)

        logger.info(f"Mined {len(states)} states from weak agent errors "
                    f"({sum(1 for s in states if s.label == RepairabilityLabel.REPAIRABLE)} repairable)")
        return states

    def mine_counterfactual_branches(
        self,
        successful_trajectories: list[dict],
        base_agent_fn,
        oracle_fn,
        env_clone_fn,
        action_sampler_fn,
    ) -> list[MistakeState]:
        """
        Source 2: Counterfactual branching from successful trajectories.

        At decision points, replace the correct action with a plausible
        alternative, execute it, then test differential solvability.
        """
        states = []
        for traj in successful_trajectories:
            task_id = traj["task_id"]
            task_goal = traj["goal"]
            steps = traj["steps"]

            for i, step in enumerate(steps):
                if i % self.branch_every_n != 0:
                    continue

                # Sample alternative actions
                alternatives = action_sampler_fn(
                    screenshot=step.get("screenshot", ""),
                    correct_action=step["action"],
                    top_k=self.top_k,
                )

                for alt_idx, alt_action in enumerate(alternatives):
                    env = env_clone_fn(traj, step_index=i)
                    if env is None:
                        continue

                    # Execute the alternative (wrong) action
                    env.step(alt_action)

                    # Test base continuation from post-mistake state
                    base_successes = 0
                    for _ in range(self.base_trials):
                        result = base_agent_fn(env.clone(), task_goal, remaining_steps=len(steps) - i - 1)
                        if result["success"]:
                            base_successes += 1
                    base_rate = base_successes / self.base_trials

                    # Test oracle recovery
                    oracle_results = oracle_fn(
                        env.clone(), task_goal,
                        beam_width=self.config.get("oracle", {}).get("beam_width", 4),
                        max_steps=self.config.get("oracle", {}).get("max_recovery_steps", 8),
                    )
                    oracle_rate = oracle_results["success_rate"]

                    label = self.filter.label_state(base_rate, oracle_rate)

                    state = MistakeState(
                        state_id=f"{task_id}_step{i}_cf{alt_idx}",
                        benchmark=traj.get("benchmark", "unknown"),
                        task_id=task_id,
                        task_goal=task_goal,
                        step_index=i,
                        total_steps=len(steps),
                        screenshot_path="",  # post-mistake screenshot captured by env
                        action_history=steps[:i],
                        mistake_action=alt_action,
                        mistake_type=self._classify_mistake_from_action(alt_action, step["action"]),
                        source="counterfactual",
                        base_continuation_success_rate=base_rate,
                        oracle_recovery_success_rate=oracle_rate,
                        label=label,
                        oracle_recovery_trajectories=oracle_results.get("successful_trajectories", []),
                        oracle_recovery_steps=oracle_results.get("shortest_recovery_steps"),
                        failed_recovery_attempts=oracle_results.get("failed_trajectories", []),
                        error_depth=1,
                        remaining_budget=len(steps) - i - 1,
                    )
                    states.append(state)

        logger.info(f"Mined {len(states)} states from counterfactual branches "
                    f"({sum(1 for s in states if s.label == RepairabilityLabel.REPAIRABLE)} repairable)")
        return states

    def _classify_mistake(self, step: dict) -> MistakeType:
        """Heuristic mistake type classification from step data."""
        action = step.get("action", {})
        action_type = action.get("type", "").lower()
        if "click" in action_type:
            return MistakeType.WRONG_CLICK
        if "type" in action_type or "input" in action_type:
            return MistakeType.WRONG_INPUT
        if "scroll" in action_type or "navigate" in action_type:
            return MistakeType.NAVIGATION_ERROR
        if "submit" in action_type or "enter" in action_type:
            return MistakeType.PREMATURE_SUBMIT
        return MistakeType.UNKNOWN

    def _classify_mistake_from_action(self, wrong_action: dict, correct_action: dict) -> MistakeType:
        """Classify mistake type by comparing wrong vs correct action."""
        w_type = wrong_action.get("type", "").lower()
        c_type = correct_action.get("type", "").lower()
        if w_type == c_type:
            # Same type but wrong target
            if "click" in w_type:
                return MistakeType.WRONG_CLICK
            if "type" in w_type:
                return MistakeType.WRONG_INPUT
        if "submit" in w_type and "submit" not in c_type:
            return MistakeType.PREMATURE_SUBMIT
        if "scroll" in w_type or "navigate" in w_type:
            return MistakeType.NAVIGATION_ERROR
        return MistakeType.UNKNOWN

    def save_states(self, states: list[MistakeState], output_path: str):
        """Save mined states to JSONL."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for state in states:
                f.write(json.dumps(asdict(state), ensure_ascii=False) + "\n")
        logger.info(f"Saved {len(states)} states to {path}")

    @staticmethod
    def load_states(input_path: str) -> list[MistakeState]:
        """Load mined states from JSONL."""
        states = []
        with open(input_path) as f:
            for line in f:
                d = json.loads(line)
                d["mistake_type"] = MistakeType(d["mistake_type"])
                d["label"] = RepairabilityLabel(d["label"])
                states.append(MistakeState(**d))
        return states
