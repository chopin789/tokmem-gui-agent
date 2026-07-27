"""
RecoverAgent: Runtime Integration
===================================
Integrates triage detector + repair policy with a frozen base agent.
Implements the switching logic with hysteresis.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol

logger = logging.getLogger(__name__)


class AgentMode(str, Enum):
    NOMINAL = "nominal"
    REPAIR = "repair"
    ABSTAIN = "abstain"


class GUIAction(Protocol):
    """Protocol for a GUI action."""
    type: str
    target: str
    value: Optional[str]


class BaseAgent(Protocol):
    """Protocol for a frozen base GUI agent."""
    def act(self, observation: dict, goal: str, history: list) -> dict: ...


class TriageDetector(Protocol):
    """Protocol for the triage detector."""
    def predict(self, observation: dict, goal: str, history: list) -> dict: ...


class RepairPolicy(Protocol):
    """Protocol for the repair policy."""
    def act(self, observation: dict, goal: str, history: list) -> dict: ...


@dataclass
class RecoverAgentConfig:
    tau_repairable: float = 0.7
    tau_nominal: float = 0.8
    tau_irrecoverable: float = 0.6
    hysteresis: bool = True
    min_repair_steps: int = 2
    max_repair_steps: int = 8


class RecoverAgent:
    """
    Main RecoverAgent runtime.

    Wraps a frozen base agent with a triage detector and repair policy.
    Switching logic:
      - NOMINAL: use base agent
      - REPAIR: use repair policy (up to K steps, then force back to nominal)
      - ABSTAIN: stop and escalate to user

    Hysteresis prevents rapid mode switching.
    """

    def __init__(
        self,
        base_agent: BaseAgent,
        triage_detector: TriageDetector,
        repair_policy: RepairPolicy,
        config: RecoverAgentConfig = None,
    ):
        self.base_agent = base_agent
        self.triage = triage_detector
        self.repair = repair_policy
        self.config = config or RecoverAgentConfig()

        # Runtime state
        self.mode = AgentMode.NOMINAL
        self.repair_steps_taken = 0
        self.total_steps = 0
        self.mode_history: list[tuple[int, AgentMode]] = []
        self._repair_cooldown = 0  # steps remaining before repair can re-activate

    def reset(self):
        """Reset runtime state for a new episode."""
        self.mode = AgentMode.NOMINAL
        self.repair_steps_taken = 0
        self.total_steps = 0
        self.mode_history = []
        self._repair_cooldown = 0

    def step(self, observation: dict, goal: str, history: list) -> dict:
        """
        Execute one step of the RecoverAgent.

        Returns:
            dict with keys: action, mode, triage_probs, metadata
        """
        self.total_steps += 1

        # Get triage prediction
        triage_result = self.triage.predict(observation, goal, history)
        p_nominal = triage_result.get("nominal", 0.0)
        p_repairable = triage_result.get("repairable", 0.0)
        p_irrecoverable = triage_result.get("irrecoverable", 0.0)

        # Mode transition logic with hysteresis
        new_mode = self._decide_mode(p_nominal, p_repairable, p_irrecoverable)

        if new_mode != self.mode:
            logger.info(f"Step {self.total_steps}: mode {self.mode.value} -> {new_mode.value} "
                        f"(probs: nom={p_nominal:.2f} rep={p_repairable:.2f} irr={p_irrecoverable:.2f})")
            self.mode = new_mode
            if new_mode == AgentMode.REPAIR:
                self.repair_steps_taken = 0
            self.mode_history.append((self.total_steps, new_mode))

        # Execute action based on current mode
        if self.mode == AgentMode.NOMINAL:
            action = self.base_agent.act(observation, goal, history)
        elif self.mode == AgentMode.REPAIR:
            action = self.repair.act(observation, goal, history)
            self.repair_steps_taken += 1
        else:  # ABSTAIN
            action = {"type": "ABSTAIN", "target": "", "value": "escalate_to_user"}

        return {
            "action": action,
            "mode": self.mode.value,
            "triage_probs": {
                "nominal": p_nominal,
                "repairable": p_repairable,
                "irrecoverable": p_irrecoverable,
            },
            "repair_steps_taken": self.repair_steps_taken,
            "total_steps": self.total_steps,
        }

    def _decide_mode(
        self, p_nominal: float, p_repairable: float, p_irrecoverable: float
    ) -> AgentMode:
        cfg = self.config

        # ABSTAIN is sticky — only reset() can clear it
        if self.mode == AgentMode.ABSTAIN:
            return AgentMode.ABSTAIN

        # Irrecoverable takes priority
        if p_irrecoverable > cfg.tau_irrecoverable:
            return AgentMode.ABSTAIN

        # Cooldown after repair budget exhaustion
        if self._repair_cooldown > 0:
            self._repair_cooldown -= 1
            return AgentMode.NOMINAL

        # Currently in repair mode
        if self.mode == AgentMode.REPAIR:
            # Hard cap: force back to nominal with cooldown
            if self.repair_steps_taken >= cfg.max_repair_steps:
                logger.info(f"Repair budget exhausted ({cfg.max_repair_steps} steps), cooldown")
                self._repair_cooldown = cfg.max_repair_steps  # prevent immediate re-entry
                return AgentMode.NOMINAL

            # Hysteresis: stay in repair for at least min_repair_steps
            if cfg.hysteresis and self.repair_steps_taken < cfg.min_repair_steps:
                return AgentMode.REPAIR

            # Exit repair if state looks nominal again
            if p_nominal > cfg.tau_nominal:
                return AgentMode.NOMINAL

            # Stay in repair
            return AgentMode.REPAIR

        # Currently in nominal mode — enter repair?
        if p_repairable > cfg.tau_repairable:
            return AgentMode.REPAIR

        return AgentMode.NOMINAL

    def get_episode_stats(self) -> dict:
        """Return statistics for the current episode."""
        repair_entries = sum(1 for _, m in self.mode_history if m == AgentMode.REPAIR)
        abstain_entries = sum(1 for _, m in self.mode_history if m == AgentMode.ABSTAIN)
        return {
            "total_steps": self.total_steps,
            "repair_activations": repair_entries,
            "abstain_activations": abstain_entries,
            "mode_switches": len(self.mode_history),
            "final_mode": self.mode.value,
        }
