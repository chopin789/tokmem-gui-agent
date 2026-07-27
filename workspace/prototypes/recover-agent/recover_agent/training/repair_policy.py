"""
RecoverAgent: Repair Policy Training
======================================
Two-stage training: SFT on oracle recovery demos, then DPO refinement.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class RepairPolicyConfig:
    model_base: str = "qwen2.5-vl-7b"
    lora_rank: int = 32
    # SFT
    sft_epochs: int = 3
    sft_lr: float = 2e-4
    sft_batch_size: int = 4
    sft_grad_accum: int = 8
    # DPO
    dpo_epochs: int = 2
    dpo_lr: float = 5e-5
    dpo_beta: float = 0.1
    dpo_batch_size: int = 2
    dpo_grad_accum: int = 16


class RepairSFTDataset:
    """
    SFT dataset: (mistake_state, goal) -> recovery_action_sequence

    Each sample is a successful oracle recovery trajectory from a
    repairable mistake state.
    """

    def __init__(self, data_path: str, tokenizer=None, max_length: int = 4096):
        self.samples = []
        with open(data_path) as f:
            for line in f:
                item = json.loads(line)
                if item.get("label") != "repairable":
                    continue
                for traj in item.get("oracle_recovery_trajectories", []):
                    self.samples.append({
                        "state": item,
                        "recovery": traj,
                    })
        self.tokenizer = tokenizer
        self.max_length = max_length
        logger.info(f"Loaded {len(self.samples)} SFT recovery samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        state = sample["state"]
        recovery = sample["recovery"]

        prompt = self._build_input(state)
        response = self._build_output(recovery)

        if self.tokenizer:
            full_text = prompt + response
            encoded = self.tokenizer(
                full_text, truncation=True, max_length=self.max_length,
                padding="max_length", return_tensors="pt",
            )
            # Mask prompt tokens in labels
            prompt_encoded = self.tokenizer(
                prompt, truncation=True, max_length=self.max_length,
            )
            prompt_len = min(len(prompt_encoded["input_ids"]), self.max_length)
            labels = encoded["input_ids"].clone().squeeze(0)
            labels[:prompt_len] = -100
            # Also mask padding tokens
            attention_mask = encoded["attention_mask"].squeeze(0)
            labels[attention_mask == 0] = -100
            return {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": attention_mask,
                "labels": labels,
            }
        return {"prompt": prompt, "response": response}

    def _build_input(self, state: dict) -> str:
        goal = state.get("task_goal", "")
        recent = state.get("action_history", [])[-5:]
        action_text = "\n".join(
            f"  Step {a.get('step', '?')}: {a.get('type', '?')} {a.get('target', '')}"
            for a in recent
        )
        mistake = state.get("mistake_action", {})
        mistake_text = f"{mistake.get('type', '?')} on {mistake.get('target', '?')}"
        return (
            f"[SYSTEM] You are a GUI repair agent. The previous agent made a mistake. "
            f"Your job is to recover and continue the task using forward actions only.\n\n"
            f"Task goal: {goal}\n"
            f"Recent actions:\n{action_text}\n"
            f"Last action (mistake): {mistake_text}\n"
            f"Current state: [screenshot]\n\n"
            f"Plan your recovery actions:\n"
        )

    def _build_output(self, recovery: dict) -> str:
        steps = recovery.get("steps", [])
        lines = []
        for i, step in enumerate(steps):
            action = step.get("action", {})
            lines.append(f"Recovery step {i+1}: {action.get('type', '?')} on {action.get('target', '?')}")
        return "\n".join(lines) + "\n[RECOVERY COMPLETE]"


class RepairDPODataset:
    """
    DPO dataset: pairs of (chosen=successful short recovery, rejected=failed/long recovery)
    """

    def __init__(self, data_path: str, tokenizer=None, max_length: int = 4096):
        self.pairs = []
        with open(data_path) as f:
            for line in f:
                item = json.loads(line)
                if item.get("label") != "repairable":
                    continue
                successes = item.get("oracle_recovery_trajectories", [])
                failures = item.get("failed_recovery_attempts", [])
                if not successes:
                    continue
                # Chosen: shortest successful recovery
                chosen = min(successes, key=lambda t: len(t.get("steps", [])))
                # Rejected: a failed attempt, or longest successful if >= 2 successes
                if failures:
                    rejected = failures[0]
                elif len(successes) >= 2:
                    rejected = max(successes, key=lambda t: len(t.get("steps", [])))
                    if rejected == chosen:
                        continue
                else:
                    continue
                self.pairs.append({
                    "state": item,
                    "chosen": chosen,
                    "rejected": rejected,
                })
        self.tokenizer = tokenizer
        self.max_length = max_length
        logger.info(f"Loaded {len(self.pairs)} DPO preference pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        sft_ds = RepairSFTDataset.__new__(RepairSFTDataset)
        prompt = sft_ds._build_input(pair["state"])
        chosen = sft_ds._build_output(pair["chosen"])
        rejected = sft_ds._build_output(pair["rejected"])
        return {"prompt": prompt, "chosen": chosen, "rejected": rejected}
