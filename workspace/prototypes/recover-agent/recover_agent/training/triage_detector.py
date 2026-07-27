"""
RecoverAgent: Triage Detector
==============================
Three-way classifier: nominal / repairable / irrecoverable

Determines whether the current GUI state needs repair, can be repaired,
or is beyond recovery.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


@dataclass
class TriageConfig:
    model_base: str = "qwen2.5-vl-7b"
    lora_rank: int = 16
    num_classes: int = 3
    tau_repairable: float = 0.7
    tau_nominal: float = 0.8
    tau_irrecoverable: float = 0.6
    hysteresis: bool = True
    min_repair_steps: int = 2
    max_repair_steps: int = 8


class TriageDataset(Dataset):
    """Dataset for triage detector training."""

    LABEL_MAP = {"nominal": 0, "repairable": 1, "irrecoverable": 2}

    def __init__(self, data_path: str, tokenizer=None, max_length: int = 2048):
        self.samples = []
        with open(data_path) as f:
            for line in f:
                item = json.loads(line)
                self.samples.append(item)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        prompt = self._build_prompt(sample)
        label = self.LABEL_MAP[sample["label"]]

        if self.tokenizer:
            encoded = self.tokenizer(
                prompt, truncation=True, max_length=self.max_length,
                padding="max_length", return_tensors="pt",
            )
            return {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": encoded["attention_mask"].squeeze(0),
                "label": torch.tensor(label, dtype=torch.long),
                "screenshot_path": sample.get("screenshot_path", ""),
            }
        return {"prompt": prompt, "label": label}

    def _build_prompt(self, sample: dict) -> str:
        goal = sample.get("task_goal", "")
        recent_actions = sample.get("action_history", [])[-3:]
        action_text = "\n".join(
            f"  Step {a.get('step', '?')}: {a.get('type', '?')} on {a.get('target', '?')}"
            for a in recent_actions
        )
        return (
            f"Task: {goal}\n"
            f"Recent actions:\n{action_text}\n"
            f"Current state: [screenshot]\n"
            f"Classify this state as: nominal, repairable, or irrecoverable."
        )
