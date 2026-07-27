#!/usr/bin/env python3
"""Test data loading for M2 training."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recover_agent.training.repair_policy import RepairSFTDataset

def test_dataset():
    print("Testing RepairSFTDataset...")

    train_path = "data/mined_states/mind2web_train_with_demos.jsonl"
    val_path = "data/mined_states/mind2web_val_with_demos.jsonl"

    # Load without tokenizer first
    print(f"\nLoading from {train_path}")
    train_ds = RepairSFTDataset(train_path)
    print(f"✅ Train dataset: {len(train_ds)} samples")

    print(f"\nLoading from {val_path}")
    val_ds = RepairSFTDataset(val_path)
    print(f"✅ Val dataset: {len(val_ds)} samples")

    # Check a sample
    if len(train_ds) > 0:
        sample = train_ds[0]
        print("\n" + "="*60)
        print("Sample 0:")
        print("="*60)
        print(f"Prompt:\n{sample['prompt'][:300]}...")
        print(f"\nResponse:\n{sample['response'][:200]}...")
        print("="*60)

    return len(train_ds) > 0 and len(val_ds) > 0

if __name__ == "__main__":
    success = test_dataset()
    sys.exit(0 if success else 1)
