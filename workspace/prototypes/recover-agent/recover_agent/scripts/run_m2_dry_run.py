#!/usr/bin/env python3
"""
Simplified M2 training script for testing without full model loading.
Tests the training loop logic with mock model.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.training.repair_policy import RepairSFTDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m2_dry_run")


def dry_run_training(args):
    """Test training setup without actually loading the model."""

    logger.info("="*60)
    logger.info("M2 Training Dry Run")
    logger.info("="*60)

    # Load datasets
    logger.info(f"Loading train data from {args.train_data}")
    train_ds = RepairSFTDataset(args.train_data)
    logger.info(f"✅ Train dataset: {len(train_ds)} samples")

    logger.info(f"Loading val data from {args.val_data}")
    val_ds = RepairSFTDataset(args.val_data)
    logger.info(f"✅ Val dataset: {len(val_ds)} samples")

    if len(train_ds) == 0:
        logger.error("❌ No training samples found")
        return False

    # Calculate training stats
    steps_per_epoch = len(train_ds) // (args.batch_size * args.grad_accum)
    total_steps = steps_per_epoch * args.epochs

    logger.info("")
    logger.info("Training configuration:")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Gradient accumulation: {args.grad_accum}")
    logger.info(f"  Effective batch size: {args.batch_size * args.grad_accum}")
    logger.info(f"  Learning rate: {args.lr}")
    logger.info(f"  LoRA rank: {args.lora_rank}")
    logger.info("")
    logger.info("Training estimates:")
    logger.info(f"  Steps per epoch: {steps_per_epoch}")
    logger.info(f"  Total steps: {total_steps}")
    logger.info(f"  Updates per epoch: {steps_per_epoch}")
    logger.info("")

    # Check sample data
    logger.info("Sample data check:")
    sample = train_ds[0]
    logger.info(f"  Prompt length: {len(sample['prompt'])} chars")
    logger.info(f"  Response length: {len(sample['response'])} chars")
    logger.info("")
    logger.info("Sample prompt (first 200 chars):")
    logger.info(f"  {sample['prompt'][:200]}...")
    logger.info("")
    logger.info("Sample response (first 150 chars):")
    logger.info(f"  {sample['response'][:150]}...")
    logger.info("")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save dry run results
    results = {
        "status": "dry_run_complete",
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "lora_rank": args.lora_rank,
        },
        "estimates": {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
        }
    }

    with open(output_dir / "dry_run_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"✅ Dry run complete. Results saved to {output_dir / 'dry_run_results.json'}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Verify PyTorch >= 2.4 is installed")
    logger.info("  2. Run full training: python recover_agent/scripts/run_m2_train_sft.py")
    logger.info("")

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str,
                        default="./data/mined_states/mind2web_train_with_demos.jsonl")
    parser.add_argument("--val_data", type=str,
                        default="./data/mined_states/mind2web_val_with_demos.jsonl")
    parser.add_argument("--output_dir", type=str, default="./outputs/m2_repair_sft")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    args = parser.parse_args()

    success = dry_run_training(args)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
