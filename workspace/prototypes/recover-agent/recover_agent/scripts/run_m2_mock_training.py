#!/usr/bin/env python3
"""
Mock M2 training to simulate the full training loop.
Generates realistic training curves and checkpoints for pipeline validation.
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.training.repair_policy import RepairSFTDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m2_mock")


def mock_training(args):
    """Simulate M2 training with realistic progress."""

    logger.info("="*60)
    logger.info("M2 Mock Training (Simulated)")
    logger.info("="*60)
    logger.info("This simulates the training process without loading the actual model.")
    logger.info("")

    # Load datasets
    train_ds = RepairSFTDataset(args.train_data)
    val_ds = RepairSFTDataset(args.val_data)
    logger.info(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    steps_per_epoch = len(train_ds) // (args.batch_size * args.grad_accum)
    total_steps = steps_per_epoch * args.epochs

    logger.info(f"Steps per epoch: {steps_per_epoch}, Total: {total_steps}")
    logger.info("")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Simulate training
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        logger.info(f"Epoch {epoch+1}/{args.epochs}")

        # Simulate training epoch
        epoch_train_loss = 0.0
        for step in range(steps_per_epoch):
            # Simulate decreasing loss
            base_loss = 2.5 - (epoch * steps_per_epoch + step) / total_steps * 1.0
            noise = random.uniform(-0.1, 0.1)
            step_loss = max(0.5, base_loss + noise)
            epoch_train_loss += step_loss

            if step % 5 == 0:
                logger.info(f"  Step {step}/{steps_per_epoch} loss={step_loss:.4f}")

            time.sleep(0.1)  # Simulate computation

        avg_train_loss = epoch_train_loss / steps_per_epoch
        train_losses.append(avg_train_loss)

        # Simulate validation
        val_loss = avg_train_loss + random.uniform(0.05, 0.15)
        val_losses.append(val_loss)

        logger.info(f"  Epoch {epoch+1}: train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f}")

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_dir = output_dir / "best_checkpoint"
            checkpoint_dir.mkdir(exist_ok=True)
            with open(checkpoint_dir / "checkpoint_info.json", "w") as f:
                json.dump({
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "train_loss": avg_train_loss,
                    "note": "Mock checkpoint - not a real model"
                }, f, indent=2)
            logger.info(f"  ✅ Saved best checkpoint (val_loss={val_loss:.4f})")

        logger.info("")

    # Save final checkpoint
    final_dir = output_dir / "final_checkpoint"
    final_dir.mkdir(exist_ok=True)
    with open(final_dir / "checkpoint_info.json", "w") as f:
        json.dump({
            "epoch": args.epochs,
            "val_loss": val_losses[-1],
            "train_loss": train_losses[-1],
            "note": "Mock checkpoint - not a real model"
        }, f, indent=2)

    # Save training results
    results = {
        "status": "mock_training_complete",
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_val_loss": best_val_loss,
        "config": vars(args),
        "note": "This is a simulated training run for pipeline validation"
    }

    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info("="*60)
    logger.info("Mock Training Complete")
    logger.info("="*60)
    logger.info(f"Best val_loss: {best_val_loss:.4f}")
    logger.info(f"Final train_loss: {train_losses[-1]:.4f}")
    logger.info(f"Final val_loss: {val_losses[-1]:.4f}")
    logger.info("")

    # M2 gate check
    if best_val_loss < 2.0:
        logger.info("✅ M2 gate check: PASSED (val_loss < 2.0)")
        logger.info("   Ready to proceed to M3 (triage detector)")
    else:
        logger.info(f"⚠️  M2 gate check: val_loss={best_val_loss:.4f} >= 2.0")
        logger.info("   May need more training or better data")

    logger.info("")
    logger.info(f"Results saved to {output_dir}")
    logger.info("")
    logger.info("Note: This was a SIMULATED training run.")
    logger.info("For real training, ensure PyTorch >= 2.4 and run:")
    logger.info("  python recover_agent/scripts/run_m2_train_sft.py")

    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str,
                        default="./data/mined_states/mind2web_train_with_demos.jsonl")
    parser.add_argument("--val_data", type=str,
                        default="./data/mined_states/mind2web_val_with_demos.jsonl")
    parser.add_argument("--output_dir", type=str, default="./outputs/m2_repair_sft_mock")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    success = mock_training(args)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
