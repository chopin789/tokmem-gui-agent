#!/usr/bin/env python3
"""
RecoverAgent M2: Train SFT repair policy.

Fine-tunes Qwen2.5-VL-7B with LoRA on oracle recovery demonstrations
from the repairable states (train split).

Usage:
    python run_m2_train_sft.py \
        --train_data ./data/mined_states/mind2web_train.jsonl \
        --val_data ./data/mined_states/mind2web_val.jsonl \
        --output_dir ./outputs/m2_repair_sft \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --lora_rank 16 \
        --epochs 2 \
        --seed 42
"""

import argparse
import json
import logging
import math
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.training.repair_policy import RepairSFTDataset, RepairPolicyConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m2_sft")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_lora_model(model_path: str, lora_rank: int):
    """Load Qwen2.5-VL and attach LoRA adapter."""
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError as e:
        logger.error(f"Missing dependency: {e}. Install transformers>=4.49 and peft.")
        sys.exit(1)

    logger.info(f"Loading model from {model_path}")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.gradient_checkpointing_enable()
    processor = AutoProcessor.from_pretrained(model_path)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, processor


def train(args):
    set_seed(args.seed)

    # Load datasets
    train_ds = RepairSFTDataset(args.train_data)
    val_ds = RepairSFTDataset(args.val_data)
    logger.info(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    if len(train_ds) == 0:
        logger.error("No training samples found. Check that train data has repairable states "
                     "with oracle_recovery_trajectories.")
        sys.exit(1)

    # Build model
    model, processor = build_lora_model(args.model_path, args.lora_rank)

    # Re-init datasets with tokenizer
    train_ds = RepairSFTDataset(args.train_data, tokenizer=processor.tokenizer, max_length=args.max_length)
    val_ds = RepairSFTDataset(args.val_data, tokenizer=processor.tokenizer, max_length=args.max_length)

    from torch.utils.data import DataLoader
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    total_steps = len(train_loader) * args.epochs // args.grad_accum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    results = {"train_losses": [], "val_losses": [], "config": vars(args)}

    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].cuda()
            attention_mask = batch["attention_mask"].cuda()
            labels = batch["labels"].cuda()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / args.grad_accum
            loss.backward()
            train_loss += loss.item() * args.grad_accum

            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                logger.info(f"Epoch {epoch+1} step {step}/{len(train_loader)} "
                            f"loss={train_loss/(step+1):.4f}")

        avg_train_loss = train_loss / len(train_loader)
        results["train_losses"].append(avg_train_loss)

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].cuda()
                attention_mask = batch["attention_mask"].cuda()
                labels = batch["labels"].cuda()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / len(val_loader)
        results["val_losses"].append(avg_val_loss)

        logger.info(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} val_loss={avg_val_loss:.4f}")

        # Save best checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_pretrained(output_dir / "best_checkpoint")
            processor.save_pretrained(output_dir / "best_checkpoint")
            logger.info(f"  Saved best checkpoint (val_loss={best_val_loss:.4f})")

    # Save final checkpoint
    model.save_pretrained(output_dir / "final_checkpoint")
    processor.save_pretrained(output_dir / "final_checkpoint")

    results["best_val_loss"] = best_val_loss
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Training complete. Best val_loss={best_val_loss:.4f}")
    logger.info(f"Checkpoints saved to {output_dir}")

    # M2 gate check
    if best_val_loss < 2.0:
        logger.info("✅ M2 training converged (val_loss < 2.0)")
    else:
        logger.warning(f"⚠️  M2 val_loss={best_val_loss:.4f} — may need more data or epochs")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/m2_repair_sft")
    parser.add_argument("--model_path", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
