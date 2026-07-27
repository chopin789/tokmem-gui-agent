#!/usr/bin/env python3
"""
Matched-data naive SFT baseline (M4).

Uses the SAME 752 oracle recovery demonstrations as the repair SFT
(run_m2_train_sft.py), but formats them as plain task-continuation data
WITHOUT the specialised repair/recovery prompt structure.

This tests whether the prompt decomposition matters: same data, same
backbone, same compute — only the framing changes.

Prompt format (naive):
    Goal: {task_goal}
    Actions so far: {action_history as text}
    Continue: {recovery actions as text}

No mention of "mistake", "repair", "recovery", or "[SYSTEM] You are a
GUI repair agent..." prefix.  No "[RECOVERY COMPLETE]" suffix.

Usage:
    CUDA_VISIBLE_DEVICES=2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python recover_agent/scripts/run_m4_naive_sft.py \
        --train_data ./data/mined_states/mind2web_train_with_demos.jsonl \
        --val_data ./data/mined_states/mind2web_val_with_demos.jsonl \
        --output_dir ./outputs/m4_naive_sft \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --lora_rank 16 --epochs 2 --lr 2e-4 --batch_size 4 --grad_accum 8 \
        --seed 42 --max_length 512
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m4_naive_sft")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class NaiveSFTDataset:
    """
    Same data as RepairSFTDataset but with a *plain continuation* prompt.

    Input:
        Goal: {task_goal}
        Actions so far:
          Step 1: TYPE target
          ...
        Continue:

    Target:
        Step N+1: TYPE on target
        Step N+2: TYPE on target
        ...

    No mention of mistake, repair, recovery, or system-role prefix.
    """

    def __init__(self, data_path: str, tokenizer=None, max_length: int = 512):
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
        logger.info(f"NaiveSFTDataset: loaded {len(self.samples)} samples from {data_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        state = sample["state"]
        recovery = sample["recovery"]

        prompt = self._build_input(state)
        response = self._build_output(state, recovery)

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
            # Mask padding
            attention_mask = encoded["attention_mask"].squeeze(0)
            labels[attention_mask == 0] = -100
            return {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": attention_mask,
                "labels": labels,
            }
        return {"prompt": prompt, "response": response}

    # -- Naive prompt: no repair/recovery framing ---------------------------

    def _build_input(self, state: dict) -> str:
        goal = state.get("task_goal", "")
        history = state.get("action_history", [])
        if history:
            action_lines = "\n".join(
                f"  Step {a.get('step', i+1)}: {a.get('type', '?')} {a.get('target', '')}"
                for i, a in enumerate(history[-5:])
            )
        else:
            action_lines = "  (none)"
        return (
            f"Goal: {goal}\n"
            f"Actions so far:\n{action_lines}\n"
            f"Continue:\n"
        )

    def _build_output(self, state: dict, recovery: dict) -> str:
        """Continuation actions — numbered sequentially after history."""
        history = state.get("action_history", [])
        start = len(history) + 1
        steps = recovery.get("steps", [])
        lines = []
        for i, step in enumerate(steps):
            action = step.get("action", {})
            lines.append(
                f"Step {start + i}: {action.get('type', '?')} on {action.get('target', '?')}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_lora_model(model_path: str, lora_rank: int):
    """Load Qwen2.5-VL and attach LoRA adapter (identical to run_m2_train_sft)."""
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


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    set_seed(args.seed)

    # Load datasets (without tokenizer first to report counts)
    train_ds = NaiveSFTDataset(args.train_data)
    val_ds = NaiveSFTDataset(args.val_data)
    logger.info(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    if len(train_ds) == 0:
        logger.error("No training samples found. Check that train data has repairable "
                      "states with oracle_recovery_trajectories.")
        sys.exit(1)

    # Build model
    model, processor = build_lora_model(args.model_path, args.lora_rank)

    # Re-init datasets with tokenizer
    train_ds = NaiveSFTDataset(args.train_data, tokenizer=processor.tokenizer,
                                max_length=args.max_length)
    val_ds = NaiveSFTDataset(args.val_data, tokenizer=processor.tokenizer,
                              max_length=args.max_length)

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))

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
                outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                                labels=labels)
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / max(len(val_loader), 1)
        results["val_losses"].append(avg_val_loss)

        logger.info(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f} "
                     f"val_loss={avg_val_loss:.4f}")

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="M4 Naive SFT baseline: same oracle data, plain continuation prompt"
    )
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--val_data", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/m4_naive_sft")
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
