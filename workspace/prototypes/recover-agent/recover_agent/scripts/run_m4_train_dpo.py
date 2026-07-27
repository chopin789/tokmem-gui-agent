#!/usr/bin/env python3
"""
R010: DPO fine-tuning on top of SFT repair policy.

Loads the M2 SFT checkpoint and applies DPO with preference pairs:
  chosen  = shortest successful oracle recovery
  rejected = failed attempt (or longest successful if no failures)

Usage:
    python run_m4_train_dpo.py \
        --sft_checkpoint ./outputs/m2_repair_sft/best_checkpoint \
        --train_data ./data/mined_states/mind2web_train_with_demos.jsonl \
        --val_data ./data/mined_states/mind2web_val_with_demos.jsonl \
        --output_dir ./outputs/m4_repair_dpo \
        --model_path /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from recover_agent.training.repair_policy import RepairDPODataset, RepairSFTDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m4_dpo")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_policy_and_ref(model_path: str, sft_checkpoint: str):
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    import copy

    logger.info("Loading SFT checkpoint as policy model...")
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_path)
    policy = PeftModel.from_pretrained(base, sft_checkpoint)
    policy.train()

    logger.info("Creating frozen reference model (merged SFT)...")
    ref_model = policy.merge_and_unload()
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Re-attach LoRA for policy training
    from peft import LoraConfig, get_peft_model, TaskType
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    policy = get_peft_model(ref_model, lora_config)
    policy.train()
    policy.print_trainable_parameters()

    return policy, ref_model, processor


def tokenize_pair(tokenizer, prompt: str, response: str, max_length: int = 512):
    full = prompt + response
    enc = tokenizer(full, truncation=True, max_length=max_length,
                    padding="max_length", return_tensors="pt")
    prompt_len = len(tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"])
    labels = enc["input_ids"].clone().squeeze(0)
    labels[:prompt_len] = -100
    labels[enc["attention_mask"].squeeze(0) == 0] = -100
    return {
        "input_ids": enc["input_ids"].squeeze(0),
        "attention_mask": enc["attention_mask"].squeeze(0),
        "labels": labels,
    }


def compute_log_probs(model, input_ids, attention_mask, labels):
    """Compute sum of log-probs on the response tokens."""
    with torch.no_grad() if not model.training else torch.enable_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1, :]  # shift
    shift_labels = labels[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (shift_labels != -100).float()
    return (token_log_probs * mask).sum(-1)  # (B,)


def dpo_loss(policy_chosen_lp, policy_rejected_lp, ref_chosen_lp, ref_rejected_lp, beta: float = 0.1):
    """DPO loss: -log σ(β*(policy_margin - ref_margin))"""
    policy_margin = policy_chosen_lp - policy_rejected_lp
    ref_margin = ref_chosen_lp - ref_rejected_lp
    loss = -F.logsigmoid(beta * (policy_margin - ref_margin))
    return loss.mean()


def train(args):
    set_seed(args.seed)

    policy, ref_model, processor = load_policy_and_ref(args.model_path, args.sft_checkpoint)
    tokenizer = processor.tokenizer

    # Load DPO pairs
    train_ds = RepairDPODataset(args.train_data, max_length=512)
    val_ds = RepairDPODataset(args.val_data, max_length=512)
    logger.info(f"DPO pairs — train: {len(train_ds)}, val: {len(val_ds)}")

    if len(train_ds) == 0:
        logger.error("No DPO pairs found. Check that train data has oracle_recovery_trajectories + failed_recovery_attempts.")
        sys.exit(1)

    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {"train_losses": [], "val_losses": [], "config": vars(args)}
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        # --- Train ---
        policy.train()
        train_loss_sum = 0.0
        indices = list(range(len(train_ds)))
        random.shuffle(indices)

        optimizer.zero_grad()
        for step_i, idx in enumerate(indices):
            pair = train_ds[idx]
            prompt, chosen, rejected = pair["prompt"], pair["chosen"], pair["rejected"]

            chosen_enc = tokenize_pair(tokenizer, prompt, chosen)
            rejected_enc = tokenize_pair(tokenizer, prompt, rejected)

            def to_cuda(d): return {k: v.unsqueeze(0).cuda() for k, v in d.items()}

            c = to_cuda(chosen_enc)
            r = to_cuda(rejected_enc)

            policy_c_lp = compute_log_probs(policy, c["input_ids"], c["attention_mask"], c["labels"])
            policy_r_lp = compute_log_probs(policy, r["input_ids"], r["attention_mask"], r["labels"])

            with torch.no_grad():
                ref_c_lp = compute_log_probs(ref_model, c["input_ids"], c["attention_mask"], c["labels"])
                ref_r_lp = compute_log_probs(ref_model, r["input_ids"], r["attention_mask"], r["labels"])

            loss = dpo_loss(policy_c_lp, policy_r_lp, ref_c_lp, ref_r_lp, beta=args.beta)
            loss = loss / args.grad_accum
            loss.backward()
            train_loss_sum += loss.item() * args.grad_accum

            if (step_i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                optimizer.zero_grad()

            if step_i % 50 == 0:
                logger.info(f"Epoch {epoch+1} step {step_i}/{len(train_ds)} loss={train_loss_sum/(step_i+1):.4f}")

        avg_train = train_loss_sum / len(train_ds)
        results["train_losses"].append(avg_train)

        # --- Validate ---
        policy.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for idx in range(len(val_ds)):
                pair = val_ds[idx]
                prompt, chosen, rejected = pair["prompt"], pair["chosen"], pair["rejected"]
                chosen_enc = tokenize_pair(tokenizer, prompt, chosen)
                rejected_enc = tokenize_pair(tokenizer, prompt, rejected)
                c = {k: v.unsqueeze(0).cuda() for k, v in chosen_enc.items()}
                r = {k: v.unsqueeze(0).cuda() for k, v in rejected_enc.items()}
                policy_c_lp = compute_log_probs(policy, c["input_ids"], c["attention_mask"], c["labels"])
                policy_r_lp = compute_log_probs(policy, r["input_ids"], r["attention_mask"], r["labels"])
                ref_c_lp = compute_log_probs(ref_model, c["input_ids"], c["attention_mask"], c["labels"])
                ref_r_lp = compute_log_probs(ref_model, r["input_ids"], r["attention_mask"], r["labels"])
                l = dpo_loss(policy_c_lp, policy_r_lp, ref_c_lp, ref_r_lp, beta=args.beta)
                val_loss_sum += l.item()

        avg_val = val_loss_sum / max(len(val_ds), 1)
        results["val_losses"].append(avg_val)
        logger.info(f"Epoch {epoch+1}: train_loss={avg_train:.4f} val_loss={avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            policy.save_pretrained(output_dir / "best_checkpoint")
            processor.save_pretrained(output_dir / "best_checkpoint")
            logger.info(f"  Saved best (val_loss={best_val_loss:.4f})")

    policy.save_pretrained(output_dir / "final_checkpoint")
    processor.save_pretrained(output_dir / "final_checkpoint")
    results["best_val_loss"] = best_val_loss

    with open(output_dir / "dpo_results.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"DPO training complete. Best val_loss={best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_checkpoint", default="./outputs/m2_repair_sft/best_checkpoint")
    parser.add_argument("--train_data", required=True)
    parser.add_argument("--val_data", required=True)
    parser.add_argument("--output_dir", default="./outputs/m4_repair_dpo")
    parser.add_argument("--model_path",
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
