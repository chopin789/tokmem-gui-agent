"""
Training functions for TokMem and LoRA on a list of grounding samples.

Both functions accept `samples` directly so the same code can train on
SeeClick (load externally) or on an in-distribution ScreenSpot fold.

Each call constructs a fresh model — no state carries over between calls,
which is required for k-fold cross-validation independence.
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

# Allow importing from tokmem/src without installing
TOKMEM_SRC = os.path.join(
    os.path.dirname(__file__), "..", "..", "tokmem", "src"
)
sys.path.insert(0, os.path.abspath(TOKMEM_SRC))

from model import TokMemGUIModel
from training import train_tokmem

from screenspot_data import (
    PROCEDURE_TOKENS,
    MAX_PIXELS_NATIVE,
    load_seeclick_samples,
    NativeGroundingDataset,
    collate_fn,
)

# ── Defaults (overridable via function args) ──────────────────────────────

MODEL_NAME  = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
DATA_DIR    = os.path.join(os.path.dirname(__file__), "..", "data", "seeclick")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "outputs")

WEIGHT_DECAY   = 0.0
BATCH_SIZE     = 1
GRAD_ACCUM     = 4
MAX_SEQ_LEN    = 2048
SEED           = 42

MIN_PIXELS = 28 * 28
MAX_PIXELS = MAX_PIXELS_NATIVE


# ── TokMem training ────────────────────────────────────────────────────────

def train_tokmem_grounding(
    device: str,
    save_dir: str,
    samples=None,
    *,
    lr: float = 2e-4,
    num_epochs: int = 3,
    procedure_tokens=None,
    n_train: int = 10000,
    log_interval: int = 50,
):
    """Train TokMem on `samples` (defaults to SeeClick if not provided).

    Always builds a fresh TokMemGUIModel so k-fold runs stay independent.
    """
    if procedure_tokens is None:
        procedure_tokens = PROCEDURE_TOKENS

    if samples is None:
        samples = load_seeclick_samples(DATA_DIR, n_total=n_train, seed=SEED)

    print(f"\n{'='*60}")
    print(f"Training TokMem ({len(procedure_tokens)} tokens) on {len(samples)} samples")
    print(f"Device: {device}  lr={lr}  epochs={num_epochs}")
    print(f"{'='*60}\n")

    model = TokMemGUIModel(
        model_name=MODEL_NAME,
        procedure_tokens=procedure_tokens,
        device=device,
        dtype=torch.bfloat16,
        decouple_embeddings=False,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,   # must match NativeGroundingDataset._smart_resize
    )

    dataset = NativeGroundingDataset(
        samples, model.processor,
        max_length=MAX_SEQ_LEN,
        use_mem_token=True,
        max_pixels=MAX_PIXELS,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )

    train_tokmem(
        model=model,
        train_loader=loader,
        num_epochs=num_epochs,
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        gradient_accumulation_steps=GRAD_ACCUM,
        device=device,
        save_dir=save_dir,
        log_interval=log_interval,
    )

    ckpt = os.path.join(save_dir, "tokmem_final.pt")
    model.save_memory_bank(ckpt)
    print(f"TokMem memory bank saved: {ckpt}")
    return model


# ── LoRA training ──────────────────────────────────────────────────────────

def train_lora_grounding(
    device: str,
    save_dir: str,
    samples=None,
    *,
    lr: float = 2e-4,
    num_epochs: int = 3,
    lora_r: int = 8,
    lora_alpha: int = 16,
    target_modules=("q_proj", "v_proj"),
    n_train: int = 10000,
    log_interval: int = 50,
):
    """Train LoRA on `samples` (defaults to SeeClick).  Fresh model per call."""
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        raise ImportError("peft not installed. Run: pip install peft")

    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from torch.optim import AdamW
    from transformers import get_linear_schedule_with_warmup

    if samples is None:
        samples = load_seeclick_samples(DATA_DIR, n_total=n_train, seed=SEED)

    print(f"\n{'='*60}")
    print(f"Training LoRA (r={lora_r}, target={list(target_modules)}) on {len(samples)} samples")
    print(f"Device: {device}  lr={lr}  epochs={num_epochs}")
    print(f"{'='*60}\n")

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME, torch_dtype=torch.bfloat16
    ).to(device)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=list(target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(backbone, lora_cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()

    dataset = NativeGroundingDataset(
        samples, processor,
        max_length=MAX_SEQ_LEN,
        use_mem_token=False,
        max_pixels=MAX_PIXELS,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    total_steps = max(1, len(loader) * num_epochs // GRAD_ACCUM)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    model.train()
    global_step, running_loss, count = 0, 0.0, 0
    for epoch in range(num_epochs):
        for batch_idx, batch in enumerate(loader):
            if batch is None:
                continue
            fwd = {
                "input_ids":      batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels":         batch["labels"].to(device),
            }
            if batch.get("pixel_values") is not None:
                fwd["pixel_values"]   = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            if batch.get("image_grid_thw") is not None:
                fwd["image_grid_thw"] = batch["image_grid_thw"].to(device)

            out  = model(**fwd)
            loss = out.loss / GRAD_ACCUM
            loss.backward()
            running_loss += loss.item() * GRAD_ACCUM
            count += 1

            if (batch_idx + 1) % GRAD_ACCUM == 0:
                optimizer.step(); optimizer.zero_grad(); scheduler.step()
                global_step += 1
                if global_step % log_interval == 0:
                    print(f"  Step {global_step}/{total_steps}  Loss: {running_loss/count:.4f}  LR: {scheduler.get_last_lr()[0]:.2e}")
                    running_loss, count = 0.0, 0

    ckpt = os.path.join(save_dir, "lora_adapter")
    model.save_pretrained(ckpt)
    processor.save_pretrained(ckpt)
    print(f"LoRA adapter saved: {ckpt}")
    return model, processor


# ── CLI (legacy: SeeClick training) ────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["tokmem", "lora"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-dir", default=None)
    parser.add_argument("--n-train", type=int, default=10000)
    parser.add_argument("--epochs",  type=int, default=1)
    parser.add_argument("--lr",      type=float, default=2e-4)
    args = parser.parse_args()

    save_dir = args.save_dir or os.path.join(OUTPUT_DIR, args.method)
    os.makedirs(save_dir, exist_ok=True)

    if args.method == "tokmem":
        train_tokmem_grounding(args.device, save_dir,
                               lr=args.lr, num_epochs=args.epochs, n_train=args.n_train)
    else:
        train_lora_grounding(args.device, save_dir,
                             lr=args.lr, num_epochs=args.epochs, n_train=args.n_train)


if __name__ == "__main__":
    main()
