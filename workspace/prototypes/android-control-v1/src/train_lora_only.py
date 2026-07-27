"""
LoRA-only baseline: ablate out the mem_token contribution in TokMem-Adapt.

Matches Adapt Phase 1 config exactly, minus the mem tokens:
  - LoRA r=8, alpha=16, q_proj + v_proj, all layers
  - 1 epoch on 23,714 preprocessed samples (mem_token prefix stripped at load)
  - lr=1e-4, bs=1, grad_accum=4, bf16, grad_ckpt

After training, LoRA is merged into the backbone and saved as a standard HF
checkpoint (drop-in for inference.py without mem_token handling).

Outputs:
  outputs/ckpts/lora_only_qwen3vl/
    config.json, model.safetensors*, tokenizer*, ...   (merged backbone)
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_loader import OSGenesisDataset, collate_fn, TrajectoryOrderedSampler
from model_utils import get_vlm_class


ROOT        = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
MODEL_PATH  = os.environ.get(
    "TOKMEM_BACKBONE",
    "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct",
)
TRAIN_JSONL = ROOT / "outputs" / "preprocessed" / "train_ac_tokmem.jsonl"
TRAJ_JSON   = ROOT / "outputs" / "preprocessed" / "trajectories.json"
SCR_DIR     = ROOT / "os_genesis_mobile_screenshots"


def train(args):
    device = args.device
    dtype = torch.bfloat16

    print(f"Loading backbone: {MODEL_PATH}")
    ModelCls = get_vlm_class(MODEL_PATH)
    backbone = ModelCls.from_pretrained(
        MODEL_PATH, torch_dtype=dtype,
    ).to(device)
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH, min_pixels=28 * 28, max_pixels=1024 * 1024,
    )
    print(f"  class: {type(backbone).__name__}")

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(backbone, lora_cfg)
    model.gradient_checkpointing_enable()
    model.train()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"LoRA trainable: {trainable:,} / {total:,} ({trainable/total*100:.4f}%)")

    dataset = OSGenesisDataset(
        jsonl_path=str(TRAIN_JSONL),
        processor=processor,
        screenshot_dir=str(SCR_DIR),
        max_seq_len=args.max_seq_len,
        strip_mem_prefix=True,
    )
    if args.smoke:
        subset_ds = Subset(dataset, range(min(args.smoke_n, len(dataset))))
        print(f"[smoke] using {len(subset_ds)} samples (no trajectory sampling)")
        loader = DataLoader(
            subset_ds, batch_size=args.batch_size, shuffle=True,
            collate_fn=collate_fn, num_workers=args.num_workers,
            pin_memory=False, drop_last=False,
        )
    else:
        traj_sampler = TrajectoryOrderedSampler(
            dataset=dataset, trajectories_json=str(TRAJ_JSON), seed=42,
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size, sampler=traj_sampler,
            collate_fn=collate_fn, num_workers=args.num_workers,
            pin_memory=False, drop_last=False,
        )

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(loader) * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"LoRA-only baseline (no mem tokens)")
    print(f"  samples:      {len(dataset)}")
    print(f"  epochs:       {args.epochs}")
    print(f"  lr:           {args.lr}")
    print(f"  lora_r:       {args.lora_r}")
    print(f"  grad_accum:   {args.grad_accum}")
    print(f"  total_steps:  {total_steps}")
    print(f"  save_dir:     {save_dir}")
    print(f"{'='*60}\n")

    global_step = 0
    running_loss = 0.0
    running_count = 0
    bad_batches = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        if not args.smoke and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        for batch_idx, batch in enumerate(loader):
            if batch is None:
                bad_batches += 1
                continue

            fwd = {
                "input_ids":      batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels":         batch["labels"].to(device),
            }
            if batch.get("pixel_values") is not None:
                fwd["pixel_values"] = batch["pixel_values"].to(device, dtype=dtype)
            if batch.get("image_grid_thw") is not None:
                fwd["image_grid_thw"] = batch["image_grid_thw"].to(device)
            if batch.get("mm_token_type_ids") is not None:
                fwd["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

            outputs = model(**fwd)
            loss = outputs.loss
            (loss / args.grad_accum).backward()

            running_loss  += loss.item()
            running_count += 1

            if (batch_idx + 1) % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % args.log_interval == 0:
                    avg = running_loss / max(1, running_count)
                    cur_lr = scheduler.get_last_lr()[0]
                    dt = time.time() - t0
                    print(
                        f"ep {epoch+1}/{args.epochs}  "
                        f"step {global_step}/{total_steps}  "
                        f"loss {avg:.4f}  lr {cur_lr:.2e}  "
                        f"skipped {bad_batches}  elapsed {dt/60:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_count = 0

                if args.smoke and global_step == 1:
                    if torch.cuda.is_available():
                        mem_gb = torch.cuda.memory_allocated(device) / 1e9
                        peak = torch.cuda.max_memory_allocated(device) / 1e9
                        print(f"[VRAM] alloc {mem_gb:.1f} GB, peak {peak:.1f} GB")

    # Merge LoRA into backbone and save as a standard HF ckpt.
    print(f"\nMerging LoRA into backbone...")
    merged = model.merge_and_unload()
    merged.save_pretrained(str(save_dir))
    processor.save_pretrained(str(save_dir))
    print(f"Saved merged backbone to {save_dir}")
    print(f"Skipped batches: {bad_batches}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument(
        "--save-dir",
        default=str(ROOT / "outputs" / "ckpts" / "lora_only_qwen3vl"),
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-n", type=int, default=60)
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.log_interval = 1
        args.save_dir = str(ROOT / "outputs" / "ckpts" / "lora_only_qwen3vl_smoke")

    train(args)


if __name__ == "__main__":
    main()
