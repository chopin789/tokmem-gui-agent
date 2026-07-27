"""
Phase B TokMem-NoAdapt training.

Trains 7 memory token embeddings on the frozen Qwen2-VL-7B backbone using the
preprocessed OS-Genesis AC data. No LoRA warmup (this is the NoAdapt baseline).

Usage (smoke test, 100 samples):
  python src/train_noadapt.py --smoke

Usage (full training, 2 epochs):
  python src/train_noadapt.py --epochs 2 --save-dir outputs/ckpts/noadapt
"""

import argparse
import os
import sys
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import get_linear_schedule_with_warmup

# Allow importing sibling modules when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokmem_model import TokMemModel, PROCEDURE_TOKENS
from data_loader import OSGenesisDataset, collate_fn, TrajectoryOrderedSampler


# ── Defaults (per Phase B plan) ─────────────────────────────────────

ROOT          = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
MODEL_PATH    = os.environ.get(
    "TOKMEM_BACKBONE",
    "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct",
)
DEFAULT_TRAIN_JSONL = ROOT / "outputs" / "preprocessed" / "train_ac_tokmem.jsonl"
TRAJ_JSON     = ROOT / "outputs" / "preprocessed" / "trajectories.json"
SCREENSHOT_DIR = ROOT / "os_genesis_mobile_screenshots"


def train(args):
    device = args.device

    # ── Model ──
    model = TokMemModel(
        model_name=MODEL_PATH,
        procedure_tokens=PROCEDURE_TOKENS,
        device=device,
        dtype=torch.bfloat16,
        min_pixels=28 * 28,
        max_pixels=1024 * 1024,
        enable_gradient_checkpointing=True,
    )
    model.train()

    # ── Data ──
    dataset = OSGenesisDataset(
        jsonl_path=str(args.train_jsonl),
        processor=model.processor,
        screenshot_dir=str(SCREENSHOT_DIR),
        max_seq_len=args.max_seq_len,
    )

    # Trajectory-aware sampler (must be built on the full dataset so raw_uid→index
    # mapping is correct). For smoke mode we then subset by limiting the yielded
    # indices post-hoc via Subset + SubsetRandomSampler? Simpler: subset=first N
    # dataset indices and disable trajectory sampling.
    if args.smoke:
        subset_ds = Subset(dataset, range(min(args.smoke_n, len(dataset))))
        print(f"[smoke] using {len(subset_ds)} samples (no trajectory sampling)")
        loader = DataLoader(
            subset_ds,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=False,
            drop_last=False,
        )
    else:
        traj_sampler = TrajectoryOrderedSampler(
            dataset=dataset,
            trajectories_json=str(TRAJ_JSON),
            seed=42,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            sampler=traj_sampler,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            pin_memory=False,
            drop_last=False,
        )

    # ── Optimizer & scheduler ──
    trainable = model.get_trainable_parameters()
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = max(1, len(loader) * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TokMem-NoAdapt Training")
    print(f"  model:        {MODEL_PATH}")
    print(f"  data:         {args.train_jsonl}")
    print(f"  samples:      {len(dataset)}")
    print(f"  epochs:       {args.epochs}")
    print(f"  lr:           {args.lr}")
    print(f"  batch_size:   {args.batch_size}")
    print(f"  grad_accum:   {args.grad_accum}")
    print(f"  max_seq_len:  {args.max_seq_len}")
    print(f"  total_steps:  {total_steps}")
    print(f"  save_dir:     {save_dir}")
    print(f"{'='*60}\n")

    # ── Training loop ──
    global_step = 0
    running_loss      = 0.0
    running_mem_loss  = 0.0
    running_count     = 0
    bad_batches       = 0
    t0 = time.time()

    proc_token_tensor = model._procedure_token_tensor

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
                fwd["pixel_values"] = batch["pixel_values"].to(device, dtype=model.dtype)
            if batch.get("image_grid_thw") is not None:
                fwd["image_grid_thw"] = batch["image_grid_thw"].to(device)
            if batch.get("mm_token_type_ids") is not None:
                fwd["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

            outputs = model(**fwd)
            loss = outputs.loss
            if loss is None:
                # Should not happen (labels provided) but guard anyway.
                logits = outputs.logits
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = fwd["labels"][..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

            # Mem loss (monitoring only — routing signal).
            with torch.no_grad():
                logits = outputs.logits
                sl = logits[..., :-1, :].contiguous()
                slab = fwd["labels"][..., 1:].contiguous()
                mem_mask = torch.isin(slab, proc_token_tensor)
                if mem_mask.any():
                    ml = F.cross_entropy(
                        sl.view(-1, sl.size(-1))[mem_mask.view(-1)],
                        slab.view(-1)[mem_mask.view(-1)],
                    )
                    running_mem_loss += ml.item()

            (loss / args.grad_accum).backward()
            running_loss  += loss.item()
            running_count += 1

            if (batch_idx + 1) % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % args.log_interval == 0:
                    avg  = running_loss / max(1, running_count)
                    mavg = running_mem_loss / max(1, running_count)
                    cur_lr = scheduler.get_last_lr()[0]
                    dt = time.time() - t0
                    print(
                        f"ep {epoch+1}/{args.epochs}  "
                        f"step {global_step}/{total_steps}  "
                        f"loss {avg:.4f}  mem_loss {mavg:.4f}  "
                        f"lr {cur_lr:.2e}  "
                        f"skipped {bad_batches}  "
                        f"elapsed {dt/60:.1f}m"
                    )
                    running_loss = running_mem_loss = 0.0
                    running_count = 0

                # Periodic VRAM check (smoke test only)
                if args.smoke and global_step == 1:
                    if torch.cuda.is_available():
                        mem_gb = torch.cuda.memory_allocated(device) / 1e9
                        max_mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
                        print(f"[VRAM] alloc {mem_gb:.1f} GB, peak {max_mem_gb:.1f} GB")

        # Epoch-end save.
        if not args.smoke:
            ckpt = save_dir / f"mem_bank_epoch{epoch+1}.pt"
            model.save_memory_bank(str(ckpt))

    # Final save.
    final = save_dir / ("mem_bank_smoke.pt" if args.smoke else "mem_bank_final.pt")
    model.save_memory_bank(str(final))
    print(f"\nTraining complete. Final ckpt: {final}")
    print(f"Skipped batches (corrupt/too-long): {bad_batches}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-dir", default=str(ROOT / "outputs" / "ckpts" / "noadapt"))
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL,
                        help="Preprocessed training JSONL. "
                             "Defaults to v1 (train_ac_tokmem.jsonl).")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 100 samples × 1 epoch")
    parser.add_argument("--smoke-n", type=int, default=100)
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.log_interval = 1
        args.save_dir = str(ROOT / "outputs" / "ckpts" / "smoke")

    train(args)


if __name__ == "__main__":
    main()
