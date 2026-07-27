"""
Full-parameter SFT baseline on Qwen3-VL-4B (Phase C).

Aligns with OS-Genesis paper's published setup:
  * Train on the full os_genesis_ac_training_data.jsonl (23,924 rows; no
    answer-filter — OS-Genesis paper does not filter).
  * task1 (plan+act) and task3 (act-given-plan) samples mixed into a single
    standard SFT run.
  * Loss only on assistant turn (prefix-based mask, matches TokMem).
  * All parameters are trainable (no LoRA, no freezing).

Hparams (as specified by user, with no official OS-Genesis reference):
  lr           = 2e-5
  epochs       = 2
  warmup       = 10% linear
  bs           = 1  per step
  grad_accum   = 8  (effective bs = 8)
  dtype        = bf16
  optimizer    = AdamW, weight_decay = 0.01
  gradient checkpointing: ON (required for bf16+all-params on 4B model)

VRAM: bf16 full-SFT on 4.4B ≈ 22 GB with grad checkpointing, headroom 60 GB
on A100-80GB.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import AutoProcessor, get_linear_schedule_with_warmup
from torch.nn.utils.rnn import pad_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import get_vlm_class


ROOT       = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
MODEL_PATH = "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct"
RAW_JSONL  = ROOT / "os_genesis_ac_training_data.jsonl"
SCR_DIR    = ROOT / "os_genesis_mobile_screenshots"


class RawOSGenesisDataset(Dataset):
    """Reads raw os_genesis_ac_training_data.jsonl (all 23,924 rows, no filter).

    Uses the same prefix-based loss mask as data_loader.OSGenesisDataset:
    mask the user turn to -100, label the assistant turn through <|im_end|>.
    """

    def __init__(self, jsonl_path, processor, screenshot_dir,
                 max_seq_len=8192, verbose=True):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.screenshot_dir = Path(screenshot_dir)
        self.max_seq_len = max_seq_len
        self.samples = []
        with open(jsonl_path) as f:
            for line in f:
                self.samples.append(json.loads(line))
        if verbose:
            print(f"[RawOSGenesisDataset] {len(self.samples)} rows from "
                  f"{jsonl_path}")
            print(f"[RawOSGenesisDataset] screenshots: {self.screenshot_dir}")
            print(f"[RawOSGenesisDataset] max_seq_len: {self.max_seq_len}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img_path = self.screenshot_dir / s["image"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            return None

        human_value = s["conversations"][0]["value"]
        gpt_value   = s["conversations"][1]["value"]
        if human_value.startswith("<image>\n"):
            user_text = human_value[len("<image>\n"):]
        elif human_value.startswith("<image>"):
            user_text = human_value[len("<image>"):].lstrip()
        else:
            user_text = human_value

        user_messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_text},
        ]}]
        full_messages = user_messages + [
            {"role": "assistant", "content": gpt_value}
        ]

        prefix_text = self.processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True)
        full_text = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False)

        try:
            prefix_inputs = self.processor(
                text=[prefix_text], images=[image],
                return_tensors="pt", padding=False,
            )
            full_inputs = self.processor(
                text=[full_text], images=[image],
                return_tensors="pt", padding=False,
            )
        except Exception:
            return None

        prefix_ids = prefix_inputs["input_ids"][0]
        full_ids   = full_inputs["input_ids"][0]
        if full_ids.shape[0] < prefix_ids.shape[0] or \
           not torch.equal(full_ids[:prefix_ids.shape[0]], prefix_ids):
            return None

        input_ids      = full_ids
        attention_mask = full_inputs["attention_mask"][0]
        pixel_values   = full_inputs.get("pixel_values")
        image_grid_thw = full_inputs.get("image_grid_thw")
        mm_tti = full_inputs.get("mm_token_type_ids")
        if mm_tti is not None:
            mm_tti = mm_tti[0]

        labels = input_ids.clone()
        labels[:prefix_ids.shape[0]] = -100
        if input_ids.shape[0] > self.max_seq_len:
            return None

        return {
            "input_ids": input_ids, "attention_mask": attention_mask,
            "labels": labels, "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw, "mm_token_type_ids": mm_tti,
        }


def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    PAD_ID = 151643
    input_ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True,
                             padding_value=PAD_ID)
    attention_mask = pad_sequence([b["attention_mask"] for b in batch],
                                  batch_first=True, padding_value=0)
    labels = pad_sequence([b["labels"] for b in batch], batch_first=True,
                          padding_value=-100)
    has_mmtti = all(b.get("mm_token_type_ids") is not None for b in batch)
    mm_tti = None
    if has_mmtti:
        mm_tti = pad_sequence([b["mm_token_type_ids"] for b in batch],
                              batch_first=True, padding_value=0)
    # bs=1 assumed for vision tensors
    pixel_values   = batch[0].get("pixel_values")
    image_grid_thw = batch[0].get("image_grid_thw")
    return {
        "input_ids": input_ids, "attention_mask": attention_mask,
        "labels": labels, "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw, "mm_token_type_ids": mm_tti,
    }


def train(args):
    device = args.device
    dev_idx = torch.device(device).index or 0
    torch.cuda.set_device(dev_idx)

    print(f"Loading processor: {MODEL_PATH}")
    processor = AutoProcessor.from_pretrained(MODEL_PATH, max_pixels=1024*1024)

    print(f"Loading model (full-SFT): {MODEL_PATH}")
    ModelCls = get_vlm_class(MODEL_PATH)
    t0 = time.time()
    model = ModelCls.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16
                                     ).to(device)
    print(f"  model class: {type(model).__name__}")
    print(f"  load time: {time.time()-t0:.1f}s")
    model.gradient_checkpointing_enable()

    # Every parameter trainable.
    for p in model.parameters():
        p.requires_grad = True
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  params: {trainable:,} / {total:,} trainable "
          f"({trainable/total*100:.2f}%)")

    # Data.
    dataset = RawOSGenesisDataset(
        jsonl_path=str(RAW_JSONL),
        processor=processor,
        screenshot_dir=str(SCR_DIR),
        max_seq_len=args.max_seq_len,
    )
    if args.smoke:
        dataset = Subset(dataset, range(min(args.smoke_n, len(dataset))))
        print(f"[smoke] using {len(dataset)} samples")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=not args.smoke,
        collate_fn=collate_fn, num_workers=args.num_workers,
        pin_memory=False, drop_last=False,
    )

    # Optimizer + schedule.
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay,
                      betas=(0.9, 0.999), eps=1e-8)
    total_steps = max(1, len(loader) * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Full-SFT training")
    print(f"  model:        {MODEL_PATH}")
    print(f"  data:         {RAW_JSONL} ({len(dataset)} rows, NO answer filter)")
    print(f"  epochs:       {args.epochs}")
    print(f"  lr:           {args.lr}")
    print(f"  weight_decay: {args.weight_decay}")
    print(f"  batch_size:   {args.batch_size}")
    print(f"  grad_accum:   {args.grad_accum}")
    print(f"  total_steps:  {total_steps}")
    print(f"  save_dir:     {save_dir}")
    print(f"{'='*60}\n")

    global_step = 0
    running_loss = 0.0
    running_count = 0
    bad_batches = 0
    t_loop = time.time()

    for epoch in range(args.epochs):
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
                fwd["pixel_values"] = batch["pixel_values"].to(device, dtype=torch.bfloat16)
            if batch.get("image_grid_thw") is not None:
                fwd["image_grid_thw"] = batch["image_grid_thw"].to(device)
            if batch.get("mm_token_type_ids") is not None:
                fwd["mm_token_type_ids"] = batch["mm_token_type_ids"].to(device)

            out = model(**fwd)
            loss = out.loss
            (loss / args.grad_accum).backward()
            running_loss += loss.item()
            running_count += 1

            if (batch_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % args.log_interval == 0:
                    avg = running_loss / max(1, running_count)
                    cur_lr = scheduler.get_last_lr()[0]
                    dt = time.time() - t_loop
                    print(f"ep {epoch+1}/{args.epochs}  "
                          f"step {global_step}/{total_steps}  "
                          f"loss {avg:.4f}  lr {cur_lr:.2e}  "
                          f"skipped {bad_batches}  "
                          f"elapsed {dt/60:.1f}m")
                    running_loss = 0.0
                    running_count = 0

                if args.smoke and global_step == 1:
                    if torch.cuda.is_available():
                        alloc = torch.cuda.memory_allocated(dev_idx)/1e9
                        peak  = torch.cuda.max_memory_allocated(dev_idx)/1e9
                        print(f"[VRAM] alloc {alloc:.1f} GB, peak {peak:.1f} GB")

        if not args.smoke:
            ep_dir = save_dir / f"epoch{epoch+1}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            print(f"\nSaving epoch {epoch+1} checkpoint to {ep_dir} ...")
            model.save_pretrained(str(ep_dir), safe_serialization=True)
            processor.save_pretrained(str(ep_dir))

    # Final save.
    if not args.smoke:
        final_dir = save_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir), safe_serialization=True)
        processor.save_pretrained(str(final_dir))
        print(f"\nFinal ckpt: {final_dir}")
    else:
        print("\n[smoke] no checkpoints saved")
    print(f"Skipped batches: {bad_batches}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--save-dir", default=str(ROOT / "outputs/ckpts/full_sft_qwen3vl"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-n", type=int, default=20)
    args = p.parse_args()

    if args.smoke:
        args.epochs = 1
        args.log_interval = 1
        args.save_dir = str(ROOT / "outputs/ckpts/full_sft_smoke")

    train(args)


if __name__ == "__main__":
    main()
