"""
Phase B TokMem-Adapt Phase 2: merge LoRA → backbone, freeze, continue training
mem_token embeddings only.

Loads Phase 1 checkpoint, merges LoRA into backbone (via PEFT merge_and_unload),
freezes all backbone params, then trains mem embeddings for 2 more epochs on
the full data.

Inputs:
  outputs/ckpts/adapt_phase1/   (Phase 1 checkpoint dir)
    adapter_model.safetensors
    adapter_config.json
    mem_bank.pt

Outputs:
  outputs/ckpts/adapt_phase2/
    mem_bank_epoch{N}.pt
    mem_bank_final.pt
    merged_backbone/              (optional, save once at start if --save-merged)
"""

import argparse
import os
import sys
import time
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import (
    AutoProcessor,
    get_linear_schedule_with_warmup,
)
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokmem_model import PROCEDURE_TOKENS
from data_loader import OSGenesisDataset, collate_fn, TrajectoryOrderedSampler
from model_utils import get_vlm_class, locate_text_embed_tokens, locate_lm_head


ROOT        = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
MODEL_PATH  = os.environ.get(
    "TOKMEM_BACKBONE",
    "/gfs/space/private/xb/gui-agent/workspace/models/Qwen3-VL-4B-Instruct",
)
DEFAULT_TRAIN_JSONL = ROOT / "outputs" / "preprocessed" / "train_ac_tokmem.jsonl"
TRAJ_JSON   = ROOT / "outputs" / "preprocessed" / "trajectories.json"
SCR_DIR     = ROOT / "os_genesis_mobile_screenshots"


class MergedTokMemModel(nn.Module):
    """Post-merge TokMem model: backbone with LoRA merged in, frozen.
    Only mem_token embeddings remain trainable (same as TokMemModel behavior).

    Construction:
      1. Load base Qwen2-VL-7B.
      2. Attach Phase 1 LoRA adapter via PeftModel.from_pretrained(...).
      3. Call merge_and_unload() → plain Qwen2VL model with LoRA absorbed.
      4. Load Phase 1 mem_bank and initialize the trainable parameter from it.
      5. Freeze backbone, patch embed/lm_head forwards.
    """

    def __init__(
        self,
        base_model_path: str,
        phase1_ckpt_dir: str,
        procedure_tokens=PROCEDURE_TOKENS,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        min_pixels: int = 28 * 28,
        max_pixels: int = 1024 * 1024,
        enable_gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.procedure_tokens = list(procedure_tokens)
        self.num_procedures = len(self.procedure_tokens)

        # ── Processor + tokenizer ────────────────────────────────────
        self.processor = AutoProcessor.from_pretrained(
            base_model_path, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.tokenizer = self.processor.tokenizer
        self.original_vocab_size = len(self.tokenizer)

        existing_specials = getattr(
            self.tokenizer, "additional_special_tokens", []
        ) or []
        self.tokenizer.add_special_tokens(
            {"additional_special_tokens": existing_specials + self.procedure_tokens}
        )
        self.procedure_token_ids = [
            self.tokenizer.convert_tokens_to_ids(t) for t in self.procedure_tokens
        ]

        # ── Load base + attach LoRA + merge ──────────────────────────
        print(f"[Phase 2] Loading base backbone: {base_model_path}")
        BaseCls = get_vlm_class(base_model_path)
        base = BaseCls.from_pretrained(
            base_model_path, torch_dtype=dtype
        ).to(device)
        print(f"[Phase 2]   backbone class: {type(base).__name__}")

        embed_mod_pre, _ = locate_text_embed_tokens(base)
        embed_vocab = embed_mod_pre.weight.shape[0]
        if max(self.procedure_token_ids) >= embed_vocab:
            base.resize_token_embeddings(len(self.tokenizer))

        print(f"[Phase 2] Attaching LoRA adapter from: {phase1_ckpt_dir}")
        peft_model = PeftModel.from_pretrained(base, phase1_ckpt_dir)
        print(f"[Phase 2] Merging LoRA into backbone...")
        merged = peft_model.merge_and_unload()
        self.model = merged.to(device)
        print(f"[Phase 2]   merged model class: {type(self.model).__name__}")

        text_cfg = getattr(self.model.config, "text_config", None) or self.model.config
        self.hidden_dim = int(text_cfg.hidden_size)

        if enable_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Freeze everything post-merge.
        for p in self.model.parameters():
            p.requires_grad = False

        # ── Load Phase 1 mem bank ────────────────────────────────────
        mem_bank_path = os.path.join(phase1_ckpt_dir, "mem_bank.pt")
        print(f"[Phase 2] Loading mem_bank from: {mem_bank_path}")
        data = torch.load(mem_bank_path, map_location="cpu", weights_only=True)
        assert data["num_procedures"] == self.num_procedures
        assert tuple(data["embeddings"].shape) == (self.num_procedures, self.hidden_dim)

        self.trainable_embeddings = nn.Parameter(
            data["embeddings"].to(device=device, dtype=dtype)
        )

        # Register routing buffers.
        embed_mod_post, _ = locate_text_embed_tokens(self.model)
        vocab_size = embed_mod_post.weight.shape[0]
        mem_lookup = torch.full((vocab_size,), -1, dtype=torch.long, device=device)
        for slot, tid in enumerate(self.procedure_token_ids):
            mem_lookup[tid] = slot
        self.register_buffer("_mem_lookup", mem_lookup, persistent=False)
        self.register_buffer(
            "_procedure_token_tensor",
            torch.tensor(self.procedure_token_ids, device=device, dtype=torch.long),
            persistent=False,
        )

        self._patch_model_forwards()

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"[Phase 2] Trainable params: {trainable:,} / {total:,}")

    def _patch_model_forwards(self):
        embed_module, _ = locate_text_embed_tokens(self.model)
        lm_head = locate_lm_head(self.model)
        orig_embed_fwd = embed_module.forward
        orig_lm_fwd    = lm_head.forward

        def custom_embed(input_ids):
            embeddings = orig_embed_fwd(input_ids)
            indices = self._mem_lookup[input_ids]
            mask = indices >= 0
            if mask.any():
                embeddings = embeddings.clone()
                mem_vectors = self.trainable_embeddings[indices[mask]]
                embeddings[mask] = mem_vectors.to(embeddings.dtype)
            return embeddings

        def custom_lm_head(hidden_states):
            logits = orig_lm_fwd(hidden_states)
            mem_logits = torch.matmul(
                hidden_states.to(self.trainable_embeddings.dtype),
                self.trainable_embeddings.T,
            ).to(logits.dtype)
            logits = logits.index_copy(
                dim=-1,
                index=self._procedure_token_tensor,
                source=mem_logits,
            )
            return logits

        embed_module.forward = custom_embed
        lm_head.forward      = custom_lm_head

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def get_trainable_parameters(self):
        return [self.trainable_embeddings]

    def save_memory_bank(self, path: str):
        torch.save({
            "procedure_tokens": self.procedure_tokens,
            "num_procedures":   self.num_procedures,
            "hidden_dim":       self.hidden_dim,
            "embeddings":       self.trainable_embeddings.detach().cpu(),
            "token_ids":        self.procedure_token_ids,
        }, path)
        print(f"Memory bank saved to {path}")


def train(args):
    device = args.device

    model = MergedTokMemModel(
        base_model_path=MODEL_PATH,
        phase1_ckpt_dir=args.phase1_dir,
        procedure_tokens=PROCEDURE_TOKENS,
        device=device,
        dtype=torch.bfloat16,
    )
    model.train()

    dataset = OSGenesisDataset(
        jsonl_path=str(args.train_jsonl),
        processor=model.processor,
        screenshot_dir=str(SCR_DIR),
        max_seq_len=args.max_seq_len,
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

    optimizer = AdamW(model.get_trainable_parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    total_steps = max(1, len(loader) * args.epochs // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"TokMem-Adapt Phase 2 (mem-only on merged backbone)")
    print(f"  phase1_dir:   {args.phase1_dir}")
    print(f"  samples:      {len(dataset)}")
    print(f"  epochs:       {args.epochs}")
    print(f"  lr:           {args.lr}")
    print(f"  total_steps:  {total_steps}")
    print(f"  save_dir:     {save_dir}")
    print(f"{'='*60}\n")

    global_step = 0
    running_loss = 0.0
    running_mem_loss = 0.0
    running_count = 0
    bad_batches = 0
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
                        f"lr {cur_lr:.2e}  skipped {bad_batches}  "
                        f"elapsed {dt/60:.1f}m"
                    )
                    running_loss = running_mem_loss = 0.0
                    running_count = 0

        if not args.smoke:
            ckpt = save_dir / f"mem_bank_epoch{epoch+1}.pt"
            model.save_memory_bank(str(ckpt))

    final = save_dir / ("mem_bank_smoke.pt" if args.smoke else "mem_bank_final.pt")
    model.save_memory_bank(str(final))
    print(f"\nPhase 2 complete. Final ckpt: {final}")
    print(f"Skipped batches: {bad_batches}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--phase1-dir", default=str(ROOT / "outputs" / "ckpts" / "adapt_phase1"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--save-dir", default=str(ROOT / "outputs" / "ckpts" / "adapt_phase2"))
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN_JSONL,
                        help="Preprocessed training JSONL. "
                             "Defaults to v1 (train_ac_tokmem.jsonl).")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-n", type=int, default=60)
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.log_interval = 1
        args.save_dir = str(ROOT / "outputs" / "ckpts" / "adapt_phase2_smoke")

    train(args)


if __name__ == "__main__":
    main()
