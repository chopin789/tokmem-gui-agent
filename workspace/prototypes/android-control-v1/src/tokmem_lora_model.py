"""
TokMem-Adapt Phase 1 model: Qwen2-VL-7B + LoRA + mem_tokens.

Used during adaptation phase. Three trainable components (in order of param
count):
  1. LoRA adapter (~4.7M params) on q_proj + v_proj across all 28 layers.
  2. 7 memory token embeddings (25K params) via monkey-patched forwards.
  3. Everything else is frozen.

Phase 2 merges the LoRA adapter into the backbone via `merge_and_unload()`,
after which the backbone is fully frozen and only the memory token embeddings
remain trainable (equivalent to TokMemModel).
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from typing import List
from transformers import AutoProcessor
from peft import LoraConfig, get_peft_model, PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_utils import (
    get_vlm_class,
    locate_text_embed_tokens,
    locate_lm_head,
    get_text_hidden_size,
)


PROCEDURE_TOKENS: List[str] = [
    "<MEM_click>",
    "<MEM_type>",
    "<MEM_scroll>",
    "<MEM_open_app>",
    "<MEM_navigate_back>",
    "<MEM_long_press>",
    "<MEM_wait>",
]


class TokMemLoRAModel(nn.Module):
    """Qwen2-VL-7B + LoRA (q_proj+v_proj) + 7 trainable memory tokens.

    Used for Adapt Phase 1 (joint LoRA + mem training).

    Args:
        lora_r: LoRA rank (default 8)
        lora_alpha: LoRA alpha (default 16)
        lora_targets: LoRA target modules (default q_proj, v_proj)
    """

    def __init__(
        self,
        model_name: str,
        procedure_tokens: List[str] = PROCEDURE_TOKENS,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        min_pixels: int = 28 * 28,
        max_pixels: int = 1024 * 1024,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_targets=("q_proj", "v_proj"),
        seed: int = 42,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.procedure_tokens = list(procedure_tokens)
        self.num_procedures = len(self.procedure_tokens)

        # ── Processor + tokenizer ────────────────────────────────────
        self.processor = AutoProcessor.from_pretrained(
            model_name, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.tokenizer = self.processor.tokenizer
        self.original_vocab_size = len(self.tokenizer)

        existing_specials = getattr(
            self.tokenizer, "additional_special_tokens", []
        ) or []
        num_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": existing_specials + self.procedure_tokens}
        )
        assert num_added == self.num_procedures

        self.procedure_token_ids = [
            self.tokenizer.convert_tokens_to_ids(t) for t in self.procedure_tokens
        ]

        # ── Backbone ────────────────────────────────────────────────
        print(f"Loading backbone: {model_name}")
        ModelCls = get_vlm_class(model_name)
        backbone = ModelCls.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)
        print(f"  backbone class: {type(backbone).__name__}, "
              f"family: {backbone.config.model_type}")

        embed_mod_pre, embed_name = locate_text_embed_tokens(backbone)
        embed_vocab = embed_mod_pre.weight.shape[0]
        if max(self.procedure_token_ids) >= embed_vocab:
            backbone.resize_token_embeddings(len(self.tokenizer))

        self.hidden_dim = get_text_hidden_size(backbone)
        print(f"  embed path (pre-LoRA): {embed_name}")
        print(f"  hidden_dim: {self.hidden_dim}")

        # ── LoRA (adapter on q_proj + v_proj, all layers) ─────────
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=list(lora_targets),
            bias="none",
            task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(backbone, lora_cfg)
        self.model.gradient_checkpointing_enable()

        # Freeze everything that's NOT a LoRA param (PEFT already freezes by
        # default; this is defensive). LoRA params have requires_grad=True.
        # We'll add mem_token params separately.

        # ── Trainable memory embeddings (coupled) ─────────────────
        self.trainable_embeddings = nn.Parameter(
            self._init_mem_embeddings(seed=seed)
        )

        # Register routing buffers.
        vocab_size = self._get_embed_module().weight.shape[0]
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

        # Stats.
        lora_params = sum(p.numel() for n, p in self.model.named_parameters()
                          if p.requires_grad and "lora" in n.lower())
        mem_params  = self.trainable_embeddings.numel()
        all_train   = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total       = sum(p.numel() for p in self.parameters())
        print(f"Trainable breakdown:")
        print(f"  LoRA:        {lora_params:>12,}")
        print(f"  Mem tokens:  {mem_params:>12,}")
        print(f"  Total:       {all_train:>12,} / {total:,} ({all_train/total*100:.4f}%)")

    # ─────────────────────────────────────────────────────────────────

    def _get_embed_module(self):
        """Reach the embed_tokens module through PEFT wrapping.

        PEFT wraps the HF model: self.model is PeftModel → .base_model →
        inner HF model. The text embed location varies by family (Qwen2-VL
        vs Qwen3-VL), so we walk from the PEFT inner model using our helper.
        """
        # Unwrap PEFT if present, otherwise use model directly.
        peft_wrapper = getattr(self.model, "base_model", None)
        if peft_wrapper is not None:
            inner = getattr(peft_wrapper, "model", peft_wrapper)
        else:
            inner = self.model
        mod, _ = locate_text_embed_tokens(inner)
        return mod

    def _get_lm_head(self):
        peft_wrapper = getattr(self.model, "base_model", None)
        if peft_wrapper is not None:
            inner = getattr(peft_wrapper, "model", peft_wrapper)
        else:
            inner = self.model
        return locate_lm_head(inner)

    def _init_mem_embeddings(self, seed: int = 42) -> torch.Tensor:
        embed = self._get_embed_module().weight.data
        existing = embed[:self.original_vocab_size].to(torch.float32)
        median_norm = existing.norm(dim=1).median()
        gen = torch.Generator(device=embed.device)
        gen.manual_seed(seed)
        init = torch.randn(
            self.num_procedures, self.hidden_dim,
            generator=gen, dtype=torch.float32, device=embed.device,
        )
        cur_norms = init.norm(dim=1, keepdim=True).clamp(min=1e-8)
        init = init * (median_norm / cur_norms)
        return init.to(dtype=embed.dtype)

    def _patch_model_forwards(self):
        embed_module = self._get_embed_module()
        lm_head      = self._get_lm_head()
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

    # ─────────────────────────────────────────────────────────────────

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def get_trainable_parameters(self):
        """Return all trainable params (LoRA + mem tokens)."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        params.append(self.trainable_embeddings)
        return params

    def get_mem_parameters(self):
        return [self.trainable_embeddings]

    def get_lora_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def save_checkpoint(self, save_dir: str):
        """Save LoRA adapter + memory bank into a directory."""
        import os
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)   # PEFT-style adapter
        torch.save({
            "procedure_tokens": self.procedure_tokens,
            "num_procedures":   self.num_procedures,
            "hidden_dim":       self.hidden_dim,
            "embeddings":       self.trainable_embeddings.detach().cpu(),
            "token_ids":        self.procedure_token_ids,
        }, os.path.join(save_dir, "mem_bank.pt"))
        print(f"Phase 1 checkpoint saved to {save_dir}")

    def merge_and_save_backbone(self, save_dir: str):
        """Merge LoRA into backbone and save the merged backbone + mem bank.

        After this call, `self.model` is a plain Qwen2VLForConditionalGeneration
        (LoRA adapters have been absorbed into the main weights).
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        merged = self.model.merge_and_unload()   # returns Qwen2VLForConditionalGeneration
        merged.save_pretrained(save_dir)
        self.processor.save_pretrained(save_dir)
        torch.save({
            "procedure_tokens": self.procedure_tokens,
            "num_procedures":   self.num_procedures,
            "hidden_dim":       self.hidden_dim,
            "embeddings":       self.trainable_embeddings.detach().cpu(),
            "token_ids":        self.procedure_token_ids,
        }, os.path.join(save_dir, "mem_bank.pt"))
        print(f"Merged backbone + mem bank saved to {save_dir}")
