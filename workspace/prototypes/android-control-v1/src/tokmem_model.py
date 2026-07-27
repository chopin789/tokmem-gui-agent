"""
TokMem model for Phase B — Qwen2-VL-7B-Instruct with 7 action_type memory tokens.

Design:
  - Backbone fully frozen.
  - 7 memory tokens added as single special tokens to the tokenizer.
  - Single trainable nn.Parameter [7, hidden_dim] shared between input embedding
    and LM head (coupled mode).
  - Initialization: L2 norm median rescaling from pretrained embeddings.
  - embed_tokens.forward and lm_head.forward are monkey-patched to route mem
    tokens to the trainable parameter.

Verified on Qwen2-VL-7B-Instruct (transformers 5.5.0):
  - embed path: model.model.language_model.embed_tokens
  - vocab: 151657 active → 151664 after mem tokens (within 152064 reserved slots)
  - hidden_size: 3584 (via config.text_config.hidden_size)
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from typing import List, Optional
from transformers import AutoProcessor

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


class TokMemModel(nn.Module):
    """Qwen2-VL-7B backbone + 7 trainable memory token embeddings."""

    def __init__(
        self,
        model_name: str,
        procedure_tokens: List[str] = PROCEDURE_TOKENS,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        min_pixels: int = 28 * 28,
        max_pixels: int = 1024 * 1024,
        enable_gradient_checkpointing: bool = True,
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

        # Record the pre-existing vocab size (used for init median norm calc).
        self.original_vocab_size = len(self.tokenizer)

        # Add procedure tokens as special tokens.
        existing_specials = getattr(
            self.tokenizer, "additional_special_tokens", []
        ) or []
        num_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": existing_specials + self.procedure_tokens}
        )
        assert num_added == self.num_procedures, (
            f"expected to add {self.num_procedures} tokens, got {num_added}"
        )

        # Cache token ids.
        self.procedure_token_ids = [
            self.tokenizer.convert_tokens_to_ids(t) for t in self.procedure_tokens
        ]
        for name, tid in zip(self.procedure_tokens, self.procedure_token_ids):
            assert tid is not None and tid != self.tokenizer.unk_token_id, (
                f"{name} not registered"
            )

        # ── Backbone ────────────────────────────────────────────────
        print(f"Loading backbone: {model_name}")
        ModelCls = get_vlm_class(model_name)
        self.model = ModelCls.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)
        print(f"  model class: {type(self.model).__name__}, "
              f"family: {self.model.config.model_type}")

        # Resize embeddings if any added mem_token id lies outside the current
        # embedding table. (Qwen2-VL reserves 152064 slots; Qwen3-VL 151936.)
        embed_module_init, embed_name = locate_text_embed_tokens(self.model)
        embed_vocab = embed_module_init.weight.shape[0]
        max_token_id = max(self.procedure_token_ids)
        if max_token_id >= embed_vocab:
            print(f"Resizing embeddings: {embed_vocab} -> {len(self.tokenizer)}")
            self.model.resize_token_embeddings(len(self.tokenizer))
            # Refresh module handle after resize (may be new object).
            embed_module_init, embed_name = locate_text_embed_tokens(self.model)

        # Hidden dim (from text_config).
        self.hidden_dim = get_text_hidden_size(self.model)
        print(f"  embed path: {embed_name}")
        print(f"  hidden_dim: {self.hidden_dim}")

        # Gradient checkpointing (useful during Adapt Phase 1 when LoRA trains too).
        if enable_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Freeze everything in the backbone.
        for p in self.model.parameters():
            p.requires_grad = False

        # ── Trainable memory embeddings (coupled: shared input / lm_head) ──
        self.trainable_embeddings = nn.Parameter(
            self._init_mem_embeddings(seed=seed)
        )

        # Register routing tensors on device (for patched forwards).
        vocab_size = embed_module_init.weight.shape[0]
        mem_lookup = torch.full(
            (vocab_size,), -1, dtype=torch.long, device=device
        )
        for slot, tid in enumerate(self.procedure_token_ids):
            mem_lookup[tid] = slot
        self.register_buffer("_mem_lookup", mem_lookup, persistent=False)
        self.register_buffer(
            "_procedure_token_tensor",
            torch.tensor(self.procedure_token_ids, device=device, dtype=torch.long),
            persistent=False,
        )

        # Patch embed_tokens.forward and lm_head.forward.
        self._patch_model_forwards()

        # Stats.
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        print(f"Trainable parameters: {trainable:,} / {total:,} "
              f"({trainable/total*100:.4f}%)")
        print(f"Memory embeddings: {self.num_procedures} tokens × {self.hidden_dim} dim")

    # ─────────────────────────────────────────────────────────────────

    def _init_mem_embeddings(self, seed: int = 42) -> torch.Tensor:
        """L2 norm median rescaling (TokMem paper Eq. 5-6)."""
        embed_mod, _ = locate_text_embed_tokens(self.model)
        embed_weight = embed_mod.weight.data
        # Use only the pre-existing vocab rows (rows past original_vocab_size may
        # be reserved/uninitialized). Cast to float32 for stable norm.
        existing = embed_weight[:self.original_vocab_size].to(torch.float32)
        median_norm = existing.norm(dim=1).median()

        gen = torch.Generator(device=embed_weight.device)
        gen.manual_seed(seed)
        init = torch.randn(
            self.num_procedures, self.hidden_dim,
            generator=gen, dtype=torch.float32, device=embed_weight.device,
        )
        cur_norms = init.norm(dim=1, keepdim=True).clamp(min=1e-8)
        init = init * (median_norm / cur_norms)
        return init.to(dtype=embed_weight.dtype)

    def _patch_model_forwards(self):
        """Monkey-patch embed_tokens.forward and lm_head.forward to route
        memory token ids through the trainable parameter.

        Note: for tie_word_embeddings=True families (e.g. Qwen3-VL), the
        embed and lm_head share weight storage — but the forward functions
        are separate objects, so monkey-patching each independently still
        works. The trainable parameter is our shared source of truth; the
        tied backbone weights are never read for mem token rows (they are
        overwritten by our patched forwards).
        """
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

    # ─────────────────────────────────────────────────────────────────

    def forward(self, **kwargs):
        return self.model(**kwargs)

    def get_trainable_parameters(self):
        return [self.trainable_embeddings]

    def save_memory_bank(self, path: str):
        torch.save({
            "procedure_tokens":    self.procedure_tokens,
            "num_procedures":      self.num_procedures,
            "hidden_dim":          self.hidden_dim,
            "embeddings":          self.trainable_embeddings.detach().cpu(),
            "token_ids":           self.procedure_token_ids,
        }, path)
        print(f"Memory bank saved to {path}")

    def load_memory_bank(self, path: str):
        data = torch.load(path, map_location="cpu", weights_only=True)
        assert data["num_procedures"] == self.num_procedures
        assert tuple(data["embeddings"].shape) == (self.num_procedures, self.hidden_dim)
        self.trainable_embeddings.data = data["embeddings"].to(self.device)
        print(f"Memory bank loaded from {path}")

    @property
    def im_start_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids("<|im_start|>")

    @property
    def im_end_id(self) -> int:
        return self.tokenizer.convert_tokens_to_ids("<|im_end|>")
