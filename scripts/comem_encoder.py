"""CoMEM continuous-memory encoder for Qwen3-VL-4B (transformers 5.5.0).

This rewrites CoMEM's `qwenVL_compressor` for the Qwen3-VL architecture. Unlike the
original (which subclassed Qwen2.5-VL and reimplemented forward/get_rope_index), we
treat the official `Qwen3VLForConditionalGeneration` as a black box and only:

  1. run a retrieved trajectory through the official `Qwen3VLModel` to get
     `last_hidden_state` (DeepStack vision injection handled by the official forward), then
  2. compress those hidden states into `num_mem_tokens` continuous tokens via the Q-Former.

A single backbone is shared between encoding and generation (see comem_train.py).
LoRA (q_proj/v_proj) is the encoder adaptation; the Q-Former is a separate trainable
module. During generation the adapter is disabled so the backbone acts as a frozen
generator (CoMEM's `model_inf` semantics) while still sharing the same weights.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from transformers import Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

from qformer import QFormer


def build_lora_config(lora_rank: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05) -> LoraConfig:
    """LoRA on the text attention q_proj/v_proj only (per integration spec)."""
    return LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )


class CoMEMEncoder(nn.Module):
    """Shared Qwen3-VL backbone (+LoRA) plus a Q-Former that compresses a trajectory.

    Attributes
    ----------
    backbone : PeftModel wrapping Qwen3VLForConditionalGeneration (the shared backbone).
    qformer  : QFormer turning hidden states into `num_mem_tokens` memory tokens.
    """

    def __init__(
        self,
        model_path: str,
        num_mem_tokens: int = 8,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        device_map: Optional[str] = None,
        # --- optional bank-12 procedural-token fusion (defaults keep pure-CoMEM behaviour) ---
        extra_vocab_size: int = 0,               # resize embedding table to this size (0 = no resize)
        extra_token_ids: Optional[list] = None,  # ids of the procedural tokens to init / train
        extra_token_embeddings: Optional[torch.Tensor] = None,  # (k, hidden) init values
        train_extra_embeddings: bool = False,    # make those rows trainable (row-masked grad)
    ):
        super().__init__()
        base = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            device_map=device_map,
        )

        # --- bank-12: ensure the embedding table is large enough, then seed the procedural
        # rows with the pretrained bank-12 embeddings. Qwen3-VL's table is already padded to
        # 151936 rows while ids 151669..151681 sit inside it, so no resize is normally needed;
        # we still guard for backbones with a tighter table. embed_tokens is tied to lm_head,
        # so seeding the input rows also seeds the output projection.
        self._extra_token_ids = list(extra_token_ids) if extra_token_ids else []
        cur_vocab = base.get_input_embeddings().weight.shape[0]
        if extra_vocab_size and extra_vocab_size > cur_vocab:
            base.resize_token_embeddings(extra_vocab_size)
        if extra_token_embeddings is not None and self._extra_token_ids:
            with torch.no_grad():
                w = base.get_input_embeddings().weight
                ids_t = torch.tensor(self._extra_token_ids, device=w.device, dtype=torch.long)
                w[ids_t] = extra_token_embeddings.to(w.device, w.dtype)

        # Freeze the full backbone; only LoRA deltas + Q-Former (+ optional token rows) train.
        base.requires_grad_(False)

        self.backbone = get_peft_model(base, build_lora_config(lora_rank, lora_alpha, lora_dropout))

        # Direct references stay valid because peft swaps Linear layers in-place.
        self._vlm = self.backbone.base_model.model          # Qwen3VLForConditionalGeneration
        self._qwen3vl = self._vlm.model                     # Qwen3VLModel (.visual + .language_model)

        # --- bank-12: enable + row-mask the procedural embedding rows AFTER peft (peft would
        # otherwise re-freeze them). embed_tokens is tied to lm_head, so gradient arrives from
        # both the input-embedding lookup and the output projection; the hook zeros every row
        # except the procedural ones, exactly like scripts/model_utils.freeze_all_but_token_*.
        self._token_emb_param = None
        if train_extra_embeddings and self._extra_token_ids:
            emb = self._vlm.get_input_embeddings()
            emb.weight.requires_grad_(True)
            self._token_emb_param = emb.weight
            self._register_row_mask(emb.weight, self._extra_token_ids)

        hidden = self._vlm.config.text_config.hidden_size   # 2560 for Qwen3-VL-4B
        self.hidden_size = hidden
        self.num_mem_tokens = num_mem_tokens
        self.qformer = QFormer(dim=hidden, embedding_dim=hidden, num_queries=num_mem_tokens).to(
            device=self._vlm.device, dtype=torch_dtype
        )

    @staticmethod
    def _register_row_mask(weight: torch.Tensor, trainable_ids: list):
        """Zero the gradient of every embedding row except `trainable_ids` (so only the
        procedural tokens move). Mirrors the bank-12 baseline's row-masked embedding training."""
        ids = torch.tensor(list(trainable_ids), dtype=torch.long)

        def hook(grad: torch.Tensor) -> torch.Tensor:
            mask = torch.zeros(grad.shape[0], dtype=grad.dtype, device=grad.device)
            mask[ids.to(grad.device)] = 1
            return grad * mask.view(-1, *([1] * (grad.dim() - 1)))

        weight.register_hook(hook)

    # -- convenient sub-module accessors (post-peft refs) ------------------------------
    @property
    def vlm(self) -> Qwen3VLForConditionalGeneration:
        return self._vlm

    @property
    def qwen3vl_model(self):
        """The Qwen3VLModel (vision + language_model)."""
        return self._qwen3vl

    @property
    def language_model(self):
        return self._qwen3vl.language_model

    @property
    def lm_head(self) -> nn.Linear:
        return self._vlm.lm_head

    @property
    def device(self):
        return self._vlm.device

    @property
    def dtype(self):
        return self._vlm.dtype

    # -- core: trajectory -> memory tokens ---------------------------------------------
    def encode_trajectory(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Compress one retrieved trajectory into (1, num_mem_tokens, hidden).

        `inputs` are processor outputs for the trajectory (multi-step screenshots+actions):
        input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw.
        Runs with the LoRA adapter ENABLED (the encoder adaptation).
        DeepStack vision injection is handled inside the official Qwen3VLModel.forward.
        """
        dev = self.device
        out = self._qwen3vl(
            input_ids=inputs["input_ids"].to(dev),
            attention_mask=inputs["attention_mask"].to(dev),
            pixel_values=inputs.get("pixel_values").to(dev, self.dtype) if inputs.get("pixel_values") is not None else None,
            image_grid_thw=inputs.get("image_grid_thw").to(dev) if inputs.get("image_grid_thw") is not None else None,
            mm_token_type_ids=inputs.get("mm_token_type_ids").to(dev) if inputs.get("mm_token_type_ids") is not None else None,
            use_cache=False,
        )
        hidden_states = out.last_hidden_state                       # (1, L, hidden)
        mask = inputs["attention_mask"].to(dev)                     # (1, L)
        mem = self.qformer(hidden_states.to(self.qformer.proj_in.weight.dtype), mask)
        return mem                                                  # (1, num_mem_tokens, hidden)

    def load_trained(self, ckpt_dir: str):
        """Load a trained checkpoint saved by comem_train._save_ckpt: a peft LoRA adapter
        under <ckpt_dir>/lora and the Q-Former weights at <ckpt_dir>/qformer.pt."""
        import os
        from peft import set_peft_model_state_dict
        lora_dir = os.path.join(ckpt_dir, "lora")
        st_path = os.path.join(lora_dir, "adapter_model.safetensors")
        if os.path.exists(st_path):
            from safetensors.torch import load_file
            sd = load_file(st_path)
        else:
            sd = torch.load(os.path.join(lora_dir, "adapter_model.bin"), map_location="cpu")
        set_peft_model_state_dict(self.backbone, sd)
        qf = torch.load(os.path.join(ckpt_dir, "qformer.pt"), map_location="cpu")
        self.qformer.load_state_dict(qf)
        self.qformer.to(self.device, self.dtype)
        print(f"Loaded trained CoMEM checkpoint from {ckpt_dir}")
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    # -- parameter groups for the fusion optimizer (different LR for the token embedding) --
    def qformer_lora_parameters(self):
        """Trainable params EXCEPT the procedural token embedding (Q-Former + LoRA)."""
        return [p for p in self.parameters()
                if p.requires_grad and p is not self._token_emb_param]

    def token_embedding_parameters(self):
        """The (row-masked) procedural token embedding weight, or [] if not training it."""
        return [self._token_emb_param] if self._token_emb_param is not None else []

    def save_token_embeddings(self, path: str):
        """Persist only the trained procedural rows (small, for eval-time reload)."""
        if self._token_emb_param is None or not self._extra_token_ids:
            return
        ids = torch.tensor(self._extra_token_ids, dtype=torch.long, device=self._token_emb_param.device)
        payload = {
            "token_ids": list(self._extra_token_ids),
            "input_embeddings": self._token_emb_param.detach()[ids].cpu(),
        }
        torch.save(payload, path)

    def load_token_embeddings(self, path: str):
        """Reload procedural rows saved by save_token_embeddings into the (resized) table."""
        import os
        if not os.path.exists(path):
            return
        payload = torch.load(path, map_location="cpu")
        ids = torch.tensor(payload["token_ids"], dtype=torch.long)
        with torch.no_grad():
            w = self._vlm.get_input_embeddings().weight
            w[ids.to(w.device)] = payload["input_embeddings"].to(w.device, w.dtype)
