"""
TokMem-GUI Model
Extends Qwen2.5-VL with trainable memory token embeddings.
Backbone is fully frozen; only memory embeddings are trainable.
"""

import torch
import torch.nn as nn
import json
from typing import List, Optional, Dict
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


class TokMemGUIModel(nn.Module):
    """TokMem model for GUI agent tasks using Qwen2.5-VL backbone.

    Each memory token represents a (website, operation_type) procedure.
    The backbone is frozen; only the memory token embeddings are trainable.
    Memory embeddings are shared between input embedding and LM head (coupled mode).
    """

    def __init__(
        self,
        model_name: str,
        procedure_tokens: List[str],
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        decouple_embeddings: bool = False,
        min_pixels: int = 28 * 28,
        max_pixels: int = 384 * 384,
    ):
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.decouple_embeddings = decouple_embeddings
        self.num_procedures = len(procedure_tokens)
        self.procedure_tokens = procedure_tokens

        # Load processor (tokenizer + image processor) with pixel limits.
        # Caller should pass the SAME max_pixels used for eval/normalisation,
        # otherwise bbox targets computed at a different resolution won't
        # match the image the model actually sees (a prior bug caused this).
        self.processor = AutoProcessor.from_pretrained(
            model_name, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.tokenizer = self.processor.tokenizer

        # Add memory tokens to vocabulary
        existing = getattr(self.tokenizer, "additional_special_tokens", []) or []
        new_tokens = {
            "additional_special_tokens": existing + procedure_tokens
        }
        num_added = self.tokenizer.add_special_tokens(new_tokens)
        print(f"Added {num_added} memory tokens to vocabulary")

        # Build token mappings
        self.token_name_to_id = {}
        self.token_id_to_name = {}
        self.procedure_token_ids = []
        for token_name in procedure_tokens:
            token_id = self.tokenizer.convert_tokens_to_ids(token_name)
            self.token_name_to_id[token_name] = token_id
            self.token_id_to_name[token_id] = token_name
            self.procedure_token_ids.append(token_id)

        self.procedure_token_tensor = torch.tensor(
            self.procedure_token_ids, device=device
        )

        # Load and freeze backbone model
        print(f"Loading backbone model: {model_name}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device)

        # Resize embeddings to accommodate new tokens
        self.model.resize_token_embeddings(len(self.tokenizer))

        # Enable gradient checkpointing to save VRAM
        self.model.gradient_checkpointing_enable()

        # Freeze all backbone parameters
        for param in self.model.parameters():
            param.requires_grad = False

        # Get the hidden dimension (Qwen2.5-VL nests it under text_config)
        text_cfg = getattr(self.model.config, "text_config", self.model.config)
        self.hidden_dim = getattr(text_cfg, "hidden_size", None) or self.model.config.hidden_size

        # Initialize trainable memory embeddings using TokMem-style random vectors
        # scaled to the median norm of the frozen pretrained embeddings.
        original_embed = self.model.model.language_model.embed_tokens.weight.data
        existing = original_embed[: original_embed.shape[0] - num_added]
        existing_norms = existing.to(torch.float32).norm(dim=1)
        median_norm = existing_norms.median()
        gen = torch.Generator(device=existing.device)
        gen.manual_seed(42)

        def _init_embed_like_tokmem():
            init = torch.randn(
                self.num_procedures,
                self.hidden_dim,
                generator=gen,
                dtype=torch.float32,
                device=existing.device,
            )
            cur_norms = init.norm(dim=1, keepdim=True).clamp(min=1e-8)
            init = init * (median_norm.to(init.dtype) / cur_norms)
            return init.to(dtype=existing.dtype)

        if self.decouple_embeddings:
            self.trainable_input_embeddings = nn.Parameter(_init_embed_like_tokmem())
            self.trainable_output_embeddings = nn.Parameter(_init_embed_like_tokmem())
        else:
            self.trainable_embeddings = nn.Parameter(_init_embed_like_tokmem())
            self.trainable_input_embeddings = self.trainable_embeddings
            self.trainable_output_embeddings = self.trainable_embeddings

        # Override embedding and LM head to use trainable memory embeddings
        self._setup_model_override()

        # Print parameter stats
        trainable_params = sum(
            p.numel() for p in self.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.4f}%)")
        print(f"Memory embeddings: {self.num_procedures} tokens x {self.hidden_dim} dim")

    def _setup_model_override(self):
        """Override embedding layer and LM head to route memory tokens."""
        original_embed_forward = self.model.model.language_model.embed_tokens.forward
        original_lm_head_forward = self.model.lm_head.forward

        self._original_embed_forward = original_embed_forward
        self._original_lm_head_forward = original_lm_head_forward

        vocab_size = self.model.model.language_model.embed_tokens.weight.shape[0]
        lookup = torch.full((vocab_size,), -1, dtype=torch.long, device=self.device)
        for idx, tid in enumerate(self.procedure_token_ids):
            lookup[tid] = idx
        self._mem_lookup = lookup

        def custom_embed_forward(input_ids):
            embeddings = original_embed_forward(input_ids)
            indices = self._mem_lookup[input_ids]
            mask = indices >= 0
            if mask.any():
                embeddings = embeddings.clone()
                mem_vectors = self.trainable_input_embeddings[indices[mask]]
                embeddings[mask] = mem_vectors.to(embeddings.dtype)
            return embeddings

        def custom_lm_head_forward(hidden_states):
            logits = original_lm_head_forward(hidden_states)
            mem_logits = torch.matmul(
                hidden_states.to(self.trainable_output_embeddings.dtype),
                self.trainable_output_embeddings.T,
            ).to(logits.dtype)
            logits = logits.index_copy(
                dim=-1,
                index=self.procedure_token_tensor,
                source=mem_logits,
            )
            return logits

        self.model.model.language_model.embed_tokens.forward = custom_embed_forward
        self.model.lm_head.forward = custom_lm_head_forward

    def forward(self, **kwargs):
        """Forward pass. Accepts same kwargs as Qwen2_5_VLForConditionalGeneration."""
        return self.model(**kwargs)

    def get_trainable_parameters(self) -> List[nn.Parameter]:
        if self.decouple_embeddings:
            return [self.trainable_input_embeddings, self.trainable_output_embeddings]
        return [self.trainable_embeddings]

    def get_memory_token_id(self, token_name: str) -> Optional[int]:
        return self.token_name_to_id.get(token_name)

    def get_memory_token_name(self, token_id: int) -> Optional[str]:
        return self.token_id_to_name.get(token_id)

    def renormalize(self, new_indices: List[int], existing_indices: List[int]):
        """Renormalize newly added memory embeddings (TokMem Eq. 5-6).

        Aligns the L2 norm of new embeddings to the median norm of existing ones.
        """
        if not existing_indices:
            return

        with torch.no_grad():
            if self.decouple_embeddings:
                embed = self.trainable_input_embeddings
            else:
                embed = self.trainable_embeddings

            existing_norms = torch.stack(
                [embed[j].norm(2) for j in existing_indices]
            )
            median_norm = torch.median(existing_norms)

            for i in new_indices:
                current_norm = embed[i].norm(2)
                embed.data[i] *= median_norm / (current_norm + 1e-8)

        print(
            f"Renormalized {len(new_indices)} new embeddings "
            f"(median existing norm: {median_norm:.4f})"
        )

    def save_memory_bank(self, filepath: str):
        """Save memory token embeddings and metadata."""
        save_data = {
            "procedure_tokens": self.procedure_tokens,
            "num_procedures": self.num_procedures,
            "decouple_embeddings": self.decouple_embeddings,
            "token_name_to_id": self.token_name_to_id,
        }
        if self.decouple_embeddings:
            save_data["input_embeddings"] = self.trainable_input_embeddings.detach().cpu()
            save_data["output_embeddings"] = self.trainable_output_embeddings.detach().cpu()
        else:
            save_data["embeddings"] = self.trainable_embeddings.detach().cpu()

        torch.save(save_data, filepath)
        print(f"Memory bank saved to {filepath}")

    def load_memory_bank(self, filepath: str):
        """Load memory token embeddings from checkpoint."""
        try:
            data = torch.load(filepath, map_location="cpu", weights_only=True)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load memory bank from {filepath} with weights_only=True. "
                f"Refusing to fall back to unsafe pickle loading. Original error: {e}"
            ) from e

        if self.decouple_embeddings:
            required_keys = {"input_embeddings", "output_embeddings"}
        else:
            required_keys = {"embeddings"}
        missing = required_keys - set(data.keys())
        if missing:
            raise ValueError(f"Memory bank at {filepath} missing required keys: {missing}")

        expected_shape = (self.num_procedures, self.hidden_dim)
        if self.decouple_embeddings:
            for key in ("input_embeddings", "output_embeddings"):
                t = data[key]
                if tuple(t.shape) != expected_shape:
                    raise ValueError(
                        f"Memory bank {key} shape mismatch: got {tuple(t.shape)}, expected {expected_shape}"
                    )
            self.trainable_input_embeddings.data = data["input_embeddings"].to(self.device)
            self.trainable_output_embeddings.data = data["output_embeddings"].to(self.device)
        else:
            t = data["embeddings"]
            if tuple(t.shape) != expected_shape:
                raise ValueError(
                    f"Memory bank embeddings shape mismatch: got {tuple(t.shape)}, expected {expected_shape}"
                )
            self.trainable_embeddings.data = data["embeddings"].to(self.device)
        print(f"Memory bank loaded from {filepath}")
