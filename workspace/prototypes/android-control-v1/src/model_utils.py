"""
Model-family abstraction for Qwen2-VL / Qwen3-VL.

Phase B originally targeted Qwen2-VL-7B; Phase C adds Qwen3-VL-4B. The two
families have slightly different module paths:

  Qwen2-VL (from ForConditionalGeneration root):
      .model.language_model.embed_tokens
      .model.language_model.layers.N.self_attn.q_proj
      tie_word_embeddings = False

  Qwen3-VL (from ForConditionalGeneration root):
      .language_model.embed_tokens                      (one level shallower)
      .language_model.layers.N.self_attn.q_proj
      tie_word_embeddings = True

Rather than branch throughout the codebase, we walk the model tree and
locate the text-side Embedding module by name suffix. The helpers below
work for both families (and should work for future Qwen-VL variants too).
"""

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from transformers import AutoConfig


def get_vlm_class(model_path: str):
    """Return the appropriate *ForConditionalGeneration class for the checkpoint."""
    cfg = AutoConfig.from_pretrained(str(model_path), trust_remote_code=True)
    mt = getattr(cfg, "model_type", "")
    if mt == "qwen3_vl":
        from transformers import Qwen3VLForConditionalGeneration
        return Qwen3VLForConditionalGeneration
    if mt == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration
        return Qwen2VLForConditionalGeneration
    # Fallback: AutoModelForVision2Seq
    from transformers import AutoModelForVision2Seq
    return AutoModelForVision2Seq


def model_family(model) -> str:
    """Return 'qwen2_vl' / 'qwen3_vl' / '?' based on the model's config."""
    cfg = getattr(model, "config", None)
    return getattr(cfg, "model_type", "?")


def locate_text_embed_tokens(hf_model) -> Tuple[nn.Embedding, str]:
    """Find the text-side nn.Embedding inside the HF VLM.

    Returns (module, name). Name is the result of `named_modules()` (without
    any leading `model.` prefix that would come from the variable name used
    to reference the container).
    """
    candidates = [
        (name, mod) for name, mod in hf_model.named_modules()
        if isinstance(mod, nn.Embedding)
        and name.endswith("language_model.embed_tokens")
    ]
    if len(candidates) != 1:
        names = [c[0] for c in candidates]
        raise RuntimeError(
            f"Expected exactly 1 language_model.embed_tokens, found "
            f"{len(candidates)}: {names}"
        )
    return candidates[0][1], candidates[0][0]


def locate_lm_head(hf_model) -> nn.Linear:
    if not hasattr(hf_model, "lm_head"):
        raise RuntimeError("HF model has no .lm_head attribute")
    return hf_model.lm_head


def locate_text_backbone(hf_model):
    """Return the text transformer module (holds `.layers`). For Qwen2-VL it's
    at `.model.language_model`; for Qwen3-VL at `.language_model`. We walk to
    find the parent of `embed_tokens`."""
    embed, embed_name = locate_text_embed_tokens(hf_model)
    # Embed name is like "language_model.embed_tokens" or
    # "model.language_model.embed_tokens". Drop the trailing ".embed_tokens".
    parent_name = embed_name.rsplit(".", 1)[0]
    # Walk attribute chain from hf_model
    mod = hf_model
    for part in parent_name.split("."):
        mod = getattr(mod, part)
    return mod, parent_name


def embed_lm_tied(hf_model) -> bool:
    """Whether embed_tokens and lm_head share storage."""
    embed, _ = locate_text_embed_tokens(hf_model)
    lm = locate_lm_head(hf_model)
    return embed.weight.data_ptr() == lm.weight.data_ptr()


def get_text_hidden_size(hf_model) -> int:
    """Return text transformer's hidden_size (2560 Qwen3-VL-4B, 3584 Qwen2-VL-7B)."""
    cfg = hf_model.config
    text_cfg = getattr(cfg, "text_config", None) or cfg
    if hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    raise RuntimeError("Cannot determine text hidden_size from config")
