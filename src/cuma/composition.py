"""The gated memory composition executed identically in training and inference."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def compose_memory_blocks(
    procedural_tokens: Tensor,
    episodic_tokens: Tensor,
    gains: Tensor,
    *,
    procedural_type_embedding: Tensor | None = None,
    episodic_type_embedding: Tensor | None = None,
    source_scales: Tensor | None = None,
) -> Tensor:
    """Layer-normalize, gain, type-mark, and concatenate P/E token blocks.

    Args:
        procedural_tokens: ``[batch, p_tokens, hidden]``.
        episodic_tokens: ``[batch, e_tokens, hidden]``.
        gains: ``[batch, 2]`` in ``[0, 1]`` ordered as procedural, episodic.
        *_type_embedding: optional tensors broadcastable to the corresponding
            normalized token block. They must be fixed/versioned upstream
            components, not hidden trainable state outside CUMA.
        source_scales: optional frozen ``[batch, 2]`` RMS calibration restoring
            each normalized block to its atomic-source reference scale.
    """

    if procedural_tokens.ndim != 3 or episodic_tokens.ndim != 3:
        raise ValueError("memory token blocks must have shape [batch, tokens, hidden]")
    if procedural_tokens.shape[0] != episodic_tokens.shape[0]:
        raise ValueError("procedural and episodic batches must match")
    if procedural_tokens.shape[2] != episodic_tokens.shape[2]:
        raise ValueError("procedural and episodic hidden dimensions must match")
    if gains.shape != (procedural_tokens.shape[0], 2):
        raise ValueError("gains must have shape [batch, 2]")
    if ((gains < 0) | (gains > 1)).any():
        raise ValueError("gains must lie in [0, 1]")
    if source_scales is not None:
        if source_scales.shape != gains.shape or (source_scales <= 0).any():
            raise ValueError("source_scales must be positive with shape [batch, 2]")

    procedural = F.layer_norm(procedural_tokens, (procedural_tokens.shape[-1],))
    episodic = F.layer_norm(episodic_tokens, (episodic_tokens.shape[-1],))
    if procedural_type_embedding is not None:
        procedural = procedural + procedural_type_embedding
    if episodic_type_embedding is not None:
        episodic = episodic + episodic_type_embedding
    if source_scales is not None:
        procedural = procedural * source_scales[:, 0, None, None]
        episodic = episodic * source_scales[:, 1, None, None]
    procedural = procedural * gains[:, 0, None, None]
    episodic = episodic * gains[:, 1, None, None]
    return torch.cat([procedural, episodic], dim=1)
