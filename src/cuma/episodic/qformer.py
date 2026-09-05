"""Qwen3-VL-sized Perceiver Q-Former for the reused episodic source.

Modified from ``WenyiWU0111/CoMEM-Agent`` commit
``b39592e8cba70e3fa8660afe0bd09b210ee84b62`` and its cited OpenFlamingo /
IP-Adapter implementations. The upstream CoMEM training code is Apache-2.0;
the complete upstream source and license are preserved under
``external/CoMEM-Agent-official``. Changes here make dimensions configurable,
fix mask propagation in the non-shared path, and expose a testable standalone
module. This component is reused infrastructure, not the proposed contribution.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    def __init__(self, dim: int, multiplier: int = 4) -> None:
        super().__init__()
        inner_dim = dim * multiplier
        self.layers = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim, bias=False),
            nn.GELU(),
            nn.Linear(inner_dim, dim, bias=False),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.layers(value)


class PerceiverAttention(nn.Module):
    def __init__(self, dim: int, dim_head: int, heads: int) -> None:
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads
        self.input_norm = nn.LayerNorm(dim)
        self.latent_norm = nn.LayerNorm(dim)
        self.to_query = nn.Linear(dim, inner_dim, bias=False)
        self.to_key_value = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_output = nn.Linear(inner_dim, dim, bias=False)

    def _heads(self, value: Tensor) -> Tensor:
        batch, length, _ = value.shape
        return value.view(batch, length, self.heads, -1).transpose(1, 2)

    def forward(self, inputs: Tensor, latents: Tensor, mask: Tensor | None = None) -> Tensor:
        inputs = self.input_norm(inputs)
        latents = self.latent_norm(latents)
        batch, latent_length, _ = latents.shape
        input_length = inputs.shape[1]
        query = self._heads(self.to_query(latents))
        key, value = self.to_key_value(torch.cat([inputs, latents], dim=1)).chunk(2, dim=-1)
        key = self._heads(key)
        value = self._heads(value)

        stable_scale = 1.0 / math.sqrt(math.sqrt(self.dim_head))
        attention = (query * stable_scale) @ (key * stable_scale).transpose(-2, -1)
        if mask is not None:
            if mask.shape != (batch, input_length):
                raise ValueError(
                    f"mask must have shape {(batch, input_length)}, got {tuple(mask.shape)}"
                )
            full_mask = torch.cat(
                [mask.bool(), torch.ones(batch, latent_length, device=mask.device, dtype=torch.bool)],
                dim=1,
            )
            attention = attention.masked_fill(
                ~full_mask[:, None, None, :], -torch.finfo(attention.dtype).max
            )
        weights = attention.float().softmax(dim=-1).to(attention.dtype)
        output = weights @ value
        output = output.transpose(1, 2).reshape(batch, latent_length, -1)
        return self.to_output(output)


class QFormer(nn.Module):
    """Compress variable-length trajectory hidden states into fixed latents."""

    def __init__(
        self,
        *,
        dim: int = 2560,
        embedding_dim: int = 2560,
        depth: int = 8,
        dim_head: int = 160,
        heads: int = 16,
        num_queries: int = 8,
        ff_multiplier: int = 4,
        share_layers: bool = True,
    ) -> None:
        super().__init__()
        if depth < 1 or num_queries < 1:
            raise ValueError("depth and num_queries must be positive")
        self.num_queries = num_queries
        self.depth = depth
        self.share_layers = share_layers
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / math.sqrt(dim))
        self.input_projection = nn.Linear(embedding_dim, dim)
        self.output_projection = nn.Linear(dim, dim)
        self.output_norm = nn.LayerNorm(dim)
        if share_layers:
            self.shared_attention = PerceiverAttention(dim, dim_head, heads)
            self.shared_feed_forward = FeedForward(dim, ff_multiplier)
            self.layers = None
        else:
            self.layers = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            PerceiverAttention(dim, dim_head, heads),
                            FeedForward(dim, ff_multiplier),
                        ]
                    )
                    for _ in range(depth)
                ]
            )

    def forward(self, hidden_states: Tensor, mask: Tensor | None = None) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch, sequence, embedding_dim]")
        inputs = self.input_projection(hidden_states)
        latents = self.latents.expand(hidden_states.shape[0], -1, -1)
        if self.share_layers:
            for _ in range(self.depth):
                latents = latents + self.shared_attention(inputs, latents, mask)
                latents = latents + self.shared_feed_forward(latents)
        else:
            assert self.layers is not None
            for attention, feed_forward in self.layers:
                latents = latents + attention(inputs, latents, mask)
                latents = latents + feed_forward(latents)
        return self.output_norm(self.output_projection(latents))

