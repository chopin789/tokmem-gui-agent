# Perceiver Resampler Q-Former for CoMEM continuous memory.
#
# Adapted from CoMEM (CoMEM-Agent-train/src_agent/training/qformer.py), itself
# derived from open_flamingo / IP-Adapter. The module is VLM-agnostic: it maps a
# variable-length sequence of VLM hidden states to a fixed number of continuous
# memory tokens. Only the default dimension changes for Qwen3-VL-4B (hidden=2560).
import math

import torch
import torch.nn as nn


# Qwen3-VL-4B text hidden size (vs 3584 for Qwen2.5-VL-7B in the original CoMEM).
QWEN3_VL_4B_HIDDEN = 2560


def FeedForward(dim, mult=4):
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


def reshape_tensor(x, heads):
    bs, length, width = x.shape
    x = x.view(bs, length, heads, -1)
    x = x.transpose(1, 2)
    x = x.reshape(bs, heads, length, -1)
    return x


class PerceiverAttention(nn.Module):
    def __init__(self, *, dim, dim_head=64, heads=8):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents, mask=None):
        """
        x:       (b, n, D) image/trajectory features
        latents: (b, l, D) learnable query latents
        mask:    (b, n) bool/0-1 over x positions (1 = keep)
        """
        x = self.norm1(x)
        latents = self.norm2(latents)

        n = x.shape[1]
        b, l, _ = latents.shape

        q = self.to_q(latents)
        kv_input = torch.cat((x, latents), dim=-2)
        k, v = self.to_kv(kv_input).chunk(2, dim=-1)

        q = reshape_tensor(q, self.heads)
        k = reshape_tensor(k, self.heads)
        v = reshape_tensor(v, self.heads)

        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (q * scale) @ (k * scale).transpose(-2, -1)

        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            mask = mask.to(torch.bool)
            # latents always attend (True); x part uses the provided mask.
            full_mask = torch.ones(b, n + l, device=mask.device, dtype=torch.bool)
            full_mask[:, :n] = mask
            full_mask = full_mask.unsqueeze(1).unsqueeze(2)  # (b, 1, 1, n+l)
            weight = weight.masked_fill(~full_mask, -torch.finfo(weight.dtype).max)

        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        out = weight @ v
        out = out.permute(0, 2, 1, 3).reshape(b, l, -1)
        return self.to_out(out)


class QFormer(nn.Module):
    """Perceiver-style resampler: (b, seq, embedding_dim) -> (b, num_queries, dim).

    Defaults match a Qwen3-VL-4B backbone (dim = embedding_dim = 2560). With
    `is_share=True` the single attention+FFN block is applied `depth` times
    (weight sharing), exactly as in the original CoMEM implementation.
    """

    def __init__(
        self,
        dim=QWEN3_VL_4B_HIDDEN,
        depth=8,
        dim_head=160,          # 160 * 16 heads = 2560 inner dim (was 224*16=3584 for 7B)
        heads=16,
        num_queries=8,
        embedding_dim=QWEN3_VL_4B_HIDDEN,
        ff_mult=4,
        is_share=True,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.dim = dim

        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim ** 0.5)
        self.proj_in = nn.Linear(embedding_dim, dim)
        self.proj_out = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)
        self.is_share = is_share

        if is_share:
            self.layers = nn.ModuleList(
                [PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads), FeedForward(dim=dim, mult=ff_mult)]
            )
            self.layer_num = depth
        else:
            self.layers = nn.ModuleList([])
            for _ in range(depth):
                self.layers.append(
                    nn.ModuleList(
                        [
                            PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                            FeedForward(dim=dim, mult=ff_mult),
                        ]
                    )
                )

    def forward(self, x, mask=None):
        """x: (b, seq, embedding_dim); mask: (b, seq) -> (b, num_queries, dim)."""
        latents = self.latents.repeat(x.size(0), 1, 1)
        x = self.proj_in(x)

        if self.is_share:
            attn, ff = self.layers
            for _ in range(self.layer_num):
                latents = attn(x, latents, mask) + latents
                latents = ff(latents) + latents
        else:
            for attn, ff in self.layers:
                latents = attn(x, latents, mask) + latents
                latents = ff(latents) + latents

        latents = self.proj_out(latents)
        latents = self.norm_out(latents)
        return latents

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())
