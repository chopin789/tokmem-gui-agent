"""Set-valued utility router for heterogeneous GUI memories."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class RouterOutput:
    """Predictions ordered as ``[none, procedural, episodic, calibrated joint]``."""

    utility: Tensor
    sign_logits: Tensor
    composition_gains: Tensor
    composition_logits: Tensor | None
    synergy_logits: Tensor

    @property
    def probabilities(self) -> Tensor:
        return self.utility.softmax(dim=-1)


class CUMARouter(nn.Module):
    """Score null/P/E and construct the calibrated joint source inside CUMA.

    The input contains exactly three materialized descriptors ordered as
    ``[none, P, E]``. The joint descriptor ``J`` is constructed from the
    contextualized P/E descriptors and the same gains later executed by
    ``compose_memory_blocks``. The scored and executed joint source therefore
    have one semantic identity.
    """

    def __init__(
        self,
        source_dim: int,
        hidden_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        composition_mode: str = "continuous",
        joint_gain_values: tuple[float, ...] = (0.25, 0.5, 1.0),
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if composition_mode not in {"continuous", "categorical"}:
            raise ValueError("composition_mode must be continuous or categorical")
        self.composition_mode = composition_mode
        if len(joint_gain_values) < 2 or any(value <= 0.0 for value in joint_gain_values):
            raise ValueError("joint_gain_values must contain at least two positive gains")
        values = torch.tensor(joint_gain_values, dtype=torch.float32)
        lattice = torch.cartesian_prod(values, values)
        self.register_buffer("joint_gain_lattice", lattice)
        self.source_encoder = nn.Sequential(
            nn.LayerNorm(source_dim),
            nn.Linear(source_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.interaction = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.post_norm = nn.LayerNorm(hidden_dim)
        composition_context_dim = hidden_dim * 4
        self.composition_parameters = nn.Sequential(
            nn.Linear(composition_context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, (len(lattice) if composition_mode == "categorical" else 2) + 1),
        )
        self.joint_encoder = nn.Sequential(
            nn.Linear(composition_context_dim + 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.utility_head = nn.Linear(hidden_dim, 1)
        self.sign_head = nn.Linear(hidden_dim, 3)

    def forward(self, source_descriptors: Tensor, source_mask: Tensor | None = None) -> RouterOutput:
        if source_descriptors.ndim != 3 or source_descriptors.shape[1] != 3:
            raise ValueError("source_descriptors must have shape [batch, 3, dim] for [none, P, E]")
        if source_mask is not None and source_mask.shape != source_descriptors.shape[:2]:
            raise ValueError("source_mask must have shape [batch, 3]")
        source_mask = None if source_mask is None else source_mask.bool()
        hidden = self.source_encoder(source_descriptors)
        key_padding_mask = None if source_mask is None else ~source_mask
        attended, _ = self.interaction(
            hidden, hidden, hidden, key_padding_mask=key_padding_mask, need_weights=False
        )
        hidden = self.post_norm(hidden + attended)

        procedural = hidden[:, 1]
        episodic = hidden[:, 2]
        composition_context = torch.cat(
            [procedural, episodic, procedural - episodic, procedural * episodic],
            dim=-1,
        )
        composition = self.composition_parameters(composition_context)
        synergy_logits = composition[:, -1]
        if self.composition_mode == "categorical":
            composition_logits = composition[:, :-1]
            probabilities = composition_logits.softmax(dim=-1)
            hard = torch.zeros_like(probabilities).scatter_(
                1, composition_logits.argmax(dim=-1, keepdim=True), 1.0
            )
            # Instantiate an exact cached lattice point in the forward pass
            # while retaining gradients into the composition predictor.
            straight_through = hard + probabilities - probabilities.detach()
            composition_gains = straight_through @ self.joint_gain_lattice.to(
                dtype=straight_through.dtype
            )
        else:
            composition_logits = None
            raw_gains = composition[:, :2].sigmoid()
            composition_gains = 0.25 + 0.75 * raw_gains
        joint_hidden = self.joint_encoder(
            torch.cat([composition_context, composition_gains], dim=-1)
        )

        candidates = torch.cat([hidden, joint_hidden[:, None, :]], dim=1)
        utility = self.utility_head(candidates).squeeze(-1)
        sign_logits = self.sign_head(candidates)
        if source_mask is not None:
            joint_available = source_mask[:, 1] & source_mask[:, 2]
            candidate_mask = torch.cat([source_mask, joint_available[:, None]], dim=1)
            utility = utility.masked_fill(
                ~candidate_mask, torch.finfo(utility.dtype).min
            )
        return RouterOutput(
            utility=utility,
            sign_logits=sign_logits,
            composition_gains=composition_gains,
            composition_logits=composition_logits,
            synergy_logits=synergy_logits,
        )

    @torch.no_grad()
    def select(
        self,
        output: RouterOutput,
        *,
        helpful_threshold: float = 0.5,
        utility_margin: float = 0.0,
    ) -> Tensor:
        """Select an eligible intervention or explicitly abstain to no memory."""

        helpful_probability = output.sign_logits.softmax(dim=-1)[..., 2]
        advantage_over_null = output.utility - output.utility[:, :1]
        eligible = (helpful_probability >= helpful_threshold) & (
            advantage_over_null > utility_margin
        )
        eligible[:, 0] = True
        scores = output.utility.masked_fill(~eligible, torch.finfo(output.utility.dtype).min)
        return scores.argmax(dim=-1)

    @torch.no_grad()
    def select_from_default(
        self,
        output: RouterOutput,
        *,
        default_source: int = 1,
        helpful_threshold: float = 0.0,
        utility_margin: float = 0.0,
    ) -> Tensor:
        """Switch away from a strong default only above a calibrated margin."""

        if not 0 <= default_source < output.utility.shape[1]:
            raise ValueError("default_source is out of range")
        margins = output.utility - output.utility[:, default_source : default_source + 1]
        helpful = output.sign_logits.softmax(dim=-1)[..., 2]
        eligible = (margins > utility_margin) & (helpful >= helpful_threshold)
        eligible[:, default_source] = False
        scores = output.utility.masked_fill(
            ~eligible, torch.finfo(output.utility.dtype).min
        )
        _, selected = scores.max(dim=-1)
        has_alternative = eligible.any(dim=-1)
        default = torch.full_like(selected, default_source)
        return torch.where(has_alternative, selected, default)
