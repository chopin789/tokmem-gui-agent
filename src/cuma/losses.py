"""Losses for counterfactual source utility, ranking, and selective risk."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .router import RouterOutput


@dataclass
class CUMALoss:
    total: Tensor
    pairwise: Tensor
    sign: Tensor
    gate: Tensor
    synergy: Tensor
    composition_action: Tensor


def cuma_loss(
    output: RouterOutput,
    *,
    preferences: Tensor,
    sign_targets: Tensor,
    composition_gain_targets: Tensor | None = None,
    composition_gain_indices: Tensor | None = None,
    synergy_targets: Tensor | None = None,
    conflict_mask: Tensor | None = None,
    composition_action_loss: Tensor | None = None,
    preference_weights: Tensor | None = None,
    sign_example_weights: Tensor | None = None,
    sign_weight: float = 1.0,
    gate_weight: float = 1.0,
    synergy_weight: float = 1.0,
    composition_action_weight: float = 1.0,
) -> CUMALoss:
    """Train pairwise preference, abstention sign, and joint composition."""

    batch, sources = output.utility.shape
    if preferences.shape != (batch, sources, sources):
        raise ValueError("preferences must have shape [batch, sources, sources]")
    if sign_targets.shape != (batch, sources):
        raise ValueError("sign_targets must have shape [batch, sources]")

    upper = torch.triu(
        torch.ones(sources, sources, device=preferences.device, dtype=torch.bool),
        diagonal=1,
    )
    valid_pairs = upper.unsqueeze(0) & preferences.ne(0)
    score_difference = output.utility[:, :, None] - output.utility[:, None, :]
    if preference_weights is not None and preference_weights.shape != preferences.shape:
        raise ValueError("preference_weights must have shape [batch, sources, sources]")
    if sign_example_weights is not None and sign_example_weights.shape != sign_targets.shape:
        raise ValueError("sign_example_weights must have shape [batch, sources]")
    if valid_pairs.any():
        signed_margin = preferences.to(score_difference.dtype) * score_difference
        pair_losses = F.softplus(-signed_margin[valid_pairs])
        if preference_weights is None:
            pairwise = pair_losses.mean()
        else:
            weights = preference_weights[valid_pairs].to(pair_losses.dtype)
            pairwise = (pair_losses * weights).sum() / weights.sum().clamp_min(1e-8)
    else:
        pairwise = output.utility.sum() * 0.0

    sign_losses = F.cross_entropy(
        output.sign_logits.reshape(batch * sources, 3),
        sign_targets.reshape(-1),
        reduction="none",
    ).reshape(batch, sources)
    if sign_example_weights is None:
        sign = sign_losses.mean()
    else:
        weights = sign_example_weights.to(sign_losses.dtype)
        sign = (sign_losses * weights).sum() / weights.sum().clamp_min(1e-8)
    zero = output.utility.sum() * 0.0
    gate = zero
    synergy = zero
    if conflict_mask is None:
        conflict_mask = torch.ones(batch, device=output.utility.device, dtype=torch.bool)
    else:
        conflict_mask = conflict_mask.bool()
    if composition_gain_indices is not None and conflict_mask.any():
        if composition_gain_indices.shape != (batch,):
            raise ValueError("composition_gain_indices must have shape [batch]")
        if output.composition_logits is None:
            raise ValueError("composition_gain_indices require categorical composition")
        gate = F.cross_entropy(
            output.composition_logits[conflict_mask],
            composition_gain_indices[conflict_mask].long(),
        )
    elif composition_gain_targets is not None and conflict_mask.any():
        if composition_gain_targets.shape != (batch, 2):
            raise ValueError("composition_gain_targets must have shape [batch, 2]")
        gate = F.smooth_l1_loss(
            output.composition_gains[conflict_mask],
            composition_gain_targets[conflict_mask],
        )
    if synergy_targets is not None and conflict_mask.any():
        if synergy_targets.shape != (batch,):
            raise ValueError("synergy_targets must have shape [batch]")
        synergy = F.binary_cross_entropy_with_logits(
            output.synergy_logits[conflict_mask],
            synergy_targets[conflict_mask].to(output.synergy_logits.dtype),
        )
    action = zero if composition_action_loss is None else composition_action_loss
    total = (
        pairwise
        + sign_weight * sign
        + gate_weight * gate
        + synergy_weight * synergy
        + composition_action_weight * action
    )
    return CUMALoss(
        total=total,
        pairwise=pairwise,
        sign=sign,
        gate=gate,
        synergy=synergy,
        composition_action=action,
    )
