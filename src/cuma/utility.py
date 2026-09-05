"""Counterfactual utility target construction.

Each row describes the same GUI state under alternative memory interventions.
The first source is always the explicit no-memory reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AuxiliaryUtilityWeights:
    exact: float = 1.0
    action_type: float = 0.25
    grounding: float = 0.25
    log_prob: float = 0.1
    cost: float = 0.01


def _require_same_shape(reference: Tensor, **tensors: Tensor) -> None:
    for name, value in tensors.items():
        if value.shape != reference.shape:
            raise ValueError(
                f"{name} has shape {tuple(value.shape)}, expected {tuple(reference.shape)}"
            )


def compute_auxiliary_scalar_utility(
    *,
    exact_success: Tensor,
    action_type_success: Tensor,
    grounding_success: Tensor,
    normalized_log_prob: Tensor,
    inference_cost: Tensor,
    weights: AuxiliaryUtilityWeights = AuxiliaryUtilityWeights(),
) -> tuple[Tensor, Tensor]:
    """Return an optional diagnostic scalar and advantage over no memory.

    This helper is intentionally not part of CUMA's public API or primary
    supervision. The paper method uses :func:`lexicographic_preferences`.
    Scalars are useful only for retrospective sensitivity analysis.
    """

    if exact_success.ndim != 2 or exact_success.shape[1] < 2:
        raise ValueError("expected [batch, sources] tensors with at least two sources")
    _require_same_shape(
        exact_success,
        action_type_success=action_type_success,
        grounding_success=grounding_success,
        normalized_log_prob=normalized_log_prob,
        inference_cost=inference_cost,
    )
    utility = (
        weights.exact * exact_success
        + weights.action_type * action_type_success
        + weights.grounding * grounding_success
        + weights.log_prob * normalized_log_prob
        - weights.cost * inference_cost
    )
    advantage = utility - utility[:, :1]
    advantage = advantage.clone()
    advantage[:, 0] = 0.0
    return utility, advantage


def lexicographic_preferences(
    outcomes: Tensor,
    tolerances: Tensor | None = None,
) -> Tensor:
    """Compare every intervention pair using an ordered outcome tuple.

    Args:
        outcomes: ``[batch, sources, criteria]`` where larger is better for
            every criterion. Put task/step success first and already negate
            normalized cost if it is used as the final tie breaker.
        tolerances: optional ``[criteria]`` tie tolerance.

    Returns:
        An integer tensor ``[batch, sources, sources]``. Entry ``(s, t)`` is
        ``+1`` when source ``s`` is preferred, ``-1`` when ``t`` is preferred,
        and ``0`` for a tie.
    """

    if outcomes.ndim != 3 or outcomes.shape[1] < 2 or outcomes.shape[2] < 1:
        raise ValueError("outcomes must have shape [batch, sources, criteria]")
    if tolerances is None:
        tolerances = torch.zeros(
            outcomes.shape[2], device=outcomes.device, dtype=outcomes.dtype
        )
    if tolerances.shape != (outcomes.shape[2],):
        raise ValueError("tolerances must have shape [criteria]")

    batch, sources, _ = outcomes.shape
    preferences = torch.zeros(
        batch, sources, sources, device=outcomes.device, dtype=torch.int8
    )
    undecided = torch.ones(
        batch, sources, sources, device=outcomes.device, dtype=torch.bool
    )
    for criterion, tolerance in enumerate(tolerances):
        values = outcomes[:, :, criterion]
        difference = values[:, :, None] - values[:, None, :]
        positive = undecided & (difference > tolerance)
        negative = undecided & (difference < -tolerance)
        preferences[positive] = 1
        preferences[negative] = -1
        undecided &= ~(positive | negative)
    diagonal = torch.arange(sources, device=outcomes.device)
    preferences[:, diagonal, diagonal] = 0
    return preferences


def lexicographic_priority_weights(
    outcomes: Tensor,
    *,
    base: float = 2.0,
) -> tuple[Tensor, Tensor]:
    """Weight supervision by the first criterion that decides each pair.

    A lexicographic target says that an exact-success difference has higher
    priority than any later proxy, but an unweighted empirical mean can let the
    much more numerous proxy-only pairs dominate optimization.  Fixed geometric
    weights preserve that declared ordering without converting the outcome
    tuple into a tuned additive utility.

    Returns pair weights ``[batch,sources,sources]`` and the corresponding
    source-vs-null sign weights ``[batch,sources]``.
    """

    if outcomes.ndim != 3 or outcomes.shape[1] < 2 or outcomes.shape[2] < 1:
        raise ValueError("outcomes must have shape [batch, sources, criteria]")
    if base <= 1.0:
        raise ValueError("base must be greater than one")
    difference = outcomes[:, :, None, :].ne(outcomes[:, None, :, :])
    decisive = difference.to(torch.int64).argmax(dim=-1)
    criteria = outcomes.shape[-1]
    priorities = torch.tensor(
        [base ** (criteria - index - 1) for index in range(criteria)],
        device=outcomes.device,
        dtype=outcomes.dtype,
    )
    pair_weights = priorities[decisive]
    pair_weights = torch.where(
        difference.any(dim=-1), pair_weights, torch.ones_like(pair_weights)
    )
    return pair_weights, pair_weights[:, :, 0]


def ordinal_labels_from_null(preferences: Tensor) -> Tensor:
    """Map pairwise preferences against source zero to H/N/H class ids.

    Class ids are ``0=harmful``, ``1=neutral``, and ``2=helpful``. The explicit
    no-memory source is neutral by definition.
    """

    if preferences.ndim != 3 or preferences.shape[1] != preferences.shape[2]:
        raise ValueError("preferences must have shape [batch, sources, sources]")
    labels = preferences[:, :, 0].to(torch.long) + 1
    labels[:, 0] = 1
    return labels


def ordinal_labels_from_reference(
    preferences: Tensor, reference_source: int
) -> Tensor:
    """Map preferences against an arbitrary deployment reference to classes."""

    if preferences.ndim != 3 or preferences.shape[1] != preferences.shape[2]:
        raise ValueError("preferences must have shape [batch, sources, sources]")
    if not 0 <= reference_source < preferences.shape[1]:
        raise ValueError("reference_source is out of range")
    labels = preferences[:, :, reference_source].to(torch.long) + 1
    labels[:, reference_source] = 1
    return labels


def realized_joint_sign_targets(
    *,
    sign_targets: Tensor,
    predicted_gains: Tensor,
    lattice_gains: Tensor,
    lattice_outcomes: Tensor,
    null_outcomes: Tensor,
) -> Tensor:
    """Relabel J against null for the gain point realized at execution.

    Training can supervise J with the best lattice teacher.  Selective
    calibration cannot: it must measure risk for the controller-predicted gain
    that will actually be instantiated.  Continuous gains are mapped to the
    nearest cached lattice point, matching the finite-cache evaluator.
    """

    if sign_targets.ndim != 2 or sign_targets.shape[1] != 4:
        raise ValueError("sign_targets must have shape [batch, 4]")
    if predicted_gains.shape != (len(sign_targets), 2):
        raise ValueError("predicted_gains must have shape [batch, 2]")
    if lattice_gains.ndim != 2 or lattice_gains.shape[1] != 2:
        raise ValueError("lattice_gains must have shape [points, 2]")
    if lattice_outcomes.ndim != 3 or lattice_outcomes.shape[:2] != (
        len(sign_targets), len(lattice_gains)
    ):
        raise ValueError("lattice_outcomes must have shape [batch, points, criteria]")
    if null_outcomes.shape != (len(sign_targets), lattice_outcomes.shape[2]):
        raise ValueError("null_outcomes must have shape [batch, criteria]")

    distance = (
        predicted_gains[:, None, :] - lattice_gains[None, :, :]
    ).square().sum(dim=-1)
    nearest = distance.argmin(dim=-1)
    batch = torch.arange(len(sign_targets), device=sign_targets.device)
    realized_joint = lattice_outcomes[batch, nearest]
    pair = lexicographic_preferences(torch.stack([null_outcomes, realized_joint], dim=1))
    realized_targets = sign_targets.clone()
    realized_targets[:, 3] = pair[:, 1, 0].long() + 1
    return realized_targets


def select_joint_lattice_teacher(
    lattice_outcomes: Tensor,
    lattice_gains: Tensor,
    tolerances: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Select the lexicographically best calibrated joint intervention.

    Args:
        lattice_outcomes: ``[batch, lattice_points, criteria]``.
        lattice_gains: ``[lattice_points, 2]``. Both gains should be strictly
            positive so the teacher source remains semantically joint.

    Returns:
        ``(index, gains, outcome)`` for the joint source ``J*`` in each batch.
        Ties deterministically prefer the earliest lattice point.
    """

    if lattice_outcomes.ndim != 3:
        raise ValueError("lattice_outcomes must have shape [batch, points, criteria]")
    if lattice_gains.shape != (lattice_outcomes.shape[1], 2):
        raise ValueError("lattice_gains must have shape [points, 2]")
    if (lattice_gains <= 0).any():
        raise ValueError("joint lattice gains must be strictly positive")
    preferences = lexicographic_preferences(lattice_outcomes, tolerances=tolerances)
    wins = preferences.gt(0).sum(dim=-1)
    indices = wins.argmax(dim=-1)
    batch_indices = torch.arange(lattice_outcomes.shape[0], device=lattice_outcomes.device)
    return (
        indices,
        lattice_gains.to(lattice_outcomes.device)[indices],
        lattice_outcomes[batch_indices, indices],
    )
