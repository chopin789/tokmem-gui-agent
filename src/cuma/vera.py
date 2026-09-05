"""Core tensor operations for VERA candidate-bank verification."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VERAConfig:
    """Inference policy for verified candidate selection."""

    default_index: int = 1
    switch_margin: float = 0.0


def build_candidate_features(
    *,
    proposal_embeddings: torch.Tensor,
    instruction_embeddings: torch.Tensor,
    image_embeddings: torch.Tensor,
    action_features: torch.Tensor,
    ui_graph_features: torch.Tensor,
    disagreement_features: torch.Tensor,
    source_features: torch.Tensor,
) -> torch.Tensor:
    """Fuse candidate-local evidence with state-conditioned interactions.

    Shapes are ``[states, candidates, dim]`` except instruction/image inputs,
    which are ``[states, embedding_dim]``.  The interaction products preserve
    which proposal is being verified rather than pooling a candidate set into
    one state descriptor.
    """

    if proposal_embeddings.ndim != 3:
        raise ValueError("proposal_embeddings must have [state, candidate, dim] shape")
    states, candidates, embedding_dim = proposal_embeddings.shape
    for name, tensor in (
        ("instruction_embeddings", instruction_embeddings),
        ("image_embeddings", image_embeddings),
    ):
        if tensor.shape != (states, embedding_dim):
            raise ValueError(f"{name} must have shape {(states, embedding_dim)}")
    for name, tensor in (
        ("action_features", action_features),
        ("ui_graph_features", ui_graph_features),
        ("disagreement_features", disagreement_features),
        ("source_features", source_features),
    ):
        if tensor.ndim != 3 or tensor.shape[:2] != (states, candidates):
            raise ValueError(f"{name} must share state/candidate axes")

    instruction = instruction_embeddings[:, None, :].expand_as(proposal_embeddings)
    image = image_embeddings[:, None, :].expand_as(proposal_embeddings)
    return torch.cat(
        [
            proposal_embeddings,
            proposal_embeddings * instruction,
            proposal_embeddings * image,
            action_features,
            ui_graph_features,
            disagreement_features,
            source_features,
        ],
        dim=-1,
    )


def materialize_candidate_rows(
    state_context: torch.Tensor,
    candidate_features: torch.Tensor,
) -> torch.Tensor:
    """Convert a state/candidate bank into shared-verifier training rows."""

    if state_context.ndim != 2 or candidate_features.ndim != 3:
        raise ValueError("expected [state, dim] context and [state, candidate, dim] candidates")
    if state_context.shape[0] != candidate_features.shape[0]:
        raise ValueError("state axes do not match")
    repeated = state_context[:, None, :].expand(
        -1, candidate_features.shape[1], -1
    )
    return torch.cat([repeated, candidate_features], dim=-1).flatten(0, 1)


def drop_candidate_disagreement(
    candidate_features: torch.Tensor,
    feature_layout: dict[str, list[int]],
    *,
    legacy_width: int = 8,
) -> torch.Tensor:
    """Apply VERA-v2's frozen removal of hand-designed disagreement scalars."""

    if candidate_features.ndim != 3:
        raise ValueError("candidate_features must have [state, candidate, dim] shape")
    if "disagreement" in feature_layout:
        start, stop = map(int, feature_layout["disagreement"])
    else:
        start = int(feature_layout["ui_geometry"][1])
        stop = start + legacy_width
    if not 0 <= start < stop <= candidate_features.shape[-1]:
        raise ValueError("disagreement feature interval is outside the candidate tensor")
    return torch.cat(
        [candidate_features[..., :start], candidate_features[..., stop:]], dim=-1
    )


def select_verified_candidates(
    scores: torch.Tensor,
    config: VERAConfig = VERAConfig(),
) -> torch.Tensor:
    """Select the highest-scoring candidate with an optional safe fallback."""

    if scores.ndim != 2:
        raise ValueError("scores must have [state, candidate] shape")
    if not 0 <= config.default_index < scores.shape[1]:
        raise ValueError("default_index is outside the candidate bank")
    selected = scores.argmax(dim=-1)
    if config.switch_margin <= 0:
        return selected
    default_scores = scores[:, config.default_index]
    selected_scores = scores.gather(1, selected[:, None]).squeeze(1)
    keep_default = (selected != config.default_index) & (
        (selected_scores - default_scores) < config.switch_margin
    )
    return torch.where(keep_default, config.default_index, selected)


def transport_candidate_priors(
    calibration_scores: torch.Tensor,
    calibration_outcomes: torch.Tensor,
    target_scores: torch.Tensor,
    *,
    smoothing: float = 1.0,
    epsilon: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct candidate-specific success-prior shift without fitting features.

    The verifier's local log odds are shifted so that each candidate's mean
    calibration score agrees with its Laplace-smoothed calibration success
    rate.  Only one scalar offset per candidate is estimated.
    """

    if calibration_scores.ndim != 2 or target_scores.ndim != 2:
        raise ValueError("scores must have [state, candidate] shape")
    if calibration_outcomes.shape != calibration_scores.shape:
        raise ValueError("calibration outcomes must match calibration scores")
    if calibration_scores.shape[1] != target_scores.shape[1]:
        raise ValueError("calibration and target candidate axes must match")
    if len(calibration_scores) == 0 or smoothing <= 0 or not 0 < epsilon < 0.5:
        raise ValueError("require nonempty calibration, positive smoothing, and valid epsilon")

    dtype = target_scores.dtype
    calibration_scores = calibration_scores.to(dtype=dtype)
    calibration_outcomes = calibration_outcomes.to(dtype=dtype)
    predicted_prior = calibration_scores.mean(dim=0).clamp(epsilon, 1.0 - epsilon)
    empirical_prior = (
        calibration_outcomes.sum(dim=0) + smoothing
    ) / (len(calibration_outcomes) + 2.0 * smoothing)
    empirical_prior = empirical_prior.clamp(epsilon, 1.0 - epsilon)
    offsets = torch.logit(empirical_prior) - torch.logit(predicted_prior)
    transported = torch.sigmoid(
        torch.logit(target_scores.clamp(epsilon, 1.0 - epsilon)) + offsets
    )
    return transported, offsets


def transport_candidate_action_priors(
    calibration_scores: torch.Tensor,
    calibration_outcomes: torch.Tensor,
    calibration_action_types: torch.Tensor,
    target_scores: torch.Tensor,
    target_action_types: torch.Tensor,
    *,
    num_action_types: int,
    smoothing: float = 1.0,
    hierarchy_strength: float = 5.0,
    epsilon: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transport candidate priors conditioned on each proposal's action type."""

    if calibration_scores.ndim != 2 or target_scores.ndim != 2:
        raise ValueError("scores must have [state, candidate] shape")
    if calibration_outcomes.shape != calibration_scores.shape:
        raise ValueError("calibration outcomes must match calibration scores")
    if calibration_action_types.shape != calibration_scores.shape:
        raise ValueError("calibration action types must match calibration scores")
    if target_action_types.shape != target_scores.shape:
        raise ValueError("target action types must match target scores")
    if calibration_scores.shape[1] != target_scores.shape[1]:
        raise ValueError("calibration and target candidate axes must match")
    if (
        len(calibration_scores) == 0
        or num_action_types < 1
        or smoothing <= 0
        or hierarchy_strength <= 0
        or not 0 < epsilon < 0.5
    ):
        raise ValueError("invalid action-prior transport configuration")
    for values in (calibration_action_types, target_action_types):
        if values.dtype == torch.bool or values.is_floating_point():
            raise ValueError("action types must be integer indices")
        if int(values.min()) < 0 or int(values.max()) >= num_action_types:
            raise ValueError("action type index is outside the declared vocabulary")

    dtype = target_scores.dtype
    calibration_scores = calibration_scores.to(dtype=dtype)
    calibration_outcomes = calibration_outcomes.to(dtype=dtype)
    base_predicted = calibration_scores.mean(dim=0).clamp(epsilon, 1.0 - epsilon)
    base_empirical = (
        calibration_outcomes.sum(dim=0) + smoothing
    ) / (len(calibration_outcomes) + 2.0 * smoothing)
    base_empirical = base_empirical.clamp(epsilon, 1.0 - epsilon)
    candidates = calibration_scores.shape[1]
    offsets = torch.empty(
        candidates,
        num_action_types,
        dtype=dtype,
        device=calibration_scores.device,
    )
    for candidate in range(candidates):
        for action_type in range(num_action_types):
            mask = calibration_action_types[:, candidate] == action_type
            count = int(mask.sum())
            predicted = (
                calibration_scores[mask, candidate].sum()
                + hierarchy_strength * base_predicted[candidate]
            ) / (count + hierarchy_strength)
            empirical = (
                calibration_outcomes[mask, candidate].sum()
                + hierarchy_strength * base_empirical[candidate]
            ) / (count + hierarchy_strength)
            offsets[candidate, action_type] = torch.logit(
                empirical.clamp(epsilon, 1.0 - epsilon)
            ) - torch.logit(predicted.clamp(epsilon, 1.0 - epsilon))

    candidate_indices = torch.arange(
        candidates, device=target_action_types.device
    ).view(1, -1)
    target_offsets = offsets[candidate_indices, target_action_types]
    transported = torch.sigmoid(
        torch.logit(target_scores.clamp(epsilon, 1.0 - epsilon)) + target_offsets
    )
    return transported, offsets
