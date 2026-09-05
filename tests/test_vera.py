import pytest
import torch

from cuma.vera import (
    VERAConfig,
    build_candidate_features,
    drop_candidate_disagreement,
    materialize_candidate_rows,
    select_verified_candidates,
    transport_candidate_priors,
    transport_candidate_action_priors,
)


def test_candidate_features_keep_candidate_conditioning() -> None:
    proposal = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    instruction = torch.tensor([[2.0, 3.0]])
    image = torch.tensor([[5.0, 7.0]])
    tail = torch.zeros(1, 2, 1)
    features = build_candidate_features(
        proposal_embeddings=proposal,
        instruction_embeddings=instruction,
        image_embeddings=image,
        action_features=tail,
        ui_graph_features=tail,
        disagreement_features=tail,
        source_features=tail,
    )
    assert features.shape == (1, 2, 10)
    assert torch.equal(features[0, 0, 2:4], torch.tensor([2.0, 6.0]))
    assert torch.equal(features[0, 1, 4:6], torch.tensor([15.0, 28.0]))


def test_materialize_candidate_rows_repeats_context() -> None:
    context = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    candidates = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    rows = materialize_candidate_rows(context, candidates)
    assert rows.shape == (6, 4)
    assert torch.equal(rows[:3, :2], context[0].expand(3, -1))
    assert torch.equal(rows[3:, :2], context[1].expand(3, -1))


def test_drop_candidate_disagreement_supports_legacy_layout() -> None:
    features = torch.arange(24, dtype=torch.float32).reshape(1, 2, 12)
    pruned = drop_candidate_disagreement(
        features,
        {"ui_geometry": [0, 2]},
        legacy_width=3,
    )
    assert pruned.shape == (1, 2, 9)
    assert torch.equal(pruned[..., :2], features[..., :2])
    assert torch.equal(pruned[..., 2:], features[..., 5:])


def test_drop_candidate_disagreement_uses_explicit_layout() -> None:
    features = torch.arange(20, dtype=torch.float32).reshape(1, 2, 10)
    pruned = drop_candidate_disagreement(
        features,
        {"ui_geometry": [0, 2], "disagreement": [4, 6]},
    )
    assert torch.equal(pruned, torch.cat([features[..., :4], features[..., 6:]], dim=-1))


def test_verified_selection_and_margin_fallback() -> None:
    scores = torch.tensor([[0.3, 0.6, 0.7], [0.8, 0.4, 0.2]])
    assert torch.equal(select_verified_candidates(scores), torch.tensor([2, 0]))
    conservative = select_verified_candidates(
        scores, VERAConfig(default_index=1, switch_margin=0.2)
    )
    assert torch.equal(conservative, torch.tensor([1, 0]))


def test_candidate_feature_shape_validation() -> None:
    with pytest.raises(ValueError, match="proposal_embeddings"):
        build_candidate_features(
            proposal_embeddings=torch.zeros(2, 3),
            instruction_embeddings=torch.zeros(2, 3),
            image_embeddings=torch.zeros(2, 3),
            action_features=torch.zeros(2, 1, 1),
            ui_graph_features=torch.zeros(2, 1, 1),
            disagreement_features=torch.zeros(2, 1, 1),
            source_features=torch.zeros(2, 1, 1),
        )


def test_candidate_prior_transport_corrects_candidate_base_rate() -> None:
    calibration_scores = torch.tensor([[0.8, 0.2], [0.7, 0.3]])
    calibration_outcomes = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    target_scores = torch.tensor([[0.6, 0.4]])
    transported, offsets = transport_candidate_priors(
        calibration_scores, calibration_outcomes, target_scores
    )
    assert offsets[0] < 0 < offsets[1]
    assert transported.argmax(dim=1).item() == 1


def test_candidate_prior_transport_validates_shapes() -> None:
    with pytest.raises(ValueError, match="outcomes"):
        transport_candidate_priors(
            torch.zeros(2, 3), torch.zeros(2, 2), torch.zeros(1, 3)
        )


def test_action_conditioned_prior_transport_uses_proposal_type() -> None:
    scores = torch.tensor([[0.8, 0.2], [0.7, 0.3], [0.2, 0.8], [0.3, 0.7]])
    outcomes = torch.tensor([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    action_types = torch.tensor([[0, 0], [0, 0], [1, 1], [1, 1]])
    target = torch.tensor([[0.6, 0.4], [0.4, 0.6]])
    target_types = torch.tensor([[0, 0], [1, 1]])
    transported, offsets = transport_candidate_action_priors(
        scores,
        outcomes,
        action_types,
        target,
        target_types,
        num_action_types=2,
        hierarchy_strength=1.0,
    )
    assert offsets.shape == (2, 2)
    assert transported[0].argmax().item() == 1
    assert transported[1].argmax().item() == 0
