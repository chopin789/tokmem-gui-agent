import torch

from cuma import (
    CUMARouter,
    build_intervention_version,
    compose_memory_blocks,
    cuma_loss,
    fit_selective_calibration,
    fit_default_relative_calibration,
    lexicographic_preferences,
    lexicographic_priority_weights,
    ordinal_labels_from_null,
    ordinal_labels_from_reference,
    realized_joint_sign_targets,
    select_joint_lattice_teacher,
)


def test_router_shapes_loss_and_backward() -> None:
    router = CUMARouter(source_dim=12, hidden_dim=32, num_heads=4, dropout=0.0)
    descriptors = torch.randn(3, 3, 12)
    output = router(descriptors)
    outcomes = torch.tensor(
        [
            [[0, 0], [1, 0], [0, 1], [1, 1]],
            [[1, 0], [0, 1], [1, 1], [1, 0]],
            [[0, 0], [0, 0], [0, 1], [1, 0]],
        ],
        dtype=torch.float32,
    )
    preferences = lexicographic_preferences(outcomes)
    signs = ordinal_labels_from_null(preferences)
    loss = cuma_loss(
        output,
        preferences=preferences,
        sign_targets=signs,
        composition_gain_targets=torch.rand(3, 2) * 0.75 + 0.25,
        synergy_targets=torch.tensor([1.0, 0.0, 1.0]),
        conflict_mask=torch.tensor([True, True, False]),
    )
    loss.total.backward()
    assert output.utility.shape == (3, 4)
    assert output.composition_gains.shape == (3, 2)
    assert output.composition_logits is None
    assert torch.isfinite(loss.total)
    assert any(parameter.grad is not None for parameter in router.parameters())


def test_counterfactual_loss_accepts_source_balancing_weights() -> None:
    router = CUMARouter(source_dim=6, hidden_dim=16, num_heads=4, dropout=0.0)
    output = router(torch.randn(2, 3, 6))
    outcomes = torch.randn(2, 4, 3)
    preferences = lexicographic_preferences(outcomes)
    signs = ordinal_labels_from_null(preferences)
    loss = cuma_loss(
        output,
        preferences=preferences,
        sign_targets=signs,
        preference_weights=torch.rand(2, 4, 4) + 0.1,
        sign_example_weights=torch.rand(2, 4) + 0.1,
    )
    loss.total.backward()
    assert torch.isfinite(loss.total)


def test_joint_calibration_uses_realized_predicted_gain() -> None:
    # The J* teacher is helpful, but the gain predicted here realizes the first
    # lattice point, which is harmful relative to null.  Calibration must use
    # the latter label so that its risk matches execution.
    artifact = {
        "sign_targets": torch.tensor([[1, 2, 1, 2]], dtype=torch.long),
        "lattice_gains": torch.tensor([[0.25, 0.25], [1.0, 1.0]]),
        "lattice_outcomes": torch.tensor([[[0.0, 0.0], [1.0, 0.0]]]),
        "outcomes": torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]]),
    }
    targets = realized_joint_sign_targets(
        sign_targets=artifact["sign_targets"],
        predicted_gains=torch.tensor([[0.3, 0.3]]),
        lattice_gains=artifact["lattice_gains"],
        lattice_outcomes=artifact["lattice_outcomes"],
        null_outcomes=artifact["outcomes"][:, 0],
    )
    assert targets.tolist() == [[1, 2, 1, 0]]


def test_abstention_selects_null_when_all_memories_are_harmful() -> None:
    router = CUMARouter(source_dim=4, hidden_dim=8, num_heads=2, dropout=0.0)
    output = router(torch.randn(2, 3, 4))
    output.utility[:, 0] = 0.0
    output.utility[:, 1:] = -2.0
    output.sign_logits[:, 1:, 0] = 10.0
    output.sign_logits[:, 1:, 2] = -10.0
    selected = router.select(output, helpful_threshold=0.5, utility_margin=0.0)
    assert torch.equal(selected, torch.zeros(2, dtype=torch.long))


def test_lexicographic_order_prioritizes_success_over_margin() -> None:
    outcomes = torch.tensor([[[0.0, 100.0], [1.0, -100.0], [0.0, 101.0], [0.0, 100.0]]])
    preferences = lexicographic_preferences(outcomes)
    assert preferences[0, 1, 0].item() == 1
    assert preferences[0, 0, 1].item() == -1
    assert preferences[0, 2, 0].item() == 1
    assert preferences[0, 0, 3].item() == 0


def test_lexicographic_priority_weights_first_decisive_criterion() -> None:
    outcomes = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]
    )
    pair_weights, sign_weights = lexicographic_priority_weights(outcomes)
    assert pair_weights[0, 1, 0].item() == 4.0
    assert pair_weights[0, 2, 0].item() == 2.0
    assert pair_weights[0, 0, 0].item() == 1.0
    assert torch.equal(sign_weights, pair_weights[:, :, 0])


def test_ordinal_labels_can_use_procedural_reference() -> None:
    outcomes = torch.tensor([[[1.0], [0.0], [0.0], [1.0]]])
    preferences = lexicographic_preferences(outcomes)
    labels = ordinal_labels_from_reference(preferences, reference_source=1)
    assert labels.tolist() == [[2, 1, 1, 2]]


def test_composition_uses_controller_gains() -> None:
    procedural = torch.randn(2, 2, 8)
    episodic = torch.randn(2, 4, 8)
    gains = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    composed = compose_memory_blocks(procedural, episodic, gains)
    assert composed.shape == (2, 6, 8)
    assert torch.count_nonzero(composed[0, 2:]).item() == 0
    assert torch.count_nonzero(composed[1, :2]).item() == 0


def test_composition_restores_frozen_source_scales() -> None:
    procedural = torch.randn(1, 2, 8)
    episodic = torch.randn(1, 4, 8)
    composed = compose_memory_blocks(
        procedural,
        episodic,
        torch.ones(1, 2),
        source_scales=torch.tensor([[0.03, 1.0]]),
    )
    assert torch.isclose(composed[:, :2].square().mean().sqrt(), torch.tensor(0.03), atol=1e-4)
    assert torch.isclose(composed[:, 2:].square().mean().sqrt(), torch.tensor(1.0), atol=1e-4)


def test_intervention_version_detects_artifact_change(tmp_path) -> None:
    policy = tmp_path / "policy.txt"
    policy.write_text("v1", encoding="utf-8")
    version_one = build_intervention_version([("policy", policy)])
    policy.write_text("v2", encoding="utf-8")
    version_two = build_intervention_version([("policy", policy)])
    assert version_one.digest != version_two.digest


def test_joint_score_depends_on_executed_gains() -> None:
    router = CUMARouter(source_dim=4, hidden_dim=8, num_heads=2, dropout=0.0)
    output = router(torch.randn(2, 3, 4))
    assert output.utility.shape == (2, 4)
    assert output.sign_logits.shape == (2, 4, 3)
    assert torch.all(output.composition_gains >= 0.25)
    assert torch.all(output.composition_gains <= 1.0)


def test_categorical_composition_instantiates_one_lattice_point() -> None:
    router = CUMARouter(
        source_dim=4,
        hidden_dim=8,
        num_heads=2,
        dropout=0.0,
        composition_mode="categorical",
    )
    output = router(torch.randn(2, 3, 4))
    assert output.composition_logits is not None
    assert output.composition_logits.shape == (2, 9)
    assert torch.allclose(
        output.composition_gains,
        router.joint_gain_lattice[output.composition_logits.argmax(dim=-1)],
    )


def test_selective_calibration_is_versioned() -> None:
    utility = torch.tensor([[0.0, 2.0, 1.0, 0.5], [0.0, -1.0, 0.5, 1.5]])
    sign_logits = torch.full((2, 4, 3), -5.0)
    sign_logits[..., 2] = 5.0
    sign_targets = torch.tensor([[1, 2, 2, 2], [1, 0, 2, 2]])
    calibration = fit_selective_calibration(
        utility=utility,
        sign_logits=sign_logits,
        sign_targets=sign_targets,
        intervention_version="policy-v1",
        calibration_split_hash="split-v1",
        target_risk=0.0,
        min_coverage=0.5,
        grid_size=5,
    )
    assert calibration.intervention_version == "policy-v1"
    assert calibration.achieved_risk == 0.0
    assert len(calibration.digest) == 64


def test_default_relative_calibration_and_selection() -> None:
    utility = torch.tensor(
        [[0.0, 1.0, 3.0, -1.0], [3.0, 1.0, 0.0, -1.0], [0.0, 1.0, 1.5, -1.0]]
    )
    outcomes = torch.tensor(
        [
            [[0.0], [0.0], [1.0], [0.0]],
            [[1.0], [0.0], [0.0], [0.0]],
            [[0.0], [1.0], [0.0], [0.0]],
        ]
    )
    preferences = lexicographic_preferences(outcomes)
    calibration = fit_default_relative_calibration(
        utility=utility,
        preferences=preferences,
        intervention_version="policy-v1",
        calibration_split_hash="split-v1",
        target_risk=0.0,
        min_coverage=0.1,
        grid_size=9,
    )
    router = CUMARouter(source_dim=4, hidden_dim=8, num_heads=2, dropout=0.0)
    output = router(torch.randn(3, 3, 4))
    output.utility = utility
    selected = router.select_from_default(
        output, utility_margin=calibration.utility_margin
    )
    assert selected.tolist()[:2] == [2, 0]
    assert calibration.reference_source == 1

    fallback = router.select_from_default(output, utility_margin=100.0)
    assert fallback.tolist() == [1, 1, 1]


def test_joint_teacher_is_the_best_joint_object() -> None:
    gains = torch.tensor([[0.25, 0.25], [0.5, 1.0], [1.0, 1.0]])
    outcomes = torch.tensor(
        [
            [[0.0, 0.9], [1.0, 0.1], [0.0, 1.0]],
            [[1.0, 0.2], [1.0, 0.7], [1.0, 0.6]],
        ]
    )
    indices, teacher_gains, teacher_outcomes = select_joint_lattice_teacher(outcomes, gains)
    assert torch.equal(indices, torch.tensor([1, 1]))
    assert torch.equal(teacher_gains, gains[[1, 1]])
    assert torch.equal(teacher_outcomes, outcomes[[0, 1], [1, 1]])
