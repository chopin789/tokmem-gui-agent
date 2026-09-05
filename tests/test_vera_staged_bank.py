import numpy as np
import pytest

from scripts.eval_vera_staged_bank_oof import (
    atomic_gate_features,
    calibration_standardize,
    calibrated_expansion_mask,
    expansion_mask,
    staged_selection,
    uniform_joint_subset_selection,
    uncertainty,
)


def test_uncertainty_prefers_small_atomic_margin() -> None:
    scores = np.asarray([[0.8, 0.1, 0.2], [0.51, 0.50, 0.1]])
    values = uncertainty(scores, "top_margin")
    assert values[1] > values[0]


def test_expansion_mask_respects_exact_budget() -> None:
    values = np.asarray([0.1, 0.4, 0.2, 0.3])
    assert expansion_mask(values, 0.5).tolist() == [False, True, False, True]


def test_calibrated_expansion_mask_is_independent_per_target() -> None:
    calibration = np.asarray([0.1, 0.2, 0.3, 0.4])
    target = np.asarray([0.15, 0.25, 0.35])
    mask, threshold = calibrated_expansion_mask(calibration, target, 0.5)
    assert threshold == pytest.approx(0.25)
    assert mask.tolist() == [False, True, True]


def test_calibration_standardize_freezes_target_transform() -> None:
    calibration = np.asarray([1.0, 2.0, 3.0])
    target = np.asarray([2.0, 4.0])
    calibration_z, target_z = calibration_standardize(calibration, target)
    assert calibration_z.mean() == pytest.approx(0.0)
    assert calibration_z.std() == pytest.approx(1.0)
    assert target_z[0] == pytest.approx(0.0)
    assert target_z[1] > 2.0


def test_staged_selection_hides_joint_candidates_without_expansion() -> None:
    scores = np.asarray(
        [
            [0.2, 0.6, 0.5, 0.9],
            [0.7, 0.2, 0.1, 0.8],
        ]
    )
    selected = staged_selection(scores, np.asarray([False, True]))
    assert selected.tolist() == [1, 3]


def test_staged_selection_keeps_zero_decoding_grammar_always_available() -> None:
    scores = np.zeros((2, 22), dtype=np.float32)
    scores[:, 12] = 0.8
    scores[:, 3] = 0.9
    cheap = np.asarray([0, 1, 2, *range(12, 22)])
    selected = staged_selection(
        scores, np.asarray([False, True]), cheap_indices=cheap
    )
    assert selected.tolist() == [12, 3]


def test_staged_validation() -> None:
    with pytest.raises(ValueError):
        uncertainty(np.zeros((2, 4)), "top_margin")
    with pytest.raises(ValueError):
        expansion_mask(np.zeros(2), 1.1)


def test_atomic_gate_features_exclude_joint_candidates() -> None:
    scores = np.asarray([[0.2, 0.3, 0.4, 0.99]])
    features = np.zeros((1, 4, 10), dtype=np.float32)
    features[0, 3] = 1000.0
    layout = {"proposal": [0, 2], "action": [2, 5], "ui_geometry": [5, 7]}
    first = atomic_gate_features(scores, features, layout)
    features[0, 3] = -1000.0
    second = atomic_gate_features(scores, features, layout)
    assert first.shape == (1, 8 + 3 + 9 + 6)
    assert np.array_equal(first, second)


def test_uniform_joint_subset_matches_budget_endpoints() -> None:
    scores = np.arange(36, dtype=np.float32).reshape(3, 12)
    atomic, no_extra = uniform_joint_subset_selection(scores, 0.0, seed=17)
    full, all_extra = uniform_joint_subset_selection(scores, 1.0, seed=17)
    assert np.array_equal(atomic, scores[:, :3].argmax(axis=1))
    assert np.array_equal(full, scores.argmax(axis=1))
    assert np.array_equal(no_extra, np.zeros(3, dtype=np.int64))
    assert np.array_equal(all_extra, np.full(3, 9, dtype=np.int64))


def test_uniform_joint_subset_exact_average_budget() -> None:
    scores = np.random.default_rng(29).normal(size=(7, 12)).astype(np.float32)
    _, extra = uniform_joint_subset_selection(scores, 0.5, seed=29)
    assert int(extra.sum()) == round(7 * 9 * 0.5)
    assert np.all((extra == 4) | (extra == 5))


def test_uniform_joint_subset_supports_grammar_closed_bank() -> None:
    scores = np.zeros((3, 22), dtype=np.float32)
    scores[:, 12] = 0.8
    scores[:, 3] = 0.9
    cheap = np.asarray([0, 1, 2, *range(12, 22)])
    expensive = np.arange(3, 12)
    closed, no_extra = uniform_joint_subset_selection(
        scores,
        0.0,
        seed=17,
        cheap_indices=cheap,
        expensive_indices=expensive,
    )
    full, all_extra = uniform_joint_subset_selection(
        scores,
        1.0,
        seed=17,
        cheap_indices=cheap,
        expensive_indices=expensive,
    )
    assert closed.tolist() == [12, 12, 12]
    assert full.tolist() == [3, 3, 3]
    assert no_extra.tolist() == [0, 0, 0]
    assert all_extra.tolist() == [9, 9, 9]
