import numpy as np
import pytest

from scripts.pilot_vera_success_oof import (
    mask_invalid_candidates,
    select_closure_with_margin,
    select_closure_with_risk_gate,
    tune_closure_margin,
    tune_closure_risk_gate,
)


def test_mask_invalid_candidates_blocks_high_scoring_padding():
    scores = np.asarray([[0.2, 0.9, 0.8], [0.7, 0.1, 0.95]])
    valid = np.asarray([[True, False, True], [True, True, False]])

    masked = mask_invalid_candidates(scores, valid)

    assert masked.argmax(axis=1).tolist() == [2, 0]
    assert scores[0, 1] == 0.9


def test_mask_invalid_candidates_rejects_misalignment():
    with pytest.raises(ValueError, match="must match"):
        mask_invalid_candidates(np.zeros((2, 3)), np.ones((2, 2), dtype=bool))


def test_closure_margin_blocks_low_gap_distractor():
    scores = np.asarray([[0.8, 0.2, 0.1], [0.4, 0.3, 0.7]])

    selected = select_closure_with_margin(scores, generated_count=2, margin=0.2)

    assert selected.tolist() == [0, 2]


def test_tuned_closure_margin_uses_calibration_outcomes():
    scores = np.asarray(
        [
            [0.60, 0.30, 0.65],
            [0.60, 0.30, 0.90],
            [0.60, 0.30, 0.70],
        ]
    )
    outcomes = np.asarray(
        [
            [1, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
        ]
    )

    margin, successes = tune_closure_margin(scores, outcomes, generated_count=2)
    selected = select_closure_with_margin(scores, generated_count=2, margin=margin)

    assert successes == 3
    assert selected.tolist() == [0, 2, 0]


def test_tuned_closure_risk_gate_separates_low_confidence_rescue():
    scores = np.asarray(
        [
            [0.90, 0.20, 1.00],
            [0.30, 0.20, 0.40],
            [0.80, 0.20, 0.90],
        ]
    )
    outcomes = np.asarray(
        [
            [1, 0, 0],
            [0, 0, 1],
            [1, 0, 0],
        ]
    )

    margin, ceiling, successes, admissions = tune_closure_risk_gate(
        scores, outcomes, generated_count=2
    )
    selected = select_closure_with_risk_gate(
        scores, generated_count=2, margin=margin, generated_score_ceiling=ceiling
    )

    assert successes == 3
    assert admissions == 1
    assert selected.tolist() == [0, 2, 0]
