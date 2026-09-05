import numpy as np

from scripts.summarize_vera_frozen_multiseed import (
    gate_decision,
    seed_averaged_deltas,
)


def test_seed_averaged_deltas_preserve_fractional_state_effects():
    outcomes = np.asarray(
        [
            [0, 1, 1],
            [1, 0, 1],
            [0, 0, 1],
        ]
    )
    reports = [
        {
            "seed": 17,
            "selections": {"closed": [1, 2, 2], "generated": [0, 0, 0]},
        },
        {
            "seed": 29,
            "selections": {"closed": [2, 0, 0], "generated": [0, 1, 0]},
        },
    ]
    averaged, runs = seed_averaged_deltas(
        outcomes,
        reports,
        method_variant="closed",
        baseline_variant="generated",
    )
    np.testing.assert_allclose(averaged, np.asarray([1.0, 0.5, 0.5]))
    assert [run["delta_successes"] for run in runs] == [2, 2]


def test_frozen_gate_matches_preregistered_rule():
    assert gate_decision(0.2, [0.01, 0.4]) == "PASS"
    assert gate_decision(0.2, [-0.1, 0.4]) == "BORDERLINE"
    assert gate_decision(0.0, [-0.1, 0.1]) == "FAIL"
    assert gate_decision(-0.2, [-0.5, 0.1]) == "FAIL"
