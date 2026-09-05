import numpy as np
import pytest

from scripts.compare_vera_oof_runs import selected_outcomes


def test_selected_outcomes_uses_report_choices():
    report = {"selections": {"argmax": [1, 0]}}
    outcomes = np.asarray([[0, 1], [1, 0]])
    assert selected_outcomes(report, "argmax", outcomes).tolist() == [1, 1]


def test_selected_outcomes_rejects_unknown_candidate():
    report = {"selections": {"argmax": [2, 0]}}
    with pytest.raises(ValueError, match="absent"):
        selected_outcomes(report, "argmax", np.zeros((2, 2), dtype=np.int64))


def test_selected_outcomes_supports_closure_decisions():
    report = {
        "decisions": [
            {"source_index": 1, "baseline_success": 0, "closure_success": 1},
            {"source_index": 0, "baseline_success": 1, "closure_success": 0},
        ]
    }
    outcomes = np.zeros((2, 2), dtype=np.int64)
    assert selected_outcomes(report, "baseline", outcomes).tolist() == [1, 0]
    assert selected_outcomes(report, "closure", outcomes).tolist() == [0, 1]
