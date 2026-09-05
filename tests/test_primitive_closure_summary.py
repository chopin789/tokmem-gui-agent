import pytest

from scripts.summarize_vera_primitive_closure import decision_arrays


def test_decision_arrays_sort_and_validate_coverage():
    report = {
        "decisions": [
            {"source_index": 1, "baseline_success": 1, "closure_success": 0},
            {"source_index": 0, "baseline_success": 0, "closure_success": 1},
        ]
    }
    baseline, closure = decision_arrays(report, 2)
    assert baseline.tolist() == [0, 1]
    assert closure.tolist() == [1, 0]


def test_decision_arrays_reject_missing_state():
    report = {
        "decisions": [
            {"source_index": 1, "baseline_success": 1, "closure_success": 0}
        ]
    }
    with pytest.raises(ValueError, match="every state"):
        decision_arrays(report, 2)
