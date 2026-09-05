from scripts.build_vera_factor_closure_bank import (
    FACTOR_PAIRS,
    canonical_web_action,
    compose_web_action,
    factor_success,
)


def candidate(action, *, operation_f1=0.0, element_correct=False):
    return {
        "details": {
            "predicted_action": action,
            "operation_f1": operation_f1,
            "element_correct": element_correct,
        }
    }


def test_factor_pairs_are_the_six_ordered_atomic_bindings():
    assert len(FACTOR_PAIRS) == 6
    assert len(set(FACTOR_PAIRS)) == 6
    assert all(operator != target for operator, target in FACTOR_PAIRS)


def test_compose_web_action_uses_semantics_and_target_from_distinct_donors():
    operator = candidate(
        {
            "action_type": "type",
            "operation": "TYPE",
            "value": "paper title",
            "x": 10,
            "y": 20,
        }
    )
    target = candidate(
        {"action_type": "click", "operation": "CLICK", "x": 700, "y": 250}
    )

    composed = compose_web_action(operator, target)

    assert composed == {
        "action_type": "type",
        "operation": "TYPE",
        "x": 700,
        "y": 250,
        "value": "paper title",
        "text": "paper title",
    }


def test_factor_success_requires_both_exact_operation_and_correct_target():
    exact_operator = candidate({}, operation_f1=1.0)
    wrong_operator = candidate({}, operation_f1=0.5)
    correct_target = candidate({}, element_correct=True)
    wrong_target = candidate({}, element_correct=False)

    assert factor_success(exact_operator, correct_target)
    assert not factor_success(wrong_operator, correct_target)
    assert not factor_success(exact_operator, wrong_target)


def test_canonical_web_action_preserves_evaluator_visible_click_value():
    canonical = canonical_web_action(
        {
            "action_type": "tap",
            "operation": "CLICK",
            "x": 12,
            "y": 34,
            "value": "ignored",
        }
    )

    assert canonical == {
        "action_type": "click",
        "operation": "CLICK",
        "x": 12,
        "y": 34,
        "value": "ignored",
    }
