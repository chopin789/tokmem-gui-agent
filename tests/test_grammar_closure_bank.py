from scripts.build_vera_grammar_closure_bank import (
    GRAMMAR_CANDIDATES,
    ac_candidate_success,
    odyssey_candidate_success,
)


def candidate(name):
    return next(value for value in GRAMMAR_CANDIDATES if value.name == name)


def test_odyssey_scroll_uses_gesture_direction():
    assert odyssey_candidate_success(candidate("G_SCROLL_DOWN"), "SCROLL: UP")
    assert not odyssey_candidate_success(candidate("G_SCROLL_DOWN"), "SCROLL: DOWN")


def test_android_control_scroll_uses_content_direction():
    gold = {"action_type": "scroll", "direction": "down"}
    assert ac_candidate_success(candidate("G_SCROLL_DOWN"), gold)
    assert not ac_candidate_success(candidate("G_SCROLL_UP"), gold)


def test_parameter_free_actions_match_benchmark_schemas():
    assert odyssey_candidate_success(candidate("G_HOME"), "PRESS_HOME")
    assert ac_candidate_success(candidate("G_BACK"), {"action_type": "navigate_back"})
    assert ac_candidate_success(candidate("G_WAIT"), {"action_type": "wait"})
