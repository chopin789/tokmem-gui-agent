from types import SimpleNamespace

from cuma.odyssey_eval import (
    convert_odyssey_prediction,
    prediction_to_odyssey,
    score_converted_odyssey_prediction,
)


def test_malformed_click_coordinates_are_repaired() -> None:
    action, parsed, method = convert_odyssey_prediction(
        'action: {"action_type":"click","x":377, 530}<|im_end|>'
    )
    assert action == "CLICK: (377, 530)"
    assert parsed == {"action_type": "click", "x": 377.0, "y": 530.0}
    assert method == "regex_repair"


def test_memory_prefix_and_malformed_type_are_repaired() -> None:
    action, parsed, _ = convert_odyssey_prediction(
        '<ACT_type><ROLE_search>action: {"action_type":"type","text":"tea","x":400,y:167}'
    )
    assert action == "TYPE: tea"
    assert parsed is not None and parsed["text"] == "tea"


def test_scroll_converts_content_to_gesture_direction() -> None:
    assert prediction_to_odyssey(
        'action: {"action_type":"scroll","direction":"down"}'
    )[0] == "SCROLL: UP"


def test_home_and_recent_actions_cover_the_official_action_space() -> None:
    assert prediction_to_odyssey(
        'action: {"action_type":"press_home"}'
    )[0] == "PRESS_HOME"
    assert prediction_to_odyssey(
        'action: {"action_type":"press_recent"}'
    )[0] == "PRESS_RECENT"


def test_converted_action_is_scored_and_canonicalized() -> None:
    matcher = SimpleNamespace(
        action_matching=lambda *args: {"is_correct": "yes", "info": "click_correct"},
        levenshtein_distance=lambda left, right: 0,
        TEXT_ANLS_THRESHOLD=0.5,
    )
    outcome, details = score_converted_odyssey_prediction(
        "CLICK: (500, 250)",
        {"action_type": "click", "x": 500, "y": 250},
        "CLICK: (500, 250)",
        [],
        matcher,
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]
    assert details["predicted_action"] == {"action_type": "click", "x": 540.0, "y": 600.0}
