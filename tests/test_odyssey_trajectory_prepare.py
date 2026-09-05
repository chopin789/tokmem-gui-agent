import json

from scripts.prepare_odyssey_train_trajectories import (
    action_text,
    canonical_action,
    content_scroll_direction,
)


def test_odyssey_coordinates_are_already_normalized():
    step = {"action": "CLICK", "info": [[846, 832], [846, 832]]}
    assert canonical_action(step) == {"action_type": "click", "x": 846, "y": 832}


def test_scroll_is_rendered_as_content_movement():
    assert content_scroll_direction([[500, 800], [500, 200]]) == "down"
    assert content_scroll_direction([[200, 500], [800, 500]]) == "left"


def test_special_keys_and_text_are_canonicalized():
    assert canonical_action({"action": "CLICK", "info": "KEY_BACK"}) == {
        "action_type": "navigate_back"
    }
    assert canonical_action({"action": "CLICK", "info": "KEY_APPSELECT"}) == {
        "action_type": "press_recent"
    }
    assert canonical_action({"action": "TEXT", "info": "hello"}) == {
        "action_type": "type",
        "text": "hello",
    }


def test_action_text_matches_policy_dialect():
    rendered = action_text(
        {
            "action": "COMPLETE",
            "info": "",
            "low_level_instruction": "Task completed.",
        }
    )
    assert rendered.startswith("Low-level thought: Task completed.\naction: ")
    assert json.loads(rendered.split("action: ", 1)[1]) == {"action_type": "complete"}
