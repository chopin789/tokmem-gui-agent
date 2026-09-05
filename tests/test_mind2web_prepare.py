import json

from scripts.prepare_mind2web_offline import build_prompt, gold_action


def candidate(node_id, bbox, *, original=False, top=False):
    return json.dumps(
        {
            "backend_node_id": node_id,
            "is_original_target": original,
            "is_top_level_target": top,
            "attributes": json.dumps({"bounding_box_rect": bbox}),
        }
    )


def test_prompt_contains_only_past_actions():
    row = {
        "confirmed_task": "book a ticket",
        "target_action_index": "2",
        "action_reprs": ["first", "second", "future"],
    }
    prompt = build_prompt(row)
    assert "1. first" in prompt
    assert "2. second" in prompt
    assert "future" not in prompt
    assert "normalized to the entire screenshot" in prompt


def test_gold_action_prefers_original_target_and_normalizes_coordinates():
    row = {
        "operation": json.dumps({"op": "TYPE", "value": "hello"}),
        "pos_candidates": [
            candidate("top", "0,0,20,20", top=True),
            candidate("original", "100,200,40,80", original=True),
        ],
    }
    action = gold_action(row, image_width=1000, image_height=2000)
    assert action == {
        "action_type": "type",
        "x": 120.0,
        "y": 120.0,
        "text": "hello",
    }


def test_gold_action_returns_none_without_positive_box():
    row = {
        "operation": json.dumps({"op": "CLICK", "value": ""}),
        "pos_candidates": [],
    }
    assert gold_action(row, image_width=1000, image_height=1000) is None


def test_gold_action_rejects_target_center_outside_full_screenshot():
    row = {
        "operation": json.dumps({"op": "CLICK", "value": ""}),
        "pos_candidates": [candidate("offscreen", "100,2000,40,80", original=True)],
    }
    assert gold_action(row, image_width=1000, image_height=1000) is None
