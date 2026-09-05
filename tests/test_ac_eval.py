from cuma.ac_eval import extract_action_json, full_matches, score_prediction


def gold_record(action: dict) -> dict:
    import json

    return {
        "conversations": [
            {"value": "prompt"},
            {"value": "actions:\n" + json.dumps(action)},
        ]
    }


def test_extract_and_score_click_within_official_threshold() -> None:
    prediction = {
        "prompt": "current state",
        "pred": 'action: {"action_type":"click","x":110,"y":220}',
    }
    outcome, details = score_prediction(
        prediction,
        gold_record({"action_type": "click", "x": 100, "y": 200}),
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]
    assert details["parse_valid"] is True


def test_type_match_can_fail_payload_success() -> None:
    prediction = {
        "prompt": "current state",
        "pred": 'action: {"action_type":"type","text":"wrong payload"}',
    }
    outcome, _ = score_prediction(
        prediction,
        gold_record({"action_type": "type", "text": "correct payload"}),
    )
    assert outcome[0] == 0.0
    assert outcome[1] == 1.0


def test_malformed_action_is_not_success() -> None:
    assert extract_action_json("click the button") is None
    outcome, _ = score_prediction(
        {"prompt": "", "pred": "click the button"},
        gold_record({"action_type": "wait"}),
    )
    assert outcome[:3] == [0.0, 0.0, 0.0]

