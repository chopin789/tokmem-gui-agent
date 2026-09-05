from cuma.mobibench_eval import parse_prediction, score_prediction


def record(gold):
    return {"mobibench": {"gold_action": gold}}


def test_bbox_click_and_malformed_coordinate_repair():
    prediction = {"pred": 'action: {"action_type":"click","x":500, 420}'}
    parsed = parse_prediction(prediction["pred"])
    assert parsed == {"action_type": "click", "x": 500.0, "y": 420.0}
    outcome, _ = score_prediction(
        prediction,
        record(
            {
                "action_type": "click",
                "x": 500.0,
                "y": 400.0,
                "bounds": [450.0, 350.0, 550.0, 450.0],
            }
        ),
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]


def test_completion_alias_is_accepted():
    outcome, details = score_prediction(
        {"pred": 'action: {"action_type":"finish"}'},
        record({"action_type": "complete"}),
    )
    assert outcome[0] == 1.0
    assert details["predicted_action"]["action_type"] == "complete"


def test_chinese_text_near_match_and_wrong_direction():
    text_outcome, _ = score_prediction(
        {"pred": 'action: {"action_type":"input_text","text":"上海外滩附近低价酒店"}'},
        record({"action_type": "type", "text": "上海外滩附近低价酒店推荐"}),
    )
    scroll_outcome, _ = score_prediction(
        {"pred": 'action: {"action_type":"scroll","direction":"up"}'},
        record({"action_type": "scroll", "direction": "down"}),
    )
    assert text_outcome[0] == 1.0
    assert scroll_outcome[:2] == [0.0, 1.0]
