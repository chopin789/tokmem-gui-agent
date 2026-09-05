import json

import pytest

from cuma.mind2web_eval import (
    action_token_f1,
    candidate_bbox,
    score_mind2web_prediction,
)


def candidate(node_id="7", bbox="100,200,80,40"):
    return json.dumps(
        {
            "backend_node_id": node_id,
            "attributes": json.dumps({"bounding_box_rect": bbox}),
        }
    )


def record(op="CLICK", value=""):
    return {
        "operation": json.dumps({"op": op, "value": value}),
        "pos_candidates": [candidate()],
        "neg_candidates": [candidate("8", "500,500,100,100")],
    }


def test_candidate_bbox_rejects_degenerate_values():
    assert candidate_bbox(candidate()) == (100.0, 200.0, 80.0, 40.0)
    assert candidate_bbox(candidate(bbox="1,2,0,4")) is None
    assert candidate_bbox("not-json") is None


def test_normalized_coordinate_click_scores_element_and_step():
    raw = 'action: {"action_type":"click","x":140,"y":220}'
    outcome, details = score_mind2web_prediction(
        raw, record(), image_width=1000, image_height=1000
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]
    assert details["operation_f1"] == 1.0


def test_backend_node_type_action_uses_official_action_f1():
    raw = (
        'action: {"action_type":"input_text","backend_node_id":"7",'
        '"text":"New York"}'
    )
    outcome, details = score_mind2web_prediction(
        raw, record("TYPE", "New York"), image_width=1000, image_height=1000
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]
    assert details["operation_f1"] == 1.0


def test_partial_value_keeps_type_and_element_but_not_step_success():
    raw = 'action: {"action_type":"type","backend_node_id":"7","text":"New"}'
    outcome, details = score_mind2web_prediction(
        raw, record("TYPE", "New York"), image_width=1000, image_height=1000
    )
    assert outcome[:3] == [0.0, 1.0, 1.0]
    assert details["operation_f1"] == pytest.approx(0.8)


def test_wrong_element_fails_step_even_with_exact_operation():
    raw = 'action: {"action_type":"select","element_id":"8","option":"Queen"}'
    outcome, details = score_mind2web_prediction(
        raw, record("SELECT", "Queen"), image_width=1000, image_height=1000
    )
    assert outcome[:3] == [0.0, 1.0, 0.0]
    assert details["operation_f1"] == 1.0


def test_action_token_f1_matches_official_set_metric():
    assert action_token_f1("CLICK", "", "CLICK", "") == 1.0
    assert action_token_f1("TYPE", "New", "TYPE", "New York") == pytest.approx(0.8)
    assert action_token_f1("TYPE", "new york", "TYPE", "New York") == 1.0


def test_prepared_nested_record_and_compact_bbox_are_supported():
    prepared = {
        "mind2web": {
            "operation": "CLICK",
            "operation_value": "",
            "pos_candidates": [{"backend_node_id": "7", "bbox": [100, 200, 80, 40]}],
        }
    }
    raw = 'action: {"action_type":"click","x":140,"y":220}'
    outcome, _ = score_mind2web_prediction(
        raw, prepared, image_width=1000, image_height=1000
    )
    assert outcome[:3] == [1.0, 1.0, 1.0]
