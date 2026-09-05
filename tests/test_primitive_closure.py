import numpy as np

from scripts.pilot_vera_primitive_closure_oof import (
    NONE,
    PRIMITIVE_ACTIONS,
    apply_closure,
    mobile_primitive_label,
    primitive_label,
    primitive_proposals,
)


def test_primitive_label_keeps_only_closed_actions():
    assert primitive_label("PRESS_HOME") == "PRESS_HOME"
    assert primitive_label("SCROLL: UP") == "SCROLL: UP"
    assert primitive_label("CLICK: (1, 2)") == NONE


def test_primitive_gate_replaces_only_above_margin():
    probabilities = np.zeros((2, 1 + len(PRIMITIVE_ACTIONS)))
    probabilities[:, 0] = [0.1, 0.8]
    probabilities[:, 1] = [0.9, 0.2]
    proposed, values = primitive_proposals(probabilities)
    assert proposed.tolist() == ["PRESS_HOME", "PRESS_HOME"]
    realized, selected = apply_closure(
        np.asarray([0, 1]),
        np.asarray(["PRESS_HOME", NONE], dtype=object),
        proposed,
        values,
        margin=0.0,
    )
    assert selected.tolist() == [True, False]
    assert realized.tolist() == [1, 1]


def test_mobile_primitive_label_maps_parameter_free_actions():
    assert mobile_primitive_label({"action_type": "wait"}) == "WAIT"
    assert mobile_primitive_label(
        {"action_type": "scroll", "direction": "left"}
    ) == "SCROLL: LEFT"
    assert mobile_primitive_label({"action_type": "click"}) == NONE
