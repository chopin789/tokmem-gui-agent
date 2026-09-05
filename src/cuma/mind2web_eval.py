"""Offline Multimodal-Mind2Web action parsing and step scoring.

The official Mind2Web protocol separates element accuracy from operation F1.
For coordinate-generating GUI policies, an element is correct when the
predicted normalized point falls inside any positive candidate box.  A
backend-node prediction is also accepted directly, which keeps the adapter
compatible with the original candidate-selection protocol.
"""

from __future__ import annotations

import json
import math
import string
from typing import Any

from cuma.ac_eval import extract_action_json


WEB_ACTION_ALIASES = {
    "click": "CLICK",
    "tap": "CLICK",
    "type": "TYPE",
    "input": "TYPE",
    "input_text": "TYPE",
    "select": "SELECT",
    "select_option": "SELECT",
}


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def parse_operation(record: dict[str, Any]) -> tuple[str, str]:
    """Return the canonical ``(operation, value)`` pair from a dataset row."""

    source = record.get("mind2web") if isinstance(record.get("mind2web"), dict) else record
    raw_operation = source.get("operation")
    if isinstance(raw_operation, str) and raw_operation.upper() in {
        "CLICK",
        "TYPE",
        "SELECT",
    }:
        return raw_operation.upper(), str(source.get("operation_value") or "")
    operation = _json_object(raw_operation)
    op = str(operation.get("op") or operation.get("original_op") or "").upper()
    if op in {"HOVER", "ENTER"}:
        op = "CLICK"
    return op, str(operation.get("value") or "")


def parse_candidate(value: Any) -> dict[str, Any]:
    return _json_object(value)


def candidate_bbox(value: Any) -> tuple[float, float, float, float] | None:
    """Parse a positive/negative candidate's ``x,y,width,height`` rectangle."""

    candidate = parse_candidate(value)
    compact = candidate.get("bbox")
    if isinstance(compact, (list, tuple)) and len(compact) == 4:
        try:
            x, y, width, height = map(float, compact)
        except (TypeError, ValueError):
            return None
        if all(math.isfinite(item) for item in (x, y, width, height)) and width > 0 and height > 0:
            return x, y, width, height
        return None
    attributes = _json_object(candidate.get("attributes"))
    raw = attributes.get("bounding_box_rect")
    if isinstance(raw, str):
        pieces = [piece.strip() for piece in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        pieces = list(raw)
    else:
        return None
    if len(pieces) != 4:
        return None
    try:
        x, y, width, height = map(float, pieces)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in (x, y, width, height)):
        return None
    if width <= 0 or height <= 0:
        return None
    return x, y, width, height


def positive_node_ids(record: dict[str, Any]) -> set[str]:
    source = record.get("mind2web") if isinstance(record.get("mind2web"), dict) else record
    return {
        str(candidate.get("backend_node_id"))
        for value in source.get("pos_candidates") or []
        if (candidate := parse_candidate(value)).get("backend_node_id") is not None
    }


def parse_web_action(text: str) -> dict[str, Any] | None:
    parsed = extract_action_json(text)
    if not isinstance(parsed, dict):
        return None
    raw_type = str(parsed.get("action_type") or parsed.get("op") or "").casefold()
    operation = WEB_ACTION_ALIASES.get(raw_type)
    if operation is None:
        return None
    result = dict(parsed)
    result["operation"] = operation
    result["value"] = str(
        parsed.get("value")
        if parsed.get("value") is not None
        else parsed.get("text")
        if parsed.get("text") is not None
        else parsed.get("option")
        if parsed.get("option") is not None
        else ""
    )
    return result


def action_token_f1(
    predicted_operation: str,
    predicted_value: str,
    gold_operation: str,
    gold_value: str,
) -> float:
    """Reproduce the official whitespace-token set F1 for the action string."""

    predicted = set(
        f"{predicted_operation} {predicted_value}".casefold().strip().split()
    )
    gold = set(f"{gold_operation} {gold_value}".casefold().strip().split())
    predicted = {token for token in predicted if token not in string.punctuation}
    gold = {token for token in gold if token not in string.punctuation}
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0
    overlap = len(predicted & gold)
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(gold)
    return 2.0 * precision * recall / (precision + recall)


def element_matches(
    record: dict[str, Any],
    predicted: dict[str, Any],
    *,
    image_width: float,
    image_height: float,
    coordinate_scale: float = 1000.0,
) -> bool:
    """Match a node ID or normalized coordinate to any positive element."""

    node_id = predicted.get("backend_node_id") or predicted.get("element_id")
    if node_id is not None and str(node_id) in positive_node_ids(record):
        return True
    try:
        x = float(predicted["x"]) / coordinate_scale * float(image_width)
        y = float(predicted["y"]) / coordinate_scale * float(image_height)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return False
    try:
        raw_x = float(predicted["x"])
        raw_y = float(predicted["y"])
    except (KeyError, TypeError, ValueError):
        return False
    if not (0.0 <= raw_x <= coordinate_scale and 0.0 <= raw_y <= coordinate_scale):
        return False
    if not math.isfinite(x) or not math.isfinite(y):
        return False
    source = record.get("mind2web") if isinstance(record.get("mind2web"), dict) else record
    for value in source.get("pos_candidates") or []:
        bbox = candidate_bbox(value)
        if bbox is None:
            continue
        left, top, width, height = bbox
        if left <= x <= left + width and top <= y <= top + height:
            return True
    return False


def score_mind2web_prediction(
    raw: str,
    gold_record: dict[str, Any],
    *,
    image_width: float,
    image_height: float,
    coordinate_scale: float = 1000.0,
) -> tuple[list[float], dict[str, Any]]:
    """Return VERA's outcome vector plus official Mind2Web diagnostics."""

    predicted = parse_web_action(raw)
    gold_operation, gold_value = parse_operation(gold_record)
    predicted_operation = str((predicted or {}).get("operation", ""))
    predicted_value = str((predicted or {}).get("value", ""))
    operation_f1 = action_token_f1(
        predicted_operation, predicted_value, gold_operation, gold_value
    )
    type_correct = bool(predicted and predicted_operation == gold_operation)
    element_correct = bool(
        predicted
        and element_matches(
            gold_record,
            predicted,
            image_width=image_width,
            image_height=image_height,
            coordinate_scale=coordinate_scale,
        )
    )
    step_success = bool(element_correct and operation_f1 == 1.0)
    outcome = [
        float(step_success),
        float(type_correct),
        float(element_correct),
        0.0,
        0.0,
    ]
    details = {
        "gold_operation": gold_operation,
        "gold_value": gold_value,
        "predicted_action": predicted,
        "parse_valid": predicted is not None,
        "element_correct": element_correct,
        "operation_f1": operation_f1,
        "step_success": step_success,
        "coordinate_scale": coordinate_scale,
    }
    return outcome, details


def candidate_geometry_nodes(record: dict[str, Any]) -> list[tuple[str, float, float]]:
    """Expose candidate centers in original screenshot coordinates."""

    nodes = []
    source = record.get("mind2web") if isinstance(record.get("mind2web"), dict) else record
    for value in (source.get("ui_candidates") or source.get("pos_candidates") or []):
        candidate = parse_candidate(value)
        bbox = candidate_bbox(candidate)
        if bbox is None:
            continue
        x, y, width, height = bbox
        nodes.append(
            (
                str(candidate.get("backend_node_id") or ""),
                x + width / 2.0,
                y + height / 2.0,
            )
        )
    return nodes
