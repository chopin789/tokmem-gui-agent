"""Teacher-forced MobiBench action parsing and bbox-aware scoring."""

from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from typing import Any

from .ac_eval import extract_action_json


TYPE_ALIASES = {
    "tap": "click",
    "left_click": "click",
    "input": "type",
    "input_text": "type",
    "type_text": "type",
    "swipe": "scroll",
    "done": "complete",
    "finish": "complete",
    "stop": "complete",
    "task_completed": "complete",
}


def canonical_type(value: Any) -> str:
    name = str(value or "").strip().casefold().replace(" ", "_")
    return TYPE_ALIASES.get(name, name)


def _number_from_text(text: str, key: str) -> float | None:
    match = re.search(
        rf"[\"']?{re.escape(key)}[\"']?\s*:\s*(-?\d+(?:\.\d+)?)",
        text,
    )
    return float(match.group(1)) if match else None


def parse_prediction(text: str) -> dict[str, Any] | None:
    """Parse JSON and repair the common ``x: 123, 456`` coordinate form."""

    parsed = extract_action_json(text)
    if parsed is None:
        return None
    parsed = dict(parsed)
    parsed["action_type"] = canonical_type(parsed.get("action_type"))
    if parsed["action_type"] in {"click", "long_press"}:
        x = parsed.get("x")
        y = parsed.get("y")
        if not isinstance(x, (int, float)):
            x = _number_from_text(text, "x")
        if not isinstance(y, (int, float)):
            y = _number_from_text(text, "y")
        if y is None:
            malformed = re.search(
                r"[\"']?x[\"']?\s*:\s*-?\d+(?:\.\d+)?\s*,\s*(-?\d+(?:\.\d+)?)",
                text,
            )
            y = float(malformed.group(1)) if malformed else None
        if x is not None:
            parsed["x"] = float(x)
        if y is not None:
            parsed["y"] = float(y)
    return parsed


def _text_matches(predicted: Any, gold: Any) -> bool:
    pred = "".join(str(predicted or "").casefold().split())
    target = "".join(str(gold or "").casefold().split())
    if not pred or not target:
        return False
    return pred == target or SequenceMatcher(None, pred, target).ratio() >= 0.75


def _click_matches(predicted: dict[str, Any], gold: dict[str, Any]) -> bool:
    try:
        x = float(predicted["x"])
        y = float(predicted["y"])
        gold_x = float(gold["x"])
        gold_y = float(gold["y"])
    except (KeyError, TypeError, ValueError):
        return False
    bounds = gold.get("bounds")
    if isinstance(bounds, list) and len(bounds) >= 4:
        try:
            x1, y1, x2, y2 = map(float, bounds[:4])
        except (TypeError, ValueError):
            return False
        return x1 <= x <= x2 and y1 <= y <= y2
    return math.hypot(x - gold_x, y - gold_y) <= math.hypot(140.0, 140.0)


def full_matches(gold: dict[str, Any], predicted: dict[str, Any]) -> bool:
    gold_type = canonical_type(gold.get("action_type"))
    if canonical_type(predicted.get("action_type")) != gold_type:
        return False
    if gold_type in {"click", "long_press"}:
        return _click_matches(predicted, gold)
    if gold_type == "type":
        return _text_matches(predicted.get("text"), gold.get("text"))
    if gold_type == "scroll":
        return str(predicted.get("direction", "")).casefold() == str(
            gold.get("direction", "")
        ).casefold()
    return gold_type in {"complete", "wait", "navigate_back"} or predicted == gold


def score_prediction(
    prediction: dict[str, Any], record: dict[str, Any]
) -> tuple[list[float], dict[str, Any]]:
    target = record.get("mobibench", {})
    gold = target.get("gold_action")
    if not isinstance(gold, dict):
        raise ValueError("MobiBench record lacks a canonical gold_action")
    raw = str(prediction.get("pred", prediction.get("raw_pred", "")))
    predicted = parse_prediction(raw)
    type_correct = bool(
        predicted
        and canonical_type(predicted.get("action_type"))
        == canonical_type(gold.get("action_type"))
    )
    full_correct = bool(predicted and full_matches(gold, predicted))
    gold_type = canonical_type(gold.get("action_type"))
    grounding_correct = full_correct if gold_type in {"click", "long_press"} else type_correct
    return (
        [
            float(full_correct),
            float(type_correct),
            float(grounding_correct),
            0.0,
            0.0,
        ],
        {
            "gold_action": gold,
            "predicted_action": predicted,
            "parse_valid": predicted is not None,
            "scorer": "mobibench-normalized-bbox-v1",
        },
    )


def canonical_json(action: dict[str, Any]) -> str:
    return "action: " + json.dumps(action, ensure_ascii=False, sort_keys=True)
