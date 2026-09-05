"""GUI-Odyssey action conversion and exact step scoring for VERA caches."""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any

from cuma.ac_eval import extract_action_json


ACTION_RE = re.compile(r"^\s*([^:]+?)(?:\s*:\s*(.*))?\s*$", re.S)
MEMORY_PREFIX_RE = re.compile(r"^(?:(?:<(?:MEM|ACT|ROLE)_[^>]+>))+\s*")


def decode_action(value: str) -> dict[str, Any]:
    match = ACTION_RE.match(value or "")
    if match is None:
        return {"action": "INVALID", "info": ""}
    action = match.group(1).strip()
    info: Any = (match.group(2) or "").strip()
    if action in {"CLICK", "LONG_PRESS"} and info:
        try:
            info = ast.literal_eval(info)
        except Exception:
            return {"action": "INVALID", "info": ""}
    return {"action": action, "info": info}


def _coordinate(value: Any, denominator: float) -> int:
    try:
        number = float(value)
    except Exception:
        return -100
    if not math.isfinite(number):
        return -100
    return int(round(number / denominator * 1000.0))


def normalized_xy(action: dict[str, Any]) -> tuple[int, int]:
    try:
        x, y = float(action.get("x", -100)), float(action.get("y", -100))
    except Exception:
        return -100, -100
    if 0 <= x <= 1000 and 0 <= y <= 1000:
        return int(round(x)), int(round(y))
    return _coordinate(x, 1080.0), _coordinate(y, 2400.0)


def number_from_action(text: str, key: str) -> float | None:
    match = re.search(rf"[\"']?{re.escape(key)}[\"']?\s*:\s*(-?\d+(?:\.\d+)?)", text)
    return float(match.group(1)) if match else None


def repair_action_from_text(
    text: str, action: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Mirror the parser repairs used by the preserved Odyssey baselines."""

    repaired: dict[str, Any] = dict(action or {})
    if "action_type" not in repaired:
        match = re.search(r'"action_type"\s*:\s*"([^"]+)"', text)
        if match:
            repaired["action_type"] = match.group(1)
    action_type = str(repaired.get("action_type", "")).casefold()
    if action_type in {"click", "tap", "long_press", "longpress"}:
        x = number_from_action(text, "x")
        y = number_from_action(text, "y")
        if y is None and x is not None:
            # Common malformed output: {"action_type":"click","x":499, 940}
            match = re.search(
                r"[\"']?x[\"']?\s*:\s*-?\d+(?:\.\d+)?\s*,\s*(-?\d+(?:\.\d+)?)",
                text,
            )
            if match:
                y = float(match.group(1))
        if x is not None:
            repaired["x"] = x
        if y is not None:
            repaired["y"] = y
    if action_type in {"type", "input", "input_text"} and "text" not in repaired:
        match = re.search(r'"text"\s*:\s*"([^"]*)"', text)
        if match:
            repaired["text"] = match.group(1)
    if action_type == "scroll" and "direction" not in repaired:
        match = re.search(r'"direction"\s*:\s*"([^"]*)"', text)
        if match:
            repaired["direction"] = match.group(1)
    return repaired if "action_type" in repaired else None


def convert_odyssey_prediction(raw: str) -> tuple[str, dict[str, Any] | None, str]:
    stripped = MEMORY_PREFIX_RE.sub("", raw or "").strip()
    parsed = extract_action_json(stripped)
    repaired = repair_action_from_text(stripped, parsed)
    parse_method = "parsed" if parsed is not None else "fail"
    if repaired is not None and repaired != parsed:
        parsed = repaired
        parse_method = "regex_repair"
    lower = stripped.casefold()
    if parsed is None:
        if "complete" in lower or "task is done" in lower:
            return "COMPLETE", None, parse_method
        if "impossible" in lower:
            return "IMPOSSIBLE", None, parse_method
        return "INVALID", None, parse_method
    action_type = str(parsed.get("action_type", "")).casefold()
    if action_type in {"click", "tap"}:
        x, y = normalized_xy(parsed)
        return f"CLICK: ({x}, {y})", parsed, parse_method
    if action_type in {"long_press", "longpress"}:
        x, y = normalized_xy(parsed)
        return f"LONG_PRESS: ({x}, {y})", parsed, parse_method
    if action_type in {"type", "input", "input_text"}:
        return f"TYPE: {parsed.get('text', '')}", parsed, parse_method
    if action_type == "scroll":
        direction = {
            "down": "UP",
            "up": "DOWN",
            "left": "RIGHT",
            "right": "LEFT",
        }.get(str(parsed.get("direction", "")).casefold(), "UP")
        return f"SCROLL: {direction}", parsed, parse_method
    if action_type in {"navigate_back", "back", "press_back"}:
        return "PRESS_BACK", parsed, parse_method
    if action_type in {"home", "press_home", "navigate_home"}:
        return "PRESS_HOME", parsed, parse_method
    if action_type in {
        "recent",
        "press_recent",
        "appselect",
        "press_appselect",
        "navigate_recent",
    }:
        return "PRESS_RECENT", parsed, parse_method
    if action_type in {"complete", "done", "stop", "finish", "finished"}:
        return "COMPLETE", parsed, parse_method
    if action_type in {"incomplete", "impossible"}:
        return "IMPOSSIBLE", parsed, parse_method
    if action_type == "open_app":
        return f"OPEN_APP: {parsed.get('app_name', '')}", parsed, parse_method
    if action_type == "wait":
        return "WAIT", parsed, parse_method
    return f"{action_type.upper() or 'INVALID'}", parsed, parse_method


def prediction_to_odyssey(raw: str) -> tuple[str, dict[str, Any] | None]:
    action, parsed, _ = convert_odyssey_prediction(raw)
    return action, parsed


def canonical_ac_action(parsed: dict[str, Any] | None, odyssey_action: str) -> dict[str, Any] | None:
    if parsed is None:
        parsed = {}
    decoded = decode_action(odyssey_action)
    action_type = decoded["action"]
    if action_type in {"CLICK", "LONG_PRESS"}:
        x, y = decoded["info"]
        return {
            "action_type": "click" if action_type == "CLICK" else "long_press",
            "x": float(x) * 1.08,
            "y": float(y) * 2.4,
        }
    if action_type == "TYPE":
        return {"action_type": "type", "text": str(decoded["info"])}
    if action_type == "SCROLL":
        raw_direction = str(parsed.get("direction", "down")).casefold()
        return {"action_type": "scroll", "direction": raw_direction}
    if action_type == "PRESS_BACK":
        return {"action_type": "navigate_back"}
    if action_type == "PRESS_HOME":
        return {"action_type": "press_home"}
    if action_type == "PRESS_RECENT":
        return {"action_type": "press_recent"}
    if action_type == "COMPLETE":
        return {"action_type": "complete"}
    if action_type == "IMPOSSIBLE":
        return {"action_type": "stop"}
    return None


def strict_text_match(gold: str, predicted: str, matcher_module: Any) -> bool:
    gold, predicted = str(gold).strip(), str(predicted).strip()
    if not predicted:
        return False
    if gold in predicted or predicted in gold:
        return True
    distance = matcher_module.levenshtein_distance(gold, predicted)
    length = max(len(gold), len(predicted))
    score = 0.0 if length == 0 else 1.0 - float(distance) / float(length)
    return score >= matcher_module.TEXT_ANLS_THRESHOLD


def score_odyssey_prediction(
    raw: str,
    gold_action: str,
    sam2_bbox: list,
    matcher_module: Any,
) -> tuple[list[float], dict[str, Any]]:
    predicted_action, parsed, parse_method = convert_odyssey_prediction(raw)
    return score_converted_odyssey_prediction(
        predicted_action,
        parsed,
        gold_action,
        sam2_bbox,
        matcher_module,
        parse_method=parse_method,
    )


def score_converted_odyssey_prediction(
    predicted_action: str,
    parsed: dict[str, Any] | None,
    gold_action: str,
    sam2_bbox: list,
    matcher_module: Any,
    *,
    parse_method: str = "parsed",
) -> tuple[list[float], dict[str, Any]]:
    gold = decode_action(gold_action)
    predicted = decode_action(predicted_action)
    try:
        match = matcher_module.action_matching(
            predicted["action"], predicted["info"], gold["action"], gold["info"], sam2_bbox
        )
    except Exception as exc:
        match = {"is_correct": "no", "info": f"invalid:{type(exc).__name__}"}
    if gold["action"] == "TYPE" and predicted["action"] == "TYPE":
        correct = strict_text_match(gold["info"], predicted["info"], matcher_module)
        match = {"is_correct": "yes" if correct else "no", "info": "type_correct" if correct else "type_fail"}
    info = str(match.get("info", ""))
    full_correct = match.get("is_correct") == "yes"
    type_correct = predicted["action"] == gold["action"]
    grounding_correct = full_correct if gold["action"] in {"CLICK", "LONG_PRESS"} else type_correct
    outcome = [float(full_correct), float(type_correct), float(grounding_correct), 0.0, 0.0]
    details = {
        "gold_action": gold_action,
        "predicted_odyssey_action": predicted_action,
        "predicted_action": canonical_ac_action(parsed, predicted_action),
        "parse_valid": parsed is not None,
        "parse_method": parse_method,
        "match_info": info,
    }
    return outcome, details
