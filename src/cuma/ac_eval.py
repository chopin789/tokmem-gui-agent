"""Minimal AndroidControl outcome adapter for preserved prediction JSONL files."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

ACTION_JSON_RE = re.compile(r"action:\s*(\{.*?\})\s*$", re.S | re.I)
ACTION_TYPE_RE = re.compile(r'"action_type"\s*:\s*"([^"]+)"')


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def extract_action_json(text: str) -> dict[str, Any] | None:
    text = text or ""
    match = ACTION_JSON_RE.search(text)
    raw = match.group(1) if match else None
    if raw is None:
        match = re.search(r"\{.*?\}", text, flags=re.S)
        raw = match.group(0) if match else ""
    for strict in (True, False):
        try:
            value = json.loads(raw, strict=strict)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    try:
        value = ast.literal_eval(raw)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    match = ACTION_TYPE_RE.search(raw)
    return {"action_type": match.group(1)} if match else None


def parse_gold_action(record: dict[str, Any]) -> dict[str, Any]:
    target = record["conversations"][1]["value"]
    return json.loads(target.split("actions:\n", 1)[1])


def type_matches(gold: dict[str, Any], predicted: dict[str, Any]) -> bool:
    gold_type = gold.get("action_type")
    predicted_type = predicted.get("action_type")
    return gold_type == predicted_type or (
        gold_type == "type" and predicted_type == "input_text"
    )


def _token_f1(predicted: str, gold: str) -> float:
    predicted_tokens = set((predicted or "").lower().split())
    gold_tokens = set((gold or "").lower().split())
    if not predicted_tokens or not gold_tokens:
        return 0.0
    overlap = len(predicted_tokens & gold_tokens)
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(gold_tokens)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def full_matches(prompt: str, gold: dict[str, Any], predicted: dict[str, Any]) -> bool:
    if not type_matches(gold, predicted):
        return False
    action_type = gold.get("action_type")
    if action_type in {"click", "long_press"}:
        try:
            distance = math.hypot(
                int(predicted["x"]) - int(gold["x"]),
                int(predicted["y"]) - int(gold["y"]),
            )
        except Exception:
            return False
        threshold = math.hypot(1080 * 0.14, 2400 * 0.14)
        return distance <= threshold
    if action_type == "type" and predicted.get("action_type") in {"type", "input_text"}:
        return predicted.get("text") == gold.get("text") or _token_f1(
            str(predicted.get("text", "")), str(gold.get("text", ""))
        ) > 0.5
    if action_type == "scroll":
        if "Scroll up" in prompt and predicted.get("direction") == "up":
            return True
        if "Scroll down" in prompt and predicted.get("direction") == "down":
            return True
    return predicted == gold


def sort_predictions(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(rows)
    indices = [row.get("metadata", {}).get("source_index") for row in rows]
    if all(index is not None for index in indices):
        if len(set(indices)) != len(indices):
            raise ValueError("duplicate prediction source_index")
        rows.sort(key=lambda row: int(row["metadata"]["source_index"]))
    return rows


def score_prediction(
    prediction: dict[str, Any],
    gold_record: dict[str, Any],
    *,
    normalized_log_margin: float = 0.0,
    normalized_cost: float = 0.0,
) -> tuple[list[float], dict[str, Any]]:
    gold = parse_gold_action(gold_record)
    predicted = extract_action_json(prediction.get("pred", ""))
    type_correct = bool(predicted and type_matches(gold, predicted))
    full_correct = bool(predicted and full_matches(prediction.get("prompt", ""), gold, predicted))
    grounding_correct = full_correct if gold.get("action_type") in {"click", "long_press"} else type_correct
    outcome = [
        float(full_correct),
        float(type_correct),
        float(grounding_correct),
        float(normalized_log_margin),
        -float(normalized_cost),
    ]
    details = {
        "gold_action": gold,
        "predicted_action": predicted,
        "parse_valid": predicted is not None,
    }
    return outcome, details

