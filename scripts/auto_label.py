#!/usr/bin/env python3
"""Create flat-12 and bank token labels for AC TokMem ablations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data_utils import (
    AC_ACTION_TYPES,
    BASE_TRAIN_JSONL,
    EXPERIMENTS_DIR,
    extract_action_json,
    read_jsonl,
)

DATA_ROOT = PROJECT_ROOT / "OS-Genesis-mobile-data"
FLAT12_JSONL = DATA_ROOT / "train_ac_flat12.jsonl"
BANK12_JSONL = DATA_ROOT / "train_ac_bank12.jsonl"

CONFIRM_WORDS = {
    "save",
    "ok",
    "done",
    "next",
    "allow",
    "submit",
    "send",
    "apply",
    "login",
    "continue",
    "yes",
    "confirm",
    "保存",
    "确认",
    "下一步",
    "允许",
    "发送",
}
NAV_WORDS = {
    "tab",
    "menu",
    "settings",
    "navigate",
    "navigation",
    "go to",
    "switch",
    "section",
    "category",
    "toolbar",
    "drawer",
    "打开",
    "进入",
    "切换",
    "导航",
    "菜单",
    "设置",
}
SEARCH_WORDS = {"search", "find", "look for", "lookup", "搜索", "查找", "寻找"}
INPUT_WORDS = {
    "edittext",
    "text field",
    "input",
    "search",
    "first name",
    "last name",
    "phone number",
    "email",
    "password",
    "username",
    "address",
    "comment",
    "message",
    "输入",
    "搜索",
}
SCROLL_EXPLORE_WORDS = {"scroll", "find", "look for", "search", "locate", "滚动", "找到", "查找"}
SCROLL_NAV_WORDS = {"next page", "previous page", "prev page", "turn page", "page down", "page up", "上一页", "下一页", "翻页", "切换"}


@dataclass(frozen=True)
class RouteLabel:
    family: str
    role: Optional[str]
    flat_token: str
    bank_tokens: Tuple[str, ...]
    uncertain: bool
    target_text: str
    reasons: Tuple[str, ...]


def extract_high_instruction(prompt: str) -> str:
    match = re.search(r"High-level instruction:\s*(.*?)\n\n", prompt or "", re.S)
    return (match.group(1).strip() if match else "").lower()


def extract_low_thought_from_prompt(prompt: str) -> str:
    match = re.search(r"Low-level thought:\s*(.*?)\n\nPlease generate", prompt or "", re.S)
    return match.group(1).strip() if match else ""


def extract_response_thought(response: str) -> str:
    match = re.search(r"Low-level thought:\s*(.*?)(?:\n\s*action:|$)", response or "", re.S)
    return match.group(1).strip() if match else ""


def extract_a11y_tree(prompt: str) -> Dict[str, str]:
    match = re.search(r"Accessibility tree:\s*(\{.*?\})\s*\n\n", prompt or "", re.S)
    if not match:
        return {}
    try:
        obj = json.loads(match.group(1))
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def parse_coord(value: Any) -> Optional[Tuple[float, float]]:
    match = re.search(r"\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)", str(value))
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def target_text_for_action(action: Dict[str, Any], tree: Dict[str, str]) -> str:
    try:
        x, y = float(action.get("x")), float(action.get("y"))
    except Exception:
        return ""
    best_text = ""
    best_dist = float("inf")
    for text, coord in tree.items():
        parsed = parse_coord(coord)
        if parsed is None:
            continue
        dist = ((parsed[0] - x) ** 2 + (parsed[1] - y) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_text = str(text)
    return best_text if best_dist <= 220 else ""


def has_any(text: str, words: Iterable[str]) -> bool:
    lower = (text or "").lower()
    return any(word in lower for word in words)


def has_keyword(text: str, words: Iterable[str]) -> bool:
    lower = (text or "").lower()
    for word in words:
        if re.search(r"[\u4e00-\u9fff]", word):
            if word in lower:
                return True
        elif re.search(r"^[a-z0-9_ -]+$", word):
            pattern = r"(?<![a-z0-9])" + re.escape(word.lower()) + r"(?![a-z0-9])"
            if re.search(pattern, lower):
                return True
        elif word.lower() in lower:
            return True
    return False


def is_input_target(text: str) -> bool:
    lower = (text or "").lower().strip()
    if has_keyword(lower, INPUT_WORDS):
        return True
    return lower in {"phone", "name", "title", "subject", "body", "to", "cc", "bcc"}


def flat_token(family: str, role: Optional[str]) -> str:
    if family == "click":
        suffix = role or "select"
        return f"<MEM_click_{suffix}>"
    if family == "type":
        suffix = "search" if role == "search" else "form"
        return f"<MEM_type_{suffix}>"
    if family == "scroll":
        suffix = "navigate" if role == "navigate" else "explore"
        return f"<MEM_scroll_{suffix}>"
    return f"<MEM_{family}>"


def bank_tokens(family: str, role: Optional[str]) -> Tuple[str, ...]:
    tokens = [f"<ACT_{family}>"]
    if role is not None:
        tokens.append(f"<ROLE_{role}>")
    return tuple(tokens)


def normalize_role_for_bank(family: str, role: Optional[str]) -> Optional[str]:
    if role is None:
        return None
    if family == "click" and role == "focus_input":
        return "enter"
    if family == "type" and role == "form":
        return "enter"
    return role


def route_label_for_record(
    record: Dict[str, Any],
    next_action_type: Optional[str] = None,
    next_same_instruction: bool = False,
    consecutive_scroll_count: int = 1,
) -> Optional[RouteLabel]:
    conversations = record.get("conversations") or []
    if len(conversations) < 2:
        return None
    prompt = conversations[0].get("value", "")
    response = conversations[1].get("value", "")
    action, _ = extract_action_json(response)
    if not action:
        return None
    family = str(action.get("action_type", ""))
    if family not in AC_ACTION_TYPES:
        return None

    tree = extract_a11y_tree(prompt)
    target_text = target_text_for_action(action, tree)
    thought = extract_response_thought(response) or extract_low_thought_from_prompt(prompt)
    high = extract_high_instruction(prompt)
    context = " ".join([prompt, response, thought, target_text])
    reasons: List[str] = []
    role: Optional[str] = None
    uncertain = False

    if family == "click":
        if has_keyword(target_text, CONFIRM_WORDS):
            role = "confirm"
            reasons.append("target_confirm_word")
        elif (next_action_type == "type" and next_same_instruction) or is_input_target(target_text):
            role = "focus_input"
            reasons.append("next_type_or_input_target")
        elif has_keyword(" ".join([thought, high, target_text]), NAV_WORDS):
            role = "navigate"
            reasons.append("navigation_keyword")
        else:
            role = "select"
            reasons.append("default_click_select")
    elif family == "type":
        if has_keyword(" ".join([thought, target_text]), SEARCH_WORDS) or has_keyword(target_text, {"search", "搜索"}):
            role = "search"
            reasons.append("search_keyword")
        else:
            role = "form"
            reasons.append("default_type_form")
    elif family == "scroll":
        if has_keyword(" ".join([thought, high, prompt]), SCROLL_NAV_WORDS):
            role = "navigate"
            reasons.append("page_navigation_keyword")
        else:
            role = "explore"
            if consecutive_scroll_count > 1:
                reasons.append("consecutive_scroll")
            elif has_keyword(" ".join([thought, high, prompt]), SCROLL_EXPLORE_WORDS):
                reasons.append("explore_keyword")
            else:
                reasons.append("default_scroll_explore")

    bank_role = normalize_role_for_bank(family, role)
    return RouteLabel(
        family=family,
        role=bank_role,
        flat_token=flat_token(family, role),
        bank_tokens=bank_tokens(family, bank_role),
        uncertain=uncertain,
        target_text=target_text,
        reasons=tuple(reasons),
    )


def record_action_type(record: Dict[str, Any]) -> Optional[str]:
    conversations = record.get("conversations") or []
    if len(conversations) < 2:
        return None
    action, _ = extract_action_json(conversations[1].get("value", ""))
    if action:
        return action.get("action_type")
    return None


def high_instruction_for_record(record: Dict[str, Any]) -> str:
    conversations = record.get("conversations") or []
    prompt = conversations[0].get("value", "") if conversations else ""
    return extract_high_instruction(prompt)


def same_or_unknown_instruction(a: str, b: str) -> bool:
    return not a or not b or a == b


def next_context(records: Sequence[Dict[str, Any]], index: int) -> Tuple[Optional[str], bool]:
    current_high = high_instruction_for_record(records[index])
    current_action = record_action_type(records[index])
    for offset in range(1, 7):
        j = index + offset
        if j >= len(records):
            break
        action_type = record_action_type(records[j])
        if action_type is None or action_type == current_action:
            continue
        return action_type, same_or_unknown_instruction(current_high, high_instruction_for_record(records[j]))
    return None, False


def consecutive_scroll_lengths(records: Sequence[Dict[str, Any]]) -> Dict[int, int]:
    lengths: Dict[int, int] = {}
    i = 0
    while i < len(records):
        if record_action_type(records[i]) != "scroll":
            i += 1
            continue
        j = i
        while j < len(records) and record_action_type(records[j]) == "scroll":
            j += 1
        length = j - i
        for k in range(i, j):
            lengths[k] = length
        i = j
    return lengths


def with_prefixed_response(record: Dict[str, Any], prefix: str, raw_uid: int, label: RouteLabel) -> Dict[str, Any]:
    out = json.loads(json.dumps(record, ensure_ascii=False))
    out["raw_uid"] = raw_uid
    out["tokmem_label"] = {
        "family": label.family,
        "role": label.role,
        "flat_token": label.flat_token,
        "bank_tokens": list(label.bank_tokens),
        "target_text": label.target_text,
        "reasons": list(label.reasons),
        "uncertain": label.uncertain,
    }
    out["conversations"][1]["value"] = prefix + out["conversations"][1]["value"]
    return out


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def label_records(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    scroll_lengths = consecutive_scroll_lengths(records)
    flat_records: List[Dict[str, Any]] = []
    bank_records: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "total_records": len(records),
        "kept_records": 0,
        "dropped_non_ac": 0,
        "family": Counter(),
        "flat_tokens": Counter(),
        "bank_act_tokens": Counter(),
        "bank_role_tokens": Counter(),
        "bank_pairs": Counter(),
        "uncertain_role": 0,
        "reasons": Counter(),
        "examples": defaultdict(list),
    }

    for index, record in enumerate(records):
        action_type, same_instruction = next_context(records, index)
        label = route_label_for_record(
            record,
            next_action_type=action_type,
            next_same_instruction=same_instruction,
            consecutive_scroll_count=scroll_lengths.get(index, 1),
        )
        if label is None:
            stats["dropped_non_ac"] += 1
            continue
        flat_records.append(with_prefixed_response(record, label.flat_token, index, label))
        bank_prefix = "".join(label.bank_tokens)
        bank_records.append(with_prefixed_response(record, bank_prefix, index, label))
        stats["kept_records"] += 1
        stats["family"][label.family] += 1
        stats["flat_tokens"][label.flat_token] += 1
        stats["bank_act_tokens"][label.bank_tokens[0]] += 1
        if len(label.bank_tokens) > 1:
            stats["bank_role_tokens"][label.bank_tokens[1]] += 1
        stats["bank_pairs"]["".join(label.bank_tokens)] += 1
        stats["uncertain_role"] += int(label.uncertain)
        for reason in label.reasons:
            stats["reasons"][reason] += 1
        if len(stats["examples"][label.flat_token]) < 3:
            stats["examples"][label.flat_token].append(
                {
                    "id": record.get("id"),
                    "image": record.get("image"),
                    "target_text": label.target_text,
                    "reasons": list(label.reasons),
                    "response": record["conversations"][1]["value"][:240],
                }
            )

    serializable = {}
    for key, value in stats.items():
        if isinstance(value, Counter):
            serializable[key] = dict(value.most_common())
        elif isinstance(value, defaultdict):
            serializable[key] = dict(value)
        else:
            serializable[key] = value
    return flat_records, bank_records, serializable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE_TRAIN_JSONL)
    parser.add_argument("--flat_output", type=Path, default=FLAT12_JSONL)
    parser.add_argument("--bank_output", type=Path, default=BANK12_JSONL)
    parser.add_argument("--stats_output", type=Path, default=EXPERIMENTS_DIR / "labeling/token_design_stats.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    records = list(read_jsonl(args.input))
    if args.limit is not None:
        records = records[: args.limit]
    flat_records, bank_records, stats = label_records(records)
    write_jsonl(args.flat_output, flat_records)
    write_jsonl(args.bank_output, bank_records)
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "input": str(args.input),
                "flat_output": str(args.flat_output),
                "bank_output": str(args.bank_output),
                "stats_output": str(args.stats_output),
                "kept_records": stats["kept_records"],
                "dropped_non_ac": stats["dropped_non_ac"],
                "family": stats["family"],
                "flat_tokens": stats["flat_tokens"],
                "bank_role_tokens": stats["bank_role_tokens"],
                "uncertain_role": stats["uncertain_role"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
