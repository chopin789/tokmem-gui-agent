"""
backend_node_id direct-output evaluation helpers.

Variant of mcq_common: instead of letter-labeled multiple choice, the model
is asked to copy the backend_node_id of the target element from the HTML
snippet directly. Tests the model's ability to locate and extract numeric
IDs from a long HTML context.

Reuses prepare_mcq_samples (letter_map is ignored downstream) so the
candidate pool is identical to the MCQ variant — only the prompt, parser,
and element-matching differ.
"""

import re
from typing import List, Optional

from mcq_common import _build_op_str, _token_f1  # reuse Mind2Web token F1


def build_bni_prompt(task_desc: str, letter_map: List[dict]) -> str:
    """Construct user text that asks the model to output a backend_node_id.

    Reuses the letter_map's HTML snippets (letter field is ignored).
    """
    lines = [f"Task: {task_desc}", "", "HTML Candidates:"]
    for entry in letter_map:
        lines.append(entry["html"])
    lines.extend(
        [
            "",
            "Action Space:",
            "- CLICK: click the element",
            "- TYPE: type text into an input",
            "- SELECT: select an option from a dropdown",
            "",
            "Instructions:",
            "Find the element needed to complete the task and copy its",
            'backend_node_id attribute value (e.g. backend_node_id="19433" -> 19433).',
            "Then choose the action to perform on it.",
            "",
            "Answer EXACTLY in this format (no markdown, no extra text):",
            "ELEMENT: <backend_node_id digits only>",
            "ACTION: <CLICK | TYPE | SELECT>",
            "VALUE: <text if TYPE or SELECT, leave blank if CLICK>",
        ]
    )
    return "\n".join(lines)


# The element id can be pretty much any string (most are numeric but some
# HTML ids are alphanumeric). Mind2Web's backend_node_id is numeric in
# practice, but we accept any non-whitespace token to be safe.
_ELE_RE = re.compile(r"ELEMENT\s*[:：]\s*([^\s\n\r]+)")
_ACT_RE = re.compile(r"ACTION\s*[:：]\s*(CLICK|TYPE|SELECT)\b", re.IGNORECASE)
_VAL_RE = re.compile(r"VALUE\s*[:：]\s*([^\n\r]*)")


def parse_bni_output(text: str) -> dict:
    """Parse a raw generation into {element, operation, value, parse_ok}."""
    if not text:
        return {"element": None, "operation": None, "value": "", "parse_ok": False}

    m_ele = _ELE_RE.search(text)
    m_act = _ACT_RE.search(text)
    m_val = _VAL_RE.search(text)

    element = None
    if m_ele:
        element = m_ele.group(1).strip()
        # Strip matched surrounding quotes
        if len(element) >= 2 and element[0] == element[-1] and element[0] in ('"', "'"):
            element = element[1:-1].strip()

    operation = m_act.group(1).upper() if m_act else None

    value = ""
    if m_val:
        value = m_val.group(1).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1].strip()

    parse_ok = bool(element) and (operation is not None)
    return {
        "element": element,
        "operation": operation,
        "value": value,
        "parse_ok": parse_ok,
    }


def score_bni_sample(pred: dict, sample: dict) -> dict:
    """Score a single sample in the BNI protocol. Parse failures -> zeros."""
    if not pred["parse_ok"]:
        return {
            "ele_correct": False,
            "op_f1": 0.0,
            "step_sr": False,
            "parse_failed": True,
            "pred_bni": None,
        }

    pred_bni = pred["element"]
    gt_bni = sample["gt_bni"]
    ele_correct = (pred_bni == gt_bni)

    pred_op_str = _build_op_str(pred["operation"], pred["value"])
    gt_op_str = _build_op_str(sample["gt_operation"], sample["gt_value"])
    op_f1 = _token_f1(pred_op_str, gt_op_str)

    step_sr = ele_correct and (op_f1 >= 1.0 - 1e-9)

    return {
        "ele_correct": ele_correct,
        "op_f1": op_f1,
        "step_sr": step_sr,
        "parse_failed": False,
        "pred_bni": pred_bni,
    }
