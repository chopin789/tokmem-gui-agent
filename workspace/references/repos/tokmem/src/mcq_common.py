"""
Multiple-Choice QA (MCQ) evaluation helpers for Multimodal-Mind2Web.

Aligns the offline evaluation protocol with SeeAct (ICML 2024) /
MindAct (NeurIPS 2023): present top-K candidates with letter labels,
model outputs ELEMENT/ACTION/VALUE, scored with exact-match element
accuracy and Mind2Web token-level Op F1.

Only used for the MCQ-style Base baseline; does NOT touch
comparison_common.py or data_preprocessing.format_action_output().
"""

import json
import random
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from data_preprocessing import (
    _format_candidate,
    parse_operation,
    sanitize_chatml,
    validate_screenshot,
)


LETTERS = list("ABCDEFGHIJKLMNOPQRST")  # 20 letters for Top-K=20
K_CANDIDATES = 20


def _extract_bni(cand) -> str:
    """Pull backend_node_id out of a candidate dict (either top-level or in attributes)."""
    if isinstance(cand, str):
        cand = json.loads(cand)
    bni = cand.get("backend_node_id", "") or ""
    if not bni:
        attrs = cand.get("attributes", "{}")
        if isinstance(attrs, str):
            try:
                attrs = json.loads(attrs)
            except json.JSONDecodeError:
                attrs = {}
        bni = (attrs or {}).get("backend_node_id", "") or ""
    return str(bni).strip()


def prepare_mcq_sample(
    raw_sample: dict,
    k: int = K_CANDIDATES,
    rng: Optional[random.Random] = None,
) -> Optional[dict]:
    """Build one MCQ sample from a raw Multimodal-Mind2Web row.

    Returns None if the sample has no positive candidate or no
    backend_node_id on the positive candidate.
    """
    if rng is None:
        rng = random.Random(42)

    pos_list = raw_sample.get("pos_candidates") or []
    if len(pos_list) == 0:
        return None

    # Ground-truth element is the first positive candidate
    gt_cand_raw = pos_list[0]
    gt_cand = json.loads(gt_cand_raw) if isinstance(gt_cand_raw, str) else gt_cand_raw
    gt_bni = _extract_bni(gt_cand)
    if not gt_bni:
        return None

    # Collect positives (cap at k)
    pos_entries = []
    for c_raw in pos_list[:k]:
        c = json.loads(c_raw) if isinstance(c_raw, str) else c_raw
        bni = _extract_bni(c)
        if not bni:
            continue
        pos_entries.append({"bni": bni, "html": _format_candidate(c)})

    if not pos_entries:
        return None

    # Fill with negatives via stride sampling
    remaining = k - len(pos_entries)
    neg_entries = []
    neg_list = list(raw_sample.get("neg_candidates") or [])
    if remaining > 0 and neg_list:
        step = max(1, len(neg_list) // remaining)
        for c_raw in neg_list[::step][:remaining]:
            c = json.loads(c_raw) if isinstance(c_raw, str) else c_raw
            bni = _extract_bni(c)
            html = _format_candidate(c)
            neg_entries.append({"bni": bni, "html": html})

    combined = pos_entries + neg_entries
    # Pad with empty slots if we still don't have k (tiny neg pool); the
    # letter_map will just be shorter in that case.
    rng.shuffle(combined)
    combined = combined[:k]

    # Assign letters and find the GT letter
    letter_map = []
    gt_letter = None
    for i, entry in enumerate(combined):
        letter = LETTERS[i]
        letter_map.append({"letter": letter, "bni": entry["bni"], "html": entry["html"]})
        if gt_letter is None and entry["bni"] == gt_bni:
            gt_letter = letter

    if gt_letter is None:
        # Shouldn't happen since positives are inserted first, but guard anyway.
        return None

    op = parse_operation(raw_sample["operation"])
    op_type = op.get("op", "").upper()
    op_value = op.get("value", "") or ""

    return {
        "task_description": sanitize_chatml(raw_sample["confirmed_task"]),
        "letter_map": letter_map,
        "gt_letter": gt_letter,
        "gt_bni": gt_bni,
        "gt_operation": op_type,
        "gt_value": sanitize_chatml(op_value),
        "screenshot": raw_sample.get("screenshot"),
        "annotation_id": raw_sample["annotation_id"],
        "action_uid": raw_sample["action_uid"],
        "website": raw_sample["website"],
    }


def prepare_mcq_samples(
    raw_samples: List[dict],
    k: int = K_CANDIDATES,
    validate_screenshots: bool = True,
    seed: int = 42,
) -> List[dict]:
    """Prepare MCQ samples from a list of raw rows, dropping invalid ones."""
    rng = random.Random(seed)
    out = []
    skipped_screenshot = 0
    skipped_no_pos = 0
    for raw in raw_samples:
        if validate_screenshots and not validate_screenshot(raw.get("screenshot")):
            skipped_screenshot += 1
            continue
        mcq = prepare_mcq_sample(raw, k=k, rng=rng)
        if mcq is None:
            skipped_no_pos += 1
            continue
        out.append(mcq)
    print(
        f"Prepared {len(out)} MCQ samples "
        f"(skipped: {skipped_screenshot} bad screenshots, {skipped_no_pos} no valid positives)"
    )
    return out


def build_mcq_prompt(task_desc: str, letter_map: List[dict]) -> str:
    """Construct the user text portion of the MCQ prompt."""
    lines = [f"Task: {task_desc}", "", "HTML Candidates:"]
    for entry in letter_map:
        lines.append(f"{entry['letter']}. {entry['html']}")
    lines.extend(
        [
            "",
            "Action Space:",
            "- CLICK: click the element",
            "- TYPE: type text into an input",
            "- SELECT: select an option from a dropdown",
            "",
            "Instructions:",
            "Choose ONE element from the candidates above needed to complete the task,",
            "then choose the action to perform on it.",
            "",
            "Answer EXACTLY in this format (no markdown, no extra text):",
            "ELEMENT: <letter A-T>",
            "ACTION: <CLICK | TYPE | SELECT>",
            "VALUE: <text if TYPE or SELECT, leave blank if CLICK>",
        ]
    )
    return "\n".join(lines)


_ELE_RE = re.compile(r"ELEMENT\s*[:：]\s*([A-Ta-t])\b")
_ACT_RE = re.compile(r"ACTION\s*[:：]\s*(CLICK|TYPE|SELECT)\b", re.IGNORECASE)
_VAL_RE = re.compile(r"VALUE\s*[:：]\s*([^\n\r]*)")


def parse_mcq_output(text: str) -> dict:
    """Parse a raw model generation into {letter, operation, value, parse_ok}."""
    if not text:
        return {"letter": None, "operation": None, "value": "", "parse_ok": False}

    m_ele = _ELE_RE.search(text)
    m_act = _ACT_RE.search(text)
    m_val = _VAL_RE.search(text)

    letter = m_ele.group(1).upper() if m_ele else None
    operation = m_act.group(1).upper() if m_act else None
    value = ""
    if m_val:
        value = m_val.group(1).strip()
        # Strip matched surrounding quotes
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1].strip()

    parse_ok = (letter is not None) and (operation is not None)
    return {
        "letter": letter,
        "operation": operation,
        "value": value,
        "parse_ok": parse_ok,
    }


def _build_op_str(operation: Optional[str], value: Optional[str]) -> str:
    op = (operation or "").upper()
    val = (value or "").strip()
    if op == "CLICK":
        return "click"
    if op in ("TYPE", "SELECT"):
        return f"{op.lower()} {val}".strip()
    return ""


def _token_f1(pred_str: str, gt_str: str) -> float:
    pt = pred_str.lower().split()
    gt = gt_str.lower().split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p = n / len(pt)
    r = n / len(gt)
    return 2 * p * r / (p + r)


def score_mcq_sample(pred: dict, sample: dict) -> dict:
    """Score a single MCQ sample. Parse failures get full zeros."""
    if not pred["parse_ok"]:
        return {
            "ele_correct": False,
            "op_f1": 0.0,
            "step_sr": False,
            "parse_failed": True,
            "pred_bni": None,
        }

    letter_map = sample["letter_map"]
    bni_by_letter = {e["letter"]: e["bni"] for e in letter_map}
    pred_bni = bni_by_letter.get(pred["letter"], None)
    gt_bni = sample["gt_bni"]
    ele_correct = (pred_bni is not None) and (pred_bni == gt_bni)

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


def aggregate_micro(results: List[dict]) -> dict:
    n = len(results)
    if n == 0:
        return {"ele_acc": 0.0, "op_f1": 0.0, "step_sr": 0.0, "n": 0}
    return {
        "ele_acc": sum(1 for r in results if r["ele_correct"]) / n,
        "op_f1": sum(r["op_f1"] for r in results) / n,
        "step_sr": sum(1 for r in results if r["step_sr"]) / n,
        "n": n,
    }


def aggregate_macro(results: List[dict]) -> dict:
    """Macro-average: group by annotation_id, average per-task, then mean."""
    from collections import defaultdict

    per_task = defaultdict(list)
    for r in results:
        per_task[r["annotation_id"]].append(r)

    if not per_task:
        return {"ele_acc": 0.0, "op_f1": 0.0, "step_sr": 0.0, "n_tasks": 0}

    task_ele, task_op, task_sr = [], [], []
    for aid, steps in per_task.items():
        m = len(steps)
        task_ele.append(sum(1 for s in steps if s["ele_correct"]) / m)
        task_op.append(sum(s["op_f1"] for s in steps) / m)
        task_sr.append(sum(1 for s in steps if s["step_sr"]) / m)

    return {
        "ele_acc": sum(task_ele) / len(task_ele),
        "op_f1": sum(task_op) / len(task_op),
        "step_sr": sum(task_sr) / len(task_sr),
        "n_tasks": len(task_ele),
    }
