"""
Compact-format helpers for TokMem (original paper faithful port).

Assistant target format (no ELEMENT/ACTION/VALUE scaffolding):
    CLICK  : <MEM_{site}_click>{letter}
    TYPE   : <MEM_{site}_type>{letter} {value}
    SELECT : <MEM_{site}_select>{letter} {value}

Example assistant bodies (memory token added separately as prefix):
    '<MEM_amazon_click>F'
    '<MEM_google_type>C hello world'
    '<MEM_kayak_select>D economy class'

Rationale: in the original TokMem paper (atomic / Natural Instructions), the
assistant target is just `<task_token>{raw_response}<eos>` — no structured
scaffolding. This keeps the mem token's share of the CE loss around 20-30%
instead of ~4%, which is the expected regime for TokMem's routing to work.

This module defines the compact body builder, parser, and scorer. Prompt
construction still uses mcq_common.build_mcq_prompt() — the user-facing
prompt is identical to the MCQ protocol, only the assistant output format
differs. That keeps Base / LoRA / TokMem eval on the same prompt distribution.
"""

import re
from typing import List, Optional

from mcq_common import LETTERS, _build_op_str, _token_f1


# ---------------------------------------------------------------------------
# Assistant body builder (no memory token — that is prepended by the dataset)
# ---------------------------------------------------------------------------

def build_compact_assistant_body(sample: dict) -> str:
    """Construct the compact assistant body (excluding memory token prefix).

    Returns:
        CLICK  -> '<letter>'
        TYPE   -> '<letter> <value>'
        SELECT -> '<letter> <value>'

    The MCQTrainDataset will prepend sample["memory_token"] via its
    `assistant_prefix_fn`, so the full assistant text becomes e.g.
    '<MEM_amazon_type>F 08817'.
    """
    letter = sample["gt_letter"]
    op = (sample["gt_operation"] or "").upper()
    if op == "CLICK":
        return letter
    value = (sample.get("gt_value", "") or "").strip()
    return f"{letter} {value}".strip()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_OP_SUFFIX_RE = re.compile(r"<MEM_.+_(click|type|select)>$", re.IGNORECASE)


def _op_from_mem_token(mem_token: Optional[str]) -> Optional[str]:
    """Extract op type (CLICK / TYPE / SELECT) from a memory token name."""
    if not mem_token:
        return None
    m = _OP_SUFFIX_RE.match(mem_token)
    if not m:
        return None
    return m.group(1).upper()


def parse_compact_output(gen_ids: List[int], tokenizer, tokmem_model) -> dict:
    """Parse a compact-format generation.

    Rules:
      1. gen_ids[0] must decode to a memory token. Otherwise parse_failed.
      2. op_type is derived from the memory token name (e.g. `<MEM_amazon_type>` -> TYPE).
      3. The remaining ids are decoded as text. The first whitespace-separated
         token is the letter (A-T). Everything after is the value.
      4. Handles common model outputs like 'F', 'F 08817', 'F08817', 'F.' etc.

    Returns dict with: memory_token, letter, operation, value, parse_ok.
    """
    result = {
        "memory_token": None,
        "letter": None,
        "operation": None,
        "value": "",
        "parse_ok": False,
    }

    if not gen_ids:
        return result

    # Strip trailing EOS tokens so we don't mis-parse them
    if tokenizer.eos_token_id is not None:
        gen_ids = list(gen_ids)
        while gen_ids and gen_ids[-1] == tokenizer.eos_token_id:
            gen_ids.pop()
    if not gen_ids:
        return result

    # 1) First token must be a memory token
    first_id = gen_ids[0]
    mem_name = tokmem_model.get_memory_token_name(first_id)
    if mem_name is None:
        return result
    result["memory_token"] = mem_name

    # 2) op_type from memory token name
    op_type = _op_from_mem_token(mem_name)
    if op_type is None:
        return result
    result["operation"] = op_type

    # 3) Decode remaining ids as body text
    rest_text = tokenizer.decode(gen_ids[1:], skip_special_tokens=True).strip()

    # 4) Extract letter
    parts = rest_text.split(maxsplit=1)
    if not parts:
        return result

    first_tok = parts[0].strip(".,;:").upper()
    letter: Optional[str] = None
    value_extra = ""

    if first_tok in LETTERS:
        letter = first_tok
    elif len(first_tok) >= 1 and first_tok[0] in LETTERS:
        # Handle glued output like "F08817" -> letter=F, value_extra="08817"
        letter = first_tok[0]
        value_extra = first_tok[1:]

    if letter is None:
        return result
    result["letter"] = letter

    # 5) Value = value_extra (if any) + rest-of-text (if any)
    rest_after_first = parts[1] if len(parts) > 1 else ""
    value_bits = []
    if value_extra:
        value_bits.append(value_extra)
    if rest_after_first:
        value_bits.append(rest_after_first)
    result["value"] = " ".join(value_bits).strip()

    result["parse_ok"] = True
    return result


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------

def score_compact_sample(pred: dict, sample: dict) -> dict:
    """Compute Element Acc / Op F1 / Step SR / Routing for a compact sample.

    Same metric definitions as score_mcq_sample, with an added
    routing_correct field. Parse failures are counted as fully wrong.
    """
    routing_correct = (pred.get("memory_token") == sample["memory_token"])

    if not pred["parse_ok"]:
        return {
            "ele_correct": False,
            "op_f1": 0.0,
            "step_sr": False,
            "parse_failed": True,
            "routing_correct": routing_correct,
            "pred_bni": None,
        }

    bni_by_letter = {e["letter"]: e["bni"] for e in sample["letter_map"]}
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
        "routing_correct": routing_correct,
        "pred_bni": pred_bni,
    }
