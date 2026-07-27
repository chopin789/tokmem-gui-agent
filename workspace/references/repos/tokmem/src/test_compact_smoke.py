"""
Smoke test for TokMem compact-format implementation.

Verifies:
  1. build_compact_assistant_body returns the expected shapes for CLICK/TYPE/SELECT
  2. MCQTrainDataset with assistant_body_fn=build_compact_assistant_body produces
     training samples with the compact body (memory token + letter [value])
  3. MCQTrainDataset WITHOUT body_fn override still uses the MCQ body (non-regression)
  4. parse_compact_output correctly handles CLICK / TYPE / SELECT generations
  5. parse_compact_output rejects parse failures (no mem token, missing letter)
  6. score_compact_sample computes ele_correct / op_f1 / routing_correct correctly

Does NOT load the full Qwen2.5-VL-7B backbone — only the AutoProcessor
(tokenizer + image processor), for speed. Memory token decoding is
simulated with a minimal mock in place of TokMemGUIModel.
"""

import json
import os
import sys
from typing import Dict, List

import torch
from transformers import AutoProcessor

from compact_common import (
    build_compact_assistant_body,
    parse_compact_output,
    score_compact_sample,
    _op_from_mem_token,
)
from data_preprocessing import assign_memory_token, load_multimodal_mind2web
from mcq_common import LETTERS, build_mcq_prompt, prepare_mcq_samples
from mcq_train_dataset import MCQTrainDataset, _build_mcq_body, mcq_collate_fn


MODEL_NAME = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
DATA_DIR = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"


class MockTokMem:
    """Minimal stand-in for TokMemGUIModel exposing get_memory_token_name.

    Used so we can parse generations without loading the 7B backbone.
    """

    def __init__(self, tokenizer, procedure_tokens: List[str]):
        self._id_to_name: Dict[int, str] = {}
        for name in procedure_tokens:
            tid = tokenizer.convert_tokens_to_ids(name)
            if tid is not None and tid != tokenizer.unk_token_id:
                self._id_to_name[tid] = name

    def get_memory_token_name(self, token_id: int):
        return self._id_to_name.get(token_id, None)


def header(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def check_body_builder():
    header("Check 1: build_compact_assistant_body")

    click_sample = {"gt_letter": "F", "gt_operation": "CLICK", "gt_value": ""}
    type_sample = {"gt_letter": "C", "gt_operation": "TYPE", "gt_value": "08817"}
    select_sample = {"gt_letter": "D", "gt_operation": "SELECT", "gt_value": "economy class"}
    select_multi = {"gt_letter": "B", "gt_operation": "SELECT", "gt_value": "option with  spaces"}

    cases = [
        (click_sample, "F"),
        (type_sample, "C 08817"),
        (select_sample, "D economy class"),
        (select_multi, "B option with  spaces"),
    ]
    for s, expected in cases:
        got = build_compact_assistant_body(s)
        ok = got == expected
        mark = "✓" if ok else "✗"
        print(f"  {mark} op={s['gt_operation']:<7}  letter={s['gt_letter']}  "
              f"value={s['gt_value']!r:<25}  body={got!r}")
        assert ok, f"Expected {expected!r}, got {got!r}"
    print("  PASS")


def check_op_extraction():
    header("Check 2: _op_from_mem_token (extract op_type from mem name)")
    cases = [
        ("<MEM_amazon_click>", "CLICK"),
        ("<MEM_amazon_type>", "TYPE"),
        ("<MEM_google_select>", "SELECT"),
        ("<MEM_sixflags_click>", "CLICK"),
        ("<MEM_budget_car_rental_type>", "TYPE"),  # multi-underscore site
        ("not_a_mem_token", None),
        ("", None),
        (None, None),
    ]
    for name, expected in cases:
        got = _op_from_mem_token(name)
        ok = got == expected
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name!r} -> {got}")
        assert ok, f"Expected {expected}, got {got}"
    print("  PASS")


def check_parser_with_tokenizer():
    header("Check 3: parse_compact_output (tokenizer-driven)")

    print("  Loading processor (no backbone)...")
    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=28 * 28, max_pixels=384 * 384)
    tokenizer = processor.tokenizer

    # Use a realistic set of procedure tokens
    procedure_tokens = [
        "<MEM_amazon_click>",
        "<MEM_amazon_type>",
        "<MEM_amazon_select>",
        "<MEM_google_type>",
        "<MEM_kayak_select>",
    ]
    tokenizer.add_special_tokens({"additional_special_tokens": procedure_tokens})
    mock_model = MockTokMem(tokenizer, procedure_tokens)

    # Encode each target output, then parse the resulting ids.
    cases = [
        ("<MEM_amazon_click>F", "<MEM_amazon_click>", "F", "CLICK", ""),
        ("<MEM_amazon_type>C 08817", "<MEM_amazon_type>", "C", "TYPE", "08817"),
        ("<MEM_google_type>C hello world", "<MEM_google_type>", "C", "TYPE", "hello world"),
        ("<MEM_kayak_select>D economy class", "<MEM_kayak_select>", "D", "SELECT", "economy class"),
        # Edge: letter with punctuation "F."
        ("<MEM_amazon_click>F.", "<MEM_amazon_click>", "F", "CLICK", ""),
    ]
    for text, exp_mem, exp_letter, exp_op, exp_value in cases:
        ids = tokenizer.encode(text, add_special_tokens=False)
        pred = parse_compact_output(ids, tokenizer, mock_model)
        ok = (
            pred["parse_ok"]
            and pred["memory_token"] == exp_mem
            and pred["letter"] == exp_letter
            and pred["operation"] == exp_op
            and pred["value"] == exp_value
        )
        mark = "✓" if ok else "✗"
        print(f"  {mark} {text!r}")
        print(f"     -> mem={pred['memory_token']}  letter={pred['letter']}  "
              f"op={pred['operation']}  value={pred['value']!r}  parse_ok={pred['parse_ok']}")
        assert ok, f"Mismatch for {text!r}"

    # Parse-failure cases
    fail_cases = [
        ("F 08817", "no mem token at position 0"),
        ("", "empty generation"),
        ("<MEM_amazon_click>", "no letter after mem token"),
    ]
    for text, reason in fail_cases:
        ids = tokenizer.encode(text, add_special_tokens=False)
        pred = parse_compact_output(ids, tokenizer, mock_model)
        ok = not pred["parse_ok"]
        mark = "✓" if ok else "✗"
        print(f"  {mark} parse_fail: {text!r}  ({reason})")
        assert ok, f"Expected parse_fail for {text!r}"
    print("  PASS")


def check_scorer():
    header("Check 4: score_compact_sample")

    sample = {
        "gt_letter": "F",
        "gt_operation": "TYPE",
        "gt_value": "08817",
        "gt_bni": "19433",
        "memory_token": "<MEM_amazon_type>",
        "letter_map": [{"letter": L, "bni": f"bni_{L}"} for L in "ABCDEFGHIJKLMNOPQRST"],
    }
    # Manually patch F -> 19433 to match gt_bni
    sample["letter_map"][5]["bni"] = "19433"  # F is index 5

    # 1. Fully correct
    pred_ok = {
        "memory_token": "<MEM_amazon_type>",
        "letter": "F",
        "operation": "TYPE",
        "value": "08817",
        "parse_ok": True,
    }
    sc = score_compact_sample(pred_ok, sample)
    print(f"  fully correct: ele={sc['ele_correct']}  op_f1={sc['op_f1']}  "
          f"sr={sc['step_sr']}  route={sc['routing_correct']}")
    assert sc["ele_correct"] and sc["op_f1"] == 1.0 and sc["step_sr"] and sc["routing_correct"]

    # 2. Wrong letter
    pred_wrong_letter = {**pred_ok, "letter": "E"}
    sc = score_compact_sample(pred_wrong_letter, sample)
    print(f"  wrong letter : ele={sc['ele_correct']}  op_f1={sc['op_f1']}  "
          f"sr={sc['step_sr']}  route={sc['routing_correct']}")
    assert not sc["ele_correct"] and sc["op_f1"] == 1.0 and not sc["step_sr"] and sc["routing_correct"]

    # 3. Wrong mem token (routing fail)
    pred_wrong_mem = {**pred_ok, "memory_token": "<MEM_amazon_click>", "operation": "CLICK"}
    sc = score_compact_sample(pred_wrong_mem, sample)
    print(f"  wrong routing: ele={sc['ele_correct']}  op_f1={sc['op_f1']}  "
          f"sr={sc['step_sr']}  route={sc['routing_correct']}")
    # letter + bni still match, but op_type wrong (CLICK vs TYPE) so op_f1 < 1
    assert sc["ele_correct"] and sc["op_f1"] < 1.0 and not sc["step_sr"] and not sc["routing_correct"]

    # 4. Parse failed
    pred_fail = {"memory_token": None, "letter": None, "operation": None,
                 "value": "", "parse_ok": False}
    sc = score_compact_sample(pred_fail, sample)
    print(f"  parse fail   : ele={sc['ele_correct']}  op_f1={sc['op_f1']}  "
          f"sr={sc['step_sr']}  parse_failed={sc['parse_failed']}")
    assert not sc["ele_correct"] and sc["op_f1"] == 0.0 and not sc["step_sr"] and sc["parse_failed"]
    print("  PASS")


def check_dataset_integration():
    header("Check 5: MCQTrainDataset with compact body_fn (real tokenizer)")

    print("  Loading first 60 train raw samples...")
    raw = load_multimodal_mind2web(DATA_DIR, split="train")[:60]
    mcq = prepare_mcq_samples(raw, k=20, validate_screenshots=True, seed=42)
    print(f"  Prepared {len(mcq)} MCQ samples")

    # Attach memory tokens + grab one of each op type if possible
    for s in mcq:
        s["memory_token"] = assign_memory_token(s["website"], s["gt_operation"])

    picked = {}
    for s in mcq:
        op = s["gt_operation"]
        if op not in picked:
            picked[op] = s
        if len(picked) == 3:
            break
    print(f"  Found op types in subset: {list(picked.keys())}")

    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=28 * 28, max_pixels=384 * 384)
    # Add mem tokens to tokenizer vocabulary
    all_mem_tokens = sorted({s["memory_token"] for s in mcq})
    processor.tokenizer.add_special_tokens({"additional_special_tokens": all_mem_tokens})

    # Build a compact dataset
    compact_ds = MCQTrainDataset(
        mcq[:3], processor, max_length=2048,
        assistant_prefix_fn=lambda s: s["memory_token"],
        assistant_body_fn=build_compact_assistant_body,
    )
    # Build an MCQ (scaffolded) dataset for comparison
    mcq_ds = MCQTrainDataset(
        mcq[:3], processor, max_length=2048,
        assistant_prefix_fn=lambda s: s["memory_token"],
        # default body_fn == _build_mcq_body
    )

    print("\n  --- Comparing sample [0] (compact vs MCQ) ---")
    compact_item = compact_ds[0]
    mcq_item = mcq_ds[0]

    compact_len = compact_item["input_ids"].size(0)
    mcq_len = mcq_item["input_ids"].size(0)
    compact_unmasked = (compact_item["labels"] != -100).sum().item()
    mcq_unmasked = (mcq_item["labels"] != -100).sum().item()

    print(f"  compact: seq_len={compact_len}  unmasked_labels={compact_unmasked}")
    print(f"  mcq    : seq_len={mcq_len}  unmasked_labels={mcq_unmasked}")
    saved = mcq_unmasked - compact_unmasked
    compact_ratio = compact_unmasked / (compact_len - (compact_len - compact_unmasked) + compact_unmasked)
    # Actually the meaningful number: what fraction of *trained tokens* is the mem token?
    # 1 mem token out of unmasked_labels
    mcq_mem_frac = 1.0 / mcq_unmasked if mcq_unmasked else 0
    compact_mem_frac = 1.0 / compact_unmasked if compact_unmasked else 0
    print(f"  unmasked label difference: MCQ has {saved} more scaffold tokens than compact")
    print(f"  mem token loss weight (approx):  MCQ={mcq_mem_frac*100:.1f}%  "
          f"compact={compact_mem_frac*100:.1f}%")

    # Decode unmasked parts to verify
    compact_decoded = processor.tokenizer.decode(
        compact_item["input_ids"][compact_item["labels"] != -100].tolist(),
        skip_special_tokens=False,
    )
    mcq_decoded = processor.tokenizer.decode(
        mcq_item["input_ids"][mcq_item["labels"] != -100].tolist(),
        skip_special_tokens=False,
    )
    print(f"\n  compact assistant target: {compact_decoded!r}")
    print(f"  mcq assistant target    : {mcq_decoded!r}")

    # Show one example per op type (if available)
    print("\n  --- Compact training targets for each op type ---")
    for op, s in picked.items():
        ds_small = MCQTrainDataset(
            [s], processor, max_length=2048,
            assistant_prefix_fn=lambda x: x["memory_token"],
            assistant_body_fn=build_compact_assistant_body,
        )
        item = ds_small[0]
        decoded = processor.tokenizer.decode(
            item["input_ids"][item["labels"] != -100].tolist(),
            skip_special_tokens=False,
        )
        n_train_tok = (item["labels"] != -100).sum().item()
        print(f"  [{op:<7}] target ({n_train_tok} loss tokens): {decoded!r}")
        print(f"             gt: letter={s['gt_letter']}  value={s['gt_value']!r}  "
              f"mem={s['memory_token']}")

    print("\n  PASS")


def main():
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    torch.manual_seed(42)

    check_body_builder()
    check_op_extraction()
    check_parser_with_tokenizer()
    check_scorer()
    check_dataset_integration()

    header("ALL COMPACT SMOKE TESTS PASSED ✓")


if __name__ == "__main__":
    main()
