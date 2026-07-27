"""
Phase B Step 1 — Preprocess OS-Genesis AC training data for TokMem.

Input:  os_genesis_ac_training_data.jsonl (23,924 rows)
Output: outputs/preprocessed/train_ac_tokmem{_mba}.jsonl (~23,714 rows)
        outputs/preprocessed/preprocessing_report{_mba}.txt

Two supported layouts (select with --layout):
  * mem_first          (v1, legacy)   <MEM_X>Low-level thought: ... action: {...}
  * mem_before_action  (v2, default)  Low-level thought: ... \\n<MEM_X>action: {...}
                                      (falls back to prepend if there is no
                                      "\\naction:" delimiter — i.e. LL task3
                                      samples whose gpt value starts directly
                                      with "action:"; in that case the mem
                                      token sits at position 0 which is
                                      functionally identical to mem_first.)

Rules:
  1. Parse action_type from conversations[1].value via ACTION_TYPE_RE.
  2. Drop sample if action_type == "answer" OR action_type not in TOKEN_MAP
     OR parse fails.
  3. Insert the corresponding mem_token per --layout (tight, no extra space).
  4. Human turn is NOT modified; action history retains original text.
  5. Sample is classified as task1 (HL, plan+act) or task3 (LL, act-only) by
     the prompt marker sentence.
  6. Coarse-group by instruction for trajectory-level stats (no fine-grained
     trajectory ID reconstruction — analysis use only).
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────

ROOT          = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
INPUT_JSONL   = ROOT / "os_genesis_ac_training_data.jsonl"
OUTPUT_DIR    = ROOT / "outputs" / "preprocessed"
DEFAULT_OUTPUT_MBA    = OUTPUT_DIR / "train_ac_tokmem_mba.jsonl"
DEFAULT_OUTPUT_V1     = OUTPUT_DIR / "train_ac_tokmem.jsonl"
DEFAULT_REPORT_MBA    = OUTPUT_DIR / "preprocessing_report_mba.txt"
DEFAULT_REPORT_V1     = OUTPUT_DIR / "preprocessing_report.txt"

# ── Token mapping (7 action_type tokens, AC schema ∩ test) ────────────

TOKEN_MAP = {
    "click":         "<MEM_click>",
    "type":          "<MEM_type>",
    "scroll":        "<MEM_scroll>",
    "open_app":      "<MEM_open_app>",
    "navigate_back": "<MEM_navigate_back>",
    "long_press":    "<MEM_long_press>",
    "wait":          "<MEM_wait>",
    # "answer" intentionally absent → filtered out (AC test has 0 answer GT)
}

# Shared regex — reused by training data loader and conditional_analysis.py.
# Single source of truth for action_type extraction across the pipeline.
ACTION_TYPE_RE = re.compile(r'"action_type"\s*:\s*"(\w+)"')

TASK1_MARKER   = "Please generate the low-level thought and action for the next step"
TASK3_MARKER   = "Please generate the action for the next step"
INSTRUCTION_RE = re.compile(r"High-level instruction:\s*(.+?)\n")

# Delimiter used by mem_before_action layout. Matches the newline that ends the
# thought line and precedes the "action:" label. Using the "\n"+literal form
# (rather than just "action:") avoids false matches inside the thought text.
ACTION_DELIM   = "\naction:"


# ── Helpers ───────────────────────────────────────────────────────────

def parse_action_type(gpt_value):
    m = ACTION_TYPE_RE.search(gpt_value)
    return m.group(1) if m else None


def classify_formulation(human_value):
    if TASK1_MARKER in human_value:
        return "task1"
    if TASK3_MARKER in human_value:
        return "task3"
    return "unknown"


def extract_instruction(human_value):
    m = INSTRUCTION_RE.search(human_value)
    return m.group(1).strip() if m else "<missing>"


def transform_sample(raw, layout: str):
    """Return (new_sample | None, metadata dict).

    layout:
      "mem_first"         — prepend mem_token to gpt value (v1).
      "mem_before_action" — insert mem_token right after the newline that
                            precedes "action:" (v2). If "\\naction:" is not
                            present (LL task3 samples), fall back to prepend;
                            that position is functionally equivalent to
                            mem_first because such samples have no thought
                            line before "action:".
    """
    gpt_value   = raw["conversations"][1]["value"]
    human_value = raw["conversations"][0]["value"]

    action_type = parse_action_type(gpt_value)
    formulation = classify_formulation(human_value)
    instruction = extract_instruction(human_value)

    meta = dict(action_type=action_type,
                formulation=formulation,
                instruction=instruction,
                mem_token=None,
                insert_mode=None,
                drop_reason=None)

    if action_type is None:
        meta["drop_reason"] = "parse_fail"
        return None, meta
    if action_type not in TOKEN_MAP:
        meta["drop_reason"] = f"filtered:{action_type}"
        return None, meta

    mem_token = TOKEN_MAP[action_type]
    meta["mem_token"] = mem_token

    if layout == "mem_first":
        new_gpt_value = f"{mem_token}{gpt_value}"   # tight, no space
        meta["insert_mode"] = "prepend"
    elif layout == "mem_before_action":
        delim_idx = gpt_value.find(ACTION_DELIM)
        if delim_idx >= 0:
            # Insert after the "\n" so the mem token sits right before
            # "action:". Result: "...thought.\n<MEM_X>action: {...}"
            insert_at = delim_idx + 1
            new_gpt_value = (
                gpt_value[:insert_at] + mem_token + gpt_value[insert_at:]
            )
            meta["insert_mode"] = "before_action"
        else:
            # LL (task3) samples start directly with "action:" — no thought
            # line ahead of it. Prepend is equivalent to "before_action" at
            # position 0.
            new_gpt_value = f"{mem_token}{gpt_value}"
            meta["insert_mode"] = (
                "ll_prepend" if gpt_value.startswith("action:")
                else "fallback_prepend"
            )
    else:
        raise ValueError(f"unknown layout: {layout}")

    new_sample = {
        "id":    raw["id"],
        "image": raw["image"],
        "conversations": [
            raw["conversations"][0],            # human turn unchanged
            {"from": "gpt", "value": new_gpt_value},
        ],
    }
    return new_sample, meta


# ── Main ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--layout", choices=["mem_first", "mem_before_action"],
        default="mem_before_action",
        help="Where to insert the mem_token in the assistant response.",
    )
    ap.add_argument(
        "--output", type=Path, default=None,
        help="Output JSONL path. Defaults to "
             "train_ac_tokmem_mba.jsonl (mem_before_action) or "
             "train_ac_tokmem.jsonl (mem_first).",
    )
    ap.add_argument(
        "--report", type=Path, default=None,
        help="Report TXT path (default derived from --output).",
    )
    ap.add_argument(
        "--limit", type=int, default=None,
        help="If set, process only the first N input rows (verification mode).",
    )
    args = ap.parse_args()

    output_path = args.output or (
        DEFAULT_OUTPUT_MBA if args.layout == "mem_before_action"
        else DEFAULT_OUTPUT_V1
    )
    report_path = args.report or (
        DEFAULT_REPORT_MBA if args.layout == "mem_before_action"
        else DEFAULT_REPORT_V1
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total = 0
    kept  = 0
    dropped_reason        = Counter()
    action_type_all       = Counter()   # over ALL input rows
    formulation_all       = Counter()
    mem_token_per_formulation = defaultdict(Counter)
    insert_mode_per_formulation = defaultdict(Counter)
    instr_to_count        = defaultdict(int)
    instr_to_actions      = defaultdict(list)

    max_human_chars = 0
    max_gpt_chars   = 0
    sum_human_chars = 0
    sum_gpt_chars   = 0

    examples = {"task1": [], "task3": []}
    EXAMPLES_WANTED = 3

    with open(INPUT_JSONL) as fin, open(output_path, "w") as fout:
        for raw_uid, line in enumerate(fin):
            if args.limit is not None and raw_uid >= args.limit:
                break
            total += 1
            raw = json.loads(line)
            new_sample, meta = transform_sample(raw, layout=args.layout)
            if new_sample is not None:
                new_sample["raw_uid"] = raw_uid

            if meta["action_type"] is not None:
                action_type_all[meta["action_type"]] += 1
            formulation_all[meta["formulation"]] += 1

            if new_sample is None:
                dropped_reason[meta["drop_reason"]] += 1
                continue

            kept += 1
            mem_token_per_formulation[meta["formulation"]][meta["mem_token"]] += 1
            insert_mode_per_formulation[meta["formulation"]][meta["insert_mode"]] += 1
            instr_to_count[meta["instruction"]] += 1
            instr_to_actions[meta["instruction"]].append(meta["action_type"])

            h = len(new_sample["conversations"][0]["value"])
            g = len(new_sample["conversations"][1]["value"])
            max_human_chars = max(max_human_chars, h)
            max_gpt_chars   = max(max_gpt_chars, g)
            sum_human_chars += h
            sum_gpt_chars   += g

            fmt = meta["formulation"]
            if fmt in examples and len(examples[fmt]) < EXAMPLES_WANTED:
                examples[fmt].append({
                    "id": raw["id"],
                    "action_type": meta["action_type"],
                    "mem_token":   meta["mem_token"],
                    "insert_mode": meta["insert_mode"],
                    "before": raw["conversations"][1]["value"][:250],
                    "after":  new_sample["conversations"][1]["value"][:250],
                })

            fout.write(json.dumps(new_sample, ensure_ascii=False) + "\n")

    # ── Write report ────────────────────────────────────────────────
    n_instr = len(instr_to_count)
    counts  = sorted(instr_to_count.values())

    def histogram_bins(counts):
        bins = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10**6)]
        out = []
        for lo, hi in bins:
            n = sum(1 for c in counts if lo <= c <= hi)
            label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 1000 else f"≥{lo}")
            out.append((label, n))
        return out

    lines = []
    P = lines.append
    P("=" * 72)
    P("Phase B Step 1: Preprocessing Report")
    P("=" * 72)
    P("")
    P(f"Input:  {INPUT_JSONL}")
    P(f"Output: {output_path}")
    P(f"Layout: {args.layout}")
    if args.limit is not None:
        P(f"Limit:  first {args.limit} input rows (verification mode)")
    P("")

    P("## 1. Sample counts")
    P(f"  Total input rows:    {total:>6}")
    P(f"  Kept (output rows):  {kept:>6}")
    P(f"  Dropped:             {total - kept:>6}")
    for reason, c in dropped_reason.most_common():
        P(f"    - {reason}: {c}")
    P("")

    P("## 2. Action type distribution (all input rows)")
    P(f"  {'action_type':<16} {'count':>7}   status")
    P(f"  {'-'*16} {'-'*7}   ------")
    for at, c in action_type_all.most_common():
        status = "kept"        if at in TOKEN_MAP else "FILTERED"
        P(f"  {at:<16} {c:>7}   {status}")
    P(f"  {'-'*16} {'-'*7}")
    P(f"  {'TOTAL':<16} {sum(action_type_all.values()):>7}")
    P("")

    P("## 3. Task formulation distribution (kept samples)")
    for fmt, c in formulation_all.most_common():
        # formulation_all counted over all rows; derive kept fmt from examples_per_formulation
        pass
    kept_per_fmt = {f: sum(mem_token_per_formulation[f].values())
                    for f in ("task1", "task3", "unknown")}
    for fmt in ("task1", "task3", "unknown"):
        P(f"  {fmt}: {kept_per_fmt[fmt]} kept")
    P("")

    P("## 4. Mem_token distribution per formulation (kept samples)")
    for fmt in ("task1", "task3"):
        P(f"  [{fmt}]")
        for tok, c in sorted(mem_token_per_formulation[fmt].items(),
                             key=lambda x: -x[1]):
            P(f"    {tok:<22} {c:>6}")
    P("")

    P("## 4b. Insert-mode distribution per formulation (kept samples)")
    for fmt in ("task1", "task3"):
        P(f"  [{fmt}]")
        for mode, c in sorted(insert_mode_per_formulation[fmt].items(),
                              key=lambda x: -x[1]):
            P(f"    {mode:<22} {c:>6}")
    P("")

    P("## 5. Instruction grouping (coarse trajectory estimate)")
    P(f"  Unique instructions: {n_instr}")
    if n_instr > 0:
        P(f"  Samples per instruction:")
        P(f"    min={counts[0]}, max={counts[-1]}, "
          f"median={counts[len(counts)//2]}, "
          f"mean={sum(counts)/len(counts):.2f}")
        P(f"  Histogram:")
        for label, c in histogram_bins(counts):
            P(f"    {label:<8} {c:>6} instructions")
    P("")

    P("## 6. Sequence length (character proxy for tokens)")
    if kept:
        avg_h = sum_human_chars // kept
        avg_g = sum_gpt_chars   // kept
    else:
        avg_h = avg_g = 0
    P(f"  Human turn:  max={max_human_chars:>6} chars, mean={avg_h:>5}")
    P(f"  GPT   turn:  max={max_gpt_chars:>6} chars, mean={avg_g:>5}")
    # rough char-to-token ratio for EN/mixed text: ~3.5 chars/token
    est_h = int(max_human_chars / 3.5)
    est_g = int(max_gpt_chars / 3.5)
    visual = 1500
    total_est = est_h + est_g + visual
    P(f"  Approx max tokens: human≈{est_h}, gpt≈{est_g}, visual≈{visual}")
    P(f"  Total worst case ≈ {total_est} tokens")
    P(f"  max_seq_len=8192 headroom: {8192 - total_est} tokens "
      f"({'OK' if total_est < 7000 else 'TIGHT' if total_est < 8192 else 'INSUFFICIENT'})")
    P("")

    P("## 7. Before/After samples")
    for fmt in ("task1", "task3"):
        P(f"  [{fmt}]")
        for ex in examples[fmt]:
            P(f"    id={ex['id']}  action_type={ex['action_type']}  "
              f"mem_token={ex['mem_token']}  insert_mode={ex['insert_mode']}")
            P(f"    BEFORE: {ex['before']!r}")
            P(f"    AFTER:  {ex['after']!r}")
            P("")

    report = "\n".join(lines)
    with open(report_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\n>>> Report saved to: {report_path}")
    print(f">>> Processed data:  {output_path}")


if __name__ == "__main__":
    main()
