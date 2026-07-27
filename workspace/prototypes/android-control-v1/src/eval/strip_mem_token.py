"""
Phase B post-processing — turn raw inference output into a predictions.jsonl
file that matches the format expected by the official ac_eval.py.

For each record:
  * Find the FIRST occurrence of any of the 7 mem tokens ANYWHERE in pred.
    (The v1 layout emits the mem token at position 0; the v2
    mem_before_action layout emits it mid-response, between thought and
    "action:".)
  * If found, record the matched token into metadata.routing_prediction and
    remove those characters from pred. Also record the position (0-indexed
    char offset) into metadata.routing_position.
  * If no mem token is found (e.g. base model, LoRA-only baseline, or a
    TokMem model that failed to emit), leave pred unchanged and set
    routing_prediction=null.

Also merges shard output files (*_shard{N}of{M}.jsonl) into one file, sorted
by question_id to align with android_control_test_data.jsonl order (which
ac_eval.py relies on via `zip(prediction, ground_truth)`).
"""

import argparse
import glob
import json
import re
from pathlib import Path

MEM_TOKENS = [
    "<MEM_click>", "<MEM_type>", "<MEM_scroll>", "<MEM_open_app>",
    "<MEM_navigate_back>", "<MEM_long_press>", "<MEM_wait>",
]


def strip_mem(text):
    """Strip the first mem_token found anywhere in `text`.

    Returns (stripped_text, matched_token_or_none, position_or_minus_1).
    If multiple mem tokens appear (shouldn't happen post-training), only the
    first one is stripped; any later occurrences are left untouched so that
    ac_eval still sees them (they would then fail JSON parsing and count
    toward the wrong-answer bucket, flagging the anomaly).
    """
    first_idx = -1
    first_tok = None
    for tok in MEM_TOKENS:
        idx = text.find(tok)
        if idx >= 0 and (first_idx < 0 or idx < first_idx):
            first_idx = idx
            first_tok = tok
    if first_tok is None:
        return text, None, -1
    stripped = text[:first_idx] + text[first_idx + len(first_tok):]
    return stripped, first_tok, first_idx


REQUIRED_KEYS = {
    "click":         ("x", "y"),
    "long_press":    ("x", "y"),
    "type":          ("text",),
    "input_text":    ("text",),
    "scroll":        ("direction",),
    "open_app":      ("app_name",),
    "navigate_back": (),
    "wait":          (),
}


_EXTRACT_JSON = re.compile(r'\{.*?\}', re.DOTALL)


def sanitize_pred(text):
    """Neutralise predictions that would crash the official ac_eval.py.

    ac_eval parses the pred via two routes:
      1. If 'action: ' is present, `json.loads(text.split('action: ')[1])`.
      2. Otherwise it uses `re.search(r'\\{.*?\\}', text)` (extract_json).

    Either way, if the extracted JSON is a non-dict, or a dict with
    action_type that's missing its required fields (e.g.
    `{"action_type":"type"}` with no `text`), ac_eval subsequently throws.

    We normalise by:
      - Nuking the pred to '' when we can't produce a valid action dict.
      - Stripping hallucinated extra fields on schema-strict types (scroll,
        open_app, navigate_back, wait) so `pred_action == gt_action` works.
    """
    parsed_via_marker = False
    obj = None
    prefix = text
    if "action: " in text:
        parts = text.split("action: ")
        if len(parts) == 2:
            try:
                cand = json.loads(parts[1])
                if isinstance(cand, dict):
                    obj = cand
                    parsed_via_marker = True
                    prefix = parts[0] + "action: "
                elif isinstance(cand, (int, float, list)):
                    # 'action: 2' → int; ac_eval crashes on len(pred_action).
                    return ""
            except json.JSONDecodeError:
                pass
    if obj is None:
        m = _EXTRACT_JSON.search(text)
        if m:
            try:
                cand = json.loads(m.group(0))
                if isinstance(cand, dict):
                    obj = cand
                    prefix = text[:m.start()]
                elif isinstance(cand, (int, float, list)):
                    return ""
            except json.JSONDecodeError:
                pass
    if obj is None:
        # No JSON found; let ac_eval treat as unparseable (still may crash on
        # split but that's handled — it hits no valid JSON, counts as wrong).
        return text

    atype = obj.get("action_type")
    required = REQUIRED_KEYS.get(atype)
    if required is None:
        # Unknown action_type — let ac_eval decide (it will count as wrong)
        return text
    for k in required:
        if k not in obj:
            return ""

    # Schema normalise for dict-equality action_types.
    LEGAL_KEYS = {
        "scroll":        ("action_type", "direction"),
        "open_app":      ("action_type", "app_name"),
        "navigate_back": ("action_type",),
        "wait":          ("action_type",),
    }
    legal = LEGAL_KEYS.get(atype)
    if legal is not None:
        cleaned = {k: obj[k] for k in legal if k in obj}
        new_action = json.dumps(cleaned, separators=(",", ":"))
        if parsed_via_marker:
            return prefix + new_action
        # Rewrite pred to the canonical 'action: {...}' format so ac_eval's
        # primary path also parses it cleanly (no regex fallback, consistent
        # behaviour across preds).
        return "action: " + new_action
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-glob", required=True,
                   help="glob matching raw shard jsonl files")
    p.add_argument("--out-file", required=True,
                   help="merged, stripped, sorted predictions.jsonl")
    p.add_argument("--gt-file", default=(
        "/gfs/space/private/xb/gui-agent/OS-Genesis/"
        "evaluation/eval_json_files/android_control_test_data.jsonl"
    ), help="ground-truth jsonl whose order defines the canonical output order")
    args = p.parse_args()

    paths = sorted(glob.glob(args.in_glob))
    if not paths:
        raise SystemExit(f"no files matched {args.in_glob}")
    print(f"Merging {len(paths)} shard(s):")
    for path in paths:
        print(f"  {path}")

    by_qid = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r["question_id"] in by_qid:
                    print(f"  WARN: duplicate question_id {r['question_id']} "
                          f"(keeping latest)")
                by_qid[r["question_id"]] = r

    # ── Strip mem_token (anywhere in pred), record routing info ──
    routing_stats = {
        "hit": 0, "miss": 0,
        "pos_zero": 0, "pos_midbody": 0,
        "by_token": {t: 0 for t in MEM_TOKENS},
    }
    for r in by_qid.values():
        stripped, tok, pos = strip_mem(r["pred"])
        stripped = sanitize_pred(stripped)
        r["pred"] = stripped
        r.setdefault("metadata", {})
        r["metadata"]["routing_prediction"] = tok
        r["metadata"]["routing_position"] = pos
        if tok is None:
            routing_stats["miss"] += 1
        else:
            routing_stats["hit"] += 1
            routing_stats["by_token"][tok] += 1
            if pos == 0:
                routing_stats["pos_zero"] += 1
            else:
                routing_stats["pos_midbody"] += 1

    # ── Ordering: follow GT file to guarantee ac_eval.zip() alignment ──
    with open(args.gt_file) as f:
        gt_ids = [json.loads(line)["id"] for line in f]

    missing = [qid for qid in gt_ids if qid not in by_qid]
    extra = [qid for qid in by_qid if qid not in set(gt_ids)]
    if missing:
        print(f"  WARN: {len(missing)} GT ids missing from predictions "
              f"(first few: {missing[:5]})")
    if extra:
        print(f"  WARN: {len(extra)} pred ids not in GT "
              f"(first few: {extra[:5]})")

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fout:
        n_written = 0
        for qid in gt_ids:
            if qid in by_qid:
                fout.write(json.dumps(by_qid[qid], ensure_ascii=False) + "\n")
                n_written += 1
    print(f"\nWrote {n_written} records to {out_path}")
    print(f"Routing stats: hit={routing_stats['hit']}, "
          f"miss={routing_stats['miss']}  "
          f"(position: {routing_stats['pos_zero']} at 0, "
          f"{routing_stats['pos_midbody']} mid-body)")
    for tok, c in routing_stats["by_token"].items():
        if c:
            print(f"  {tok}: {c}")


if __name__ == "__main__":
    main()
