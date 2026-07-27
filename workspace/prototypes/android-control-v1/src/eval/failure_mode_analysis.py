"""
Failure-mode bucketing: Base / NoAdapt / LoRA-only × HL / LL.

Quantifies where each run fails and which failure modes get resolved by
  1. Base → NoAdapt (mem token + frozen backbone)
  2. NoAdapt → LoRA-only (full LoRA on backbone, no mem)

Parsing exactly mirrors OS-Genesis/evaluation/android_control/ac_eval.py:
  * First try `json.loads(pred.split("action: ")[1])`.
  * Else `re.search(r'\\{.*?\\}', pred)` + json.loads.
  * If either yields a non-dict or no action_type → parse_fail.

Buckets (mutually exclusive, first match wins):
  correct            — passes ac_eval success criteria
  parse_fail         — no valid action dict, or missing action_type/required field
  action_type_wrong  — action_type mismatch (modulo input_text ≡ type)
  coord_imprecise    — click/long_press: tol < distance ≤ 2·tol
  coord_far          — click/long_press: distance > 2·tol
  arg_wrong          — type/scroll/open_app/etc: type matches but arg wrong
  other              — fallback (should be 0 in practice)

Coord tolerance: √((1080*0.14)² + (2400*0.14)²) ≈ 367.4 px
  (ac_eval.py line 165 — 14% of screen diagonal on 1080×2400).
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/gfs/space/private/xb/gui-agent/workspace/prototypes/android-control-v1")
GT_PATH = ROOT / "OS-Genesis-main/evaluation/eval_json_files/android_control_test_data.jsonl"
EVAL = ROOT / "outputs" / "eval"

TOL = math.sqrt((1080 * 0.14) ** 2 + (2400 * 0.14) ** 2)

RUNS = [
    ("Base",      EVAL / "base_qwen3vl"),
    ("NoAdapt",   EVAL / "noadapt_qwen3vl"),
    ("LoRA-only", EVAL / "lora_only_qwen3vl"),
]

LEVELS = [
    ("HL", "hl_soft"),
    ("LL", "ll_soft"),
]

BUCKETS = [
    "correct",
    "parse_fail",
    "action_type_wrong",
    "coord_imprecise",
    "coord_far",
    "arg_wrong",
    "other",
]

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


def parse_pred(pred_str):
    """Mirror ac_eval.py extraction exactly."""
    if "action: " in pred_str:
        parts = pred_str.split("action: ")
        if len(parts) >= 2:
            try:
                obj = json.loads(parts[1])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    m = _EXTRACT_JSON.search(pred_str)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def f1_token(pred_text, gt_text):
    p = set(pred_text.lower().split())
    g = set(gt_text.lower().split())
    common = p & g
    if len(p) == 0 or len(g) == 0:
        return 0.0
    prec = len(common) / len(p)
    rec  = len(common) / len(g)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def classify(pred_rec, gt_rec):
    gt_action = json.loads(gt_rec["conversations"][1]["value"].split("actions:\n")[1])
    gt_at = gt_action["action_type"]

    pred_action = parse_pred(pred_rec["pred"])
    if pred_action is None:
        return "parse_fail", gt_at
    pred_at = pred_action.get("action_type")
    if pred_at is None:
        return "parse_fail", gt_at

    required = REQUIRED_KEYS.get(pred_at)
    if required is None:
        return "action_type_wrong", gt_at
    for k in required:
        if k not in pred_action:
            return "parse_fail", gt_at

    type_match = (pred_at == gt_at) or (gt_at == "type" and pred_at == "input_text")
    if not type_match:
        return "action_type_wrong", gt_at

    if gt_at in ("click", "long_press"):
        try:
            px, py = int(pred_action["x"]), int(pred_action["y"])
        except Exception:
            return "parse_fail", gt_at
        gx, gy = int(gt_action["x"]), int(gt_action["y"])
        d = math.sqrt((px - gx) ** 2 + (py - gy) ** 2)
        if d <= TOL:
            return "correct", gt_at
        if d <= 2 * TOL:
            return "coord_imprecise", gt_at
        return "coord_far", gt_at

    if gt_at == "type":
        pt = pred_action.get("text", "")
        gtt = gt_action["text"]
        if pt == gtt or f1_token(pt, gtt) > 0.5:
            return "correct", gt_at
        return "arg_wrong", gt_at

    if gt_at == "scroll":
        dirn = pred_action.get("direction")
        prompt = pred_rec["prompt"]
        if "Scroll up" in prompt and dirn == "up":
            return "correct", gt_at
        if "Scroll down" in prompt and dirn == "down":
            return "correct", gt_at
        if pred_action == gt_action:
            return "correct", gt_at
        return "arg_wrong", gt_at

    if pred_action == gt_action:
        return "correct", gt_at
    return "arg_wrong", gt_at


def analyze_run(pred_path, gt_list):
    """Returns (bucket_counter, per_sample_bucket_list)."""
    with open(pred_path) as f:
        preds = [json.loads(l) for l in f]
    assert len(preds) == len(gt_list), (len(preds), len(gt_list))
    buckets = Counter()
    per_sample = []
    for p, g in zip(preds, gt_list):
        b, _ = classify(p, g)
        buckets[b] += 1
        per_sample.append(b)
    return buckets, per_sample


def fmt_pct(n, total):
    return f"{n:>5}  ({n/total*100:>5.2f}%)"


def print_table(level_name, counts_by_run, total):
    run_names = [r[0] for r in RUNS]
    print()
    print("=" * 108)
    print(f"  {level_name} (soft)  —  failure-mode bucketing")
    print("=" * 108)
    w_bucket = 20
    w_cell   = 16
    w_delta  = 18
    header = f"{'bucket':<{w_bucket}}"
    for rn in run_names:
        header += f"{rn:>{w_cell}}"
    header += f"{'Base→NoAdapt':>{w_delta}}"
    header += f"{'NoAdapt→LoRA':>{w_delta}}"
    print(header)
    print("-" * len(header))
    print(f"{'Total samples':<{w_bucket}}" +
          "".join(f"{total:>{w_cell}}" for _ in run_names) +
          " " * (w_delta * 2))

    for bucket in BUCKETS:
        row = f"{bucket:<{w_bucket}}"
        for rn in run_names:
            c = counts_by_run[rn][bucket]
            row += f"{fmt_pct(c, total):>{w_cell}}"
        base_n    = counts_by_run["Base"][bucket]
        noadapt_n = counts_by_run["NoAdapt"][bucket]
        lora_n    = counts_by_run["LoRA-only"][bucket]
        d1 = base_n - noadapt_n
        d2 = noadapt_n - lora_n
        sign1 = "+" if d1 > 0 else ""
        sign2 = "+" if d2 > 0 else ""
        label = "resolved" if bucket != "correct" else "gained"
        if bucket == "correct":
            # For "correct" we want to show NoAdapt-Base and LoRA-NoAdapt (gained)
            d1 = noadapt_n - base_n
            d2 = lora_n - noadapt_n
            sign1 = "+" if d1 > 0 else ""
            sign2 = "+" if d2 > 0 else ""
        row += f"{sign1}{d1:>{w_delta-1}}"
        row += f"{sign2}{d2:>{w_delta-1}}"
        print(row)
    print()


def _transition_matrix(from_samples, to_samples):
    m = {b: Counter() for b in BUCKETS}
    for fb, tb in zip(from_samples, to_samples):
        m[fb][tb] += 1
    return m


def print_transition(level_name, from_name, to_name, from_samples, to_samples):
    """Per-sample transition matrix: rows = from bucket, cols = to bucket."""
    print("-" * 108)
    print(f"  {level_name}:  {from_name} → {to_name}  (per-sample bucket transitions)")
    print("-" * 108)
    rows = {b: Counter() for b in BUCKETS}
    for fb, tb in zip(from_samples, to_samples):
        rows[fb][tb] += 1
    col_w = 9
    from_to_label = "from / to"
    header = f"{from_to_label:<20}" + "".join(f"{b[:8]:>{col_w}}" for b in BUCKETS) + f"{'total':>8}"
    print(header)
    for fb in BUCKETS:
        tot = sum(rows[fb].values())
        if tot == 0:
            continue
        row = f"{fb:<20}" + "".join(f"{rows[fb][tb]:>{col_w}}" for tb in BUCKETS) + f"{tot:>8}"
        print(row)
    print()


def validate_expectations(name, counts, transitions):
    """Returns list of (expectation, passed_bool, evidence_str).

    Uses BOTH raw counts and per-sample transitions to distinguish real
    improvements from pipeline-flow artifacts (e.g. Base's action_type_wrong
    looks tiny only because 73% of HL samples parse-fail first).
    """
    base = counts["Base"]
    no   = counts["NoAdapt"]
    lo   = counts["LoRA-only"]
    b_to_n = transitions["Base→NoAdapt"]
    n_to_l = transitions["NoAdapt→LoRA"]

    out = []

    # 1. Primary claim: NoAdapt's gain is dominated by parse_fail resolution.
    #    Use per-sample transition: of Base's parse_fail samples, what % become
    #    non-parse_fail in NoAdapt?
    base_pf_total = sum(b_to_n["parse_fail"].values())
    base_pf_resolved = base_pf_total - b_to_n["parse_fail"]["parse_fail"]
    base_pf_to_correct = b_to_n["parse_fail"]["correct"]
    rate = base_pf_resolved / max(1, base_pf_total) * 100
    exp1 = rate > 75
    out.append((
        f"[{name}] Base→NoAdapt: ≥75% of Base's parse_fail samples stop parse-failing",
        exp1,
        f"{base_pf_resolved}/{base_pf_total} = {rate:.1f}% resolved; "
        f"{base_pf_to_correct} of them ({base_pf_to_correct/max(1,base_pf_total)*100:.1f}%) become correct",
    ))

    # 2. LoRA's MARGINAL gain beyond NoAdapt is dominated by grounding/type, not parse_fail.
    #    Compare how NoAdapt's already-parseable-but-wrong samples redistribute in LoRA.
    already_parseable = 0
    moved_to_correct = 0
    coord_moved_to_correct = 0
    at_wrong_moved_to_correct = 0
    for fb in BUCKETS:
        if fb in ("correct", "parse_fail"):
            continue
        fb_total = sum(n_to_l[fb].values())
        fb_to_correct = n_to_l[fb]["correct"]
        already_parseable += fb_total
        moved_to_correct  += fb_to_correct
        if fb in ("coord_imprecise", "coord_far"):
            coord_moved_to_correct += fb_to_correct
        if fb == "action_type_wrong":
            at_wrong_moved_to_correct += fb_to_correct
    pf_to_correct_lora = n_to_l["parse_fail"]["correct"]
    exp2 = moved_to_correct > pf_to_correct_lora
    out.append((
        f"[{name}] NoAdapt→LoRA: more gains come from fixing parseable-but-wrong samples than from fixing parse_fail",
        exp2,
        f"parseable-but-wrong → correct: {moved_to_correct}; "
        f"parse_fail → correct: {pf_to_correct_lora}",
    ))

    # 3. Among LoRA's marginal gains, coord fixes contribute significantly.
    coord_frac = coord_moved_to_correct / max(1, moved_to_correct) * 100
    exp3 = coord_frac > 20
    out.append((
        f"[{name}] NoAdapt→LoRA: ≥20% of parseable-but-wrong → correct gains come from coord fixes",
        exp3,
        f"coord_imprecise+coord_far → correct: {coord_moved_to_correct}/"
        f"{moved_to_correct} = {coord_frac:.1f}%",
    ))

    # 4. coord rate (coord issues / click samples) should DECREASE from NoAdapt to LoRA.
    #    Raw coord counts in Base look low only because parse_fail eats the samples.
    coord_rate_no = (no["coord_imprecise"] + no["coord_far"]) / 7708 * 100
    coord_rate_lo = (lo["coord_imprecise"] + lo["coord_far"]) / 7708 * 100
    exp4 = coord_rate_lo < coord_rate_no
    out.append((
        f"[{name}] coord issue rate: LoRA < NoAdapt (grounding improves)",
        exp4,
        f"NoAdapt={coord_rate_no:.2f}%, LoRA={coord_rate_lo:.2f}%",
    ))

    # 5. Of NoAdapt's action_type_wrong samples, a non-trivial fraction become
    #    correct in LoRA (LoRA actively fixes routing — not just gets blamed for
    #    inflow from resolved parse_fails). Using transition rather than
    #    absolute count avoids the pipeline-flow artifact.
    at_total = sum(n_to_l["action_type_wrong"].values())
    at_to_correct = n_to_l["action_type_wrong"]["correct"]
    at_rescue_rate = at_to_correct / max(1, at_total) * 100
    exp5 = at_rescue_rate > 20
    out.append((
        f"[{name}] NoAdapt→LoRA rescues ≥20% of NoAdapt's action_type_wrong "
        f"(routing fixes beyond mem)",
        exp5,
        f"{at_to_correct}/{at_total} = {at_rescue_rate:.1f}% rescued to correct",
    ))

    # 6. Decomposition: Base→NoAdapt gains are dominated by parse_fail rescues;
    #    NoAdapt→LoRA gains are spread across non-parse buckets.
    b_to_n_gains = sum(
        b_to_n[fb]["correct"] for fb in BUCKETS if fb != "correct"
    )
    b_to_n_from_pf = b_to_n["parse_fail"]["correct"]
    pf_frac_b_to_n = b_to_n_from_pf / max(1, b_to_n_gains) * 100

    n_to_l_gains = sum(
        n_to_l[fb]["correct"] for fb in BUCKETS if fb != "correct"
    )
    n_to_l_from_pf = n_to_l["parse_fail"]["correct"]
    pf_frac_n_to_l = n_to_l_from_pf / max(1, n_to_l_gains) * 100

    exp6 = pf_frac_b_to_n > pf_frac_n_to_l
    out.append((
        f"[{name}] Parse-fail share of rescue-to-correct: Base→NoAdapt heavier than NoAdapt→LoRA",
        exp6,
        f"Base→NoAdapt: {b_to_n_from_pf}/{b_to_n_gains}={pf_frac_b_to_n:.1f}% from parse_fail; "
        f"NoAdapt→LoRA: {n_to_l_from_pf}/{n_to_l_gains}={pf_frac_n_to_l:.1f}% from parse_fail",
    ))

    return out


def main():
    print(f"Coord tolerance: {TOL:.2f} px (14% of 1080x2400 diagonal)")
    print(f"  coord_imprecise: TOL < d ≤ 2·TOL  ({TOL:.1f} < d ≤ {2*TOL:.1f})")
    print(f"  coord_far      : d > 2·TOL        (d > {2*TOL:.1f})")

    with open(GT_PATH) as f:
        gt_list = [json.loads(l) for l in f]
    print(f"GT samples: {len(gt_list)}")

    all_verifications = []

    for level_name, subdir in LEVELS:
        counts_by_run = {}
        samples_by_run = {}
        for run_name, eval_dir in RUNS:
            pred_path = eval_dir / subdir / "predictions.jsonl"
            c, s = analyze_run(pred_path, gt_list)
            counts_by_run[run_name] = c
            samples_by_run[run_name] = s
        print_table(level_name, counts_by_run, len(gt_list))
        print_transition(level_name, "Base", "NoAdapt",
                         samples_by_run["Base"], samples_by_run["NoAdapt"])
        print_transition(level_name, "NoAdapt", "LoRA-only",
                         samples_by_run["NoAdapt"], samples_by_run["LoRA-only"])

        transitions = {
            "Base→NoAdapt": _transition_matrix(samples_by_run["Base"],
                                               samples_by_run["NoAdapt"]),
            "NoAdapt→LoRA": _transition_matrix(samples_by_run["NoAdapt"],
                                               samples_by_run["LoRA-only"]),
        }
        all_verifications.extend(
            validate_expectations(level_name, counts_by_run, transitions)
        )

    # ── Validation summary ───────────────────────────────────────
    print("=" * 108)
    print("  Expectation verification")
    print("=" * 108)
    any_fail = False
    for desc, passed, evidence in all_verifications:
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {desc}")
        print(f"         → {evidence}")
        if not passed:
            any_fail = True
    print()
    if any_fail:
        print("  => Some expectations FAILED. See marked items above.")
    else:
        print("  => All expectations confirmed: NoAdapt ≈ format/routing fix; "
              "LoRA ≈ visual grounding fix.")
    print()


if __name__ == "__main__":
    main()
