#!/usr/bin/env python3
"""
Strict re-evaluation under a unified, format-agnostic parser and a
no-heuristic-success metric. Scores stored model generations
(eval_details.jsonl) against both the original (templatic) oracle
trajectories and the new contextual oracle trajectories.

This addresses three reviewer findings:

1. Per-method parser inconsistency — the prior pipeline used different
   parsers for different methods (`Recovery step` vs `Step N:` vs any
   keyword line), which biased controls toward 0%.
2. Heuristic success on no-oracle states — disallowed here.
3. Templatic memorization — the contextual scoring exposes whether
   recovery is contextually grounded or just template parroting.

Outputs a CSV summary and a per-state JSONL.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

# ---- Unified format-agnostic parser ------------------------------------
ACTION_LINE = re.compile(
    r"""
    ^\s*
    (?:
        (?:Recovery\s+step|Step|Action)\s*\d+\s*[:.\-)]?\s*  # "Recovery step 1:" / "Step 2." / "Action 3)"
      | \d+\s*[\.:\)]\s*                                      # "1." / "2:" / "3)"
      | [-*]\s+                                               # "- " / "* "
    )?
    (?P<body>.+?)\s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)

ACTION_TYPE_KWS = ["click", "type", "scroll", "navigate", "clear", "press", "hover", "select"]
TYPE_OBJ_PATTERNS = [
    re.compile(r"^(?P<type>[A-Za-z]+)\s+on\s+(?P<target>.+)$", re.IGNORECASE),
    re.compile(r"^(?P<type>[A-Za-z]+)\s*[:\-]\s*(?P<target>.+)$", re.IGNORECASE),
    re.compile(r"^(?P<type>[A-Za-z]+)\s+(?P<target>\[.+)$", re.IGNORECASE),  # "CLICK [button] Foo"
]


def normalize_target(t: str) -> str:
    """Lowercase, strip Mind2Web tag prefix `[xxx]`, trailing `-> ACTION`, and surrounding whitespace.
    Returns the *element name* token, e.g. `[button] Search -> CLICK` -> `search`."""
    if not t:
        return ""
    t = t.strip().lower()
    # Drop trailing arrow + verb.
    t = re.sub(r"\s*->\s*\w+\s*$", "", t)
    # Drop leading `[tag]`.
    t = re.sub(r"^\[\w+\]\s*", "", t)
    # Drop trailing typed value `... -> type: foo` or `: foo`.
    t = re.sub(r"\s*[:\-]\s*type\s*:.*$", "", t)
    return t.strip()


def parse_actions(text: str, max_actions: int = 16) -> list[dict]:
    if not text:
        return []
    actions: list[dict] = []
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        # End markers.
        if line.lower().startswith(("[recovery complete]", "done", "[end]")):
            break
        # Skip pure prose lines that don't contain any action keyword.
        if not any(kw in line.lower() for kw in ACTION_TYPE_KWS):
            continue

        m = ACTION_LINE.match(line)
        body = m.group("body").strip() if m else line

        # Strip leading bullet/markdown emphasis.
        body = re.sub(r"^[*_`]+|[*_`]+$", "", body).strip()

        # Try the type+target patterns.
        atype, target = "", ""
        for pat in TYPE_OBJ_PATTERNS:
            mm = pat.match(body)
            if mm and mm.group("type").lower() in ACTION_TYPE_KWS:
                atype = mm.group("type").upper()
                target = mm.group("target").strip()
                break

        if not atype:
            # Fallback: find first known keyword.
            for kw in ACTION_TYPE_KWS:
                if kw in body.lower():
                    atype = kw.upper()
                    # Crude target = remainder of line after the keyword.
                    target = re.sub(rf"(?i).*?{kw}\b\s*", "", body).strip()
                    break

        if atype:
            actions.append({"type": atype, "target": target})
            if len(actions) >= max_actions:
                break
    return actions


# ---- Strict matching ---------------------------------------------------
def target_match(gen: str, orc: str) -> float:
    """Return a 0/0.5/1 element-name match score.

    Stricter than the original: substring matches are counted only when the
    generated element name is a meaningful token in the oracle target, not
    just any character substring.
    """
    g, o = normalize_target(gen), normalize_target(orc)
    if not g or not o:
        return 0.0
    if g == o:
        return 1.0
    g_tokens, o_tokens = set(g.split()), set(o.split())
    if g_tokens and o_tokens and g_tokens & o_tokens:
        # Need at least one shared non-trivial token (>2 chars).
        shared = [t for t in (g_tokens & o_tokens) if len(t) > 2]
        if shared:
            return 0.5
    return 0.0


def score_against_oracle(generated: list[dict], oracle: list[dict], budget: int) -> dict:
    """Return strict scoring metrics."""
    gen = generated[:budget]
    orc = oracle[: len(orc) if False else len(oracle)]  # full oracle ref
    if not orc:
        # No oracle: hard fail, no heuristic credit.
        return dict(success_strict=0, first_match=0.0, key2_match=0.0, target_overlap=0.0,
                    seq_match=0.0)

    # First-step type+target match.
    first_match = 0.0
    if gen:
        if gen[0].get("type", "").lower() == orc[0].get("type", "").lower():
            first_match = 0.5 + 0.5 * target_match(gen[0].get("target", ""), orc[0].get("target", ""))

    # Key-2 match: averaged over first 2 oracle steps.
    key_steps = min(2, len(orc))
    key_total = 0.0
    for i in range(key_steps):
        if i < len(gen):
            type_ok = gen[i].get("type", "").lower() == orc[i].get("type", "").lower()
            tgt = target_match(gen[i].get("target", ""), orc[i].get("target", ""))
            key_total += (0.5 * type_ok + 0.5 * tgt)
    key2_match = key_total / max(key_steps, 1)

    # Target-set overlap: fraction of the first ≤budget oracle targets whose
    # element name appears in the generated set.
    orc_names = [normalize_target(s.get("target", "")) for s in orc[:budget]]
    gen_names = {normalize_target(a.get("target", "")) for a in gen}
    if any(orc_names):
        hit = sum(1 for n in orc_names if n and any(target_match(n, gg) > 0 for gg in gen_names))
        target_overlap = hit / sum(1 for n in orc_names if n)
    else:
        target_overlap = 0.0

    # Sequence match: type+target on aligned positions, normalized by oracle length.
    seq_total = 0.0
    for i in range(min(len(orc), len(gen), budget)):
        type_ok = gen[i].get("type", "").lower() == orc[i].get("type", "").lower()
        tgt = target_match(gen[i].get("target", ""), orc[i].get("target", ""))
        seq_total += 0.5 * type_ok + 0.5 * tgt
    seq_match = seq_total / len(orc)

    success_strict = int(key2_match >= 0.75 and target_overlap >= 0.5)
    return dict(
        success_strict=success_strict,
        first_match=first_match,
        key2_match=key2_match,
        target_overlap=target_overlap,
        seq_match=seq_match,
    )


# ---- Aggregator --------------------------------------------------------
def load_state_oracles(path: Path) -> dict:
    """state_id -> {templatic_oracle: [...], contextual_oracle: [...]}"""
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") != "repairable":
                continue
            trajs = [t for t in d.get("oracle_recovery_trajectories", []) if t.get("success", False)]
            # Pick the shortest successful trajectory as canonical oracle.
            if trajs:
                trajs = sorted(trajs, key=lambda t: len(t.get("steps", [])))
                oracle = [s.get("action", {}) for s in trajs[0].get("steps", [])]
            else:
                oracle = []
            out[d["state_id"]] = oracle
    return out


def load_generations(path: Path) -> dict:
    """state_id -> {budget -> generated_text}"""
    by_state = defaultdict(dict)
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            sid = d.get("state_id")
            budget = int(d.get("budget", d.get("k", 5)))
            text = d.get("generated_text") or d.get("generation") or d.get("response") or ""
            if sid is not None:
                by_state[sid][budget] = text
    return dict(by_state)


def evaluate_method(name: str, gens: dict, oracles: dict, budgets=(5, 8)) -> dict:
    rows = []
    aggregate = {b: defaultdict(list) for b in budgets}
    for sid, by_b in gens.items():
        if sid not in oracles:
            continue
        oracle = oracles[sid]
        for b in budgets:
            text = by_b.get(b) or by_b.get(max(by_b.keys()))
            actions = parse_actions(text or "")
            scores = score_against_oracle(actions, oracle, b)
            scores.update(state_id=sid, budget=b, num_parsed=len(actions))
            rows.append(scores)
            for k, v in scores.items():
                if isinstance(v, (int, float)):
                    aggregate[b][k].append(v)
    summary = {}
    for b in budgets:
        n = len(aggregate[b]["success_strict"])
        if n == 0:
            continue
        for k, vals in aggregate[b].items():
            summary[f"{k}@{b}"] = round(sum(vals) / n, 3)
        summary[f"n@{b}"] = n
    summary["method"] = name
    return summary, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default=str(ROOT / "outputs/strict_reeval"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    templatic_path = ROOT / "data/repairbench/repairbench_test_with_demos.jsonl"
    contextual_path = ROOT / "data/repairbench/repairbench_test_contextual.jsonl"

    templatic = load_state_oracles(templatic_path)
    contextual = load_state_oracles(contextual_path)

    methods = {
        "repair_sft": ROOT / "outputs/m2_eval/eval_details.jsonl",
        "repair_sft_v2": ROOT / "outputs/m2_eval_v2/eval_details.jsonl",
        "naive_sft": ROOT / "outputs/m4_naive_sft_eval/eval_details.jsonl",
        "equal_data_sft": ROOT / "outputs/m4_equal_sft_eval/eval_details.jsonl",
        "replanning": ROOT / "outputs/m4_replanning/eval_details.jsonl",
    }

    all_summaries = []
    all_details = []
    for name, p in methods.items():
        if not p.exists():
            print(f"[skip] {name} ({p})")
            continue
        gens = load_generations(p)
        for oracle_kind, oracle in (("templatic", templatic), ("contextual", contextual)):
            label = f"{name}__{oracle_kind}"
            summary, rows = evaluate_method(label, gens, oracle)
            summary.update(oracle=oracle_kind)
            all_summaries.append(summary)
            for r in rows:
                r.update(method=name, oracle=oracle_kind)
                all_details.append(r)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    with open(out_dir / "details.jsonl", "w") as f:
        for r in all_details:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Pretty CSV / Markdown.
    keys = ["method", "oracle", "n@5",
            "success_strict@5", "first_match@5", "key2_match@5",
            "target_overlap@5", "seq_match@5",
            "success_strict@8", "first_match@8", "key2_match@8"]
    print("\n## Strict Re-Evaluation Summary\n")
    header = "| " + " | ".join(keys) + " |"
    sep = "| " + " | ".join("---" for _ in keys) + " |"
    print(header)
    print(sep)
    md_lines = [header, sep]
    for s in all_summaries:
        row = "| " + " | ".join(str(s.get(k, "")) for k in keys) + " |"
        print(row)
        md_lines.append(row)
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\nWrote {out_dir}/summary.json, summary.md, details.jsonl")


if __name__ == "__main__":
    main()
