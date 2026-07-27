#!/usr/bin/env python3
"""
Oracle-robust strict re-evaluation.

For each state, score generated actions against multiple successful oracle
trajectories and report three aggregations:

  - single_shortest: original metric, score against the shortest successful
    oracle (brittle to oracle randomness).
  - best_of_k: max over all k=4 successful oracles (forgiving).
  - union_of_targets: target_overlap computed against the *union* of element
    names across all successful oracles' first 5 steps; success_strict requires
    key2_match >= 0.75 against ANY oracle AND target_overlap >= 0.5 against the
    union.

Also reports bootstrap 95% CIs on success_strict by resampling states.

Usage:
    python run_strict_reeval_robust.py \
        --eval_details outputs/m2_eval_contextual_clean101/eval_details.jsonl \
        --test_data data/repairbench/repairbench_test_expanded_contextual.jsonl \
        --label tag_for_run
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

import sys
sys.path.insert(0, str(ROOT))
from recover_agent.scripts.run_strict_reeval import (  # noqa: E402
    parse_actions, target_match, normalize_target, score_against_oracle,
)


def load_state_oracles_multi(path: Path) -> dict:
    """state_id -> list of successful oracle trajectories (each = list of action dicts)."""
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") != "repairable":
                continue
            trajs = [t for t in d.get("oracle_recovery_trajectories", []) if t.get("success", False)]
            out[d["state_id"]] = [
                [s.get("action", {}) for s in t.get("steps", [])] for t in trajs
            ]
    return out


def score_robust(generated: list[dict], oracles: list[list[dict]], budget: int) -> dict:
    """Three robust aggregations."""
    if not oracles:
        return dict(success_strict=0, key2_match=0.0, target_overlap=0.0,
                    success_strict_bok=0, key2_match_bok=0.0, target_overlap_bok=0.0,
                    success_strict_union=0, key2_match_union=0.0, target_overlap_union=0.0)

    # Single shortest
    shortest = min(oracles, key=len)
    s_short = score_against_oracle(generated, shortest, budget)

    # Best of k
    per_oracle = [score_against_oracle(generated, o, budget) for o in oracles]
    best_strict = max(p["success_strict"] for p in per_oracle)
    best_key2 = max(p["key2_match"] for p in per_oracle)
    best_overlap = max(p["target_overlap"] for p in per_oracle)

    # Union of targets across all oracles (first `budget` steps)
    union_targets = []
    for o in oracles:
        for i, a in enumerate(o[:budget]):
            t = normalize_target(a.get("target", ""))
            if t and t not in union_targets:
                union_targets.append(t)

    gen_names = [normalize_target(a.get("target", "")) for a in generated[:budget]]
    if union_targets:
        hit = sum(1 for t in union_targets if any(target_match(t, g) > 0 for g in gen_names))
        union_overlap = hit / len(union_targets)
    else:
        union_overlap = 0.0

    union_strict = int(best_key2 >= 0.75 and union_overlap >= 0.5)

    return dict(
        success_strict=s_short["success_strict"],
        key2_match=s_short["key2_match"],
        target_overlap=s_short["target_overlap"],
        success_strict_bok=best_strict,
        key2_match_bok=best_key2,
        target_overlap_bok=best_overlap,
        success_strict_union=union_strict,
        key2_match_union=best_key2,  # same as bok
        target_overlap_union=union_overlap,
    )


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = [values[rng.randrange(len(values))] for _ in range(len(values))]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def evaluate(eval_details: Path, oracles: dict, label: str) -> dict:
    by_state = defaultdict(dict)
    with open(eval_details) as f:
        for line in f:
            d = json.loads(line)
            sid = d["state_id"]
            by_state[sid][int(d["budget"])] = d.get("generated_text") or ""

    rows = []
    aggregate = defaultdict(list)
    for sid, by_b in by_state.items():
        if sid not in oracles:
            continue
        for b, text in by_b.items():
            actions = parse_actions(text)
            scores = score_robust(actions, oracles[sid], b)
            scores.update(state_id=sid, budget=b, num_parsed=len(actions))
            rows.append(scores)
            for k, v in scores.items():
                if isinstance(v, (int, float)):
                    aggregate[(b, k)].append(v)

    summary = {"label": label}
    for (b, k), vals in aggregate.items():
        summary[f"{k}@{b}"] = round(sum(vals) / len(vals), 3)
        summary[f"n@{b}"] = len(vals)

    # Bootstrap CIs for success_strict_union (the most defensible metric).
    for b in (5, 8):
        vals = aggregate.get((b, "success_strict_union"), [])
        if vals:
            lo, hi = bootstrap_ci(vals)
            summary[f"success_strict_union_ci_lo@{b}"] = round(lo, 3)
            summary[f"success_strict_union_ci_hi@{b}"] = round(hi, 3)

    return summary, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_details", required=True, help="Path to eval_details.jsonl from inference")
    p.add_argument("--test_data", required=True, help="Path to test data with multi-oracle trajectories")
    p.add_argument("--label", required=True, help="Run name tag for outputs")
    p.add_argument("--out_dir", default=str(ROOT / "outputs/strict_reeval_robust"))
    args = p.parse_args()

    oracles = load_state_oracles_multi(Path(args.test_data))
    summary, rows = evaluate(Path(args.eval_details), oracles, args.label)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.label}.json", "w") as f:
        json.dump({"summary": summary, "details": rows}, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
