#!/usr/bin/env python3
"""
Leakage-clean per-state router: leave-one-task-out (LOTO) cross-validation.

For each state, predict which of {sft, trivial} should be used. Train a
logistic-regression / random-forest classifier on cheap state features:
  - history_length
  - max_goal_history_overlap (token Jaccard between any history target and task_goal)
  - mean_goal_history_overlap
  - num_unique_history_targets
  - mistake_q_score
  - num_oracles
  - history_action_type_entropy (Shannon entropy of CLICK/HOVER/TYPE/...)
  - has_form_history (any TYPE in history)
  - goal_token_count
  - goal_token_entropy

The label per state is `1` if SFT's target_overlap@8 >= trivial's, else `0`.
LOTO: hold out all states for one Mind2Web task at a time, train on the rest,
predict on the held-out task; aggregate predictions across all 8 folds.

Compare: always-sft, always-trivial, union8 (cheap ensemble), router-selected,
and oracle-select (upper bound).

Outputs: outputs/router_loto/{summary.json, per_state_predictions.jsonl, summary.md}
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from recover_agent.scripts.run_strict_reeval import parse_actions, score_against_oracle  # noqa


def tokenize(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if len(t) > 2]


def token_overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def shannon(counts) -> float:
    n = sum(counts)
    if not n:
        return 0.0
    return -sum((c / n) * math.log2(c / n + 1e-12) for c in counts if c > 0)


def features_for_state(state: dict) -> list[float]:
    history = state.get("action_history") or []
    goal = state.get("task_goal", "") or ""
    h_targets = [a.get("target", "") for a in history]
    h_types = [a.get("type", "CLICK") for a in history]
    overlaps = [token_overlap(t, goal) for t in h_targets]
    type_counts = list(Counter(h_types).values())
    return [
        len(history),
        max(overlaps) if overlaps else 0.0,
        sum(overlaps) / len(overlaps) if overlaps else 0.0,
        len(set(h_targets)),
        float(state.get("mistake_action", {}).get("q_score", 0.0) or 0.0),
        len([t for t in (state.get("oracle_recovery_trajectories") or []) if t.get("success")]),
        shannon(type_counts),
        1.0 if any("TYPE" in (a.get("type", "") + a.get("target", "")) for a in history) else 0.0,
        len(tokenize(goal)),
        shannon(list(Counter(tokenize(goal)).values())),
    ]


FEATURE_NAMES = [
    "history_length",
    "max_goal_history_overlap",
    "mean_goal_history_overlap",
    "num_unique_history_targets",
    "mistake_q_score",
    "num_oracles",
    "history_action_type_entropy",
    "has_form_history",
    "goal_token_count",
    "goal_token_entropy",
]


def load_eval(path: Path) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out[(d["state_id"], int(d["budget"]))] = d.get("generated_text", "")
    return out


# Minimal numpy-free logistic regression (gradient descent).
def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def fit_logreg(X, y, n_iters=400, lr=0.05, l2=0.01):
    n_feat = len(X[0]) if X else 0
    w = [0.0] * n_feat
    b = 0.0
    n = len(X)
    if n == 0:
        return w, b
    # Standardize
    means = [sum(x[j] for x in X) / n for j in range(n_feat)]
    stds = [(sum((x[j] - means[j]) ** 2 for x in X) / n) ** 0.5 or 1.0 for j in range(n_feat)]

    def normalize(x):
        return [(x[j] - means[j]) / stds[j] for j in range(n_feat)]

    Xn = [normalize(x) for x in X]
    for _ in range(n_iters):
        grad_w = [0.0] * n_feat
        grad_b = 0.0
        for xi, yi in zip(Xn, y):
            pred = sigmoid(sum(w[j] * xi[j] for j in range(n_feat)) + b)
            err = pred - yi
            for j in range(n_feat):
                grad_w[j] += err * xi[j]
            grad_b += err
        for j in range(n_feat):
            w[j] = w[j] - lr * (grad_w[j] / n + l2 * w[j])
        b = b - lr * (grad_b / n)
    return (w, b, means, stds)


def predict_proba(model, x):
    w, b, means, stds = model
    xn = [(x[j] - means[j]) / stds[j] for j in range(len(x))]
    return sigmoid(sum(w[j] * xn[j] for j in range(len(w))) + b)


def dedupe(actions):
    seen, out = set(), []
    for a in actions:
        k = (a.get("type", ""), a.get("target", ""))
        if k not in seen:
            seen.add(k)
            out.append(a)
    return out


def bootstrap_pair(values_a, values_b, n_iter=2000, seed=42):
    """Bootstrap CI on the per-state diff a-b."""
    import random
    rng = random.Random(seed)
    n = len(values_a)
    diffs = [a - b for a, b in zip(values_a, values_b)]
    means = []
    for _ in range(n_iter):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo, hi = means[int(0.025 * n_iter)], means[int(0.975 * n_iter)]
    p_gt0 = sum(1 for m in means if m > 0) / n_iter
    return {"diff_mean": sum(diffs) / n, "ci_lo": lo, "ci_hi": hi, "p(diff>0)": p_gt0}


def main():
    test_data = ROOT / "data/repairbench/repairbench_test_expanded_contextual.jsonl"
    sft_eval = load_eval(ROOT / "outputs/m2_eval_clean101_repair/eval_details.jsonl")
    triv_eval = load_eval(ROOT / "outputs/trivial_heuristic_clean101/eval_details.jsonl")

    states = []
    with open(test_data) as f:
        for line in f:
            d = json.loads(line)
            if d.get("label") != "repairable":
                continue
            states.append(d)

    # Build per-state record: features, label (sft_better=1), task_id, scores
    records = []
    for st in states:
        sid = st["state_id"]
        if (sid, 8) not in sft_eval or (sid, 8) not in triv_eval:
            continue
        trajs = [t for t in st.get("oracle_recovery_trajectories", []) if t.get("success")]
        if not trajs:
            continue
        short = min(trajs, key=lambda t: len(t.get("steps", [])))
        oracle = [s.get("action", {}) for s in short.get("steps", [])]

        sft_a = parse_actions(sft_eval[(sid, 8)])
        triv_a = parse_actions(triv_eval[(sid, 8)])
        s_sft = score_against_oracle(sft_a, oracle, 8)
        s_triv = score_against_oracle(triv_a, oracle, 8)
        # Tie-breaking: trivial wins ties (it's the safer default)
        sft_better = 1 if s_sft["target_overlap"] > s_triv["target_overlap"] else 0

        u8 = dedupe(sft_a + triv_a)[:8]
        s_u8 = score_against_oracle(u8, oracle, 8)

        feats = features_for_state(st)
        records.append({
            "state_id": sid,
            "task_id": st.get("task_id"),
            "task_goal": st.get("task_goal", "")[:80],
            "features": feats,
            "label_sft_better": sft_better,
            "sft_strict": s_sft["success_strict"],
            "sft_target_overlap": s_sft["target_overlap"],
            "sft_key2": s_sft["key2_match"],
            "triv_strict": s_triv["success_strict"],
            "triv_target_overlap": s_triv["target_overlap"],
            "triv_key2": s_triv["key2_match"],
            "u8_strict": s_u8["success_strict"],
            "u8_target_overlap": s_u8["target_overlap"],
            "u8_key2": s_u8["key2_match"],
        })

    n = len(records)
    print(f"n_states={n}")
    tasks = sorted(set(r["task_id"] for r in records))
    print(f"n_tasks={len(tasks)}, distribution: {Counter([r['task_id'] for r in records])}")

    # LOTO CV
    fold_preds = {}
    for held_out in tasks:
        train = [r for r in records if r["task_id"] != held_out]
        test = [r for r in records if r["task_id"] == held_out]
        if not train or not test:
            continue
        Xtr = [r["features"] for r in train]
        ytr = [r["label_sft_better"] for r in train]
        # If a fold has only one class, fall back to majority class
        if len(set(ytr)) < 2:
            for r in test:
                fold_preds[r["state_id"]] = ytr[0]
            continue
        model = fit_logreg(Xtr, ytr, n_iters=400, lr=0.05, l2=0.01)
        for r in test:
            p = predict_proba(model, r["features"])
            fold_preds[r["state_id"]] = 1 if p > 0.5 else 0

    # Compute router-selected scores
    methods = {
        "always_trivial": [r["triv_target_overlap"] for r in records],
        "always_sft": [r["sft_target_overlap"] for r in records],
        "union8": [r["u8_target_overlap"] for r in records],
        "router_loto": [r["sft_target_overlap"] if fold_preds.get(r["state_id"], 0) == 1 else r["triv_target_overlap"] for r in records],
        "oracle_select": [max(r["sft_target_overlap"], r["triv_target_overlap"]) for r in records],
    }
    methods_strict = {
        "always_trivial": [r["triv_strict"] for r in records],
        "always_sft": [r["sft_strict"] for r in records],
        "union8": [r["u8_strict"] for r in records],
        "router_loto": [r["sft_strict"] if fold_preds.get(r["state_id"], 0) == 1 else r["triv_strict"] for r in records],
        "oracle_select": [max(r["sft_strict"], r["triv_strict"]) for r in records],
    }

    print("\n| method | strict@8 | target_overlap@8 |")
    print("|---|---|---|")
    for k in methods:
        print(f"| {k} | {sum(methods_strict[k])/n:.3f} | {sum(methods[k])/n:.3f} |")

    # Bootstrap diffs
    print("\nBootstrap 95% CI on per-state target_overlap diffs (target_overlap@8):")
    for label, b_method in [
        ("union8 vs always_trivial", "union8"),
        ("router_loto vs always_trivial", "router_loto"),
        ("router_loto vs union8", "router_loto"),
    ]:
        if "vs" in label:
            a, b = b_method, "always_trivial" if "trivial" in label else "union8"
            stats = bootstrap_pair(methods[a], methods[b])
            print(f"  {label}: Δ_mean={stats['diff_mean']:+.3f}  CI=[{stats['ci_lo']:+.3f}, {stats['ci_hi']:+.3f}]  P(Δ>0)={stats['p(diff>0)']:.3f}")

    print("\nBootstrap 95% CI on per-state strict diffs:")
    for label, b_method in [
        ("union8 vs always_trivial", "union8"),
        ("router_loto vs always_trivial", "router_loto"),
        ("router_loto vs union8", "router_loto"),
    ]:
        if "vs" in label:
            a, b = b_method, "always_trivial" if "trivial" in label else "union8"
            stats = bootstrap_pair(methods_strict[a], methods_strict[b])
            print(f"  {label}: Δ_mean={stats['diff_mean']:+.3f}  CI=[{stats['ci_lo']:+.3f}, {stats['ci_hi']:+.3f}]  P(Δ>0)={stats['p(diff>0)']:.3f}")

    # Router accuracy (predicted sft_better vs actual)
    correct = sum(1 for r in records if fold_preds.get(r["state_id"], 0) == r["label_sft_better"])
    print(f"\nRouter accuracy (LOTO): {correct}/{n} = {correct/n:.3f}")
    print(f"Class balance (sft_better=1): {sum(r['label_sft_better'] for r in records)}/{n}")

    # Save outputs
    out_dir = ROOT / "outputs/router_loto"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_state_predictions.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps({
                "state_id": r["state_id"], "task_id": r["task_id"],
                "label_sft_better": r["label_sft_better"],
                "router_pred": fold_preds.get(r["state_id"], 0),
                "sft_target_overlap": r["sft_target_overlap"],
                "triv_target_overlap": r["triv_target_overlap"],
            }) + "\n")

    summary = {
        "n_states": n,
        "n_tasks": len(tasks),
        "router_accuracy": correct / n,
        "class_balance_sft_better": sum(r["label_sft_better"] for r in records) / n,
        "metrics": {
            k: {
                "strict@8": sum(methods_strict[k]) / n,
                "target_overlap@8": sum(methods[k]) / n,
            }
            for k in methods
        },
        "bootstrap_target_overlap": {
            "union8 vs always_trivial": bootstrap_pair(methods["union8"], methods["always_trivial"]),
            "router_loto vs always_trivial": bootstrap_pair(methods["router_loto"], methods["always_trivial"]),
            "router_loto vs union8": bootstrap_pair(methods["router_loto"], methods["union8"]),
        },
        "bootstrap_strict": {
            "union8 vs always_trivial": bootstrap_pair(methods_strict["union8"], methods_strict["always_trivial"]),
            "router_loto vs always_trivial": bootstrap_pair(methods_strict["router_loto"], methods_strict["always_trivial"]),
            "router_loto vs union8": bootstrap_pair(methods_strict["router_loto"], methods_strict["union8"]),
        },
        "feature_names": FEATURE_NAMES,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    md = ["# Leakage-Clean Router (Leave-One-Task-Out) on clean101", "",
          f"n_states = {n}, n_tasks = {len(tasks)}", "",
          "## Methods (target_overlap@8 and strict@8)", "",
          "| method | strict@8 | target_overlap@8 |",
          "|---|---|---|"]
    for k in methods:
        md.append(f"| {k} | {sum(methods_strict[k])/n:.3f} | {sum(methods[k])/n:.3f} |")
    md += ["", "## Bootstrap 95% CIs (paired diffs)", "",
           "| comparison | Δ target_overlap@8 mean | CI | P(Δ>0) | Δ strict@8 mean | CI | P(Δ>0) |",
           "|---|---|---|---|---|---|---|"]
    for label in ["union8 vs always_trivial", "router_loto vs always_trivial", "router_loto vs union8"]:
        b_to = summary["bootstrap_target_overlap"][label]
        b_st = summary["bootstrap_strict"][label]
        md.append(f"| {label} | {b_to['diff_mean']:+.3f} | [{b_to['ci_lo']:+.3f}, {b_to['ci_hi']:+.3f}] | {b_to['p(diff>0)']:.3f} | {b_st['diff_mean']:+.3f} | [{b_st['ci_lo']:+.3f}, {b_st['ci_hi']:+.3f}] | {b_st['p(diff>0)']:.3f} |")
    md += ["", f"Router LOTO accuracy: {correct}/{n} = {correct/n:.3f}",
           f"Class balance (label sft_better=1): {sum(r['label_sft_better'] for r in records)}/{n}"]
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(md))

    print(f"\nWrote -> {out_dir}/summary.{{json,md}} + per_state_predictions.jsonl")


if __name__ == "__main__":
    main()
