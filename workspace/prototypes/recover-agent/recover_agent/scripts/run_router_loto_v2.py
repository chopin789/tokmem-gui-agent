#!/usr/bin/env python3
"""
Router LOTO v2: tries class-balanced training (resample minority) + threshold sweep.

If the basic LOTO router collapses to majority class (always-trivial), this v2
checks whether a recalibrated classifier with rebalanced training data and a
lower decision threshold can recover the latent complementarity (oracle-select
ceiling = 0.386 strict@8 vs trivial 0.248).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from recover_agent.scripts.run_router_loto import (  # noqa
    features_for_state, FEATURE_NAMES, fit_logreg, predict_proba,
    load_eval, dedupe, bootstrap_pair,
)
from recover_agent.scripts.run_strict_reeval import parse_actions, score_against_oracle  # noqa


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
        sft_better = 1 if s_sft["target_overlap"] > s_triv["target_overlap"] else 0
        feats = features_for_state(st)
        records.append({
            "state_id": sid, "task_id": st.get("task_id"),
            "features": feats, "label_sft_better": sft_better,
            "sft_strict": s_sft["success_strict"], "sft_target_overlap": s_sft["target_overlap"],
            "triv_strict": s_triv["success_strict"], "triv_target_overlap": s_triv["target_overlap"],
        })

    n = len(records)
    tasks = sorted(set(r["task_id"] for r in records))

    def loto_router(threshold: float, balance: bool):
        fold_preds = {}
        for held_out in tasks:
            train = [r for r in records if r["task_id"] != held_out]
            test = [r for r in records if r["task_id"] == held_out]
            if not train or not test:
                continue
            Xtr = [r["features"] for r in train]
            ytr = [r["label_sft_better"] for r in train]
            if balance:
                # Oversample minority class
                pos = [(x, y) for x, y in zip(Xtr, ytr) if y == 1]
                neg = [(x, y) for x, y in zip(Xtr, ytr) if y == 0]
                if pos and neg:
                    if len(pos) < len(neg):
                        pos = pos * (len(neg) // len(pos)) + pos[:len(neg) % len(pos)]
                    else:
                        neg = neg * (len(pos) // len(neg)) + neg[:len(pos) % len(neg)]
                    Xtr = [x for x, _ in pos + neg]
                    ytr = [y for _, y in pos + neg]
            if len(set(ytr)) < 2:
                for r in test:
                    fold_preds[r["state_id"]] = ytr[0] if ytr else 0
                continue
            model = fit_logreg(Xtr, ytr, n_iters=400, lr=0.05, l2=0.01)
            for r in test:
                p = predict_proba(model, r["features"])
                fold_preds[r["state_id"]] = 1 if p > threshold else 0
        return fold_preds

    def score_router(fold_preds):
        to = [r["sft_target_overlap"] if fold_preds.get(r["state_id"], 0) == 1 else r["triv_target_overlap"] for r in records]
        st = [r["sft_strict"] if fold_preds.get(r["state_id"], 0) == 1 else r["triv_strict"] for r in records]
        n_routed_sft = sum(fold_preds.get(r["state_id"], 0) for r in records)
        correct = sum(1 for r in records if fold_preds.get(r["state_id"], 0) == r["label_sft_better"])
        # Per-class precision/recall on sft_better=1
        tp = sum(1 for r in records if fold_preds.get(r["state_id"], 0) == 1 and r["label_sft_better"] == 1)
        fp = sum(1 for r in records if fold_preds.get(r["state_id"], 0) == 1 and r["label_sft_better"] == 0)
        fn = sum(1 for r in records if fold_preds.get(r["state_id"], 0) == 0 and r["label_sft_better"] == 1)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        return {
            "target_overlap@8": sum(to) / n,
            "strict@8": sum(st) / n,
            "routed_sft_count": n_routed_sft,
            "accuracy": correct / n,
            "precision_sft_better": prec,
            "recall_sft_better": rec,
        }

    print("\n## Router sweep (threshold × balance)")
    print(f"\n| threshold | balance | strict@8 | target_overlap@8 | n_sft | acc | prec | rec |")
    print("|---|---|---|---|---|---|---|---|")
    grid = []
    for balance in [False, True]:
        for thr in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]:
            fp = loto_router(thr, balance)
            s = score_router(fp)
            grid.append((thr, balance, s, fp))
            print(f"| {thr:.2f} | {'yes' if balance else 'no'} | {s['strict@8']:.3f} | {s['target_overlap@8']:.3f} | {s['routed_sft_count']} | {s['accuracy']:.3f} | {s['precision_sft_better']:.3f} | {s['recall_sft_better']:.3f} |")

    # Pick the best by target_overlap@8
    best = max(grid, key=lambda g: g[2]["target_overlap@8"])
    thr, bal, s, fp = best
    print(f"\nBest router: threshold={thr}, balance={'yes' if bal else 'no'}, target_overlap@8={s['target_overlap@8']:.3f}, strict@8={s['strict@8']:.3f}")

    # Bootstrap diff vs trivial (target_overlap@8)
    triv_o = [r["triv_target_overlap"] for r in records]
    router_o = [r["sft_target_overlap"] if fp.get(r["state_id"], 0) == 1 else r["triv_target_overlap"] for r in records]
    triv_s = [r["triv_strict"] for r in records]
    router_s = [r["sft_strict"] if fp.get(r["state_id"], 0) == 1 else r["triv_strict"] for r in records]

    sft_o = [r["sft_target_overlap"] for r in records]
    sft_s = [r["sft_strict"] for r in records]

    print("\nBootstrap 95% CI (paired):")
    for label, a, b in [
        ("router vs trivial (target_overlap)", router_o, triv_o),
        ("router vs trivial (strict)", router_s, triv_s),
        ("router vs always_sft (target_overlap)", router_o, sft_o),
        ("router vs always_sft (strict)", router_s, sft_s),
    ]:
        st = bootstrap_pair(a, b)
        print(f"  {label}: Δ={st['diff_mean']:+.3f}  CI=[{st['ci_lo']:+.3f}, {st['ci_hi']:+.3f}]  P(Δ>0)={st['p(diff>0)']:.3f}")

    # Save
    out_dir = ROOT / "outputs/router_loto"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary_v2.json", "w") as f:
        json.dump({
            "n_states": n, "n_tasks": len(tasks),
            "best": {"threshold": thr, "balance": bal, **s},
            "grid": [{"threshold": t, "balance": ba, **sc} for t, ba, sc, _ in grid],
            "bootstrap_router_vs_trivial_target_overlap": bootstrap_pair(router_o, triv_o),
            "bootstrap_router_vs_trivial_strict": bootstrap_pair(router_s, triv_s),
            "bootstrap_router_vs_sft_target_overlap": bootstrap_pair(router_o, sft_o),
            "bootstrap_router_vs_sft_strict": bootstrap_pair(router_s, sft_s),
        }, f, indent=2)
    print(f"\nWrote -> {out_dir}/summary_v2.json")


if __name__ == "__main__":
    main()
