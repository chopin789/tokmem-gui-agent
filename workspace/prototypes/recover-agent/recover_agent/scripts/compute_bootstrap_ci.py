#!/usr/bin/env python3
"""
Compute 95% bootstrap confidence intervals for RecoverAgent eval metrics.

Reads per-state results from each milestone's output directory, resamples
1000 times, and prints a formatted table with mean [CI_low, CI_high].

Usage:
    python recover_agent/scripts/compute_bootstrap_ci.py
"""

import json
import numpy as np
from pathlib import Path

N_BOOTSTRAP = 1000
CI_ALPHA = 0.05  # 95% CI
SEED = 42

# Milestone result files and their formats
MILESTONES = {
    "M2 (SFT)": {
        "path": "outputs/m2_eval_v2/eval_details.jsonl",
        "format": "jsonl",
    },
    "M3 (Full System)": {
        "path": "outputs/m3_full_system/full_system_results.json",
        "format": "json_per_state",
    },
    "M4 (Oracle Trigger)": {
        "path": "outputs/m4_oracle_trigger/oracle_trigger_results.json",
        "format": "json_per_state",
    },
    "M5 (E2E Mind2Web)": {
        "path": "outputs/m5_e2e_mind2web/e2e_results.json",
        "format": "json_per_state",
    },
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def load_per_state_results(milestone_cfg: dict) -> dict[int, list[dict]]:
    """Load per-state results grouped by budget.

    Returns: {budget: [list of per-state result dicts]}
    """
    fpath = PROJECT_ROOT / milestone_cfg["path"]
    if not fpath.exists():
        print(f"  WARNING: {fpath} not found, skipping.")
        return {}

    fmt = milestone_cfg["format"]
    records = []

    if fmt == "jsonl":
        with open(fpath) as f:
            for line in f:
                records.append(json.loads(line))
    elif fmt == "json_per_state":
        with open(fpath) as f:
            data = json.load(f)
        records = data.get("per_state", [])
    else:
        raise ValueError(f"Unknown format: {fmt}")

    # Group by budget
    by_budget: dict[int, list[dict]] = {}
    for r in records:
        b = r.get("budget", 5)
        by_budget.setdefault(b, []).append(r)
    return by_budget


def bootstrap_ci(values: np.ndarray, n_bootstrap: int = N_BOOTSTRAP,
                 alpha: float = CI_ALPHA, rng: np.random.Generator = None) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via percentile bootstrap."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)

    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        boot_means[i] = sample.mean()

    mean = values.mean()
    ci_low = np.percentile(boot_means, 100 * alpha / 2)
    ci_high = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(mean), float(ci_low), float(ci_high)


def main():
    rng = np.random.default_rng(SEED)

    all_rows = []  # (milestone, metric_name, budget, mean, ci_low, ci_high)

    for milestone_name, cfg in MILESTONES.items():
        print(f"\nProcessing {milestone_name} ...")
        by_budget = load_per_state_results(cfg)

        if not by_budget:
            continue

        for budget in sorted(by_budget.keys()):
            results = by_budget[budget]

            # Recovery@K: fraction of successful states
            successes = np.array([1.0 if r.get("success", False) else 0.0 for r in results])
            rec_mean, rec_lo, rec_hi = bootstrap_ci(successes * 100, rng=rng)
            all_rows.append((milestone_name, "Recovery", budget, rec_mean, rec_lo, rec_hi))

            # Progress@K: mean progress_retained
            progress = np.array([r.get("progress_retained", 0.0) for r in results])
            prog_mean, prog_lo, prog_hi = bootstrap_ci(progress, rng=rng)
            all_rows.append((milestone_name, "Progress", budget, prog_mean, prog_lo, prog_hi))

    # Print formatted table
    print("\n" + "=" * 85)
    print(f"{'Milestone':<22} {'Metric':<12} {'K':>3}   {'Mean':>7}   {'95% CI':>20}")
    print("=" * 85)

    current_milestone = None
    for milestone, metric, budget, mean, ci_lo, ci_hi in all_rows:
        if milestone != current_milestone:
            if current_milestone is not None:
                print("-" * 85)
            current_milestone = milestone

        if metric == "Recovery":
            mean_str = f"{mean:5.1f}%"
            ci_str = f"[{ci_lo:5.1f}%, {ci_hi:5.1f}%]"
        else:
            mean_str = f"{mean:.3f}"
            ci_str = f"[{ci_lo:.3f}, {ci_hi:.3f}]"

        print(f"{milestone:<22} {metric+'@'+str(budget):<12} {budget:>3}   {mean_str:>7}   {ci_str:>20}")

    print("=" * 85)
    print(f"\nBootstrap resamples: {N_BOOTSTRAP}, CI level: {100*(1-CI_ALPHA):.0f}%")


if __name__ == "__main__":
    main()
