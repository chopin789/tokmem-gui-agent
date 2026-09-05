#!/usr/bin/env python3
"""Aggregate grammar-closure OOF runs with paired episode uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

try:
    from summarize_vera_multiseed import clustered_interval
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.summarize_vera_multiseed import clustered_interval


def decision_arrays(report: dict, states: int) -> tuple[np.ndarray, np.ndarray]:
    """Return baseline and closure outcomes after checking full OOF coverage."""

    decisions = sorted(report["decisions"], key=lambda row: int(row["source_index"]))
    indices = [int(row["source_index"]) for row in decisions]
    if indices != list(range(states)):
        raise ValueError("closure report does not cover every state exactly once")
    baseline = np.asarray(
        [int(row["baseline_success"]) for row in decisions], dtype=np.int64
    )
    closure = np.asarray(
        [int(row["closure_success"]) for row in decisions], dtype=np.int64
    )
    return baseline, closure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    episodes = np.asarray(list(map(str, bank["episode_ids"])))
    states = len(episodes)
    runs = []
    for path in args.result:
        report = json.loads(path.read_text())
        baseline, closure = decision_arrays(report, states)
        delta = closure - baseline
        benefit = int(np.sum(delta > 0))
        harm = int(np.sum(delta < 0))
        discordant = benefit + harm
        runs.append(
            {
                "seed": int(report["seed"]),
                "states": states,
                "episodes": len(set(episodes.tolist())),
                "baseline_success_count": int(baseline.sum()),
                "baseline_success_rate": float(baseline.mean()),
                "closure_success_count": int(closure.sum()),
                "closure_success_rate": float(closure.mean()),
                "delta_successes": int(delta.sum()),
                "delta_pp": float(delta.mean() * 100.0),
                "benefit_harm": [benefit, harm],
                "mcnemar_exact_two_sided_p": (
                    float(binomtest(benefit, discordant, 0.5).pvalue)
                    if discordant
                    else 1.0
                ),
                "episode_cluster_bootstrap_95_delta_pp": clustered_interval(
                    delta,
                    episodes,
                    seed=20000 + int(report["seed"]),
                    samples=args.bootstrap_samples,
                ),
                "primitive_selections": int(report["closure"]["primitive_selections"]),
                "result": str(path.resolve()),
            }
        )

    rates = np.asarray([run["closure_success_rate"] for run in runs])
    deltas = np.asarray([run["delta_pp"] for run in runs])
    payload = {
        "schema_version": "vera-primitive-closure-summary-v1",
        "comparison": "calibration-gated grammar closure vs nested OOF generated-bank verifier",
        "runs": runs,
        "mean": {
            "closure_success_rate": float(rates.mean()),
            "closure_success_rate_sample_std": (
                float(rates.std(ddof=1)) if len(rates) > 1 else 0.0
            ),
            "delta_pp": float(deltas.mean()),
            "delta_pp_sample_std": (
                float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0
            ),
            "positive_seeds": int(np.sum(deltas > 0)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
