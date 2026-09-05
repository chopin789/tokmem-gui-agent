#!/usr/bin/env python3
"""Apply the preregistered pooled gate to frozen FAV target evaluations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from summarize_vera_multiseed import clustered_interval
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.summarize_vera_multiseed import clustered_interval


def seed_averaged_deltas(
    outcomes: np.ndarray,
    reports: list[dict[str, Any]],
    *,
    method_variant: str,
    baseline_variant: str,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if not reports:
        raise ValueError("at least one seed report is required")
    if len({int(report["seed"]) for report in reports}) != len(reports):
        raise ValueError("seed reports must have unique seeds")
    state_deltas = []
    runs = []
    rows = np.arange(len(outcomes))
    for report in reports:
        method = np.asarray(report["selections"][method_variant], dtype=np.int64)
        baseline = np.asarray(report["selections"][baseline_variant], dtype=np.int64)
        if len(method) != len(outcomes) or len(baseline) != len(outcomes):
            raise ValueError("selection length does not match target bank")
        delta = outcomes[rows, method] - outcomes[rows, baseline]
        state_deltas.append(delta)
        runs.append(
            {
                "seed": int(report["seed"]),
                "method_success_count": int(outcomes[rows, method].sum()),
                "baseline_success_count": int(outcomes[rows, baseline].sum()),
                "delta_successes": int(delta.sum()),
                "delta_pp": float(100.0 * delta.mean()),
                "benefit_harm": [
                    int(np.sum(delta > 0)),
                    int(np.sum(delta < 0)),
                ],
            }
        )
    return np.stack(state_deltas, axis=0).mean(axis=0), runs


def gate_decision(mean_delta_pp: float, interval: list[float]) -> str:
    if mean_delta_pp <= 0.0:
        return "FAIL"
    if interval[0] > 0.0:
        return "PASS"
    return "BORDERLINE"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--method-variant", default="fav_closed_argmax")
    parser.add_argument("--baseline-variant", default="fav_generated_argmax")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=87087)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episodes = np.asarray(list(map(str, bank["episode_ids"])))
    reports = [json.loads(path.read_text()) for path in args.result]
    averaged_delta, runs = seed_averaged_deltas(
        outcomes,
        reports,
        method_variant=args.method_variant,
        baseline_variant=args.baseline_variant,
    )
    interval = clustered_interval(
        averaged_delta,
        episodes,
        seed=args.bootstrap_seed,
        samples=args.bootstrap_samples,
    )
    mean_delta_pp = float(100.0 * averaged_delta.mean())
    payload = {
        "schema_version": "vera-frozen-multiseed-gate-v1",
        "method_variant": args.method_variant,
        "baseline_variant": args.baseline_variant,
        "states": len(outcomes),
        "episodes": len(set(episodes.tolist())),
        "seeds": [int(report["seed"]) for report in reports],
        "runs": runs,
        "pooled_seed_averaged": {
            "delta_pp": mean_delta_pp,
            "episode_cluster_bootstrap_95_delta_pp": interval,
            "positive_seeds": int(sum(run["delta_pp"] > 0.0 for run in runs)),
        },
        "decision": gate_decision(mean_delta_pp, interval),
        "decision_rule": {
            "PASS": "mean delta > 0 and pooled interval lower bound > 0",
            "BORDERLINE": "mean delta > 0 and pooled interval includes 0",
            "FAIL": "mean delta <= 0",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
