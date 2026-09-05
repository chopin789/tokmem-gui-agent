#!/usr/bin/env python3
"""Paired comparison of two aligned VERA OOF selection reports."""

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


def selected_outcomes(
    report: dict, variant: str, outcomes: np.ndarray
) -> np.ndarray:
    if "decisions" in report:
        if variant not in {"baseline", "closure"}:
            raise ValueError("decision reports expose only baseline or closure")
        decisions = sorted(
            report["decisions"], key=lambda row: int(row["source_index"])
        )
        if [int(row["source_index"]) for row in decisions] != list(
            range(len(outcomes))
        ):
            raise ValueError("decision report does not have full aligned coverage")
        return np.asarray(
            [int(row[f"{variant}_success"]) for row in decisions], dtype=np.int64
        )
    indices = np.asarray(
        report.get("test_indices", list(range(len(outcomes)))), dtype=np.int64
    )
    if not np.array_equal(indices, np.arange(len(outcomes))):
        raise ValueError("comparison currently requires full aligned OOF coverage")
    selected = np.asarray(report["selections"][variant], dtype=np.int64)
    if len(selected) != len(outcomes):
        raise ValueError("selection length does not match bank")
    if np.any(selected < 0) or np.any(selected >= outcomes.shape[1]):
        raise ValueError("selection references a candidate absent from the bank")
    return outcomes[np.arange(len(outcomes)), selected]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument(
        "--baseline-result", type=Path, action="append", required=True
    )
    parser.add_argument("--variant", default="argmax")
    parser.add_argument("--baseline-variant", default="argmax")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if len(args.result) != len(args.baseline_result):
        raise ValueError("result and baseline-result counts differ")
    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episodes = np.asarray(list(map(str, bank["episode_ids"])))
    runs = []
    for result_path, baseline_path in zip(args.result, args.baseline_result):
        report = json.loads(result_path.read_text())
        baseline_report = json.loads(baseline_path.read_text())
        if int(report["seed"]) != int(baseline_report["seed"]):
            raise ValueError("paired reports use different seeds")
        realized = selected_outcomes(report, args.variant, outcomes)
        baseline = selected_outcomes(
            baseline_report, args.baseline_variant, outcomes
        )
        delta = realized - baseline
        benefit = int(np.sum(delta > 0))
        harm = int(np.sum(delta < 0))
        discordant = benefit + harm
        seed = int(report["seed"])
        runs.append(
            {
                "seed": seed,
                "states": len(outcomes),
                "episodes": len(set(episodes.tolist())),
                "success_count": int(realized.sum()),
                "success_rate": float(realized.mean()),
                "baseline_success_count": int(baseline.sum()),
                "baseline_success_rate": float(baseline.mean()),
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
                    seed=30000 + seed,
                    samples=args.bootstrap_samples,
                ),
                "result": str(result_path.resolve()),
                "baseline_result": str(baseline_path.resolve()),
            }
        )
    rates = np.asarray([run["success_rate"] for run in runs])
    deltas = np.asarray([run["delta_pp"] for run in runs])
    payload = {
        "schema_version": "vera-paired-oof-comparison-v1",
        "variant": args.variant,
        "baseline_variant": args.baseline_variant,
        "runs": runs,
        "mean": {
            "success_rate": float(rates.mean()),
            "success_rate_sample_std": (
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
