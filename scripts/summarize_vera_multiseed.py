#!/usr/bin/env python3
"""Aggregate VERA seed runs with episode-clustered paired uncertainty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest


def clustered_interval(
    delta: np.ndarray,
    episodes: np.ndarray,
    *,
    seed: int,
    samples: int,
) -> list[float]:
    unique = np.asarray(list(dict.fromkeys(episodes.tolist())))
    episode_sums = np.asarray(
        [delta[episodes == episode].sum() for episode in unique], dtype=np.float64
    )
    episode_sizes = np.asarray(
        [np.sum(episodes == episode) for episode in unique], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=np.float64)
    # Draw in bounded chunks.  This is the same episode-cluster bootstrap as
    # the scalar implementation, but avoids millions of Python dictionary
    # lookups on full benchmark summaries.
    chunk_size = 1024
    for start in range(0, samples, chunk_size):
        stop = min(start + chunk_size, samples)
        selected = rng.integers(
            0, len(unique), size=(stop - start, len(unique))
        )
        numerator = episode_sums[selected].sum(axis=1)
        denominator = episode_sizes[selected].sum(axis=1)
        values[start:stop] = 100.0 * numerator / denominator
    return np.quantile(values, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--variant", default="argmax")
    parser.add_argument(
        "--baseline",
        choices=("P", "best-fixed", "train-selected-fixed", "calibration-selected-fixed"),
        default="best-fixed",
    )
    parser.add_argument(
        "--baseline-variant",
        help="paired selection variant from each report; overrides --baseline",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    names = list(bank["candidate_names"])
    episode_ids = np.asarray(list(map(str, bank["episode_ids"])))
    reports = [json.loads(path.read_text()) for path in args.result]
    runs = []
    evaluation_indices = None
    for path, report in zip(args.result, reports):
        indices = np.asarray(report.get("test_indices", list(range(len(outcomes)))), dtype=np.int64)
        if evaluation_indices is None:
            evaluation_indices = indices
        elif not np.array_equal(evaluation_indices, indices):
            raise ValueError("seed reports evaluate different state sets")
        selected = np.asarray(report["selections"][args.variant], dtype=np.int64)
        if len(selected) != len(indices):
            raise ValueError(f"{path}: selection length does not match evaluation indices")
        local_outcomes = outcomes[indices]
        if args.baseline_variant:
            baseline_selected = np.asarray(
                report["selections"][args.baseline_variant], dtype=np.int64
            )
            if len(baseline_selected) != len(indices):
                raise ValueError(f"{path}: baseline selection length mismatch")
            baseline_name = args.baseline_variant
            baseline = local_outcomes[np.arange(len(indices)), baseline_selected]
        elif args.baseline == "P":
            baseline_index = names.index("P")
            baseline_name = names[baseline_index]
            baseline = local_outcomes[:, baseline_index]
        elif args.baseline == "best-fixed":
            baseline_index = int(local_outcomes.sum(axis=0).argmax())
            baseline_name = names[baseline_index]
            baseline = local_outcomes[:, baseline_index]
        else:
            key = args.baseline.replace("-", "_")
            baseline_index = names.index(str(report[key]["name"]))
            baseline_name = names[baseline_index]
            baseline = local_outcomes[:, baseline_index]
        realized = local_outcomes[np.arange(len(indices)), selected]
        delta = realized - baseline
        benefit = int(np.sum(delta > 0))
        harm = int(np.sum(delta < 0))
        discordant = benefit + harm
        runs.append(
            {
                "seed": int(report["seed"]),
                "states": len(indices),
                "episodes": len(set(episode_ids[indices].tolist())),
                "success_count": int(realized.sum()),
                "success_rate": float(realized.mean()),
                "baseline_name": baseline_name,
                "baseline_success_count": int(baseline.sum()),
                "baseline_success_rate": float(baseline.mean()),
                "delta_successes": int(delta.sum()),
                "delta_pp": float(delta.mean() * 100),
                "benefit_harm": [benefit, harm],
                "mcnemar_exact_two_sided_p": (
                    float(binomtest(benefit, discordant, 0.5).pvalue) if discordant else 1.0
                ),
                "episode_cluster_bootstrap_95_delta_pp": clustered_interval(
                    delta,
                    episode_ids[indices],
                    seed=10000 + int(report["seed"]),
                    samples=args.bootstrap_samples,
                ),
                "atomic_selections": int(np.sum(selected < 3)),
                "joint_selections": int(np.sum(selected >= 3)),
                "result": str(path.resolve()),
            }
        )
    rates = np.asarray([run["success_rate"] for run in runs])
    deltas = np.asarray([run["delta_pp"] for run in runs])
    payload = {
        "schema_version": "vera-multiseed-summary-v1",
        "variant": args.variant,
        "baseline": args.baseline_variant or args.baseline,
        "bank": str(args.bank.resolve()),
        "runs": runs,
        "mean": {
            "success_rate": float(rates.mean()),
            "success_rate_sample_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
            "delta_pp": float(deltas.mean()),
            "delta_pp_sample_std": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
            "positive_seeds": int(np.sum(deltas > 0)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
