#!/usr/bin/env python3
"""Pair frozen generated/closed verifier selections on one target bank."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_vera_frozen import cluster_bootstrap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--closed-result", type=Path, required=True)
    parser.add_argument("--generated-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episodes = np.asarray(list(map(str, bank["episode_ids"])))
    names = list(bank["candidate_names"])
    grammar_count = len(bank.get("grammar_candidates", []))
    generated_count = len(names) - grammar_count
    if grammar_count < 2:
        raise ValueError("closed bank must contain HOME and RECENT grammar candidates")

    closed_report = json.loads(args.closed_result.read_text())
    generated_report = json.loads(args.generated_result.read_text())
    closed_by_seed = {int(row["seed"]): row for row in closed_report["variants"]}
    generated_by_seed = {int(row["seed"]): row for row in generated_report["variants"]}
    if closed_by_seed.keys() != generated_by_seed.keys():
        raise ValueError("frozen result seeds do not align")

    home_or_recent = outcomes[
        :, generated_count : generated_count + 2
    ].max(axis=1).astype(bool)
    masks = {
        "all": np.ones(len(outcomes), dtype=bool),
        "home_or_recent": home_or_recent,
        "not_home_or_recent": ~home_or_recent,
    }
    runs = []
    for seed in sorted(closed_by_seed):
        closed_selected = np.asarray(
            closed_by_seed[seed]["selected_indices"], dtype=np.int64
        )
        generated_selected = np.asarray(
            generated_by_seed[seed]["selected_indices"], dtype=np.int64
        )
        if closed_selected.shape != (len(outcomes),):
            raise ValueError("closed selections do not align with target bank")
        if generated_selected.shape != (len(outcomes),):
            raise ValueError("generated selections do not align with target bank")
        closed = outcomes[np.arange(len(outcomes)), closed_selected]
        generated = outcomes[np.arange(len(outcomes)), generated_selected]
        delta = closed - generated
        strata = {}
        for name, mask in masks.items():
            values = delta[mask]
            strata[name] = {
                "states": int(mask.sum()),
                "generated_success_rate": float(generated[mask].mean()),
                "closed_success_rate": float(closed[mask].mean()),
                "delta_successes": int(values.sum()),
                "delta_pp": float(values.mean() * 100.0),
                "benefit_harm": [
                    int(np.sum(values > 0)),
                    int(np.sum(values < 0)),
                ],
                "episode_cluster_bootstrap_95_delta_pp": cluster_bootstrap(
                    values, episodes[mask].tolist(), seed
                ),
            }
        runs.append({"seed": seed, "strata": strata})

    report = {
        "schema_version": "vera-frozen-grammar-closure-analysis-v1",
        "states": len(outcomes),
        "episodes": len(set(episodes.tolist())),
        "generated_candidates": generated_count,
        "grammar_candidates": grammar_count,
        "runs": runs,
        "mean_delta_pp": {
            name: float(np.mean([run["strata"][name]["delta_pp"] for run in runs]))
            for name in masks
        },
        "all_seed_intervals_positive": {
            name: all(
                run["strata"][name]["episode_cluster_bootstrap_95_delta_pp"][0] > 0
                for run in runs
            )
            for name in masks
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
