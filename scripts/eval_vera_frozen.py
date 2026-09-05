#!/usr/bin/env python3
"""Evaluate a serialized VERA verifier on a prospectively generated bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from pilot_vera_candidate_bank import (
    ablate_candidate_features,
    materialize_rows,
    probability,
    summarize,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cluster_bootstrap(
    delta: np.ndarray,
    episodes: list[str],
    seed: int,
    samples: int = 20000,
    chunk_size: int = 512,
) -> list[float]:
    """Bootstrap episodes while retaining state-weighted success-rate deltas.

    Resampling an episode repeats all of its states.  Therefore each replicate can
    be computed from per-episode sums and counts without repeatedly concatenating
    state-level arrays.  Chunking bounds peak memory on full GUI-Odyssey.
    """
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 1 or len(delta) != len(episodes):
        raise ValueError("delta and episodes must be aligned one-dimensional arrays")
    if not episodes:
        raise ValueError("cluster bootstrap requires at least one episode")
    if samples <= 0 or chunk_size <= 0:
        raise ValueError("samples and chunk_size must be positive")

    episode_to_index: dict[str, int] = {}
    inverse = np.empty(len(episodes), dtype=np.int64)
    for state_index, episode in enumerate(episodes):
        if episode not in episode_to_index:
            episode_to_index[episode] = len(episode_to_index)
        inverse[state_index] = episode_to_index[episode]
    episode_count = len(episode_to_index)
    sums = np.bincount(inverse, weights=delta, minlength=episode_count)
    counts = np.bincount(inverse, minlength=episode_count).astype(np.float64)

    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=np.float64)
    for start in range(0, samples, chunk_size):
        stop = min(start + chunk_size, samples)
        sampled = rng.choice(
            episode_count,
            size=(stop - start, episode_count),
            replace=True,
        )
        values[start:stop] = (
            sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1) * 100.0
        )
    return np.quantile(values, [0.025, 0.975]).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bundle = joblib.load(args.verifier)
    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    names = list(bank["candidate_names"])
    context = bank["state_context"].float().numpy()
    raw_candidates = bank["candidate_features"].float().numpy()
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episodes = np.asarray(list(map(str, bank["episode_ids"])))
    if bundle["schema_version"] not in {
        "vera-frozen-verifier-v1",
        "vera-frozen-verifier-v2",
    }:
        raise ValueError("unsupported verifier bundle")
    if names != bundle["candidate_names"]:
        raise ValueError("candidate names changed after verifier freeze")
    if context.shape[1] != bundle["state_context_width"]:
        raise ValueError("state-context layout changed after verifier freeze")
    expected_raw_width = bundle.get(
        "raw_candidate_feature_width", bundle["candidate_feature_width"]
    )
    if raw_candidates.shape[2] != expected_raw_width:
        raise ValueError("raw candidate-feature layout changed after verifier freeze")
    if "feature_layout" in bundle:
        frozen_layout = bundle["feature_layout"]
        target_layout = bank["feature_layout"]
        if any(target_layout.get(key) != value for key, value in frozen_layout.items()):
            raise ValueError("feature layout changed after verifier freeze")
    feature_set = bundle.get("feature_set", "context-candidate")
    candidate_ablation = bundle.get("candidate_ablation", "none")
    candidates = ablate_candidate_features(
        raw_candidates,
        bank["feature_layout"],
        candidate_ablation,
    )
    if candidates.shape[2] != bundle["candidate_feature_width"]:
        raise ValueError("effective candidate-feature layout changed after verifier freeze")
    rows = materialize_rows(
        context,
        candidates,
        np.arange(len(outcomes)),
        feature_set,
    )
    if rows.shape[1] != bundle.get("materialized_feature_width", rows.shape[1]):
        raise ValueError("materialized feature width changed after verifier freeze")

    fixed_counts = outcomes.sum(axis=0)
    best_fixed_index = int(fixed_counts.argmax())
    best_fixed_outcomes = outcomes[:, best_fixed_index]

    variants = []
    for seed, model in zip(bundle["seeds"], bundle["models"]):
        scores = probability(model, rows).reshape(len(outcomes), len(names))
        selected = scores.argmax(axis=1)
        summary = summarize(selected, outcomes, names)
        delta = outcomes[np.arange(len(outcomes)), selected] - outcomes[:, 1]
        summary["episode_cluster_bootstrap_95_delta_pp"] = cluster_bootstrap(
            delta, episodes.tolist(), seed
        )
        summary["mcnemar_benefit_harm"] = [
            int(np.sum(delta > 0)), int(np.sum(delta < 0))
        ]
        summary["seed"] = seed
        summary["selected_indices"] = selected.tolist()
        delta_best = (
            outcomes[np.arange(len(outcomes)), selected] - best_fixed_outcomes
        )
        summary["delta_successes_vs_best_fixed"] = int(delta_best.sum())
        summary["delta_pp_vs_best_fixed"] = float(delta_best.mean() * 100.0)
        summary["episode_cluster_bootstrap_95_delta_pp_vs_best_fixed"] = (
            cluster_bootstrap(delta_best, episodes.tolist(), seed)
        )
        summary["mcnemar_benefit_harm_vs_best_fixed"] = [
            int(np.sum(delta_best > 0)), int(np.sum(delta_best < 0))
        ]

        atomic_selected = scores[:, :3].argmax(axis=1)
        atomic_summary = summarize(atomic_selected, outcomes, names)
        atomic_summary["selected_indices"] = atomic_selected.tolist()
        bank_vs_atomic = (
            outcomes[np.arange(len(outcomes)), selected]
            - outcomes[np.arange(len(outcomes)), atomic_selected]
        )
        atomic_summary["bank_delta_successes"] = int(bank_vs_atomic.sum())
        atomic_summary["bank_delta_pp"] = float(bank_vs_atomic.mean() * 100.0)
        atomic_summary["bank_episode_cluster_bootstrap_95_delta_pp"] = (
            cluster_bootstrap(bank_vs_atomic, episodes.tolist(), seed)
        )
        summary["atomic_restricted"] = atomic_summary
        variants.append(summary)
    deltas = np.asarray([row["delta_pp_vs_P"] for row in variants])
    rates = np.asarray([row["success_rate"] for row in variants])
    report = {
        "schema_version": "vera-prospective-evaluation-v1",
        "protocol": (
            f"verifier serialized on {bundle['training_states']} training states before "
            "target-bank evaluation; argmax without target calibration"
        ),
        "feature_set": feature_set,
        "candidate_ablation": candidate_ablation,
        "verifier": str(args.verifier.resolve()),
        "verifier_sha256": sha256(args.verifier),
        "target_bank": str(args.bank.resolve()),
        "target_bank_sha256": sha256(args.bank),
        "states": len(outcomes),
        "episodes": len(set(episodes.tolist())),
        "fixed_P": summarize(np.ones(len(outcomes), dtype=np.int64), outcomes, names),
        "fixed_candidates": {
            name: {
                "success_count": int(outcomes[:, index].sum()),
                "success_rate": float(outcomes[:, index].mean()),
            }
            for index, name in enumerate(names)
        },
        "best_fixed": {
            "name": names[best_fixed_index],
            "success_count": int(fixed_counts[best_fixed_index]),
            "success_rate": float(outcomes[:, best_fixed_index].mean()),
        },
        "atomic_oracle": float(outcomes[:, :3].max(axis=1).mean()),
        "bank_oracle": float(outcomes.max(axis=1).mean()),
        "variants": variants,
        "mean": {
            "success_rate": float(rates.mean()),
            "success_rate_sample_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
            "delta_pp_vs_P": float(deltas.mean()),
            "delta_pp_sample_std": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
            "positive_seeds": int(np.sum(deltas > 0)),
        },
    }
    best_deltas = np.asarray(
        [row["delta_pp_vs_best_fixed"] for row in variants], dtype=np.float64
    )
    bank_atomic_deltas = np.asarray(
        [row["atomic_restricted"]["bank_delta_pp"] for row in variants],
        dtype=np.float64,
    )
    report["mean"]["delta_pp_vs_best_fixed"] = float(best_deltas.mean())
    report["mean"]["delta_pp_vs_best_fixed_sample_std"] = (
        float(best_deltas.std(ddof=1)) if len(best_deltas) > 1 else 0.0
    )
    report["mean"]["bank_delta_pp_vs_atomic_restricted"] = float(
        bank_atomic_deltas.mean()
    )
    report["mean"]["bank_delta_pp_vs_atomic_restricted_sample_std"] = (
        float(bank_atomic_deltas.std(ddof=1))
        if len(bank_atomic_deltas) > 1
        else 0.0
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
