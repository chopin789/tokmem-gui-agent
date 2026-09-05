#!/usr/bin/env python3
"""Evaluate a frozen VERA verifier with scalar candidate-prior transport."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.stats import binomtest

from cuma.vera import transport_candidate_priors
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
    episodes: np.ndarray,
    *,
    seed: int,
    samples: int,
) -> list[float]:
    unique = np.asarray(list(dict.fromkeys(episodes.tolist())))
    grouped = {episode: delta[episodes == episode] for episode in unique}
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        numerator = sum(float(grouped[item].sum()) for item in sampled)
        denominator = sum(len(grouped[item]) for item in sampled)
        values[index] = 100.0 * numerator / denominator
    return np.quantile(values, [0.025, 0.975]).tolist()


def paired_report(
    selected: np.ndarray,
    outcomes: np.ndarray,
    baseline: np.ndarray,
    episodes: np.ndarray,
    *,
    names: list[str],
    seed: int,
    samples: int,
) -> dict:
    realized = outcomes[np.arange(len(outcomes)), selected]
    delta = realized - baseline
    benefit = int(np.sum(delta > 0))
    harm = int(np.sum(delta < 0))
    discordant = benefit + harm
    return {
        **summarize(selected, outcomes, names),
        "delta_successes_vs_best_fixed": int(delta.sum()),
        "delta_pp_vs_best_fixed": float(delta.mean() * 100.0),
        "benefit_harm_vs_best_fixed": [benefit, harm],
        "mcnemar_exact_two_sided_p": (
            float(binomtest(benefit, discordant, 0.5).pvalue)
            if discordant
            else 1.0
        ),
        "episode_cluster_bootstrap_95_delta_pp_vs_best_fixed": cluster_bootstrap(
            delta, episodes, seed=seed, samples=samples
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--smoothing", type=float, default=1.0)
    parser.add_argument("--shift-threshold", type=float, default=0.25)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if not 0 < args.calibration_fraction < 1:
        raise ValueError("calibration fraction must lie in (0,1)")

    bundle = joblib.load(args.verifier)
    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    names = list(bank["candidate_names"])
    if names != bundle["candidate_names"]:
        raise ValueError("candidate names changed after verifier freeze")
    context = bank["state_context"].float().numpy()
    raw_candidates = bank["candidate_features"].float().numpy()
    if context.shape[1] != bundle["state_context_width"]:
        raise ValueError("state-context width changed after verifier freeze")
    if raw_candidates.shape[2] != bundle["raw_candidate_feature_width"]:
        raise ValueError("raw candidate width changed after verifier freeze")
    if any(
        bank["feature_layout"].get(key) != value
        for key, value in bundle["feature_layout"].items()
    ):
        raise ValueError("feature layout changed after verifier freeze")
    candidates = ablate_candidate_features(
        raw_candidates,
        bank["feature_layout"],
        bundle["candidate_ablation"],
    )
    rows = materialize_rows(
        context,
        candidates,
        np.arange(len(context)),
        bundle["feature_set"],
    )
    if rows.shape[1] != bundle["materialized_feature_width"]:
        raise ValueError("materialized feature width changed after verifier freeze")

    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episode_ids = np.asarray(list(map(str, bank["episode_ids"])))
    ordered_episodes = list(dict.fromkeys(episode_ids.tolist()))
    cut = round(len(ordered_episodes) * args.calibration_fraction)
    calibration_episodes = set(ordered_episodes[:cut])
    calibration_indices = np.flatnonzero(np.isin(episode_ids, list(calibration_episodes)))
    test_indices = np.flatnonzero(~np.isin(episode_ids, list(calibration_episodes)))
    calibration_outcomes = outcomes[calibration_indices]
    test_outcomes = outcomes[test_indices]
    test_episodes = episode_ids[test_indices]
    fixed_counts = test_outcomes.sum(axis=0)
    best_fixed_index = int(fixed_counts.argmax())
    best_fixed = test_outcomes[:, best_fixed_index]
    calibration_selected_index = int(calibration_outcomes.sum(axis=0).argmax())

    score_matrices = [
        probability(model, rows).reshape(len(outcomes), len(names))
        for model in bundle["models"]
    ]

    def evaluate_scores(scores: np.ndarray, seed: int) -> dict:
        calibration_scores = torch.from_numpy(scores[calibration_indices])
        target_scores = torch.from_numpy(scores[test_indices])
        transported, offsets = transport_candidate_priors(
            calibration_scores,
            torch.from_numpy(calibration_outcomes),
            target_scores,
            smoothing=args.smoothing,
        )
        uncalibrated = target_scores.argmax(dim=1).numpy()
        selected = transported.argmax(dim=1).numpy()
        mismatch = float(offsets.abs().mean())
        shift_triggered = selected if mismatch > args.shift_threshold else uncalibrated
        atomic = transported[:, :3].argmax(dim=1).numpy()
        prior = (
            calibration_outcomes.sum(axis=0) + args.smoothing
        ) / (len(calibration_outcomes) + 2.0 * args.smoothing)
        bank_vs_atomic = (
            test_outcomes[np.arange(len(test_outcomes)), selected]
            - test_outcomes[np.arange(len(test_outcomes)), atomic]
        )
        return {
            "seed": seed,
            "calibration_empirical_prior": prior.tolist(),
            "calibration_predicted_prior": scores[calibration_indices].mean(axis=0).tolist(),
            "logit_offsets": offsets.numpy().tolist(),
            "mean_absolute_logit_offset": mismatch,
            "shift_threshold": args.shift_threshold,
            "shift_triggered": mismatch > args.shift_threshold,
            "uncalibrated": paired_report(
                uncalibrated,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=1000 + seed,
                samples=args.bootstrap_samples,
            ),
            "prior_transport": paired_report(
                selected,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=2000 + seed,
                samples=args.bootstrap_samples,
            ),
            "shift_triggered_transport": paired_report(
                shift_triggered,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=2500 + seed,
                samples=args.bootstrap_samples,
            ),
            "atomic_restricted": paired_report(
                atomic,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=3000 + seed,
                samples=args.bootstrap_samples,
            ),
            "bank_delta_successes_vs_atomic_restricted": int(bank_vs_atomic.sum()),
            "bank_delta_pp_vs_atomic_restricted": float(bank_vs_atomic.mean() * 100.0),
            "bank_bootstrap_95_delta_pp_vs_atomic_restricted": cluster_bootstrap(
                bank_vs_atomic,
                test_episodes,
                seed=4000 + seed,
                samples=args.bootstrap_samples,
            ),
        }

    runs = [
        evaluate_scores(scores, int(seed))
        for seed, scores in zip(bundle["seeds"], score_matrices)
    ]
    ensemble = evaluate_scores(np.mean(score_matrices, axis=0), 172943)
    rates = np.asarray(
        [run["prior_transport"]["success_rate"] for run in runs], dtype=np.float64
    )
    deltas = np.asarray(
        [run["prior_transport"]["delta_pp_vs_best_fixed"] for run in runs],
        dtype=np.float64,
    )
    report = {
        "schema_version": "vera-frozen-prior-transport-v1",
        "status": "post-hoc adaptation experiment; does not replace the no-calibration frozen result",
        "method": (
            "candidate-wise logit prior transport with fixed Laplace smoothing; "
            "no target feature-model fitting"
        ),
        "verifier": str(args.verifier.resolve()),
        "verifier_sha256": sha256(args.verifier),
        "bank": str(args.bank.resolve()),
        "bank_sha256": sha256(args.bank),
        "calibration_fraction": args.calibration_fraction,
        "smoothing": args.smoothing,
        "shift_threshold": args.shift_threshold,
        "split": {
            "calibration_states": len(calibration_indices),
            "calibration_episodes": len(calibration_episodes),
            "test_states": len(test_indices),
            "test_episodes": len(set(test_episodes.tolist())),
        },
        "best_fixed": {
            "name": names[best_fixed_index],
            "success_count": int(fixed_counts[best_fixed_index]),
            "success_rate": float(best_fixed.mean()),
        },
        "calibration_selected_fixed": {
            "name": names[calibration_selected_index],
            "test_success_count": int(fixed_counts[calibration_selected_index]),
            "test_success_rate": float(
                test_outcomes[:, calibration_selected_index].mean()
            ),
        },
        "test_atomic_oracle": float(test_outcomes[:, :3].max(axis=1).mean()),
        "test_bank_oracle": float(test_outcomes.max(axis=1).mean()),
        "runs": runs,
        "seed_mean": {
            "success_rate": float(rates.mean()),
            "success_rate_sample_std": float(rates.std(ddof=1)),
            "delta_pp_vs_best_fixed": float(deltas.mean()),
            "delta_pp_vs_best_fixed_sample_std": float(deltas.std(ddof=1)),
            "positive_seeds": int(np.sum(deltas > 0)),
        },
        "ensemble": ensemble,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
