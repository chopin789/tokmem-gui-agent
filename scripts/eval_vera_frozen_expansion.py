#!/usr/bin/env python3
"""Evaluate frozen VERA prior transport plus a target-blind expansion gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from cuma.vera import transport_candidate_priors
from eval_vera_frozen_prior_transport import cluster_bootstrap, paired_report, sha256
from eval_vera_staged_bank_oof import (
    atomic_gate_features,
    calibrated_expansion_mask,
    expansion_mask,
    staged_selection,
)
from pilot_vera_candidate_bank import (
    ablate_candidate_features,
    materialize_rows,
    probability,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument(
        "--calibration-seed",
        type=int,
        help=(
            "optionally sample complete calibration episodes with a fixed seed; "
            "the default preserves the original ordered-prefix protocol"
        ),
    )
    parser.add_argument("--smoothing", type=float, default=1.0)
    parser.add_argument("--shift-threshold", type=float, default=0.25)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()
    if not 0.0 < args.calibration_fraction < 1.0:
        raise ValueError("calibration fraction must lie in (0, 1)")

    verifier = joblib.load(args.verifier)
    gate = joblib.load(args.gate)
    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    names = list(bank["candidate_names"])
    if names != list(verifier["candidate_names"]) or names != list(gate["candidate_names"]):
        raise ValueError("candidate schema differs from frozen artifacts")
    if gate["source_verifier_sha256"] != sha256(args.verifier):
        raise ValueError("gate was not trained against the supplied verifier")
    context = bank["state_context"].float().numpy()
    raw_candidates = bank["candidate_features"].float().numpy()
    candidates = ablate_candidate_features(
        raw_candidates, bank["feature_layout"], verifier["candidate_ablation"]
    )
    rows = materialize_rows(
        context, candidates, np.arange(len(context)), verifier["feature_set"]
    )
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    episode_ids = np.asarray(list(map(str, bank["episode_ids"])))
    ordered_episodes = list(dict.fromkeys(episode_ids.tolist()))
    cut = round(len(ordered_episodes) * args.calibration_fraction)
    if args.calibration_seed is None:
        calibration_episode_list = ordered_episodes[:cut]
        calibration_policy = "ordered-prefix"
    else:
        rng = np.random.default_rng(args.calibration_seed)
        positions = rng.permutation(len(ordered_episodes))[:cut]
        calibration_episode_list = [ordered_episodes[int(position)] for position in positions]
        calibration_policy = "seeded-random-complete-episodes"
    calibration_episodes = set(calibration_episode_list)
    calibration = np.flatnonzero(np.isin(episode_ids, list(calibration_episodes)))
    test = np.flatnonzero(~np.isin(episode_ids, list(calibration_episodes)))
    calibration_outcomes = outcomes[calibration]
    test_outcomes = outcomes[test]
    test_episodes = episode_ids[test]
    fixed_counts = test_outcomes.sum(axis=0)
    best_fixed_index = int(fixed_counts.argmax())
    best_fixed = test_outcomes[:, best_fixed_index]
    score_matrices = [
        probability(model, rows).reshape(len(outcomes), len(names))
        for model in verifier["models"]
    ]

    def evaluate(
        scores: np.ndarray,
        gate_models: list,
        *,
        seed: int,
    ) -> dict:
        transported, offsets = transport_candidate_priors(
            torch.from_numpy(scores[calibration]),
            torch.from_numpy(calibration_outcomes),
            torch.from_numpy(scores[test]),
            smoothing=args.smoothing,
        )
        mismatch = float(offsets.abs().mean())
        active_scores = (
            transported.numpy()
            if mismatch > args.shift_threshold
            else scores[test]
        )
        active_calibration_scores, _ = transport_candidate_priors(
            torch.from_numpy(scores[calibration]),
            torch.from_numpy(calibration_outcomes),
            torch.from_numpy(scores[calibration]),
            smoothing=args.smoothing,
        )
        active_calibration_scores = (
            active_calibration_scores.numpy()
            if mismatch > args.shift_threshold
            else scores[calibration]
        )
        gate_features = atomic_gate_features(
            active_scores, candidates[test], bank["feature_layout"]
        )
        calibration_gate_features = atomic_gate_features(
            active_calibration_scores,
            candidates[calibration],
            bank["feature_layout"],
        )
        gate_probabilities = np.mean(
            [probability(model, gate_features) for model in gate_models], axis=0
        )
        calibration_gate_probabilities = np.mean(
            [
                probability(model, calibration_gate_features)
                for model in gate_models
            ],
            axis=0,
        )
        expand, value_threshold = calibrated_expansion_mask(
            calibration_gate_probabilities,
            gate_probabilities,
            float(gate["expansion_budget"]),
        )
        selected = staged_selection(active_scores, expand)
        full = active_scores.argmax(axis=1)
        full_realized = test_outcomes[np.arange(len(test)), full]
        selected_realized = test_outcomes[np.arange(len(test)), selected]
        delta_vs_full = selected_realized - full_realized
        return {
            "seed": seed,
            "mean_absolute_logit_offset": mismatch,
            "shift_threshold": args.shift_threshold,
            "shift_triggered": mismatch > args.shift_threshold,
            "expansion_budget": float(gate["expansion_budget"]),
            "calibration_value_threshold": value_threshold,
            "expanded_states": int(expand.sum()),
            "expansion_rate": float(expand.mean()),
            "drafts_per_state": float(3.0 + 9.0 * expand.mean()),
            "draft_reduction_vs_full_bank": float(
                1.0 - (3.0 + 9.0 * expand.mean()) / 12.0
            ),
            "value_gated": paired_report(
                selected,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=5000 + seed,
                samples=args.bootstrap_samples,
            ),
            "full_v3": paired_report(
                full,
                test_outcomes,
                best_fixed,
                test_episodes,
                names=names,
                seed=6000 + seed,
                samples=args.bootstrap_samples,
            ),
            "delta_successes_vs_full_v3": int(delta_vs_full.sum()),
            "delta_pp_vs_full_v3": float(delta_vs_full.mean() * 100.0),
            "bootstrap_95_delta_pp_vs_full_v3": cluster_bootstrap(
                delta_vs_full,
                test_episodes,
                seed=7000 + seed,
                samples=args.bootstrap_samples,
            ),
            "test_indices": test.tolist(),
            "selected": selected.tolist(),
            "expanded": expand.tolist(),
        }

    runs = [
        evaluate(scores, [gate_model], seed=int(seed))
        for seed, scores, gate_model in zip(
            verifier["seeds"], score_matrices, gate["models"]
        )
    ]
    ensemble = evaluate(
        np.mean(score_matrices, axis=0), list(gate["models"]), seed=172943
    )
    rates = np.asarray([run["value_gated"]["success_rate"] for run in runs])
    deltas = np.asarray(
        [run["value_gated"]["delta_pp_vs_best_fixed"] for run in runs]
    )
    report = {
        "schema_version": "vera-frozen-expansion-eval-v1",
        "method": "shift-triggered prior transport plus frozen value-gated bank expansion",
        "verifier": str(args.verifier.resolve()),
        "verifier_sha256": sha256(args.verifier),
        "gate": str(args.gate.resolve()),
        "gate_sha256": sha256(args.gate),
        "bank": str(args.bank.resolve()),
        "bank_sha256": sha256(args.bank),
        "split": {
            "calibration_policy": calibration_policy,
            "calibration_seed": args.calibration_seed,
            "calibration_states": len(calibration),
            "calibration_episodes": len(calibration_episodes),
            "test_states": len(test),
            "test_episodes": len(set(test_episodes.tolist())),
        },
        "best_fixed": {
            "name": names[best_fixed_index],
            "success_count": int(fixed_counts[best_fixed_index]),
            "success_rate": float(best_fixed.mean()),
        },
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
