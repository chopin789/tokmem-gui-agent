#!/usr/bin/env python3
"""Nested-OOF mixture of an atomic specialist and a scalable bank verifier."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from pilot_vera_candidate_bank import (
    fit_binary,
    materialize_rows,
    probability,
    summarize,
)


def estimator(seed: int, *, n_estimators: int, max_features: float, min_samples_leaf: int):
    return ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )


def compose_scores(
    atomic: np.ndarray,
    bank: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    atomic_weight, joint_scale, joint_bias, _ = params
    scores = bank.copy()
    scores[:, :3] = atomic_weight * atomic + (1.0 - atomic_weight) * bank[:, :3]
    scores[:, 3:] = joint_scale * bank[:, 3:] + joint_bias
    return scores


def select_experts(
    atomic: np.ndarray,
    bank: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    scores = compose_scores(atomic, bank, params)
    margin = params[3]
    alternatives = scores.copy()
    alternatives[:, 1] = -np.inf
    selected = alternatives.argmax(axis=1)
    best = alternatives[np.arange(len(scores)), selected]
    choose = (best - scores[:, 1]) >= margin
    return np.where(choose, selected, 1)


def tune_experts(
    atomic: np.ndarray,
    bank: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[tuple[float, float, float, float], dict]:
    best = None
    for params in itertools.product(
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
        (-0.2, -0.1, 0.0, 0.1, 0.2),
        (-0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3),
    ):
        selected = select_experts(atomic, bank, params)
        realized = outcomes[np.arange(len(outcomes)), selected]
        candidate = (float(realized.mean()), -int(np.sum(selected != 1)), params)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--bank-max-features", type=float, default=0.1)
    parser.add_argument("--atomic-max-features", type=float, default=0.2)
    parser.add_argument("--min-samples-leaf", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = artifact["state_context"].float().numpy()
    candidate_features = artifact["candidate_features"].float().numpy()
    outcomes = artifact["outcomes"].numpy().astype(np.int64)
    folds = artifact["folds"].numpy()
    names = list(artifact["candidate_names"])
    num_candidates = len(names)
    bank_model = estimator(
        args.seed,
        n_estimators=args.n_estimators,
        max_features=args.bank_max_features,
        min_samples_leaf=args.min_samples_leaf,
    )
    atomic_model = estimator(
        args.seed,
        n_estimators=args.n_estimators,
        max_features=args.atomic_max_features,
        min_samples_leaf=args.min_samples_leaf,
    )
    oof = {"atomic_argmax": [], "bank_argmax": [], "expert_mixture": []}
    fold_reports = []

    for test_fold in range(int(folds.max()) + 1):
        calibration_fold = (test_fold + 1) % (int(folds.max()) + 1)
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)
        train_rows = materialize_rows(context, candidate_features, train, "context-candidate")
        calibration_rows = materialize_rows(
            context, candidate_features, calibration, "context-candidate"
        )
        test_rows = materialize_rows(context, candidate_features, test, "context-candidate")
        fitted_bank = fit_binary(bank_model, train_rows, outcomes[train].reshape(-1))
        calibration_bank = probability(fitted_bank, calibration_rows).reshape(-1, num_candidates)
        test_bank = probability(fitted_bank, test_rows).reshape(-1, num_candidates)
        del fitted_bank, train_rows, calibration_rows, test_rows

        fitted_atomic = [
            fit_binary(atomic_model, context[train], outcomes[train, source])
            for source in range(3)
        ]
        calibration_atomic = np.stack(
            [probability(model, context[calibration]) for model in fitted_atomic], axis=1
        )
        test_atomic = np.stack(
            [probability(model, context[test]) for model in fitted_atomic], axis=1
        )
        params, calibration_report = tune_experts(
            calibration_atomic, calibration_bank, outcomes[calibration]
        )
        selections = {
            "atomic_argmax": test_atomic.argmax(axis=1),
            "bank_argmax": test_bank.argmax(axis=1),
            "expert_mixture": select_experts(test_atomic, test_bank, params),
        }
        for variant, selected in selections.items():
            oof[variant].extend(zip(test.tolist(), selected.tolist()))
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "mixture_params": list(params),
                "mixture_calibration": calibration_report,
                "test": {
                    variant: summarize(selected, outcomes[test], names)
                    for variant, selected in selections.items()
                },
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    variants = {}
    selections = {}
    for variant, pairs in oof.items():
        pairs.sort()
        selected = np.asarray([candidate for _, candidate in pairs])
        variants[variant] = summarize(selected, outcomes, names)
        selections[variant] = selected.tolist()
    report = {
        "schema_version": "vera-expert-mixture-pilot-v1",
        "seed": args.seed,
        "states": len(outcomes),
        "candidates": num_candidates,
        "fixed_P": summarize(np.ones(len(outcomes), dtype=np.int64), outcomes, names),
        "bank_oracle": {
            "success_count": int(outcomes.max(axis=1).sum()),
            "success_rate": float(outcomes.max(axis=1).mean()),
        },
        "variants": variants,
        "folds": fold_reports,
        "selections": selections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"folds", "selections"}}, indent=2))


if __name__ == "__main__":
    main()
