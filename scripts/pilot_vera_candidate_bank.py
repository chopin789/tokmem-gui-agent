#!/usr/bin/env python3
"""Episode-disjoint OOF pilot for VERA's scalable candidate bank."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier

from cuma.vera import drop_candidate_disagreement


class ConstantProbability:
    def __init__(self, value: float):
        self.value = float(value)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        positive = np.full(len(features), self.value)
        return np.stack([1.0 - positive, positive], axis=1)


def fit_binary(model, features: np.ndarray, target: np.ndarray):
    unique = np.unique(target)
    if len(unique) == 1:
        return ConstantProbability(float(unique[0]))
    return clone(model).fit(features, target)


def probability(model, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def materialize_rows(
    state_context: np.ndarray,
    candidate_features: np.ndarray,
    indices: np.ndarray,
    feature_set: str,
) -> np.ndarray:
    candidates = candidate_features[indices]
    if feature_set == "candidate-only":
        return candidates.reshape(-1, candidates.shape[-1])
    repeated_context = np.repeat(state_context[indices], candidates.shape[1], axis=0)
    return np.concatenate([repeated_context, candidates.reshape(-1, candidates.shape[-1])], axis=1)


def candidate_matrix(values: np.ndarray, num_candidates: int) -> np.ndarray:
    return values.reshape(-1, num_candidates)


def ablate_candidate_features(
    features: np.ndarray,
    feature_layout: dict,
    ablation: str,
) -> np.ndarray:
    if ablation == "none":
        return features
    ui_start, ui_stop = feature_layout["ui_geometry"]
    if ablation == "no-ui":
        keep = np.r_[0:ui_start, ui_stop:features.shape[-1]]
    elif ablation == "no-cross-modal":
        keep = np.r_[0:512, 1536:features.shape[-1]]
    elif ablation == "no-disagreement":
        return drop_candidate_disagreement(
            torch.from_numpy(features), feature_layout
        ).numpy()
    else:
        raise ValueError(ablation)
    return features[..., keep]


def select_absolute(probabilities: np.ndarray, params: tuple[float, float, float]) -> np.ndarray:
    p_max, alternative_min, margin = params
    alternative_indices = np.asarray([index for index in range(probabilities.shape[1]) if index != 1])
    alternative_probabilities = probabilities[:, alternative_indices]
    local = alternative_probabilities.argmax(axis=1)
    alternative = alternative_indices[local]
    alternative_score = alternative_probabilities.max(axis=1)
    choose = (
        (probabilities[:, 1] <= p_max)
        & (alternative_score >= alternative_min)
        & ((alternative_score - probabilities[:, 1]) >= margin)
    )
    return np.where(choose, alternative, 1)


def tune_absolute(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[tuple, dict]:
    best = None
    for params in itertools.product(
        np.linspace(0.2, 1.0, 9),
        np.linspace(0.2, 0.8, 7),
        (-0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3),
    ):
        selected = select_absolute(probabilities, params)
        realized = outcomes[np.arange(len(outcomes)), selected]
        candidate = (float(realized.mean()), -int(np.sum(selected != 1)), params)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def select_family_gate(probabilities: np.ndarray, margin: float) -> np.ndarray:
    """Select within atomic/J families, then require verified evidence for J."""

    if probabilities.shape[1] <= 3:
        return probabilities.argmax(axis=1)
    atomic = probabilities[:, :3].argmax(axis=1)
    joint = probabilities[:, 3:].argmax(axis=1) + 3
    rows = np.arange(len(probabilities))
    advantage = probabilities[rows, joint] - probabilities[rows, atomic]
    return np.where(advantage >= margin, joint, atomic)


def tune_family_gate(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[float, dict]:
    best = None
    margins = tuple(np.linspace(-0.2, 0.5, 29)) + (float("inf"),)
    for margin in margins:
        selected = select_family_gate(probabilities, margin)
        realized = outcomes[np.arange(len(outcomes)), selected]
        joint = int(np.sum(selected >= 3))
        candidate = (float(realized.mean()), -joint, float(margin))
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "joint_selections": -best[1]}


def select_relative(
    benefit: np.ndarray,
    harm: np.ndarray,
    params: tuple[float, float, float],
    anchor_index: int = 1,
) -> np.ndarray:
    harm_weight, atomic_threshold, joint_threshold = params
    utility = benefit - harm_weight * harm
    thresholds = np.full(utility.shape[1], joint_threshold)
    thresholds[:3] = atomic_threshold
    thresholds[anchor_index] = np.inf
    eligible = utility >= thresholds[None]
    masked = np.where(eligible, utility, -np.inf)
    selected = masked.argmax(axis=1)
    return np.where(np.isfinite(masked.max(axis=1)), selected, anchor_index)


def tune_relative(
    benefit: np.ndarray,
    harm: np.ndarray,
    outcomes: np.ndarray,
    anchor_index: int = 1,
) -> tuple[tuple, dict]:
    best = None
    thresholds = (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    for params in itertools.product((0.0, 0.25, 0.5, 1.0, 2.0, 4.0), thresholds, thresholds):
        selected = select_relative(benefit, harm, params, anchor_index)
        realized = outcomes[np.arange(len(outcomes)), selected]
        candidate = (float(realized.mean()), -int(np.sum(selected != anchor_index)), params)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def summarize(selected: np.ndarray, outcomes: np.ndarray, names: list[str]) -> dict:
    realized = outcomes[np.arange(len(outcomes)), selected]
    delta = realized - outcomes[:, 1]
    selection_counts = {name: int(np.sum(selected == index)) for index, name in enumerate(names)}
    return {
        "states": len(selected),
        "success_count": int(realized.sum()),
        "success_rate": float(realized.mean()),
        "delta_successes_vs_P": int(delta.sum()),
        "delta_pp_vs_P": float(delta.mean() * 100),
        "selection_counts": selection_counts,
        "atomic_selections": int(np.sum(selected < 3)),
        "joint_selections": int(np.sum(selected >= 3)),
        "beneficial_switches": int(np.sum((selected != 1) & (delta > 0))),
        "harmful_switches": int(np.sum((selected != 1) & (delta < 0))),
        "net_atomic_vs_P": int(delta[selected < 3].sum()),
        "net_joint_vs_P": int(delta[selected >= 3].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-set", choices=("candidate-only", "context-candidate"), default="candidate-only")
    parser.add_argument(
        "--candidate-ablation",
        choices=("none", "no-ui", "no-cross-modal", "no-disagreement"),
        default="none",
    )
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.2)
    parser.add_argument("--min-samples-leaf", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    state_context = artifact["state_context"].float().numpy()
    candidate_features = ablate_candidate_features(
        artifact["candidate_features"].float().numpy(),
        artifact["feature_layout"],
        args.candidate_ablation,
    )
    outcomes = artifact["outcomes"].numpy().astype(np.int64)
    folds = artifact["folds"].numpy()
    names = list(artifact["candidate_names"])
    num_candidates = len(names)
    base_model = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        max_features=args.max_features,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
    )
    oof = {
        "argmax": [],
        "atomic_argmax": [],
        "family_gate": [],
        "cascade": [],
        "relative": [],
        "adaptive_relative": [],
    }
    fold_reports = []

    for test_fold in range(int(folds.max()) + 1):
        calibration_fold = (test_fold + 1) % (int(folds.max()) + 1)
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)
        train_rows = materialize_rows(state_context, candidate_features, train, args.feature_set)
        calibration_rows = materialize_rows(state_context, candidate_features, calibration, args.feature_set)
        test_rows = materialize_rows(state_context, candidate_features, test, args.feature_set)
        train_outcomes = outcomes[train].reshape(-1)

        success_model = fit_binary(base_model, train_rows, train_outcomes)
        calibration_success = candidate_matrix(
            probability(success_model, calibration_rows), num_candidates
        )
        test_success = candidate_matrix(probability(success_model, test_rows), num_candidates)
        del success_model

        train_delta = outcomes[train] - outcomes[train, 1:2]
        alternative_mask = np.tile(np.arange(num_candidates) != 1, len(train))
        benefit_model = fit_binary(
            base_model,
            train_rows[alternative_mask],
            (train_delta.reshape(-1)[alternative_mask] > 0).astype(np.int64),
        )
        harm_model = fit_binary(
            base_model,
            train_rows[alternative_mask],
            (train_delta.reshape(-1)[alternative_mask] < 0).astype(np.int64),
        )
        calibration_benefit = candidate_matrix(
            probability(benefit_model, calibration_rows), num_candidates
        )
        calibration_harm = candidate_matrix(
            probability(harm_model, calibration_rows), num_candidates
        )
        test_benefit = candidate_matrix(probability(benefit_model, test_rows), num_candidates)
        test_harm = candidate_matrix(probability(harm_model, test_rows), num_candidates)

        adaptive_anchor = int(outcomes[train].mean(axis=0).argmax())
        adaptive_delta = outcomes[train] - outcomes[train, adaptive_anchor : adaptive_anchor + 1]
        adaptive_mask = np.tile(np.arange(num_candidates) != adaptive_anchor, len(train))
        adaptive_benefit_model = fit_binary(
            base_model,
            train_rows[adaptive_mask],
            (adaptive_delta.reshape(-1)[adaptive_mask] > 0).astype(np.int64),
        )
        adaptive_harm_model = fit_binary(
            base_model,
            train_rows[adaptive_mask],
            (adaptive_delta.reshape(-1)[adaptive_mask] < 0).astype(np.int64),
        )
        adaptive_calibration_benefit = candidate_matrix(
            probability(adaptive_benefit_model, calibration_rows), num_candidates
        )
        adaptive_calibration_harm = candidate_matrix(
            probability(adaptive_harm_model, calibration_rows), num_candidates
        )
        adaptive_test_benefit = candidate_matrix(
            probability(adaptive_benefit_model, test_rows), num_candidates
        )
        adaptive_test_harm = candidate_matrix(
            probability(adaptive_harm_model, test_rows), num_candidates
        )
        del (
            benefit_model,
            harm_model,
            adaptive_benefit_model,
            adaptive_harm_model,
            train_rows,
            calibration_rows,
            test_rows,
        )

        absolute_params, absolute_report = tune_absolute(
            calibration_success, outcomes[calibration]
        )
        family_margin, family_report = tune_family_gate(
            calibration_success, outcomes[calibration]
        )
        relative_params, relative_report = tune_relative(
            calibration_benefit, calibration_harm, outcomes[calibration]
        )
        adaptive_relative_params, adaptive_relative_report = tune_relative(
            adaptive_calibration_benefit,
            adaptive_calibration_harm,
            outcomes[calibration],
            adaptive_anchor,
        )
        selections = {
            "argmax": test_success.argmax(axis=1),
            "atomic_argmax": test_success[:, :3].argmax(axis=1),
            "family_gate": select_family_gate(test_success, family_margin),
            "cascade": select_absolute(test_success, absolute_params),
            "relative": select_relative(test_benefit, test_harm, relative_params),
            "adaptive_relative": select_relative(
                adaptive_test_benefit,
                adaptive_test_harm,
                adaptive_relative_params,
                adaptive_anchor,
            ),
        }
        for variant, selected in selections.items():
            oof[variant].extend(zip(test.tolist(), selected.tolist()))
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "train_states": len(train),
                "absolute_params": list(absolute_params),
                "absolute_calibration": absolute_report,
                "family_margin": family_margin,
                "family_calibration": family_report,
                "relative_params": list(relative_params),
                "relative_calibration": relative_report,
                "adaptive_anchor": {"index": adaptive_anchor, "name": names[adaptive_anchor]},
                "adaptive_relative_params": list(adaptive_relative_params),
                "adaptive_relative_calibration": adaptive_relative_report,
                "test": {
                    variant: summarize(selected, outcomes[test], names)
                    for variant, selected in selections.items()
                },
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    variants = {}
    selections_report = {}
    for variant, pairs in oof.items():
        pairs.sort()
        indices = np.asarray([index for index, _ in pairs])
        if not np.array_equal(indices, np.arange(len(outcomes))):
            raise ValueError(f"incomplete OOF coverage for {variant}")
        selected = np.asarray([candidate for _, candidate in pairs])
        variants[variant] = summarize(selected, outcomes, names)
        selections_report[variant] = selected.tolist()
    fixed_p = summarize(np.ones(len(outcomes), dtype=np.int64), outcomes, names)
    fixed_candidates = {
        name: {
            "success_count": int(outcomes[:, index].sum()),
            "success_rate": float(outcomes[:, index].mean()),
        }
        for index, name in enumerate(names)
    }
    best_fixed_name = max(names, key=lambda name: fixed_candidates[name]["success_count"])
    report = {
        "schema_version": "vera-candidate-bank-pilot-v1",
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "seed": args.seed,
        "model": {
            "type": "ExtraTreesClassifier",
            "n_estimators": args.n_estimators,
            "max_features": args.max_features,
            "min_samples_leaf": args.min_samples_leaf,
        },
        "states": len(outcomes),
        "candidates": num_candidates,
        "candidate_names": names,
        "fixed_P": fixed_p,
        "fixed_candidates": fixed_candidates,
        "best_fixed": {"name": best_fixed_name, **fixed_candidates[best_fixed_name]},
        "atomic_oracle": {
            "success_count": int(outcomes[:, :3].max(axis=1).sum()),
            "success_rate": float(outcomes[:, :3].max(axis=1).mean()),
        },
        "bank_oracle": {
            "success_count": int(outcomes.max(axis=1).sum()),
            "success_rate": float(outcomes.max(axis=1).mean()),
        },
        "variants": variants,
        "folds": fold_reports,
        "selections": selections_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"folds", "selections"}}, indent=2))


if __name__ == "__main__":
    main()
