#!/usr/bin/env python3
"""Episode-disjoint OOF evaluation of budgeted VERA bank expansion.

The gate observes only the three generated atomic verifier scores.  Cheap
selection additionally includes any fixed zero-decoding grammar candidates.
The gate requests the nine joint candidates under a fixed expansion budget,
then uses the full selector on expanded states.  Joint features are present in
the offline artifact solely to score the counterfactual experiment; joint
scores never enter the gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from cuma.vera import transport_candidate_priors

try:
    from pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        summarize,
    )
except ModuleNotFoundError:  # Supports import as scripts.eval_vera_staged_bank_oof.
    from scripts.pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        summarize,
    )

try:
    from pilot_vera_success_oof import mask_invalid_candidates
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.pilot_vera_success_oof import mask_invalid_candidates


BUDGETS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
METRICS = ("top_margin", "top_score", "binary_entropy")
HARM_WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
HYBRID_CEV_WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)


def uncertainty(scores: np.ndarray, metric: str) -> np.ndarray:
    """Return an uncertainty value where larger means expand first."""

    if scores.ndim != 2 or scores.shape[1] != 3:
        raise ValueError("atomic scores must have [state, 3] shape")
    clipped = np.clip(scores, 1e-6, 1.0 - 1e-6)
    if metric == "top_margin":
        ordered = np.sort(clipped, axis=1)
        return -(ordered[:, -1] - ordered[:, -2])
    if metric == "top_score":
        return -clipped.max(axis=1)
    if metric == "binary_entropy":
        entropy = -(clipped * np.log(clipped) + (1.0 - clipped) * np.log(1.0 - clipped))
        return entropy.mean(axis=1)
    raise ValueError(f"unknown uncertainty metric: {metric}")


def expansion_mask(values: np.ndarray, budget: float) -> np.ndarray:
    """Choose exactly the highest-uncertainty states under a batch budget."""

    if values.ndim != 1 or not 0.0 <= budget <= 1.0:
        raise ValueError("uncertainty must be one-dimensional and budget in [0, 1]")
    count = int(round(len(values) * budget))
    mask = np.zeros(len(values), dtype=bool)
    if count:
        # Stable sorting makes ties deterministic and independent of outcomes.
        order = np.argsort(-values, kind="stable")
        mask[order[:count]] = True
    return mask


def calibrated_expansion_mask(
    calibration_values: np.ndarray,
    target_values: np.ndarray,
    budget: float,
) -> tuple[np.ndarray, float]:
    """Freeze a calibration quantile and make independent target decisions."""

    if calibration_values.ndim != 1 or target_values.ndim != 1:
        raise ValueError("calibration and target values must be one-dimensional")
    if len(calibration_values) == 0 or not 0.0 <= budget <= 1.0:
        raise ValueError("require calibration values and budget in [0, 1]")
    if budget == 0.0:
        return np.zeros(len(target_values), dtype=bool), float("inf")
    if budget == 1.0:
        return np.ones(len(target_values), dtype=bool), float("-inf")
    threshold = float(
        np.quantile(calibration_values, 1.0 - budget, method="linear")
    )
    return target_values >= threshold, threshold


def calibration_standardize(
    calibration_values: np.ndarray,
    target_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Put two gate scores on a calibration-frozen comparable scale."""

    if calibration_values.ndim != 1 or target_values.ndim != 1:
        raise ValueError("gate values must be one-dimensional")
    if len(calibration_values) == 0:
        raise ValueError("calibration values cannot be empty")
    center = float(calibration_values.mean())
    scale = float(calibration_values.std())
    if scale < 1e-8:
        scale = 1.0
    return (
        (calibration_values - center) / scale,
        (target_values - center) / scale,
    )


def staged_selection(
    scores: np.ndarray,
    expand: np.ndarray,
    cheap_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Select cheap candidates unless the target state requests expansion."""

    if scores.ndim != 2 or scores.shape[1] < 4 or expand.shape != (len(scores),):
        raise ValueError("invalid score or expansion-mask shape")
    if cheap_indices is None:
        cheap_indices = np.arange(3, dtype=np.int64)
    cheap_indices = np.asarray(cheap_indices, dtype=np.int64)
    if (
        cheap_indices.ndim != 1
        or len(cheap_indices) == 0
        or np.any(cheap_indices < 0)
        or np.any(cheap_indices >= scores.shape[1])
    ):
        raise ValueError("invalid cheap candidate indices")
    cheap = cheap_indices[scores[:, cheap_indices].argmax(axis=1)]
    full = scores.argmax(axis=1)
    return np.where(expand, full, cheap)


def uniform_joint_subset_selection(
    scores: np.ndarray,
    budget: float,
    *,
    seed: int,
    cheap_indices: np.ndarray | None = None,
    expensive_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Spread the same J-draft budget uniformly across target states.

    Candidate identities are sampled independently of outcomes and verifier
    scores.  The total number of exposed J candidates exactly matches
    ``round(states * 9 * budget)``.
    """

    if scores.ndim != 2 or not 0.0 <= budget <= 1.0:
        raise ValueError("uniform subsets require score rows and budget in [0, 1]")
    if cheap_indices is None:
        cheap_indices = np.arange(3, dtype=np.int64)
    if expensive_indices is None:
        expensive_indices = np.arange(3, scores.shape[1], dtype=np.int64)
    cheap_indices = np.asarray(cheap_indices, dtype=np.int64)
    expensive_indices = np.asarray(expensive_indices, dtype=np.int64)
    if len(expensive_indices) != 9:
        raise ValueError("uniform J allocation requires exactly nine expensive drafts")
    combined = np.concatenate([cheap_indices, expensive_indices])
    if len(np.unique(combined)) != len(combined) or np.any(
        (combined < 0) | (combined >= scores.shape[1])
    ):
        raise ValueError("cheap and expensive candidate indices must be valid and disjoint")
    states = len(scores)
    total_extra = int(round(states * 9 * budget))
    base, remainder = divmod(total_extra, states)
    counts = np.full(states, base, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if remainder:
        counts[rng.permutation(states)[:remainder]] += 1
    if np.any((counts < 0) | (counts > 9)):
        raise ValueError("invalid uniform J allocation")

    selected = cheap_indices[scores[:, cheap_indices].argmax(axis=1)]
    for state_index, count in enumerate(counts.tolist()):
        if count == 0:
            continue
        joint = expensive_indices[rng.permutation(len(expensive_indices))[:count]]
        allowed = np.concatenate([cheap_indices, joint])
        selected[state_index] = allowed[int(scores[state_index, allowed].argmax())]
    return selected, counts


def atomic_gate_features(
    scores: np.ndarray,
    candidate_features: np.ndarray,
    feature_layout: dict,
) -> np.ndarray:
    """Build a compact gate view without touching any joint-candidate feature."""

    if scores.ndim != 2 or scores.shape[1] < 3:
        raise ValueError("scores must expose the three atomic candidates")
    if candidate_features.ndim != 3 or candidate_features.shape[:2] != (
        len(scores),
        scores.shape[1],
    ):
        raise ValueError("candidate features must align with scores")
    atomic_scores = np.clip(scores[:, :3], 1e-6, 1.0 - 1e-6)
    ordered = np.sort(atomic_scores, axis=1)
    score_summary = np.column_stack(
        [
            atomic_scores,
            ordered[:, -1],
            ordered[:, -2],
            ordered[:, -1] - ordered[:, -2],
            atomic_scores.mean(axis=1),
            atomic_scores.std(axis=1),
        ]
    )
    proposal_start, proposal_stop = map(int, feature_layout["proposal"])
    proposals = candidate_features[:, :3, proposal_start:proposal_stop]
    proposal_norm = proposals / np.clip(
        np.linalg.norm(proposals, axis=-1, keepdims=True), 1e-6, None
    )
    proposal_agreement = np.column_stack(
        [
            (proposal_norm[:, 0] * proposal_norm[:, 1]).sum(axis=1),
            (proposal_norm[:, 0] * proposal_norm[:, 2]).sum(axis=1),
            (proposal_norm[:, 1] * proposal_norm[:, 2]).sum(axis=1),
        ]
    )
    action_start, action_stop = map(int, feature_layout["action"])
    ui_start, ui_stop = map(int, feature_layout["ui_geometry"])
    atomic_action = candidate_features[:, :3, action_start:action_stop].reshape(
        len(scores), -1
    )
    atomic_ui = candidate_features[:, :3, ui_start:ui_stop].reshape(len(scores), -1)
    return np.concatenate(
        [score_summary, proposal_agreement, atomic_action, atomic_ui], axis=1
    ).astype(np.float32, copy=False)


def variant_name(budget: float) -> str:
    return f"staged_{budget:g}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.05)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--gate-estimators", type=int, default=200)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="parallel workers used by every ExtraTrees model",
    )
    parser.add_argument(
        "--feature-set",
        choices=("candidate-only", "context-candidate"),
        default="context-candidate",
    )
    parser.add_argument(
        "--candidate-ablation",
        choices=("none", "no-ui", "no-cross-modal", "no-disagreement"),
        default="no-disagreement",
    )
    args = parser.parse_args()

    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = artifact["state_context"].float().numpy()
    candidates = ablate_candidate_features(
        artifact["candidate_features"].float().numpy(),
        artifact["feature_layout"],
        args.candidate_ablation,
    )
    outcomes = artifact["outcomes"].numpy().astype(np.int64)
    folds = artifact["folds"].numpy()
    names = list(artifact["candidate_names"])
    valid_candidates = artifact.get("candidate_valid_mask")
    if valid_candidates is not None:
        valid_candidates = valid_candidates.numpy().astype(bool)
        if valid_candidates.shape != outcomes.shape:
            raise ValueError("candidate-valid mask must match bank outcomes")
    grammar_count = len(artifact.get("grammar_candidates", []))
    generated_count = len(names) - grammar_count
    if names[:3] != ["0", "P", "E"] or generated_count != 12:
        raise ValueError(
            "staged VERA requires 0/P/E/9xJ with an optional fixed grammar closure"
        )
    cheap_indices = np.asarray(
        list(range(3)) + list(range(generated_count, len(names))), dtype=np.int64
    )
    expensive_indices = np.arange(3, generated_count, dtype=np.int64)
    if len(expensive_indices) != 9:
        raise ValueError("staged VERA expects exactly nine expensive J drafts")

    variants = [variant_name(budget) for budget in BUDGETS] + [
        f"value_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"oracle_value_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"threshold_value_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"{metric}_{variant_name(budget)}"
        for metric in METRICS
        for budget in BUDGETS
    ] + [
        f"random_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"difficulty_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"uniform_j_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"oracle_expansion_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"hybrid_value_{variant_name(budget)}" for budget in BUDGETS
    ] + [
        f"threshold_hybrid_value_{variant_name(budget)}" for budget in BUDGETS
    ]
    oof: dict[str, list[tuple[int, int]]] = {name: [] for name in variants}
    expansion_oof: dict[str, list[tuple[int, bool]]] = {name: [] for name in variants}
    uniform_extra_oof: dict[str, list[tuple[int, int]]] = {
        f"uniform_j_{variant_name(budget)}": [] for budget in BUDGETS
    }
    fold_reports = []
    num_folds = int(folds.max()) + 1
    for test_fold in range(num_folds):
        calibration_fold = (test_fold + 1) % num_folds
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)
        model = ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_features=args.max_features,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            n_jobs=args.n_jobs,
            random_state=args.seed,
        )
        train_rows = materialize_rows(context, candidates, train, args.feature_set)
        train_targets = outcomes[train].reshape(-1)
        if valid_candidates is not None:
            train_valid = valid_candidates[train].reshape(-1)
            train_rows = train_rows[train_valid]
            train_targets = train_targets[train_valid]
        fitted = fit_binary(
            model,
            train_rows,
            train_targets,
        )
        train_scores = probability(
            fitted,
            materialize_rows(context, candidates, train, args.feature_set),
        ).reshape(len(train), len(names))
        calibration_scores = probability(
            fitted,
            materialize_rows(context, candidates, calibration, args.feature_set),
        ).reshape(len(calibration), len(names))
        test_scores = probability(
            fitted,
            materialize_rows(context, candidates, test, args.feature_set),
        ).reshape(len(test), len(names))

        transported, offsets = transport_candidate_priors(
            torch.from_numpy(calibration_scores),
            torch.from_numpy(outcomes[calibration]),
            torch.from_numpy(test_scores),
            smoothing=1.0,
        )
        mismatch = float(offsets.abs().mean())
        triggered = mismatch > 0.25
        if triggered:
            active_test_scores = transported.numpy()
            active_train_scores, _ = transport_candidate_priors(
                torch.from_numpy(calibration_scores),
                torch.from_numpy(outcomes[calibration]),
                torch.from_numpy(train_scores),
                smoothing=1.0,
            )
            active_train_scores = active_train_scores.numpy()
            active_calibration_scores, _ = transport_candidate_priors(
                torch.from_numpy(calibration_scores),
                torch.from_numpy(outcomes[calibration]),
                torch.from_numpy(calibration_scores),
                smoothing=1.0,
            )
            active_calibration_scores = active_calibration_scores.numpy()
        else:
            active_train_scores = train_scores
            active_calibration_scores = calibration_scores
            active_test_scores = test_scores

        active_train_scores = mask_invalid_candidates(
            active_train_scores,
            valid_candidates[train] if valid_candidates is not None else None,
        )
        active_calibration_scores = mask_invalid_candidates(
            active_calibration_scores,
            valid_candidates[calibration]
            if valid_candidates is not None
            else None,
        )
        active_test_scores = mask_invalid_candidates(
            active_test_scores,
            valid_candidates[test] if valid_candidates is not None else None,
        )

        train_gate_features = atomic_gate_features(
            active_train_scores, candidates[train], artifact["feature_layout"]
        )
        calibration_gate_features = atomic_gate_features(
            active_calibration_scores,
            candidates[calibration],
            artifact["feature_layout"],
        )
        test_gate_features = atomic_gate_features(
            active_test_scores, candidates[test], artifact["feature_layout"]
        )
        train_cheap = cheap_indices[
            active_train_scores[:, cheap_indices].argmax(axis=1)
        ]
        train_full = active_train_scores.argmax(axis=1)
        train_delta = (
            outcomes[train, train_full] - outcomes[train, train_cheap]
        )
        gate_model = ExtraTreesClassifier(
            n_estimators=args.gate_estimators,
            max_features=0.5,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=args.n_jobs,
            random_state=args.seed + 1000 + test_fold,
        )
        train_cheap_oracle = outcomes[train][:, cheap_indices].max(axis=1)
        train_joint_oracle = outcomes[train][:, expensive_indices].max(axis=1)
        train_oracle_delta = train_joint_oracle - train_cheap_oracle
        benefit_gate = fit_binary(
            gate_model,
            train_gate_features,
            (train_oracle_delta > 0).astype(np.int64),
        )
        calibration_benefit = probability(benefit_gate, calibration_gate_features)
        test_benefit = probability(benefit_gate, test_gate_features)
        oracle_benefit_gate = fit_binary(
            gate_model,
            train_gate_features,
            (train_oracle_delta > 0).astype(np.int64),
        )
        oracle_harm_gate = fit_binary(
            gate_model,
            train_gate_features,
            (train_oracle_delta < 0).astype(np.int64),
        )
        calibration_oracle_benefit = probability(
            oracle_benefit_gate, calibration_gate_features
        )
        calibration_oracle_harm = probability(
            oracle_harm_gate, calibration_gate_features
        )
        test_oracle_benefit = probability(oracle_benefit_gate, test_gate_features)
        test_oracle_harm = probability(oracle_harm_gate, test_gate_features)
        difficulty_gate = fit_binary(
            ExtraTreesClassifier(
                n_estimators=args.gate_estimators,
                max_features=0.5,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=args.n_jobs,
                random_state=args.seed + 2000 + test_fold,
            ),
            train_gate_features,
            (1 - outcomes[train, train_cheap]).astype(np.int64),
        )
        calibration_difficulty = probability(
            difficulty_gate, calibration_gate_features
        )
        test_difficulty = probability(difficulty_gate, test_gate_features)
        calibration_benefit_z, test_benefit_z = calibration_standardize(
            calibration_benefit, test_benefit
        )
        calibration_difficulty_z, test_difficulty_z = calibration_standardize(
            calibration_difficulty, test_difficulty
        )

        budget_reports = {}
        for budget in BUDGETS:
            for metric_name in METRICS:
                metric_expand = expansion_mask(
                    uncertainty(active_test_scores[:, :3], metric_name), budget
                )
                metric_selected = staged_selection(
                    active_test_scores, metric_expand, cheap_indices
                )
                metric_variant = f"{metric_name}_{variant_name(budget)}"
                oof[metric_variant].extend(zip(test.tolist(), metric_selected.tolist()))
                expansion_oof[metric_variant].extend(
                    zip(test.tolist(), metric_expand.tolist())
                )
                budget_reports[metric_variant] = {
                    "budget": budget,
                    "metric": metric_name,
                    "test_expanded_states": int(metric_expand.sum()),
                    "test": summarize(metric_selected, outcomes[test], names),
                }

            random_rng = np.random.default_rng(
                args.seed + 3000 + 100 * test_fold + int(round(100 * budget))
            )
            random_expand = expansion_mask(random_rng.random(len(test)), budget)
            random_selected = staged_selection(
                active_test_scores, random_expand, cheap_indices
            )
            random_name = f"random_{variant_name(budget)}"
            oof[random_name].extend(zip(test.tolist(), random_selected.tolist()))
            expansion_oof[random_name].extend(zip(test.tolist(), random_expand.tolist()))
            budget_reports[random_name] = {
                "budget": budget,
                "test_expanded_states": int(random_expand.sum()),
                "test": summarize(random_selected, outcomes[test], names),
            }

            difficulty_expand = expansion_mask(test_difficulty, budget)
            difficulty_selected = staged_selection(
                active_test_scores, difficulty_expand, cheap_indices
            )
            difficulty_name = f"difficulty_{variant_name(budget)}"
            oof[difficulty_name].extend(zip(test.tolist(), difficulty_selected.tolist()))
            expansion_oof[difficulty_name].extend(
                zip(test.tolist(), difficulty_expand.tolist())
            )
            budget_reports[difficulty_name] = {
                "budget": budget,
                "target": "predicted failure of the verifier-selected cheap candidate",
                "test_expanded_states": int(difficulty_expand.sum()),
                "test": summarize(difficulty_selected, outcomes[test], names),
            }

            uniform_selected, uniform_counts = uniform_joint_subset_selection(
                active_test_scores,
                budget,
                seed=args.seed + 4000 + 100 * test_fold + int(round(100 * budget)),
                cheap_indices=cheap_indices,
                expensive_indices=expensive_indices,
            )
            uniform_name = f"uniform_j_{variant_name(budget)}"
            oof[uniform_name].extend(zip(test.tolist(), uniform_selected.tolist()))
            expansion_oof[uniform_name].extend(
                zip(test.tolist(), (uniform_counts > 0).tolist())
            )
            uniform_extra_oof[uniform_name].extend(
                zip(test.tolist(), uniform_counts.tolist())
            )
            budget_reports[uniform_name] = {
                "budget": budget,
                "mean_extra_j_drafts": float(uniform_counts.mean()),
                "test": summarize(uniform_selected, outcomes[test], names),
            }

            oracle_atomic = cheap_indices[
                active_test_scores[:, cheap_indices].argmax(axis=1)
            ]
            oracle_full = active_test_scores.argmax(axis=1)
            realized_expansion_value = (
                outcomes[test, oracle_full] - outcomes[test, oracle_atomic]
            )
            oracle_expand = expansion_mask(realized_expansion_value.astype(float), budget)
            oracle_selected = staged_selection(
                active_test_scores, oracle_expand, cheap_indices
            )
            oracle_name = f"oracle_expansion_{variant_name(budget)}"
            oof[oracle_name].extend(zip(test.tolist(), oracle_selected.tolist()))
            expansion_oof[oracle_name].extend(zip(test.tolist(), oracle_expand.tolist()))
            budget_reports[oracle_name] = {
                "budget": budget,
                "uses_test_outcomes": True,
                "test_expanded_states": int(oracle_expand.sum()),
                "test": summarize(oracle_selected, outcomes[test], names),
            }

            best = None
            for metric in METRICS:
                cal_expand = expansion_mask(
                    uncertainty(active_calibration_scores[:, :3], metric), budget
                )
                cal_selected = staged_selection(
                    active_calibration_scores, cal_expand, cheap_indices
                )
                cal_successes = int(
                    outcomes[calibration, cal_selected].sum()
                )
                candidate = (cal_successes, -METRICS.index(metric), metric)
                if best is None or candidate > best:
                    best = candidate
            assert best is not None
            metric = best[2]
            test_expand = expansion_mask(
                uncertainty(active_test_scores[:, :3], metric), budget
            )
            test_selected = staged_selection(
                active_test_scores, test_expand, cheap_indices
            )
            name = variant_name(budget)
            oof[name].extend(zip(test.tolist(), test_selected.tolist()))
            expansion_oof[name].extend(zip(test.tolist(), test_expand.tolist()))
            budget_reports[name] = {
                "budget": budget,
                "calibration_selected_metric": metric,
                "calibration_success_count": best[0],
                "test_expanded_states": int(test_expand.sum()),
                "test": summarize(test_selected, outcomes[test], names),
            }
            cal_value_expand = expansion_mask(calibration_benefit, budget)
            cal_value_selected = staged_selection(
                active_calibration_scores, cal_value_expand, cheap_indices
            )
            cal_value_successes = int(
                outcomes[calibration, cal_value_selected].sum()
            )
            test_value_expand = expansion_mask(test_benefit, budget)
            test_value_selected = staged_selection(
                active_test_scores, test_value_expand, cheap_indices
            )
            value_name = f"value_{name}"
            oof[value_name].extend(zip(test.tolist(), test_value_selected.tolist()))
            expansion_oof[value_name].extend(
                zip(test.tolist(), test_value_expand.tolist())
            )
            budget_reports[value_name] = {
                "budget": budget,
                "calibration_selected_harm_weight": 0.0,
                "calibration_success_count": cal_value_successes,
                "test_expanded_states": int(test_value_expand.sum()),
                "test": summarize(test_value_selected, outcomes[test], names),
            }
            threshold_expand, value_threshold = calibrated_expansion_mask(
                calibration_benefit, test_benefit, budget
            )
            threshold_selected = staged_selection(
                active_test_scores, threshold_expand, cheap_indices
            )
            threshold_name = f"threshold_value_{name}"
            oof[threshold_name].extend(
                zip(test.tolist(), threshold_selected.tolist())
            )
            expansion_oof[threshold_name].extend(
                zip(test.tolist(), threshold_expand.tolist())
            )
            budget_reports[threshold_name] = {
                "calibration_budget": budget,
                "calibration_value_threshold": value_threshold,
                "test_expanded_states": int(threshold_expand.sum()),
                "test_expansion_rate": float(threshold_expand.mean()),
                "test": summarize(threshold_selected, outcomes[test], names),
            }

            hybrid_best = None
            for cev_weight in HYBRID_CEV_WEIGHTS:
                calibration_hybrid = (
                    cev_weight * calibration_benefit_z
                    + (1.0 - cev_weight) * calibration_difficulty_z
                )
                calibration_hybrid_expand = expansion_mask(
                    calibration_hybrid, budget
                )
                calibration_hybrid_selected = staged_selection(
                    active_calibration_scores,
                    calibration_hybrid_expand,
                    cheap_indices,
                )
                calibration_hybrid_successes = int(
                    outcomes[calibration, calibration_hybrid_selected].sum()
                )
                candidate = (
                    calibration_hybrid_successes,
                    -HYBRID_CEV_WEIGHTS.index(cev_weight),
                    cev_weight,
                    calibration_hybrid,
                )
                if hybrid_best is None or candidate[:2] > hybrid_best[:2]:
                    hybrid_best = candidate
            assert hybrid_best is not None
            hybrid_successes, _, cev_weight, calibration_hybrid = hybrid_best
            test_hybrid = (
                cev_weight * test_benefit_z
                + (1.0 - cev_weight) * test_difficulty_z
            )
            hybrid_expand = expansion_mask(test_hybrid, budget)
            hybrid_selected = staged_selection(
                active_test_scores, hybrid_expand, cheap_indices
            )
            hybrid_name = f"hybrid_value_{name}"
            oof[hybrid_name].extend(zip(test.tolist(), hybrid_selected.tolist()))
            expansion_oof[hybrid_name].extend(
                zip(test.tolist(), hybrid_expand.tolist())
            )
            budget_reports[hybrid_name] = {
                "budget": budget,
                "calibration_selected_cev_weight": cev_weight,
                "calibration_success_count": hybrid_successes,
                "test_expanded_states": int(hybrid_expand.sum()),
                "test": summarize(hybrid_selected, outcomes[test], names),
            }

            threshold_hybrid_expand, hybrid_threshold = calibrated_expansion_mask(
                calibration_hybrid, test_hybrid, budget
            )
            threshold_hybrid_selected = staged_selection(
                active_test_scores, threshold_hybrid_expand, cheap_indices
            )
            threshold_hybrid_name = f"threshold_hybrid_value_{name}"
            oof[threshold_hybrid_name].extend(
                zip(test.tolist(), threshold_hybrid_selected.tolist())
            )
            expansion_oof[threshold_hybrid_name].extend(
                zip(test.tolist(), threshold_hybrid_expand.tolist())
            )
            budget_reports[threshold_hybrid_name] = {
                "calibration_budget": budget,
                "calibration_selected_cev_weight": cev_weight,
                "calibration_success_count": hybrid_successes,
                "calibration_value_threshold": hybrid_threshold,
                "test_expanded_states": int(threshold_hybrid_expand.sum()),
                "test_expansion_rate": float(threshold_hybrid_expand.mean()),
                "test": summarize(
                    threshold_hybrid_selected, outcomes[test], names
                ),
            }
            oracle_value_best = None
            for harm_weight in HARM_WEIGHTS:
                cal_oracle_value = (
                    calibration_oracle_benefit
                    - harm_weight * calibration_oracle_harm
                )
                cal_oracle_expand = expansion_mask(cal_oracle_value, budget)
                cal_oracle_selected = staged_selection(
                    active_calibration_scores, cal_oracle_expand, cheap_indices
                )
                cal_oracle_successes = int(
                    outcomes[calibration, cal_oracle_selected].sum()
                )
                candidate = (
                    cal_oracle_successes,
                    -HARM_WEIGHTS.index(harm_weight),
                    harm_weight,
                )
                if oracle_value_best is None or candidate > oracle_value_best:
                    oracle_value_best = candidate
            assert oracle_value_best is not None
            oracle_harm_weight = oracle_value_best[2]
            test_oracle_value = (
                test_oracle_benefit - oracle_harm_weight * test_oracle_harm
            )
            test_oracle_expand = expansion_mask(test_oracle_value, budget)
            test_oracle_selected = staged_selection(
                active_test_scores, test_oracle_expand, cheap_indices
            )
            oracle_value_name = f"oracle_value_{name}"
            oof[oracle_value_name].extend(
                zip(test.tolist(), test_oracle_selected.tolist())
            )
            expansion_oof[oracle_value_name].extend(
                zip(test.tolist(), test_oracle_expand.tolist())
            )
            budget_reports[oracle_value_name] = {
                "budget": budget,
                "calibration_selected_harm_weight": oracle_harm_weight,
                "calibration_success_count": oracle_value_best[0],
                "test_expanded_states": int(test_oracle_expand.sum()),
                "test": summarize(test_oracle_selected, outcomes[test], names),
            }
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "train_states": len(train),
                "calibration_states": len(calibration),
                "test_states": len(test),
                "prior_transport_mismatch": mismatch,
                "prior_transport_threshold": 0.25,
                "prior_transport_triggered": triggered,
                "expansion_value_gate": {
                    "train_beneficial_expansions": int(np.sum(train_delta > 0)),
                    "train_harmful_expansions": int(np.sum(train_delta < 0)),
                    "train_joint_oracle_unique": int(np.sum(train_oracle_delta > 0)),
                    "train_cheap_oracle_unique": int(np.sum(train_oracle_delta < 0)),
                    "train_atomic_oracle_unique": int(np.sum(train_oracle_delta < 0)),
                    "feature_width": int(train_gate_features.shape[1]),
                    "n_estimators": args.gate_estimators,
                    "max_features": 0.5,
                    "min_samples_leaf": 5,
                    "harm_weights": list(HARM_WEIGHTS),
                },
                "budgets": budget_reports,
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    summaries = {}
    selections = {}
    expansion_masks = {}
    cost = {}
    for name in variants:
        pairs = sorted(oof[name])
        indices = np.asarray([index for index, _ in pairs])
        if not np.array_equal(indices, np.arange(len(outcomes))):
            raise ValueError(f"incomplete OOF coverage for {name}")
        selected = np.asarray([candidate for _, candidate in pairs])
        expand_pairs = sorted(expansion_oof[name])
        expanded = np.asarray([value for _, value in expand_pairs], dtype=bool)
        summaries[name] = summarize(selected, outcomes, names)
        selections[name] = selected.tolist()
        expansion_masks[name] = expanded.tolist()
        if name in uniform_extra_oof:
            extra_pairs = sorted(uniform_extra_oof[name])
            extra_indices = np.asarray([index for index, _ in extra_pairs])
            if not np.array_equal(extra_indices, np.arange(len(outcomes))):
                raise ValueError(f"incomplete uniform-J cost coverage for {name}")
            extra_drafts = np.asarray([value for _, value in extra_pairs], dtype=np.int64)
            expansion_rate = float(np.mean(extra_drafts > 0))
            drafts_per_state = 3.0 + float(extra_drafts.mean())
            verifier_candidates_per_state = float(len(cheap_indices)) + float(
                extra_drafts.mean()
            )
        else:
            expansion_rate = float(expanded.mean())
            drafts_per_state = 3.0 + 9.0 * expansion_rate
            verifier_candidates_per_state = float(len(cheap_indices)) + 9.0 * expansion_rate
        cost[name] = {
            "expanded_states": int(expanded.sum()),
            "expansion_rate": expansion_rate,
            "drafts_per_state": drafts_per_state,
            "model_drafts_per_state": drafts_per_state,
            "zero_decoding_grammar_candidates": grammar_count,
            "verifier_candidates_per_state": verifier_candidates_per_state,
            "draft_reduction_vs_full_generated_bank": 1.0 - drafts_per_state / 12.0,
            "draft_reduction_vs_full_bank": 1.0 - drafts_per_state / 12.0,
            "verifier_reduction_vs_full_closed_bank": (
                1.0 - verifier_candidates_per_state / len(names)
            ),
        }

    fixed_candidates = {
        candidate: {
            "success_count": int(outcomes[:, index].sum()),
            "success_rate": float(outcomes[:, index].mean()),
        }
        for index, candidate in enumerate(names)
    }
    best_name = max(names, key=lambda name: fixed_candidates[name]["success_count"])
    report = {
        "schema_version": "vera-staged-bank-oof-v1",
        "method": "zero-decoding grammar closure plus value-gated J expansion",
        "seed": args.seed,
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "states": len(outcomes),
        "episodes": len(set(map(str, artifact["episode_ids"]))),
        "budgets": list(BUDGETS),
        "uncertainty_metrics": list(METRICS),
        "candidate_cost_partition": {
            "cheap_candidate_indices": cheap_indices.tolist(),
            "cheap_candidate_names": [names[index] for index in cheap_indices],
            "expensive_candidate_indices": expensive_indices.tolist(),
            "expensive_candidate_names": [names[index] for index in expensive_indices],
            "grammar_candidates_require_model_decoding": False,
        },
        "expansion_value_gate": {
            "inputs": "atomic verifier scores, atomic proposal agreement, atomic action and UI features",
            "joint_candidate_features_used_by_gate": False,
            "targets": {
                "counterfactual_value": "J-oracle unique success beyond all cheap candidates",
                "oracle": [
                    "J-oracle unique success beyond cheap closure",
                    "cheap-closure oracle unique success",
                ],
            },
            "harm_weights": list(HARM_WEIGHTS),
            "n_estimators": args.gate_estimators,
        },
        "hybrid_expansion_gate": {
            "inputs": "calibration-standardized CEV and atomic-failure scores",
            "cev_weight_grid": list(HYBRID_CEV_WEIGHTS),
            "weight_selection": "calibration success with CEV-first deterministic ties",
            "target_decisions": "independent after a calibration-frozen quantile threshold",
        },
        "best_fixed": {"name": best_name, **fixed_candidates[best_name]},
        "atomic_oracle": {
            "success_count": int(outcomes[:, :3].max(axis=1).sum()),
            "success_rate": float(outcomes[:, :3].max(axis=1).mean()),
        },
        "cheap_oracle": {
            "success_count": int(outcomes[:, cheap_indices].max(axis=1).sum()),
            "success_rate": float(outcomes[:, cheap_indices].max(axis=1).mean()),
        },
        "bank_oracle": {
            "success_count": int(outcomes.max(axis=1).sum()),
            "success_rate": float(outcomes.max(axis=1).mean()),
        },
        "variants": summaries,
        "cost": cost,
        "folds": fold_reports,
        "selections": selections,
        "expansion_masks": expansion_masks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"folds", "selections", "expansion_masks"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
