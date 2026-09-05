#!/usr/bin/env python3
"""Efficient nested OOF evaluation of VERA's shared success verifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from cuma.vera import transport_candidate_action_priors, transport_candidate_priors

try:
    from pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        select_absolute,
        select_family_gate,
        summarize,
        tune_absolute,
        tune_family_gate,
    )
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        select_absolute,
        select_family_gate,
        summarize,
        tune_absolute,
        tune_family_gate,
    )


def mask_invalid_candidates(
    scores: np.ndarray, valid: np.ndarray | None
) -> np.ndarray:
    """Prevent padded closure slots from participating in candidate selection."""

    if valid is None:
        return scores
    valid = np.asarray(valid, dtype=bool)
    if scores.shape != valid.shape:
        raise ValueError("candidate-valid mask must match verifier scores")
    masked = scores.copy()
    masked[~valid] = -1.0
    return masked


def select_closure_with_margin(
    scores: np.ndarray, generated_count: int, margin: float
) -> np.ndarray:
    """Admit a zero-decoding closure candidate only above a shared margin."""

    if (
        scores.ndim != 2
        or not 0 < generated_count < scores.shape[1]
        or not np.isfinite(margin)
    ):
        raise ValueError("closure-margin selection requires a split candidate bank")
    generated = scores[:, :generated_count].argmax(axis=1)
    local_closure = scores[:, generated_count:].argmax(axis=1)
    closure = generated_count + local_closure
    rows = np.arange(len(scores))
    gap = scores[rows, closure] - scores[rows, generated]
    valid_closure = scores[rows, closure] >= 0.0
    return np.where(valid_closure & (gap >= margin), closure, generated)


def tune_closure_margin(
    calibration_scores: np.ndarray,
    calibration_outcomes: np.ndarray,
    generated_count: int,
) -> tuple[float, int]:
    """Choose one conservative closure-admission margin on calibration data."""

    if calibration_scores.shape != calibration_outcomes.shape:
        raise ValueError("closure calibration scores and outcomes must align")
    rows = np.arange(len(calibration_scores))
    generated = calibration_scores[:, :generated_count].argmax(axis=1)
    local_closure = calibration_scores[:, generated_count:].argmax(axis=1)
    closure = generated_count + local_closure
    gaps = calibration_scores[rows, closure] - calibration_scores[rows, generated]
    valid = calibration_scores[rows, closure] >= 0.0
    # A margin above every observed gap implements the generated-only fallback.
    no_closure_margin = float(max(1.0, gaps[valid].max(initial=-1.0) + 1e-6))
    margins = np.unique(np.concatenate([[no_closure_margin], gaps[valid]]))
    best: tuple[int, float] | None = None
    for margin in margins.tolist():
        selected = select_closure_with_margin(
            calibration_scores, generated_count, float(margin)
        )
        successes = int(calibration_outcomes[rows, selected].sum())
        candidate = (successes, float(margin))
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[1], best[0]


def select_closure_with_risk_gate(
    scores: np.ndarray,
    generated_count: int,
    margin: float,
    generated_score_ceiling: float,
) -> np.ndarray:
    """Admit closure only when it wins and the generated bank is uncertain."""

    if not np.isfinite(generated_score_ceiling):
        raise ValueError("generated-score ceiling must be finite")
    generated = scores[:, :generated_count].argmax(axis=1)
    closure = generated_count + scores[:, generated_count:].argmax(axis=1)
    rows = np.arange(len(scores))
    generated_scores = scores[rows, generated]
    closure_scores = scores[rows, closure]
    admit = (
        (closure_scores >= 0.0)
        & ((closure_scores - generated_scores) >= margin)
        & (generated_scores <= generated_score_ceiling)
    )
    return np.where(admit, closure, generated)


def tune_closure_risk_gate(
    calibration_scores: np.ndarray,
    calibration_outcomes: np.ndarray,
    generated_count: int,
) -> tuple[float, float, int, int]:
    """Calibrate a two-signal safe-admission rule without fitting another model."""

    if calibration_scores.shape != calibration_outcomes.shape:
        raise ValueError("closure calibration scores and outcomes must align")
    rows = np.arange(len(calibration_scores))
    generated = calibration_scores[:, :generated_count].argmax(axis=1)
    closure = generated_count + calibration_scores[:, generated_count:].argmax(axis=1)
    generated_scores = calibration_scores[rows, generated]
    closure_scores = calibration_scores[rows, closure]
    valid = closure_scores >= 0.0
    gaps = closure_scores - generated_scores
    quantiles = np.linspace(0.0, 1.0, 21)
    valid_gaps = gaps[valid]
    no_closure_margin = float(max(1.0, valid_gaps.max(initial=-1.0) + 1e-6))
    margins = np.unique(
        np.concatenate(
            [
                [no_closure_margin],
                np.quantile(valid_gaps, quantiles) if valid_gaps.size else [],
            ]
        )
    )
    ceilings = np.unique(
        np.concatenate(
            [
                [-1.0, 1.0],
                np.quantile(generated_scores[valid], quantiles)
                if valid.any()
                else [],
            ]
        )
    )
    best: tuple[int, int, float, float] | None = None
    for margin in margins.tolist():
        for ceiling in ceilings.tolist():
            selected = select_closure_with_risk_gate(
                calibration_scores,
                generated_count,
                float(margin),
                float(ceiling),
            )
            successes = int(calibration_outcomes[rows, selected].sum())
            admissions = int(np.sum(selected >= generated_count))
            candidate = (
                successes,
                -admissions,
                float(margin),
                -float(ceiling),
            )
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    return best[2], -best[3], best[0], -best[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.05)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="parallel workers used by each ExtraTrees verifier",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--feature-set",
        choices=("candidate-only", "context-candidate"),
        default="context-candidate",
    )
    parser.add_argument(
        "--candidate-ablation",
        choices=("none", "no-ui", "no-cross-modal", "no-disagreement"),
        default="none",
    )
    args = parser.parse_args()

    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = artifact["state_context"].float().numpy()
    raw_candidates = artifact["candidate_features"].float().numpy()
    candidates = ablate_candidate_features(
        raw_candidates,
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
    action_start = int(artifact["feature_layout"]["action"][0])
    action_width = len(artifact["action_type_vocabulary"])
    action_one_hot = raw_candidates[
        ..., action_start : action_start + action_width
    ]
    action_types = action_one_hot.argmax(axis=-1).astype(np.int64)
    action_types[action_one_hot.sum(axis=-1) == 0] = action_width
    grammar_count = len(artifact.get("grammar_candidates", []))
    generated_count = len(names) - grammar_count
    if grammar_count and generated_count <= 0:
        raise ValueError("grammar bank does not contain generated candidates")
    variants = [
        "argmax",
        "atomic_argmax",
        "family_gate",
        "cascade",
        "prior_transport",
        "shift_triggered_transport",
        "action_prior_transport",
    ]
    if grammar_count:
        variants.extend(
            (
                "generated_argmax",
                "grammar_argmax",
                "closure_margin",
                "closure_risk_gate",
            )
        )
    oof: dict[str, list[tuple[int, int]]] = {name: [] for name in variants}
    fold_reports = []
    for test_fold in range(int(folds.max()) + 1):
        calibration_fold = (test_fold + 1) % (int(folds.max()) + 1)
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)
        base = ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_features=args.max_features,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            n_jobs=args.n_jobs,
            random_state=args.seed,
        )
        train_rows = materialize_rows(
            context, candidates, train, args.feature_set
        )
        train_targets = outcomes[train].reshape(-1)
        if valid_candidates is not None:
            train_valid = valid_candidates[train].reshape(-1)
            train_rows = train_rows[train_valid]
            train_targets = train_targets[train_valid]
        model = fit_binary(base, train_rows, train_targets)
        calibration_probabilities = probability(
            model,
            materialize_rows(context, candidates, calibration, args.feature_set),
        ).reshape(len(calibration), len(names))
        test_probabilities = probability(
            model,
            materialize_rows(context, candidates, test, args.feature_set),
        ).reshape(len(test), len(names))
        transported, prior_offsets = transport_candidate_priors(
            torch.from_numpy(calibration_probabilities),
            torch.from_numpy(outcomes[calibration]),
            torch.from_numpy(test_probabilities),
            smoothing=1.0,
        )
        prior_mismatch = float(prior_offsets.abs().mean())
        prior_triggered = prior_mismatch > 0.25
        action_transported, action_prior_offsets = transport_candidate_action_priors(
            torch.from_numpy(calibration_probabilities),
            torch.from_numpy(outcomes[calibration]),
            torch.from_numpy(action_types[calibration]),
            torch.from_numpy(test_probabilities),
            torch.from_numpy(action_types[test]),
            num_action_types=action_width + 1,
            smoothing=1.0,
            hierarchy_strength=5.0,
        )
        calibration_probabilities = mask_invalid_candidates(
            calibration_probabilities,
            valid_candidates[calibration] if valid_candidates is not None else None,
        )
        test_probabilities = mask_invalid_candidates(
            test_probabilities,
            valid_candidates[test] if valid_candidates is not None else None,
        )
        transported_scores = mask_invalid_candidates(
            transported.numpy(),
            valid_candidates[test] if valid_candidates is not None else None,
        )
        action_transported_scores = mask_invalid_candidates(
            action_transported.numpy(),
            valid_candidates[test] if valid_candidates is not None else None,
        )
        absolute_params, absolute_calibration = tune_absolute(
            calibration_probabilities, outcomes[calibration]
        )
        family_margin, family_calibration = tune_family_gate(
            calibration_probabilities, outcomes[calibration]
        )
        selections = {
            "argmax": test_probabilities.argmax(axis=1),
            "atomic_argmax": test_probabilities[:, :3].argmax(axis=1),
            "family_gate": select_family_gate(test_probabilities, family_margin),
            "cascade": select_absolute(test_probabilities, absolute_params),
            "prior_transport": transported_scores.argmax(axis=1),
            "shift_triggered_transport": (
                transported_scores.argmax(axis=1)
                if prior_triggered
                else test_probabilities.argmax(axis=1)
            ),
            "action_prior_transport": action_transported_scores.argmax(axis=1),
        }
        if grammar_count:
            closure_margin, closure_calibration_successes = tune_closure_margin(
                calibration_probabilities,
                outcomes[calibration],
                generated_count,
            )
            (
                closure_risk_margin,
                closure_generated_score_ceiling,
                closure_risk_calibration_successes,
                closure_risk_calibration_admissions,
            ) = tune_closure_risk_gate(
                calibration_probabilities,
                outcomes[calibration],
                generated_count,
            )
            selections.update(
                {
                    "generated_argmax": test_probabilities[
                        :, :generated_count
                    ].argmax(axis=1),
                    "grammar_argmax": generated_count
                    + test_probabilities[:, generated_count:].argmax(axis=1),
                    "closure_margin": select_closure_with_margin(
                        test_probabilities, generated_count, closure_margin
                    ),
                    "closure_risk_gate": select_closure_with_risk_gate(
                        test_probabilities,
                        generated_count,
                        closure_risk_margin,
                        closure_generated_score_ceiling,
                    ),
                }
            )
        for variant, selected in selections.items():
            oof[variant].extend(zip(test.tolist(), selected.tolist()))
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "train_states": len(train),
                "calibration_states": len(calibration),
                "test_states": len(test),
                "absolute_params": list(absolute_params),
                "absolute_calibration": absolute_calibration,
                "family_margin": family_margin,
                "family_calibration": family_calibration,
                "prior_transport_smoothing": 1.0,
                "prior_transport_offsets": prior_offsets.numpy().tolist(),
                "prior_transport_mismatch": prior_mismatch,
                "prior_transport_threshold": 0.25,
                "prior_transport_triggered": prior_triggered,
                "action_prior_transport_hierarchy_strength": 5.0,
                "action_prior_transport_offsets": action_prior_offsets.numpy().tolist(),
                **(
                    {
                        "closure_admission_margin": closure_margin,
                        "closure_margin_calibration_success_count": closure_calibration_successes,
                        "closure_risk_margin": closure_risk_margin,
                        "closure_generated_score_ceiling": closure_generated_score_ceiling,
                        "closure_risk_calibration_success_count": closure_risk_calibration_successes,
                        "closure_risk_calibration_admissions": closure_risk_calibration_admissions,
                    }
                    if grammar_count
                    else {}
                ),
                "test": {
                    name: summarize(selected, outcomes[test], names)
                    for name, selected in selections.items()
                },
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    summaries = {}
    selection_report = {}
    for variant, pairs in oof.items():
        pairs.sort()
        indices = np.asarray([index for index, _ in pairs])
        if not np.array_equal(indices, np.arange(len(outcomes))):
            raise ValueError(f"incomplete OOF coverage for {variant}")
        selected = np.asarray([candidate for _, candidate in pairs])
        summaries[variant] = summarize(selected, outcomes, names)
        summaries[variant]["selection_family_counts"] = {
            "generated_atomic": int(np.sum(selected < 3)),
            "generated_joint": int(
                np.sum((selected >= 3) & (selected < generated_count))
            ),
            "zero_decoding_grammar": int(np.sum(selected >= generated_count)),
        }
        selection_report[variant] = selected.tolist()
    fixed_candidates = {
        name: {
            "success_count": int(outcomes[:, index].sum()),
            "success_rate": float(outcomes[:, index].mean()),
        }
        for index, name in enumerate(names)
    }
    best_name = max(names, key=lambda name: fixed_candidates[name]["success_count"])
    report = {
        "schema_version": "vera-success-oof-v1",
        "seed": args.seed,
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "states": len(outcomes),
        "episodes": len(set(map(str, artifact["episode_ids"]))),
        "fixed_P": summarize(np.ones(len(outcomes), dtype=np.int64), outcomes, names),
        "fixed_candidates": fixed_candidates,
        "best_fixed": {"name": best_name, **fixed_candidates[best_name]},
        "atomic_oracle": {
            "success_count": int(outcomes[:, :3].max(axis=1).sum()),
            "success_rate": float(outcomes[:, :3].max(axis=1).mean()),
        },
        "bank_oracle": {
            "success_count": int(outcomes.max(axis=1).sum()),
            "success_rate": float(outcomes.max(axis=1).mean()),
        },
        "variants": summaries,
        "folds": fold_reports,
        "selections": selection_report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key not in {"folds", "selections"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
