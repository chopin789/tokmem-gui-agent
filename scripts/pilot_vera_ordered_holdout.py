#!/usr/bin/env python3
"""Ordered, episode-disjoint 60/20/20 holdout for VERA-Bank."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from cuma.vera import transport_candidate_priors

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


def select_prior_anchored(
    probabilities: np.ndarray,
    prior: np.ndarray,
    anchor: int,
    alpha: float,
    margin: float,
) -> np.ndarray:
    """Blend global competence with local evidence, then require a safe switch."""

    scores = alpha * probabilities + (1.0 - alpha) * prior[None, :]
    proposed = scores.argmax(axis=1)
    advantage = scores[np.arange(len(scores)), proposed] - scores[:, anchor]
    return np.where((proposed != anchor) & (advantage >= margin), proposed, anchor)


def tune_prior_anchored(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    prior: np.ndarray,
    anchor: int,
) -> tuple[tuple[float, float], dict]:
    """Tune only the prior/local mixture and switch margin on calibration episodes."""

    best = None
    for alpha, margin in itertools.product(
        np.linspace(0.0, 1.0, 9),
        (0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3),
    ):
        selected = select_prior_anchored(probabilities, prior, anchor, alpha, margin)
        realized = outcomes[np.arange(len(outcomes)), selected]
        switches = int(np.sum(selected != anchor))
        candidate = (float(realized.mean()), -switches, -float(alpha), (float(alpha), margin))
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[3], {"success_rate": best[0], "switches": -best[1]}


def tune_dual_view(
    context_probabilities: np.ndarray,
    local_probabilities: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[float, dict]:
    best = None
    for context_weight in np.linspace(0.0, 1.0, 17):
        scores = context_weight * context_probabilities + (1.0 - context_weight) * local_probabilities
        selected = scores.argmax(axis=1)
        realized = outcomes[np.arange(len(outcomes)), selected]
        candidate = (float(realized.mean()), -abs(float(context_weight) - 0.5), context_weight)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return float(best[2]), {"success_rate": best[0]}


def select_confidence_view(
    context_probabilities: np.ndarray,
    local_probabilities: np.ndarray,
    context_margin_ratio: float,
) -> np.ndarray:
    context_ordered = np.sort(context_probabilities, axis=1)
    local_ordered = np.sort(local_probabilities, axis=1)
    context_margin = context_ordered[:, -1] - context_ordered[:, -2]
    local_margin = local_ordered[:, -1] - local_ordered[:, -2]
    use_context = context_margin >= context_margin_ratio * local_margin
    return np.where(
        use_context,
        context_probabilities.argmax(axis=1),
        local_probabilities.argmax(axis=1),
    )


def tune_confidence_view(
    context_probabilities: np.ndarray,
    local_probabilities: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[float, dict]:
    best = None
    for ratio in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 4.0):
        selected = select_confidence_view(context_probabilities, local_probabilities, ratio)
        realized = outcomes[np.arange(len(outcomes)), selected]
        candidate = (float(realized.mean()), -abs(np.log2(ratio)), ratio)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return float(best[2]), {"success_rate": best[0]}


def augment_comparison(
    summary: dict,
    selected: np.ndarray,
    outcomes: np.ndarray,
    reference: int,
    strongest_fixed: int,
) -> dict:
    delta = outcomes[np.arange(len(outcomes)), selected] - outcomes[:, reference]
    strongest_delta = outcomes[np.arange(len(outcomes)), selected] - outcomes[:, strongest_fixed]
    return {
        **summary,
        "delta_successes_vs_adaptive_anchor": int(delta.sum()),
        "delta_pp_vs_adaptive_anchor": float(delta.mean() * 100),
        "delta_successes_vs_test_best_fixed": int(strongest_delta.sum()),
        "delta_pp_vs_test_best_fixed": float(strongest_delta.mean() * 100),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.05)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="fraction of the fixed first-60%% training episode block to use",
    )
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
    parser.add_argument(
        "--dual-view",
        action="store_true",
        help="fit context-candidate and candidate-local verifiers and calibrate their fusion",
    )
    args = parser.parse_args()
    if not 0.0 < args.train_fraction <= 1.0:
        raise ValueError("--train-fraction must be in (0, 1]")

    artifact = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = artifact["state_context"].float().numpy()
    candidates = ablate_candidate_features(
        artifact["candidate_features"].float().numpy(),
        artifact["feature_layout"],
        args.candidate_ablation,
    )
    outcomes = artifact["outcomes"].numpy().astype(np.int64)
    names = list(artifact["candidate_names"])
    episodes = list(map(str, artifact["episode_ids"]))
    ordered_episodes = list(dict.fromkeys(episodes))
    train_stop = round(len(ordered_episodes) * 0.6)
    calibration_stop = round(len(ordered_episodes) * 0.8)
    full_train_episode_order = ordered_episodes[:train_stop]
    used_train_episodes = max(1, round(len(full_train_episode_order) * args.train_fraction))
    train_episodes = set(full_train_episode_order[:used_train_episodes])
    calibration_episodes = set(ordered_episodes[train_stop:calibration_stop])
    test_episodes = set(ordered_episodes[calibration_stop:])
    train = np.asarray([index for index, episode in enumerate(episodes) if episode in train_episodes])
    calibration = np.asarray(
        [index for index, episode in enumerate(episodes) if episode in calibration_episodes]
    )
    test = np.asarray([index for index, episode in enumerate(episodes) if episode in test_episodes])
    if train_episodes & calibration_episodes or train_episodes & test_episodes or calibration_episodes & test_episodes:
        raise AssertionError("episode split overlap")

    model = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        max_features=args.max_features,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
    )
    train_rows = materialize_rows(context, candidates, train, args.feature_set)
    calibration_rows = materialize_rows(context, candidates, calibration, args.feature_set)
    test_rows = materialize_rows(context, candidates, test, args.feature_set)
    fitted = fit_binary(model, train_rows, outcomes[train].reshape(-1))
    calibration_probabilities = probability(fitted, calibration_rows).reshape(
        len(calibration), len(names)
    )
    test_probabilities = probability(fitted, test_rows).reshape(len(test), len(names))
    dual_report = None
    local_probabilities = None
    if args.dual_view:
        if args.feature_set != "context-candidate":
            raise ValueError("--dual-view requires --feature-set context-candidate")
        local_model = fit_binary(
            model,
            materialize_rows(context, candidates, train, "candidate-only"),
            outcomes[train].reshape(-1),
        )
        local_calibration = probability(
            local_model,
            materialize_rows(context, candidates, calibration, "candidate-only"),
        ).reshape(len(calibration), len(names))
        local_probabilities = probability(
            local_model,
            materialize_rows(context, candidates, test, "candidate-only"),
        ).reshape(len(test), len(names))
        dual_weight, dual_calibration = tune_dual_view(
            calibration_probabilities, local_calibration, outcomes[calibration]
        )
        confidence_ratio, confidence_calibration = tune_confidence_view(
            calibration_probabilities, local_calibration, outcomes[calibration]
        )
        dual_report = {
            "context_weight": dual_weight,
            "calibration": dual_calibration,
            "confidence_context_margin_ratio": confidence_ratio,
            "confidence_calibration": confidence_calibration,
        }
    train_prior = (outcomes[train].sum(axis=0) + 1.0) / (len(train) + 2.0)
    adaptive_anchor = int(train_prior.argmax())
    cascade_params, cascade_calibration = tune_absolute(
        calibration_probabilities, outcomes[calibration]
    )
    family_margin, family_calibration = tune_family_gate(
        calibration_probabilities, outcomes[calibration]
    )
    anchored_params, anchored_calibration = tune_prior_anchored(
        calibration_probabilities,
        outcomes[calibration],
        train_prior,
        adaptive_anchor,
    )
    transported, prior_transport_offsets = transport_candidate_priors(
        torch.from_numpy(calibration_probabilities),
        torch.from_numpy(outcomes[calibration]),
        torch.from_numpy(test_probabilities),
        smoothing=1.0,
    )
    prior_transport_mismatch = float(prior_transport_offsets.abs().mean())
    prior_transport_triggered = prior_transport_mismatch > 0.25
    selections = {
        "argmax": test_probabilities.argmax(axis=1),
        "atomic_argmax": test_probabilities[:, :3].argmax(axis=1),
        "family_gate": select_family_gate(test_probabilities, family_margin),
        "cascade": select_absolute(test_probabilities, cascade_params),
        "prior_anchored": select_prior_anchored(
            test_probabilities,
            train_prior,
            adaptive_anchor,
            *anchored_params,
        ),
        "prior_transport": transported.argmax(dim=1).numpy(),
        "shift_triggered_transport": (
            transported.argmax(dim=1).numpy()
            if prior_transport_triggered
            else test_probabilities.argmax(axis=1)
        ),
    }
    if args.dual_view:
        assert dual_report is not None and local_probabilities is not None
        selections.update(
            {
                "local_argmax": local_probabilities.argmax(axis=1),
                "dual_view": (
                    dual_report["context_weight"] * test_probabilities
                    + (1.0 - dual_report["context_weight"]) * local_probabilities
                ).argmax(axis=1),
                "confidence_view": select_confidence_view(
                    test_probabilities,
                    local_probabilities,
                    dual_report["confidence_context_margin_ratio"],
                ),
            }
        )
    fixed_candidates = {
        name: {
            "success_count": int(outcomes[test, index].sum()),
            "success_rate": float(outcomes[test, index].mean()),
        }
        for index, name in enumerate(names)
    }
    best_fixed_name = max(names, key=lambda name: fixed_candidates[name]["success_count"])
    best_fixed_index = names.index(best_fixed_name)
    calibration_fixed_index = int(outcomes[calibration].mean(axis=0).argmax())
    train_fixed_index = int(outcomes[train].mean(axis=0).argmax())
    report = {
        "schema_version": "vera-ordered-holdout-v1",
        "seed": args.seed,
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "dual_view": dual_report,
        "split": {
            "policy": (
                "selected prefix of first 60% / next 20% calibration / "
                "last 20% test of episodes in dataset order"
            ),
            "train_fraction_of_fixed_block": args.train_fraction,
            "available_train_episodes": len(full_train_episode_order),
            "train_episodes": len(train_episodes),
            "calibration_episodes": len(calibration_episodes),
            "test_episodes": len(test_episodes),
            "train_states": len(train),
            "calibration_states": len(calibration),
            "test_states": len(test),
        },
        "cascade_params": list(cascade_params),
        "cascade_calibration": cascade_calibration,
        "family_margin": family_margin,
        "family_calibration": family_calibration,
        "adaptive_anchor": {
            "name": names[adaptive_anchor],
            "index": adaptive_anchor,
            "train_success_rate": float(outcomes[train, adaptive_anchor].mean()),
            "test": fixed_candidates[names[adaptive_anchor]],
        },
        "prior_anchored_params": {
            "alpha": anchored_params[0],
            "switch_margin": anchored_params[1],
        },
        "prior_anchored_calibration": anchored_calibration,
        "prior_transport": {
            "smoothing": 1.0,
            "logit_offsets": prior_transport_offsets.numpy().tolist(),
            "mean_absolute_logit_offset": prior_transport_mismatch,
            "trigger_threshold": 0.25,
            "triggered": prior_transport_triggered,
        },
        "fixed_P": summarize(np.ones(len(test), dtype=np.int64), outcomes[test], names),
        "fixed_candidates": fixed_candidates,
        "best_fixed": {"name": best_fixed_name, **fixed_candidates[best_fixed_name]},
        "train_selected_fixed": {
            "name": names[train_fixed_index],
            **fixed_candidates[names[train_fixed_index]],
        },
        "calibration_selected_fixed": {
            "name": names[calibration_fixed_index],
            **fixed_candidates[names[calibration_fixed_index]],
        },
        "test_oracle": {
            "success_count": int(outcomes[test].max(axis=1).sum()),
            "success_rate": float(outcomes[test].max(axis=1).mean()),
        },
        "variants": {
            variant: augment_comparison(
                summarize(selected, outcomes[test], names),
                selected,
                outcomes[test],
                adaptive_anchor,
                best_fixed_index,
            )
            for variant, selected in selections.items()
        },
        "test_indices": test.tolist(),
        "selections": {variant: selected.tolist() for variant, selected in selections.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"test_indices", "selections"}}, indent=2))


if __name__ == "__main__":
    main()
