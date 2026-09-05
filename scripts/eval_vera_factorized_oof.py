#!/usr/bin/env python3
"""Episode-disjoint evaluation of Factorized Action Verification (FAV).

FAV fits semantic and target-correctness heads on ordinary generated proposals
only.  It scores a generated action with the product of its two head
probabilities and a typed factor candidate with the product inherited from its
operation/value and target donors.  The primary rule has no admission gate or
factor-specific bias.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.ensemble import ExtraTreesClassifier

try:
    from build_vera_ui_graph_features import read_jsonl
    from pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        summarize,
    )
    from summarize_vera_multiseed import clustered_interval
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.build_vera_ui_graph_features import read_jsonl
    from scripts.pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        summarize,
    )
    from scripts.summarize_vera_multiseed import clustered_interval


ATOMIC_SOURCES = ("0", "P", "E")


def generated_component_labels(
    rows: list[dict[str, Any]], candidate_names: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact semantic and grounding labels for generated candidates."""

    semantic: list[list[int]] = []
    target: list[list[int]] = []
    expected_joint = candidate_names[3:]
    for row in rows:
        atomic = row["atomic"]
        joint = list(row["joint_lattice"])
        if len(joint) != len(expected_joint):
            raise ValueError("cache joint lattice does not match generated bank")
        candidates = [atomic[source] for source in ATOMIC_SOURCES] + joint
        semantic.append(
            [
                int(float(candidate.get("details", {}).get("operation_f1", 0.0)) == 1.0)
                for candidate in candidates
            ]
        )
        target.append(
            [
                int(bool(candidate.get("details", {}).get("element_correct", False)))
                for candidate in candidates
            ]
        )
    return np.asarray(semantic, dtype=np.int64), np.asarray(target, dtype=np.int64)


def factor_donor_indices(
    factor_specs: list[dict[str, Any]], generated_names: list[str]
) -> list[tuple[int, int]]:
    """Resolve the fixed donor graph encoded by the factor-bank manifest."""

    indices = {name: index for index, name in enumerate(generated_names)}
    pairs: list[tuple[int, int]] = []
    for spec in factor_specs:
        if spec.get("kind") != "typed_factor_binding":
            raise ValueError("FAV accepts only typed factor-binding closure rows")
        operator = str(spec["operator_source"])
        target = str(spec["target_source"])
        if operator not in ATOMIC_SOURCES or target not in ATOMIC_SOURCES:
            raise ValueError("factor donors must be atomic sources")
        if operator == target:
            raise ValueError("factor donors must be distinct")
        pairs.append((indices[operator], indices[target]))
    return pairs


def compose_fav_scores(
    semantic_probability: np.ndarray,
    target_probability: np.ndarray,
    donor_pairs: list[tuple[int, int]],
    factor_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return matched generated-only and raw-product closed-bank scores."""

    if semantic_probability.shape != target_probability.shape:
        raise ValueError("semantic and target probabilities must align")
    if semantic_probability.ndim != 2:
        raise ValueError("component probabilities must be state-by-candidate matrices")
    if factor_valid.shape != (len(semantic_probability), len(donor_pairs)):
        raise ValueError("factor-valid mask does not match donor graph")
    generated = semantic_probability * target_probability
    factor_columns = [
        semantic_probability[:, operator] * target_probability[:, target]
        for operator, target in donor_pairs
    ]
    factor = (
        np.stack(factor_columns, axis=1)
        if factor_columns
        else np.empty((len(generated), 0), dtype=generated.dtype)
    )
    factor = np.where(factor_valid, factor, -np.inf)
    return generated, np.concatenate([generated, factor], axis=1)


def mechanism_summary(
    outcomes: np.ndarray,
    generated_selected: np.ndarray,
    closed_selected: np.ndarray,
    generated_count: int,
) -> dict[str, Any]:
    """Audit factor rescue and collateral harm against the matched control."""

    rows = np.arange(len(outcomes))
    generated_success = outcomes[rows, generated_selected]
    closed_success = outcomes[rows, closed_selected]
    delta = closed_success - generated_success
    factor_oracle = outcomes[:, generated_count:].max(axis=1)
    generated_oracle = outcomes[:, :generated_count].max(axis=1)
    unique_hole = (generated_oracle == 0) & (factor_oracle == 1)
    factor_applicable = factor_oracle == 1
    factor_chosen = closed_selected >= generated_count
    selected_factor_successes = int(closed_success[factor_chosen].sum())
    factor_selections = int(factor_chosen.sum())
    return {
        "beneficial_switches": int(np.sum(delta > 0)),
        "harmful_switches": int(np.sum(delta < 0)),
        "net_successes": int(delta.sum()),
        "factor_selections": factor_selections,
        "factor_selected_successes": selected_factor_successes,
        "factor_selection_precision": (
            float(selected_factor_successes / factor_selections)
            if factor_selections
            else 0.0
        ),
        "unique_factor_holes": int(unique_hole.sum()),
        "unique_holes_recovered": int(closed_success[unique_hole].sum()),
        "factor_applicable_states": int(factor_applicable.sum()),
        "factor_applicable_delta_successes": int(delta[factor_applicable].sum()),
        "non_factor_applicable_states": int((~factor_applicable).sum()),
        "non_factor_applicable_delta_successes": int(delta[~factor_applicable].sum()),
    }


def make_head(seed: int, args: argparse.Namespace) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        max_features=args.max_features,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced",
        n_jobs=args.n_jobs,
        random_state=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.05)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=17)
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
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    args = parser.parse_args()

    closed_bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    factor_specs = list(closed_bank.get("grammar_candidates", []))
    generated_count = len(closed_bank["candidate_names"]) - len(factor_specs)
    if generated_count != 12 or len(factor_specs) != 6:
        raise ValueError("registered FAV expects a 12+6 factor-closure bank")
    generated_names = list(closed_bank["candidate_names"][:generated_count])
    donor_pairs = factor_donor_indices(factor_specs, generated_names)

    base_path = Path(closed_bank["provenance"]["base_bank"])
    base_bank = torch.load(base_path, map_location="cpu", weights_only=False)
    if list(base_bank["candidate_names"]) != generated_names:
        raise ValueError("base bank candidate schema does not match closed bank")
    if list(map(str, base_bank["state_ids"])) != list(map(str, closed_bank["state_ids"])):
        raise ValueError("base and closed bank state order differs")

    cache_path = args.cache or Path(closed_bank["provenance"]["factor_cache"])
    cache_rows = read_jsonl(cache_path)
    by_state = {str(row["state_id"]): row for row in cache_rows}
    state_ids = list(map(str, closed_bank["state_ids"]))
    if len(by_state) != len(cache_rows) or set(by_state) != set(state_ids):
        raise ValueError("cache state IDs do not match factor bank")
    cache_rows = [by_state[state_id] for state_id in state_ids]
    semantic_labels, target_labels = generated_component_labels(
        cache_rows, generated_names
    )

    outcomes = closed_bank["outcomes"].numpy().astype(np.int64)
    valid = closed_bank["candidate_valid_mask"].numpy().astype(bool)
    factor_valid = valid[:, generated_count:]
    expected_factor_outcomes = np.stack(
        [
            semantic_labels[:, operator] * target_labels[:, target]
            for operator, target in donor_pairs
        ],
        axis=1,
    )
    if not np.array_equal(
        outcomes[:, generated_count:], expected_factor_outcomes * factor_valid
    ):
        raise ValueError("factor outcomes do not match the registered donor graph")

    context = base_bank["state_context"].float().numpy()
    raw_candidates = base_bank["candidate_features"].float().numpy()
    candidates = ablate_candidate_features(
        raw_candidates,
        base_bank["feature_layout"],
        args.candidate_ablation,
    )
    folds = closed_bank["folds"].numpy().astype(np.int64)
    episodes = np.asarray(list(map(str, closed_bank["episode_ids"])))
    if len(context) != len(outcomes) or semantic_labels.shape != outcomes[:, :12].shape:
        raise ValueError("FAV inputs are not state aligned")

    oof_semantic = np.zeros_like(semantic_labels, dtype=np.float64)
    oof_target = np.zeros_like(target_labels, dtype=np.float64)
    fold_reports = []
    for test_fold in range(int(folds.max()) + 1):
        train = np.flatnonzero(folds != test_fold)
        test = np.flatnonzero(folds == test_fold)
        if set(episodes[train].tolist()) & set(episodes[test].tolist()):
            raise ValueError("episode leakage between FAV train and test folds")
        train_rows = materialize_rows(context, candidates, train, args.feature_set)
        test_rows = materialize_rows(context, candidates, test, args.feature_set)
        semantic_model = fit_binary(
            make_head(args.seed, args),
            train_rows,
            semantic_labels[train].reshape(-1),
        )
        target_model = fit_binary(
            make_head(args.seed + 100000, args),
            train_rows,
            target_labels[train].reshape(-1),
        )
        oof_semantic[test] = probability(semantic_model, test_rows).reshape(
            len(test), generated_count
        )
        oof_target[test] = probability(target_model, test_rows).reshape(
            len(test), generated_count
        )
        fold_reports.append(
            {
                "test_fold": test_fold,
                "train_states": len(train),
                "test_states": len(test),
                "train_episodes": len(set(episodes[train].tolist())),
                "test_episodes": len(set(episodes[test].tolist())),
                "episode_overlap": 0,
                "semantic_train_positive_rate": float(semantic_labels[train].mean()),
                "target_train_positive_rate": float(target_labels[train].mean()),
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    generated_scores, closed_scores = compose_fav_scores(
        oof_semantic, oof_target, donor_pairs, factor_valid
    )
    generated_selected = generated_scores.argmax(axis=1)
    closed_selected = closed_scores.argmax(axis=1)
    rows = np.arange(len(outcomes))
    generated_success = outcomes[rows, generated_selected]
    closed_success = outcomes[rows, closed_selected]
    delta = closed_success - generated_success
    benefit = int(np.sum(delta > 0))
    harm = int(np.sum(delta < 0))
    discordant = benefit + harm
    mechanism = mechanism_summary(
        outcomes, generated_selected, closed_selected, generated_count
    )
    report = {
        "schema_version": "vera-factorized-action-verification-oof-v1",
        "method": {
            "name": "Factorized Action Verification",
            "primary_rule": "raw donor product; beta=0",
            "generated_score": "p_sem(x,A_i) * p_tgt(x,A_i)",
            "factor_score": "p_sem(x,A_s) * p_tgt(x,A_t)",
            "component_training_candidates": "generated 12-bank only",
            "factor_specific_model": False,
            "admission_gate": False,
        },
        "seed": args.seed,
        "states": len(outcomes),
        "episodes": len(set(episodes.tolist())),
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "component_labels": {
            "rows": int(semantic_labels.size),
            "semantic_positive_count": int(semantic_labels.sum()),
            "semantic_positive_rate": float(semantic_labels.mean()),
            "target_positive_count": int(target_labels.sum()),
            "target_positive_rate": float(target_labels.mean()),
            "joint_success_count": int(outcomes[:, :generated_count].sum()),
            "joint_success_rate": float(outcomes[:, :generated_count].mean()),
        },
        "head_oof": {
            "semantic_brier": float(np.mean((oof_semantic - semantic_labels) ** 2)),
            "target_brier": float(np.mean((oof_target - target_labels) ** 2)),
            "semantic_mean_probability": float(oof_semantic.mean()),
            "target_mean_probability": float(oof_target.mean()),
        },
        "bank_oracle": {
            "generated_success_count": int(outcomes[:, :generated_count].max(axis=1).sum()),
            "closed_success_count": int(outcomes.max(axis=1).sum()),
        },
        "variants": {
            "fav_generated_argmax": summarize(
                generated_selected, outcomes, list(closed_bank["candidate_names"])
            ),
            "fav_closed_argmax": summarize(
                closed_selected, outcomes, list(closed_bank["candidate_names"])
            ),
        },
        "paired_closed_vs_generated": {
            "delta_successes": int(delta.sum()),
            "delta_pp": float(100.0 * delta.mean()),
            "benefit_harm": [benefit, harm],
            "mcnemar_exact_two_sided_p": (
                float(binomtest(benefit, discordant, 0.5).pvalue)
                if discordant
                else 1.0
            ),
            "episode_cluster_bootstrap_95_delta_pp": clustered_interval(
                delta,
                episodes,
                seed=20000 + args.seed,
                samples=args.bootstrap_samples,
            ),
        },
        "mechanism": mechanism,
        "folds": fold_reports,
        "selections": {
            "fav_generated_argmax": generated_selected.tolist(),
            "fav_closed_argmax": closed_selected.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "selections"}, indent=2))


if __name__ == "__main__":
    main()
