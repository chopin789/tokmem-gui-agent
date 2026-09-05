#!/usr/bin/env python3
"""Frozen source-to-target evaluation of Factorized Action Verification.

The two component heads are fit once on all source generated candidates.  The
target outcome tensor and target component labels are deliberately untouched
until both generated-only and factor-closed selections have been materialized.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import binomtest

try:
    from build_vera_ui_graph_features import read_jsonl
    from eval_vera_factorized_oof import (
        compose_fav_scores,
        factor_donor_indices,
        generated_component_labels,
        make_head,
        mechanism_summary,
    )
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
    from scripts.eval_vera_factorized_oof import (
        compose_fav_scores,
        factor_donor_indices,
        generated_component_labels,
        make_head,
        mechanism_summary,
    )
    from scripts.pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
        summarize,
    )
    from scripts.summarize_vera_multiseed import clustered_interval


GENERATED_COUNT = 12
FACTOR_COUNT = 6


def ordered_cache_rows(path: Path, state_ids: list[str]) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    by_state = {str(row["state_id"]): row for row in rows}
    if len(by_state) != len(rows) or set(by_state) != set(state_ids):
        raise ValueError(f"{path}: cache state IDs do not match bank state IDs")
    return [by_state[state_id] for state_id in state_ids]


def load_base_bank(closed_bank: dict[str, Any]) -> dict[str, Any]:
    base_path = Path(closed_bank["provenance"]["base_bank"])
    base_bank = torch.load(base_path, map_location="cpu", weights_only=False)
    if list(base_bank["candidate_names"]) != list(
        closed_bank["candidate_names"][:GENERATED_COUNT]
    ):
        raise ValueError("base and factor-closed candidate schemas differ")
    if list(map(str, base_bank["state_ids"])) != list(
        map(str, closed_bank["state_ids"])
    ):
        raise ValueError("base and factor-closed state orders differ")
    return base_bank


def validate_closed_schema(closed_bank: dict[str, Any]) -> list[tuple[int, int]]:
    names = list(closed_bank["candidate_names"])
    specs = list(closed_bank.get("grammar_candidates", []))
    if len(names) != GENERATED_COUNT + FACTOR_COUNT or len(specs) != FACTOR_COUNT:
        raise ValueError("frozen FAV requires a 12+6 factor-closure bank")
    return factor_donor_indices(specs, names[:GENERATED_COUNT])


def candidate_rows(
    base_bank: dict[str, Any],
    *,
    feature_set: str,
    candidate_ablation: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context = base_bank["state_context"].float().numpy()
    candidates = ablate_candidate_features(
        base_bank["candidate_features"].float().numpy(),
        base_bank["feature_layout"],
        candidate_ablation,
    )
    indices = np.arange(len(context), dtype=np.int64)
    rows = materialize_rows(context, candidates, indices, feature_set)
    return context, candidates, rows


def select_without_target_labels(
    semantic_probability: np.ndarray,
    target_probability: np.ndarray,
    donor_pairs: list[tuple[int, int]],
    factor_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Freeze both target selections using scores and legality only."""

    generated_scores, closed_scores = compose_fav_scores(
        semantic_probability,
        target_probability,
        donor_pairs,
        factor_valid,
    )
    return generated_scores.argmax(axis=1), closed_scores.argmax(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bank", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path)
    parser.add_argument("--target-inference-bank", type=Path, required=True)
    parser.add_argument("--target-evaluation-bank", type=Path, required=True)
    parser.add_argument("--target-cache", type=Path)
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

    # Source fitting phase: only source labels and generated-candidate features
    # are made available to either model.
    source_closed = torch.load(args.source_bank, map_location="cpu", weights_only=False)
    source_pairs = validate_closed_schema(source_closed)
    source_base = load_base_bank(source_closed)
    source_state_ids = list(map(str, source_closed["state_ids"]))
    source_cache_path = args.source_cache or Path(
        source_closed["provenance"]["factor_cache"]
    )
    source_cache = ordered_cache_rows(source_cache_path, source_state_ids)
    source_semantic, source_target = generated_component_labels(
        source_cache,
        list(source_closed["candidate_names"][:GENERATED_COUNT]),
    )
    _, source_candidates, source_rows = candidate_rows(
        source_base,
        feature_set=args.feature_set,
        candidate_ablation=args.candidate_ablation,
    )
    semantic_model = fit_binary(
        make_head(args.seed, args), source_rows, source_semantic.reshape(-1)
    )
    target_model = fit_binary(
        make_head(args.seed + 100000, args),
        source_rows,
        source_target.reshape(-1),
    )

    # Target selection phase: outcome tensors and component labels remain
    # inaccessible.  Only the label-independent legality mask is consulted.
    target_view = torch.load(
        args.target_inference_bank, map_location="cpu", weights_only=False
    )
    if target_view.get("schema_version") != "vera-fav-label-free-inference-view-v1":
        raise ValueError("target selection requires a label-free inference view")
    forbidden_target_fields = {
        "outcomes",
        "folds",
        "preferences",
        "sign_targets",
    }
    if forbidden_target_fields & set(target_view):
        raise ValueError("target inference view contains label-bearing fields")
    target_pairs = validate_closed_schema(target_view)
    if target_pairs != source_pairs:
        raise ValueError("source and target factor donor graphs differ")
    if list(target_view["candidate_names"]) != list(source_closed["candidate_names"]):
        raise ValueError("source and target candidate order differs")
    _, target_candidates, target_rows = candidate_rows(
        target_view,
        feature_set=args.feature_set,
        candidate_ablation=args.candidate_ablation,
    )
    if source_candidates.shape[1:] != target_candidates.shape[1:]:
        raise ValueError("source and target generated feature layouts differ")
    target_semantic_probability = probability(semantic_model, target_rows).reshape(
        len(target_candidates), GENERATED_COUNT
    )
    target_target_probability = probability(target_model, target_rows).reshape(
        len(target_candidates), GENERATED_COUNT
    )
    factor_valid = (
        target_view["candidate_valid_mask"].numpy().astype(bool)[:, GENERATED_COUNT:]
    )
    generated_selected, closed_selected = select_without_target_labels(
        target_semantic_probability,
        target_target_probability,
        target_pairs,
        factor_valid,
    )

    # Evaluation phase begins only after both target selections are frozen.
    target_closed = torch.load(
        args.target_evaluation_bank, map_location="cpu", weights_only=False
    )
    evaluation_pairs = validate_closed_schema(target_closed)
    if evaluation_pairs != target_pairs:
        raise ValueError("inference and evaluation donor graphs differ")
    if list(target_closed["candidate_names"]) != list(target_view["candidate_names"]):
        raise ValueError("inference and evaluation candidate orders differ")
    if list(map(str, target_closed["state_ids"])) != list(
        map(str, target_view["state_ids"])
    ):
        raise ValueError("inference and evaluation state orders differ")
    if list(map(str, target_closed["episode_ids"])) != list(
        map(str, target_view["episode_ids"])
    ):
        raise ValueError("inference and evaluation episode orders differ")
    outcomes = target_closed["outcomes"].numpy().astype(np.int64)
    target_state_ids = list(map(str, target_closed["state_ids"]))
    target_cache_path = args.target_cache or Path(
        target_closed["provenance"]["factor_cache"]
    )
    target_cache = ordered_cache_rows(target_cache_path, target_state_ids)
    target_semantic, target_target = generated_component_labels(
        target_cache,
        list(target_closed["candidate_names"][:GENERATED_COUNT]),
    )
    expected_factor_outcomes = np.stack(
        [
            target_semantic[:, operator] * target_target[:, target]
            for operator, target in target_pairs
        ],
        axis=1,
    )
    if not np.array_equal(
        outcomes[:, GENERATED_COUNT:], expected_factor_outcomes * factor_valid
    ):
        raise ValueError("target factor outcomes disagree with frozen donor graph")

    rows = np.arange(len(outcomes))
    generated_success = outcomes[rows, generated_selected]
    closed_success = outcomes[rows, closed_selected]
    delta = closed_success - generated_success
    benefit = int(np.sum(delta > 0))
    harm = int(np.sum(delta < 0))
    discordant = benefit + harm
    episodes = np.asarray(list(map(str, target_closed["episode_ids"])))
    report = {
        "schema_version": "vera-factorized-action-verification-frozen-v1",
        "method": {
            "name": "Factorized Action Verification",
            "primary_rule": "raw donor product; beta=0",
            "generated_score": "p_sem(x,A_i) * p_tgt(x,A_i)",
            "factor_score": "p_sem(x,A_s) * p_tgt(x,A_t)",
            "component_training_candidates": "source generated 12-bank only",
            "factor_specific_model": False,
            "admission_gate": False,
            "target_fitting": False,
            "target_calibration": False,
        },
        "seed": args.seed,
        "source": {
            "states": len(source_state_ids),
            "episodes": len(set(map(str, source_closed["episode_ids"]))),
            "component_rows": int(source_semantic.size),
            "semantic_positive_count": int(source_semantic.sum()),
            "semantic_positive_rate": float(source_semantic.mean()),
            "target_positive_count": int(source_target.sum()),
            "target_positive_rate": float(source_target.mean()),
        },
        "target": {
            "states": len(outcomes),
            "episodes": len(set(episodes.tolist())),
            "inference_view_schema": target_view["schema_version"],
            "labels_accessed_after_selection": True,
        },
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "bank_oracle": {
            "generated_success_count": int(
                outcomes[:, :GENERATED_COUNT].max(axis=1).sum()
            ),
            "closed_success_count": int(outcomes.max(axis=1).sum()),
        },
        "variants": {
            "fav_generated_argmax": summarize(
                generated_selected,
                outcomes,
                list(target_closed["candidate_names"]),
            ),
            "fav_closed_argmax": summarize(
                closed_selected,
                outcomes,
                list(target_closed["candidate_names"]),
            ),
        },
        "paired_closed_vs_generated": {
            "delta_successes": int(delta.sum()),
            "delta_pp": float(100.0 * delta.mean()),
            "benefit_harm": [benefit, harm],
            "mcnemar_exact_two_sided_p": (
                float(binomtest(benefit, discordant, 0.5).pvalue) if discordant else 1.0
            ),
            "episode_cluster_bootstrap_95_delta_pp": clustered_interval(
                delta,
                episodes,
                seed=30000 + args.seed,
                samples=args.bootstrap_samples,
            ),
        },
        "mechanism": mechanism_summary(
            outcomes, generated_selected, closed_selected, GENERATED_COUNT
        ),
        "selections": {
            "fav_generated_argmax": generated_selected.tolist(),
            "fav_closed_argmax": closed_selected.tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "selections"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
