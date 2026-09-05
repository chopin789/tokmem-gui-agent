#!/usr/bin/env python3
"""Run a common-schema, identity-masked 2x2 bank attribution control.

Both generated-bank and closed-bank verifiers are fitted from scratch after
removing disagreement, source-identity, and primitive-identity columns.  The
remaining candidate representation has the same width in every train/test
cell, so the control separates candidate exposure from the effect of explicit
candidate identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from eval_vera_frozen import cluster_bootstrap
from pilot_vera_candidate_bank import fit_binary, materialize_rows, probability


SEEDS = (17, 29, 43)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def common_features(bank: dict, common_stop: int) -> np.ndarray:
    """Retain semantic/action/UI columns before disagreement and identities."""

    raw = bank["candidate_features"].float().numpy()
    if raw.shape[-1] < common_stop:
        raise ValueError(f"candidate width {raw.shape[-1]} < common stop {common_stop}")
    return raw[..., :common_stop]


def fit_models(bank: dict, common_stop: int, n_estimators: int) -> list:
    context = bank["state_context"].float().numpy()
    candidates = common_features(bank, common_stop)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    rows = materialize_rows(
        context, candidates, np.arange(len(outcomes)), "context-candidate"
    )
    target = outcomes.reshape(-1)
    models = []
    for seed in SEEDS:
        base = ExtraTreesClassifier(
            n_estimators=n_estimators,
            max_features=0.05,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        models.append(fit_binary(base, rows, target))
        print(json.dumps({"trained_seed": seed, "training_candidates": outcomes.shape[1]}), flush=True)
    return models


def score(models: list, bank: dict, common_stop: int) -> tuple[dict, list[np.ndarray]]:
    context = bank["state_context"].float().numpy()
    candidates = common_features(bank, common_stop)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    rows = materialize_rows(
        context, candidates, np.arange(len(outcomes)), "context-candidate"
    )
    variants = []
    realized = []
    for seed, model in zip(SEEDS, models):
        scores = probability(model, rows).reshape(outcomes.shape)
        selected = scores.argmax(axis=1)
        values = outcomes[np.arange(len(outcomes)), selected]
        realized.append(values)
        variants.append(
            {
                "seed": seed,
                "successes": int(values.sum()),
                "success_rate": float(values.mean()),
            }
        )
    rates = np.asarray([row["success_rate"] for row in variants])
    return (
        {
            "candidate_count": int(outcomes.shape[1]),
            "variants": variants,
            "mean_success_rate": float(rates.mean()),
            "sample_std_success_rate": float(rates.std(ddof=1)),
        },
        realized,
    )


def paired(
    left: list[np.ndarray],
    right: list[np.ndarray],
    episodes: list[str],
    label: str,
) -> dict:
    variants = []
    for seed, left_values, right_values in zip(SEEDS, left, right):
        delta = right_values - left_values
        variants.append(
            {
                "seed": seed,
                "delta_pp": float(delta.mean() * 100.0),
                "benefit_harm": [int(np.sum(delta > 0)), int(np.sum(delta < 0))],
                "episode_cluster_bootstrap_95_delta_pp": cluster_bootstrap(
                    delta, episodes, seed
                ),
            }
        )
    values = np.asarray([row["delta_pp"] for row in variants])
    return {
        "label": label,
        "variants": variants,
        "mean_delta_pp": float(values.mean()),
        "sample_std_delta_pp": float(values.std(ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-train", type=Path, required=True)
    parser.add_argument("--closed-train", type=Path, required=True)
    parser.add_argument("--generated-test", type=Path, required=True)
    parser.add_argument("--closed-test", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    banks = {
        "generated_train": torch.load(args.generated_train, map_location="cpu", weights_only=False),
        "closed_train": torch.load(args.closed_train, map_location="cpu", weights_only=False),
        "generated_test": torch.load(args.generated_test, map_location="cpu", weights_only=False),
        "closed_test": torch.load(args.closed_test, map_location="cpu", weights_only=False),
    }
    for split in ("train", "test"):
        generated = banks[f"generated_{split}"]
        closed = banks[f"closed_{split}"]
        if list(map(str, generated["state_ids"])) != list(map(str, closed["state_ids"])):
            raise ValueError(f"{split} state IDs are not aligned")
        if not torch.equal(generated["outcomes"], closed["outcomes"][:, :12]):
            raise ValueError(f"{split} generated outcomes differ inside closed bank")

    closed_layout = banks["closed_train"]["feature_layout"]
    common_stop = int(closed_layout["disagreement"][0])
    if common_stop != int(closed_layout["ui_geometry"][1]):
        raise ValueError("expected disagreement and identity features after UI geometry")

    generated_models = fit_models(
        banks["generated_train"], common_stop, args.n_estimators
    )
    closed_models = fit_models(banks["closed_train"], common_stop, args.n_estimators)

    cells = {}
    realized = {}
    for train_name, models in (
        ("generated", generated_models),
        ("closed", closed_models),
    ):
        for test_name in ("generated", "closed"):
            key = f"{train_name}_train__{test_name}_test"
            cells[key], realized[key] = score(
                models, banks[f"{test_name}_test"], common_stop
            )

    episodes = list(map(str, banks["generated_test"]["episode_ids"]))
    comparisons = {
        "bank_effect_generated_trained": paired(
            realized["generated_train__generated_test"],
            realized["generated_train__closed_test"],
            episodes,
            "generated-trained: closed minus generated bank",
        ),
        "bank_effect_closed_trained": paired(
            realized["closed_train__generated_test"],
            realized["closed_train__closed_test"],
            episodes,
            "closed-trained: closed minus generated bank",
        ),
        "training_effect_generated_bank": paired(
            realized["generated_train__generated_test"],
            realized["closed_train__generated_test"],
            episodes,
            "generated bank: closed-trained minus generated-trained",
        ),
        "training_effect_closed_bank": paired(
            realized["generated_train__closed_test"],
            realized["closed_train__closed_test"],
            episodes,
            "closed bank: closed-trained minus generated-trained",
        ),
    }
    interaction_left = [
        closed - generated
        for generated, closed in zip(
            realized["generated_train__generated_test"],
            realized["generated_train__closed_test"],
        )
    ]
    interaction_right = [
        closed - generated
        for generated, closed in zip(
            realized["closed_train__generated_test"],
            realized["closed_train__closed_test"],
        )
    ]
    comparisons["interaction"] = paired(
        interaction_left,
        interaction_right,
        episodes,
        "difference-in-differences: closed-trained minus generated-trained bank effect",
    )

    paths = {
        "generated_train": args.generated_train,
        "closed_train": args.closed_train,
        "generated_test": args.generated_test,
        "closed_test": args.closed_test,
    }
    output = {
        "schema_version": "vera-cross-bank-identity-masked-v1",
        "protocol": (
            "fresh GUIOdyssey held-out-935 2x2; both verifiers refitted after "
            "dropping disagreement, source identity, and primitive identity"
        ),
        "states": len(episodes),
        "episodes": len(set(episodes)),
        "seeds": list(SEEDS),
        "n_estimators": args.n_estimators,
        "common_candidate_feature_width": common_stop,
        "materialized_feature_width": int(
            banks["generated_train"]["state_context"].shape[1] + common_stop
        ),
        "inputs": {
            name: {"path": str(path.resolve()), "sha256": sha256(path)}
            for name, path in paths.items()
        },
        "cells": cells,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cells": {key: value["mean_success_rate"] for key, value in cells.items()},
                "comparisons": {
                    key: value["mean_delta_pp"] for key, value in comparisons.items()
                },
                "output": str(args.output.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
