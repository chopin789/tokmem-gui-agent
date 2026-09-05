#!/usr/bin/env python3
"""Run a 2x2 frozen-verifier/candidate-bank attribution experiment.

The experiment crosses a verifier trained on the generated bank or the closed
bank with a target bank exposing generated candidates or generated+grammar
candidates. Cross-bank feature schemas are adapted without fitting: closed
features are truncated for the generated-trained verifier, while generated
features receive zero-valued primitive-identity columns for the closed-trained
verifier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from eval_vera_frozen import cluster_bootstrap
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


def adapt_width(raw: np.ndarray, width: int) -> tuple[np.ndarray, str]:
    current = raw.shape[-1]
    if current == width:
        return raw, "identity"
    if current > width:
        return raw[..., :width], f"truncate:{current}->{width}"
    return np.pad(raw, ((0, 0), (0, 0), (0, width - current))), f"zero-pad:{current}->{width}"


def score_cell(bundle: dict, bank: dict, bank_name: str) -> dict:
    context = bank["state_context"].float().numpy()
    raw = bank["candidate_features"].float().numpy()
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    names = list(bank["candidate_names"])
    raw, adaptation = adapt_width(raw, int(bundle["raw_candidate_feature_width"]))
    candidates = ablate_candidate_features(
        raw,
        bundle["feature_layout"],
        bundle.get("candidate_ablation", "none"),
    )
    if candidates.shape[-1] != int(bundle["candidate_feature_width"]):
        raise ValueError(
            f"adapted width {candidates.shape[-1]} != frozen width "
            f"{bundle['candidate_feature_width']}"
        )
    rows = materialize_rows(
        context,
        candidates,
        np.arange(len(outcomes)),
        bundle.get("feature_set", "context-candidate"),
    )
    variants = []
    for seed, model in zip(bundle["seeds"], bundle["models"]):
        scores = probability(model, rows).reshape(len(outcomes), len(names))
        selected = scores.argmax(axis=1)
        report = summarize(selected, outcomes, names)
        report.update(
            {
                "seed": int(seed),
                "selected_indices": selected.tolist(),
                "selected_grammar": int(np.sum(selected >= 12)),
            }
        )
        variants.append(report)
    rates = np.asarray([row["success_rate"] for row in variants], dtype=np.float64)
    return {
        "target_bank": bank_name,
        "feature_adaptation": adaptation,
        "candidate_count": len(names),
        "variants": variants,
        "mean_success_rate": float(rates.mean()),
        "sample_std_success_rate": float(rates.std(ddof=1)),
    }


def selected_outcomes(cell: dict, bank: dict, seed_index: int) -> np.ndarray:
    selected = np.asarray(cell["variants"][seed_index]["selected_indices"], dtype=np.int64)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    return outcomes[np.arange(len(outcomes)), selected]


def paired_comparison(
    left: dict,
    left_bank: dict,
    right: dict,
    right_bank: dict,
    episodes: list[str],
    label: str,
) -> dict:
    variants = []
    for index, seed in enumerate(left_seed["seed"] for left_seed in left["variants"]):
        if int(right["variants"][index]["seed"]) != int(seed):
            raise ValueError("seed order differs across cells")
        left_values = selected_outcomes(left, left_bank, index)
        right_values = selected_outcomes(right, right_bank, index)
        delta = right_values - left_values
        variants.append(
            {
                "seed": int(seed),
                "delta_successes": int(delta.sum()),
                "delta_pp": float(delta.mean() * 100.0),
                "benefit_harm": [int(np.sum(delta > 0)), int(np.sum(delta < 0))],
                "episode_cluster_bootstrap_95_delta_pp": cluster_bootstrap(
                    delta, episodes, int(seed)
                ),
            }
        )
    values = np.asarray([row["delta_pp"] for row in variants])
    return {
        "label": label,
        "direction": "right-minus-left",
        "variants": variants,
        "mean_delta_pp": float(values.mean()),
        "sample_std_delta_pp": float(values.std(ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-verifier", type=Path, required=True)
    parser.add_argument("--closed-verifier", type=Path, required=True)
    parser.add_argument("--generated-bank", type=Path, required=True)
    parser.add_argument("--closed-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    generated_bundle = joblib.load(args.generated_verifier)
    closed_bundle = joblib.load(args.closed_verifier)
    generated_bank = torch.load(args.generated_bank, map_location="cpu", weights_only=False)
    closed_bank = torch.load(args.closed_bank, map_location="cpu", weights_only=False)

    if list(map(str, generated_bank["state_ids"])) != list(map(str, closed_bank["state_ids"])):
        raise ValueError("target state IDs are not aligned")
    if list(map(str, generated_bank["episode_ids"])) != list(map(str, closed_bank["episode_ids"])):
        raise ValueError("target episode IDs are not aligned")
    if not torch.equal(generated_bank["outcomes"], closed_bank["outcomes"][:, :12]):
        raise ValueError("generated outcomes differ inside the closed bank")
    if not torch.equal(
        generated_bank["candidate_features"],
        closed_bank["candidate_features"][:, :12, : generated_bank["candidate_features"].shape[-1]],
    ):
        raise ValueError("generated candidate features differ inside the closed bank")

    cells = {
        "generated_train__generated_test": score_cell(
            generated_bundle, generated_bank, "generated"
        ),
        "generated_train__closed_test": score_cell(
            generated_bundle, closed_bank, "closed"
        ),
        "closed_train__generated_test": score_cell(
            closed_bundle, generated_bank, "generated"
        ),
        "closed_train__closed_test": score_cell(closed_bundle, closed_bank, "closed"),
    }
    episodes = list(map(str, generated_bank["episode_ids"]))
    comparisons = {
        "support_with_generated_trained_verifier": paired_comparison(
            cells["generated_train__generated_test"],
            generated_bank,
            cells["generated_train__closed_test"],
            closed_bank,
            episodes,
            "generated-trained: closed minus generated bank",
        ),
        "support_with_closed_trained_verifier": paired_comparison(
            cells["closed_train__generated_test"],
            generated_bank,
            cells["closed_train__closed_test"],
            closed_bank,
            episodes,
            "closed-trained: closed minus generated bank",
        ),
        "training_effect_on_generated_bank": paired_comparison(
            cells["generated_train__generated_test"],
            generated_bank,
            cells["closed_train__generated_test"],
            generated_bank,
            episodes,
            "generated bank: closed-trained minus generated-trained",
        ),
        "training_effect_on_closed_bank": paired_comparison(
            cells["generated_train__closed_test"],
            closed_bank,
            cells["closed_train__closed_test"],
            closed_bank,
            episodes,
            "closed bank: closed-trained minus generated-trained",
        ),
    }

    output = {
        "schema_version": "vera-frozen-cross-bank-2x2-v1",
        "protocol": (
            "prospective GUIOdyssey fresh-935 evaluation; both verifier bundles frozen "
            "on dev-200; cross-bank feature schemas adapted by deterministic truncation "
            "or zero-padding without fitting"
        ),
        "states": len(episodes),
        "episodes": len(set(episodes)),
        "inputs": {
            "generated_verifier": str(args.generated_verifier.resolve()),
            "generated_verifier_sha256": sha256(args.generated_verifier),
            "closed_verifier": str(args.closed_verifier.resolve()),
            "closed_verifier_sha256": sha256(args.closed_verifier),
            "generated_bank": str(args.generated_bank.resolve()),
            "generated_bank_sha256": sha256(args.generated_bank),
            "closed_bank": str(args.closed_bank.resolve()),
            "closed_bank_sha256": sha256(args.closed_bank),
        },
        "cells": cells,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    summary = {
        "cells": {key: value["mean_success_rate"] for key, value in cells.items()},
        "comparisons": {
            key: value["mean_delta_pp"] for key, value in comparisons.items()
        },
        "output": str(args.output.resolve()),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
