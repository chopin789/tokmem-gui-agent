#!/usr/bin/env python3
"""Fit and serialize VERA verifiers before prospective target generation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from pilot_vera_candidate_bank import (
    ablate_candidate_features,
    fit_binary,
    materialize_rows,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--max-features", type=float, default=0.05)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 43])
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

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = bank["state_context"].float().numpy()
    raw_candidates = bank["candidate_features"].float().numpy()
    candidates = ablate_candidate_features(
        raw_candidates,
        bank["feature_layout"],
        args.candidate_ablation,
    )
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    indices = np.arange(len(outcomes))
    rows = materialize_rows(context, candidates, indices, args.feature_set)
    target = outcomes.reshape(-1)
    models = []
    for seed in args.seeds:
        base = ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_features=args.max_features,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
        models.append(fit_binary(base, rows, target))
        print(json.dumps({"trained_seed": seed}), flush=True)
    bundle = {
        "schema_version": "vera-frozen-verifier-v2",
        "models": models,
        "seeds": list(args.seeds),
        "model_config": {
            "type": "ExtraTreesClassifier",
            "n_estimators": args.n_estimators,
            "max_features": args.max_features,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": "balanced",
            "selection": "argmax",
            "feature_set": args.feature_set,
            "candidate_ablation": args.candidate_ablation,
        },
        "feature_set": args.feature_set,
        "candidate_ablation": args.candidate_ablation,
        "candidate_names": list(bank["candidate_names"]),
        "state_context_width": context.shape[1],
        "raw_candidate_feature_width": raw_candidates.shape[2],
        "candidate_feature_width": candidates.shape[2],
        "materialized_feature_width": rows.shape[1],
        "feature_layout": bank["feature_layout"],
        "action_type_vocabulary": list(bank["action_type_vocabulary"]),
        "training_states": len(outcomes),
        "training_bank": str(args.bank.resolve()),
        "training_bank_sha256": sha256(args.bank),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output, compress=3)
    report = {key: value for key, value in bundle.items() if key != "models"}
    report["output"] = str(args.output.resolve())
    report["output_sha256"] = sha256(args.output)
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
