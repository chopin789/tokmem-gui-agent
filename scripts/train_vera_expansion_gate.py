#!/usr/bin/env python3
"""Train a target-blind VERA counterfactual expansion-value gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

from eval_vera_staged_bank_oof import atomic_gate_features
from pilot_vera_candidate_bank import (
    ablate_candidate_features,
    fit_binary,
    materialize_rows,
    probability,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-features", type=float, default=0.5)
    parser.add_argument("--min-samples-leaf", type=int, default=5)
    parser.add_argument("--expansion-budget", type=float, default=0.75)
    args = parser.parse_args()
    if not 0.0 < args.expansion_budget < 1.0:
        raise ValueError("expansion budget must lie in (0, 1)")

    verifier = joblib.load(args.verifier)
    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    if list(bank["candidate_names"]) != list(verifier["candidate_names"]):
        raise ValueError("candidate schema differs from the frozen verifier")
    context = bank["state_context"].float().numpy()
    raw_candidates = bank["candidate_features"].float().numpy()
    candidates = ablate_candidate_features(
        raw_candidates, bank["feature_layout"], verifier["candidate_ablation"]
    )
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    rows = materialize_rows(
        context, candidates, np.arange(len(outcomes)), verifier["feature_set"]
    )
    gate_models = []
    training_reports = []
    for seed, model in zip(verifier["seeds"], verifier["models"]):
        scores = probability(model, rows).reshape(
            len(outcomes), len(verifier["candidate_names"])
        )
        atomic_oracle = outcomes[:, :3].max(axis=1)
        joint_oracle = outcomes[:, 3:].max(axis=1)
        counterfactual_value = joint_oracle - atomic_oracle
        features = atomic_gate_features(scores, candidates, bank["feature_layout"])
        base = ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_features=args.max_features,
            min_samples_leaf=args.min_samples_leaf,
            class_weight="balanced",
            n_jobs=-1,
            random_state=10_000 + int(seed),
        )
        gate_models.append(
            fit_binary(
                base,
                features,
                (counterfactual_value > 0).astype(np.int64),
            )
        )
        training_reports.append(
            {
                "seed": int(seed),
                "joint_oracle_unique_successes": int(
                    np.sum(counterfactual_value > 0)
                ),
                "atomic_oracle_unique_successes": int(
                    np.sum(counterfactual_value < 0)
                ),
                "oracle_ties": int(np.sum(counterfactual_value == 0)),
                "feature_width": int(features.shape[1]),
            }
        )
        print(json.dumps({"trained_gate_seed": int(seed)}), flush=True)

    payload = {
        "schema_version": "vera-frozen-expansion-gate-v1",
        "method": "atomic-evidence predictor of counterfactual joint-bank headroom",
        "models": gate_models,
        "seeds": list(map(int, verifier["seeds"])),
        "model_config": {
            "type": "ExtraTreesClassifier",
            "n_estimators": args.n_estimators,
            "max_features": args.max_features,
            "min_samples_leaf": args.min_samples_leaf,
            "class_weight": "balanced",
        },
        "gate_inputs": (
            "atomic verifier scores, pairwise atomic proposal agreement, "
            "atomic action syntax, atomic UI geometry"
        ),
        "joint_candidate_features_used_by_gate": False,
        "target": "max_J success > max_{0,P,E} success on source training states",
        "expansion_budget": args.expansion_budget,
        "candidate_names": list(verifier["candidate_names"]),
        "feature_layout": bank["feature_layout"],
        "training_states": len(outcomes),
        "training_bank": str(args.bank.resolve()),
        "training_bank_sha256": sha256(args.bank),
        "source_verifier": str(args.verifier.resolve()),
        "source_verifier_sha256": sha256(args.verifier),
        "training_reports": training_reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, args.output, compress=3)
    manifest = {key: value for key, value in payload.items() if key != "models"}
    manifest["output"] = str(args.output.resolve())
    manifest["output_sha256"] = sha256(args.output)
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
