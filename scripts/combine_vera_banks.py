#!/usr/bin/env python3
"""Concatenate compatible VERA candidate banks without changing their order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

try:
    from build_controller_descriptors import balanced_episode_folds
except ModuleNotFoundError:  # imported as ``scripts.combine_vera_banks`` in tests
    from scripts.build_controller_descriptors import balanced_episode_folds


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_feature_layout(layout: dict, candidate_width: int) -> dict:
    """Normalize pre-v2 layout metadata without changing physical features."""

    normalized = {key: list(value) for key, value in layout.items()}
    if "disagreement" not in normalized:
        start = int(normalized["ui_geometry"][1])
        normalized["disagreement"] = [start, start + 8]
    if "source_identity" not in normalized:
        normalized["source_identity"] = [candidate_width - 8, candidate_width]
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-folds", type=int, default=5)
    args = parser.parse_args()
    if len(args.bank) < 2:
        raise ValueError("at least two banks are required")

    banks = [torch.load(path, map_location="cpu", weights_only=False) for path in args.bank]
    reference = banks[0]
    exact_keys = (
        "schema_version",
        "candidate_names",
        "j_gains",
        "action_type_vocabulary",
    )
    for path, bank in zip(args.bank[1:], banks[1:]):
        for key in exact_keys:
            if bank[key] != reference[key]:
                raise ValueError(f"{path}: incompatible {key}")
        if bank["state_context"].shape[1:] != reference["state_context"].shape[1:]:
            raise ValueError(f"{path}: incompatible state-context shape")
        if bank["candidate_features"].shape[1:] != reference["candidate_features"].shape[1:]:
            raise ValueError(f"{path}: incompatible candidate-feature shape")
        reference_layout = normalized_feature_layout(
            reference["feature_layout"], int(reference["candidate_features"].shape[-1])
        )
        bank_layout = normalized_feature_layout(
            bank["feature_layout"], int(bank["candidate_features"].shape[-1])
        )
        if bank_layout != reference_layout:
            raise ValueError(f"{path}: incompatible feature_layout")

    state_ids = [str(item) for bank in banks for item in bank["state_ids"]]
    episode_ids = [str(item) for bank in banks for item in bank["episode_ids"]]
    if len(state_ids) != len(set(state_ids)):
        raise ValueError("banks overlap in state IDs")
    artifact = {
        "schema_version": reference["schema_version"],
        "state_ids": state_ids,
        "episode_ids": episode_ids,
        "folds": balanced_episode_folds(episode_ids, args.num_folds),
        "candidate_names": list(reference["candidate_names"]),
        "j_gains": list(reference["j_gains"]),
        "state_context": torch.cat([bank["state_context"] for bank in banks]),
        "candidate_features": torch.cat([bank["candidate_features"] for bank in banks]),
        "outcomes": torch.cat([bank["outcomes"] for bank in banks]),
        "action_type_vocabulary": list(reference["action_type_vocabulary"]),
        "feature_layout": reference["feature_layout"],
        "provenance": {
            "operation": "ordered concatenation; no target-dependent filtering",
            "banks": [
                {"path": str(path.resolve()), "sha256": sha256(path)} for path in args.bank
            ],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    outcomes = artifact["outcomes"]
    report = {
        "schema_version": "vera-combined-bank-v1",
        "states": len(state_ids),
        "episodes": len(set(episode_ids)),
        "candidates": len(artifact["candidate_names"]),
        "candidate_names": artifact["candidate_names"],
        "candidate_success_counts": outcomes.sum(dim=0).int().tolist(),
        "oracle_success_count": int(outcomes.max(dim=1).values.sum()),
        "inputs": artifact["provenance"]["banks"],
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
