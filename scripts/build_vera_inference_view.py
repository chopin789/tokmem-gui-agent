#!/usr/bin/env python3
"""Build a label-free FAV target artifact for frozen source-only selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def make_inference_view(
    closed_bank: dict[str, Any], base_bank: dict[str, Any]
) -> dict[str, Any]:
    generated_names = list(base_bank["candidate_names"])
    closed_names = list(closed_bank["candidate_names"])
    grammar = list(closed_bank.get("grammar_candidates", []))
    if len(generated_names) != 12 or len(grammar) != 6:
        raise ValueError("FAV inference view requires a 12+6 closure bank")
    if closed_names[: len(generated_names)] != generated_names:
        raise ValueError("base and closed candidate schemas differ")
    state_ids = list(map(str, closed_bank["state_ids"]))
    if list(map(str, base_bank["state_ids"])) != state_ids:
        raise ValueError("base and closed state orders differ")
    valid = closed_bank["candidate_valid_mask"].bool()
    if tuple(valid.shape) != (len(state_ids), len(closed_names)):
        raise ValueError("candidate-valid mask has the wrong shape")
    return {
        "schema_version": "vera-fav-label-free-inference-view-v1",
        "state_ids": state_ids,
        "episode_ids": list(map(str, closed_bank["episode_ids"])),
        "candidate_names": closed_names,
        "grammar_candidates": grammar,
        "state_context": base_bank["state_context"],
        "candidate_features": base_bank["candidate_features"],
        "candidate_valid_mask": valid,
        "feature_layout": dict(base_bank["feature_layout"]),
        "provenance": {
            "label_policy": "outcomes and target component labels excluded",
            "base_schema_version": str(base_bank.get("schema_version", "")),
            "closure_schema_version": str(closed_bank.get("schema_version", "")),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    closed_bank = torch.load(args.closed_bank, map_location="cpu", weights_only=False)
    base_path = Path(closed_bank["provenance"]["base_bank"])
    base_bank = torch.load(base_path, map_location="cpu", weights_only=False)
    view = make_inference_view(closed_bank, base_bank)
    forbidden = {"outcomes", "folds", "preferences", "sign_targets"}
    if forbidden & set(view):
        raise AssertionError("label-bearing fields entered the inference view")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(view, args.output)
    report = {
        "schema_version": view["schema_version"],
        "states": len(view["state_ids"]),
        "candidates": len(view["candidate_names"]),
        "state_context_shape": list(view["state_context"].shape),
        "candidate_feature_shape": list(view["candidate_features"].shape),
        "excluded_fields": sorted(forbidden),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
