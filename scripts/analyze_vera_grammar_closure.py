#!/usr/bin/env python3
"""Mechanism audit for an aligned grammar-closed VERA OOF run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def realized(report: dict, outcomes: np.ndarray, variant: str) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(report["selections"][variant], dtype=np.int64)
    if selected.shape != (len(outcomes),):
        raise ValueError("OOF selections do not align with the bank")
    return selected, outcomes[np.arange(len(outcomes)), selected]


def stratum_report(
    mask: np.ndarray, baseline: np.ndarray, closed: np.ndarray
) -> dict:
    states = int(mask.sum())
    if not states:
        return {"states": 0}
    delta = closed[mask] - baseline[mask]
    return {
        "states": states,
        "baseline_success_count": int(baseline[mask].sum()),
        "baseline_success_rate": float(baseline[mask].mean()),
        "closed_success_count": int(closed[mask].sum()),
        "closed_success_rate": float(closed[mask].mean()),
        "delta_successes": int(delta.sum()),
        "delta_pp": float(delta.mean() * 100.0),
        "benefit_harm": [int(np.sum(delta > 0)), int(np.sum(delta < 0))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument(
        "--baseline-result", type=Path, action="append", required=True
    )
    parser.add_argument("--variant", default="argmax")
    parser.add_argument("--baseline-variant", default="argmax")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.result) != len(args.baseline_result):
        raise ValueError("result and baseline-result counts differ")

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    names = list(bank["candidate_names"])
    grammar_count = len(bank.get("grammar_candidates", []))
    if not grammar_count:
        raise ValueError("bank has no grammar closure")
    generated_count = len(names) - grammar_count
    generated_oracle = outcomes[:, :generated_count].max(axis=1)
    grammar_oracle = outcomes[:, generated_count:].max(axis=1)
    home_or_recent = outcomes[
        :, generated_count : generated_count + 2
    ].max(axis=1).astype(bool)
    masks = {
        "all": np.ones(len(outcomes), dtype=bool),
        "home_or_recent": home_or_recent,
        "not_home_or_recent": ~home_or_recent,
        "grammar_applicable": grammar_oracle.astype(bool),
        "unique_grammar_rescue": (grammar_oracle > generated_oracle),
        "no_grammar_target": ~grammar_oracle.astype(bool),
    }

    runs = []
    for result_path, baseline_path in zip(args.result, args.baseline_result):
        report = json.loads(result_path.read_text())
        baseline_report = json.loads(baseline_path.read_text())
        if int(report["seed"]) != int(baseline_report["seed"]):
            raise ValueError("paired reports use different seeds")
        selected, closed = realized(report, outcomes, args.variant)
        _, baseline = realized(baseline_report, outcomes, args.baseline_variant)
        family_masks = {
            "generated_atomic": selected < 3,
            "generated_joint": (selected >= 3) & (selected < generated_count),
            "zero_decoding_grammar": selected >= generated_count,
        }
        runs.append(
            {
                "seed": int(report["seed"]),
                "strata": {
                    name: stratum_report(mask, baseline, closed)
                    for name, mask in masks.items()
                },
                "selected_families": {
                    name: {
                        "selections": int(mask.sum()),
                        "successes": int(closed[mask].sum()),
                        "success_rate": float(closed[mask].mean()) if mask.any() else 0.0,
                    }
                    for name, mask in family_masks.items()
                },
            }
        )

    payload = {
        "schema_version": "vera-grammar-closure-mechanism-v1",
        "states": len(outcomes),
        "generated_candidates": generated_count,
        "grammar_candidates": grammar_count,
        "grammar_applicable_states": int(grammar_oracle.sum()),
        "unique_grammar_rescues": int(np.sum(grammar_oracle > generated_oracle)),
        "runs": runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
