#!/usr/bin/env python3
"""Materialize shift-triggered OOF selections from flat/CPT seed results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pilot_vera_candidate_bank import summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    report = json.loads(args.result.read_text())
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    folds = bank["folds"].numpy()
    names = list(bank["candidate_names"])
    flat = np.asarray(report["selections"]["argmax"], dtype=np.int64)
    transported = np.asarray(
        report["selections"]["prior_transport"], dtype=np.int64
    )
    selected = flat.copy()
    decisions = []
    for fold in report["folds"]:
        offsets = np.asarray(fold["prior_transport_offsets"], dtype=np.float64)
        mismatch = float(np.abs(offsets).mean())
        triggered = mismatch > args.threshold
        test_fold = int(fold["test_fold"])
        if triggered:
            selected[folds == test_fold] = transported[folds == test_fold]
        fold["prior_transport_mismatch"] = mismatch
        fold["prior_transport_threshold"] = args.threshold
        fold["prior_transport_triggered"] = triggered
        decisions.append(
            {
                "test_fold": test_fold,
                "mean_absolute_logit_offset": mismatch,
                "triggered": triggered,
            }
        )
    report["selections"]["shift_triggered_transport"] = selected.tolist()
    report["variants"]["shift_triggered_transport"] = summarize(
        selected, outcomes, names
    )
    report["shift_trigger"] = {
        "threshold": args.threshold,
        "statistic": "mean absolute candidate logit prior offset",
        "folds_triggered": int(sum(item["triggered"] for item in decisions)),
        "decisions": decisions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "seed": report["seed"],
                "shift_trigger": report["shift_trigger"],
                "result": report["variants"]["shift_triggered_transport"],
                "output": str(args.output.resolve()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
