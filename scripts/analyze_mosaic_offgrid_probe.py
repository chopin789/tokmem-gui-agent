#!/usr/bin/env python3
"""Score local off-grid perturbations around J-only exact-success anchors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuma.ac_eval import extract_action_json, read_jsonl, score_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--success-retention-threshold", type=float, default=0.90)
    parser.add_argument("--action-agreement-threshold", type=float, default=0.80)
    return parser.parse_args()


def gain_key(pair: list[float] | tuple[float, float]) -> str:
    return f"{float(pair[0]):g},{float(pair[1]):g}"


def canonical(action: dict | None) -> str | None:
    return json.dumps(action, sort_keys=True, separators=(",", ":")) if action else None


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text())
    gold = read_jsonl(args.ground_truth)
    needed = {
        gain_key(probe)
        for state in selection["states"]
        for anchor in state["anchors"]
        for probe in anchor["probe_gains"]
    }
    predictions: dict[str, dict[int, dict]] = {}
    for key in sorted(needed):
        procedural, episodic = (float(value) for value in key.split(","))
        name = f"{args.prefix}_g{procedural:g}_{episodic:g}_shard*.jsonl"
        candidates = sorted(args.predictions_dir.glob(f"chunk*/{name}"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"expected one {name} below {args.predictions_dir}, found {candidates}"
            )
        path = candidates[0]
        rows = read_jsonl(path)
        mapped = {int(row["metadata"]["source_index"]): row for row in rows}
        if len(mapped) != len(rows):
            raise ValueError(f"duplicate state in {path}")
        predictions[key] = mapped

    evaluations = []
    success_values = []
    agreement_values = []
    for state in selection["states"]:
        source_index = int(state["source_index"])
        for anchor in state["anchors"]:
            anchor_action = anchor["canonical_action"]
            for probe in anchor["probe_gains"]:
                key = gain_key(probe)
                prediction = predictions[key].get(source_index)
                if prediction is None:
                    raise ValueError(f"gain {key} misses state {source_index}")
                outcome, details = score_prediction(prediction, gold[source_index])
                predicted_action = canonical(extract_action_json(prediction.get("pred", "")))
                success = float(outcome[0])
                agreement = float(predicted_action is not None and predicted_action == anchor_action)
                success_values.append(success)
                agreement_values.append(agreement)
                evaluations.append(
                    {
                        "source_index": source_index,
                        "state_id": state["state_id"],
                        "anchor_gains": anchor["gains"],
                        "probe_gains": probe,
                        "success": success,
                        "canonical_action_agreement": agreement,
                        "predicted_action": details["predicted_action"],
                    }
                )

    success_retention = sum(success_values) / len(success_values)
    action_agreement = sum(agreement_values) / len(agreement_values)
    report = {
        "schema_version": "mosaic-offgrid-analysis-v1",
        "development_only": True,
        "states": len(selection["states"]),
        "anchor_probe_pairs": len(evaluations),
        "epsilon": selection["epsilon"],
        "success_retention": success_retention,
        "canonical_action_agreement": action_agreement,
        "registered_thresholds": {
            "success_retention": args.success_retention_threshold,
            "canonical_action_agreement": args.action_agreement_threshold,
        },
        "gate_pass": success_retention >= args.success_retention_threshold
        and action_agreement >= args.action_agreement_threshold,
        "evaluations": evaluations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "evaluations"}, indent=2))


if __name__ == "__main__":
    main()
