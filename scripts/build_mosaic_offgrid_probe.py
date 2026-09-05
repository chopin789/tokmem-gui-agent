#!/usr/bin/env python3
"""Build a development-only local robustness probe around J-only successes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--chunks", type=int, default=6)
    return parser.parse_args()


def canonical_action(item: dict) -> str | None:
    action = item.get("details", {}).get("predicted_action")
    return json.dumps(action, sort_keys=True, separators=(",", ":")) if action else None


def main() -> None:
    args = parse_args()
    if not 0.0 < args.epsilon < 0.25:
        raise ValueError("epsilon must lie in (0,0.25)")
    if args.chunks < 1:
        raise ValueError("chunks must be positive")
    rows = [json.loads(line) for line in args.cache.read_text().splitlines() if line.strip()]
    states = []
    all_pairs: set[tuple[float, float]] = set()
    for row in rows:
        atomic_success = max(float(row["atomic"][source]["outcome"][0]) for source in ("0", "P", "E"))
        successful = [
            item for item in row["joint_lattice"] if float(item["outcome"][0]) > 0.0
        ]
        if atomic_success > 0.0 or not successful:
            continue
        anchors = []
        for item in successful:
            anchor = tuple(float(value) for value in item["gains"])
            probes = set()
            for dimension in range(2):
                for direction in (-1.0, 1.0):
                    values = list(anchor)
                    values[dimension] = round(values[dimension] + direction * args.epsilon, 8)
                    if 0.0 <= values[dimension] <= 1.0:
                        probes.add((values[0], values[1]))
            all_pairs.update(probes)
            anchors.append(
                {
                    "gains": list(anchor),
                    "canonical_action": canonical_action(item),
                    "probe_gains": [list(value) for value in sorted(probes)],
                }
            )
        states.append(
            {
                "source_index": int(row.get("metadata", {}).get("index")),
                "state_id": str(row["state_id"]),
                "reason": "J exact success while all atomic sources fail",
                "anchors": anchors,
            }
        )

    if len(states) != 36:
        raise ValueError(f"expected 36 full-cache J increments, found {len(states)}")
    pairs = sorted(all_pairs)
    chunks = [pairs[index:: args.chunks] for index in range(args.chunks)]
    if any(not chunk for chunk in chunks):
        raise ValueError("too many chunks for the number of probe gains")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = {
        "schema_version": "mosaic-offgrid-selection-v1",
        "cache": str(args.cache.resolve()),
        "epsilon": args.epsilon,
        "states": states,
        "unique_probe_gain_pairs": len(pairs),
    }
    (args.output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    for index, chunk in enumerate(chunks):
        payload = {
            "schema_version": "mosaic-offgrid-gains-v1",
            "epsilon": args.epsilon,
            "chunk": index,
            "chunks": args.chunks,
            "gain_pairs": [list(value) for value in chunk],
        }
        (args.output_dir / f"gain_pairs_chunk{index}.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )
    report = {
        "states": len(states),
        "successful_anchors": sum(len(item["anchors"]) for item in states),
        "unique_probe_gain_pairs": len(pairs),
        "chunks": [len(chunk) for chunk in chunks],
        "predictions_if_global": len(states) * len(pairs),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
