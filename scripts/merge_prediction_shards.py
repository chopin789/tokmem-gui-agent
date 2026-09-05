#!/usr/bin/env python3
"""Merge prediction shards with strict source-index validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=int)
    parser.add_argument(
        "--indices-manifest",
        type=Path,
        help="validate against sparse source indices in a J conflict manifest",
    )
    args = parser.parse_args()

    rows = []
    for path in args.input:
        with path.open() as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    indices = [int(row["metadata"]["source_index"]) for row in rows]
    question_ids = [str(row["question_id"]) for row in rows]
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate source_index across shards")
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("duplicate question_id across shards")
    rows.sort(key=lambda row: int(row["metadata"]["source_index"]))
    if args.indices_manifest is not None:
        payload = json.loads(args.indices_manifest.read_text())
        expected_indices = sorted(int(row["source_index"]) for row in payload["states"])
        actual_indices = [int(row["metadata"]["source_index"]) for row in rows]
        if actual_indices != expected_indices:
            raise ValueError(
                f"incomplete sparse indices: expected {expected_indices}, got {actual_indices}"
            )
        if args.expected is not None and len(expected_indices) != args.expected:
            raise ValueError("--expected disagrees with --indices-manifest")
    elif args.expected is not None:
        expected_indices = list(range(args.expected))
        actual_indices = [int(row["metadata"]["source_index"]) for row in rows]
        if actual_indices != expected_indices:
            raise ValueError(
                f"incomplete indices: expected {expected_indices}, got {actual_indices}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "schema_version": "cuma-prediction-merge-v1",
        "rows": len(rows),
        "parse_valid": sum(bool(row["metadata"].get("parse_valid")) for row in rows),
        "inputs": [str(path.resolve()) for path in args.input],
        "indices_manifest": (
            str(args.indices_manifest.resolve()) if args.indices_manifest is not None else None
        ),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
