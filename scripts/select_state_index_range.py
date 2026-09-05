#!/usr/bin/env python3
"""Create an outcome-blind contiguous state manifest from an evaluation JSONL."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


EPISODE_PATTERN = re.compile(r"episode_([^_/]+)")


def episode_id(row: dict) -> str:
    for value in (row.get("image"), row.get("image_id")):
        match = EPISODE_PATTERN.search(str(value or ""))
        if match is not None:
            return match.group(1)
    metadata = row.get("metadata", {})
    if metadata.get("episode_id") is not None:
        return str(metadata["episode_id"])
    raise ValueError(f"cannot recover episode for state {row.get('id')!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True, help="inclusive source index")
    parser.add_argument("--stop", type=int, help="exclusive source index; defaults to EOF")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    stop = len(rows) if args.stop is None else args.stop
    if not 0 <= args.start < stop <= len(rows):
        raise ValueError("require 0 <= start < stop <= number of dataset rows")

    states = []
    seen_ids = set()
    for source_index in range(args.start, stop):
        row = rows[source_index]
        state_id = str(row.get("id", row.get("question_id", source_index)))
        if state_id in seen_ids:
            raise ValueError(f"duplicate state id in selected range: {state_id}")
        seen_ids.add(state_id)
        states.append(
            {
                "source_index": source_index,
                "state_id": state_id,
                "episode_id": episode_id(row),
                "image": row.get("image", row.get("image_id")),
            }
        )

    payload = {
        "schema_version": "vera-state-index-range-v1",
        "selection_policy": "contiguous source-index range without outcome access",
        "dataset": str(args.dataset.resolve()),
        "source_index_start": args.start,
        "source_index_stop": stop,
        "selected_states": len(states),
        "selected_episodes": len({state["episode_id"] for state in states}),
        "states": states,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
