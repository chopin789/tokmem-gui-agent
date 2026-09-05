#!/usr/bin/env python3
"""Select a deterministic complete-episode Mind2Web state block."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--minimum-states", type=int, required=True)
    parser.add_argument("--skip-episodes", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.minimum_states < 1 or args.skip_episodes < 0:
        raise ValueError("minimum-states must be positive and skip-episodes nonnegative")

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    episode_indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        episode = str(row["mind2web"]["annotation_id"])
        episode_indices[episode].append(index)
    ordered_episodes = list(episode_indices)
    selected_episodes = []
    selected_states = 0
    for episode in ordered_episodes[args.skip_episodes :]:
        selected_episodes.append(episode)
        selected_states += len(episode_indices[episode])
        if selected_states >= args.minimum_states:
            break
    if selected_states < args.minimum_states:
        raise ValueError("not enough episodes remain for the requested block")
    selected = set(selected_episodes)
    states = [
        {
            "source_index": index,
            "state_id": str(row["id"]),
            "episode_id": str(row["mind2web"]["annotation_id"]),
            "image": str(row["image"]),
        }
        for index, row in enumerate(rows)
        if str(row["mind2web"]["annotation_id"]) in selected
    ]
    payload = {
        "schema_version": "vera-mind2web-episode-block-v1",
        "selection_policy": "first complete episodes in official parquet order",
        "dataset": str(args.dataset.resolve()),
        "minimum_states": args.minimum_states,
        "skip_episodes": args.skip_episodes,
        "selected_states": len(states),
        "selected_episodes": len(selected_episodes),
        "episodes": selected_episodes,
        "states": states,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
