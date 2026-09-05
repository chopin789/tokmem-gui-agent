#!/usr/bin/env python3
"""Select a target-blind, full-episode block after a frozen training prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


EPISODE_PATTERN = re.compile(r"episode_([^_/]+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def episode_id(row: dict) -> str:
    match = EPISODE_PATTERN.search(str(row.get("image", "")))
    if match is None:
        raise ValueError(f"cannot recover episode from {row.get('image')!r}")
    return match.group(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-limit", type=int, required=True)
    parser.add_argument("--minimum-states", type=int, required=True)
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="exclude complete episodes already used by an earlier prospective block",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    if not 0 < args.train_limit < len(rows) or args.minimum_states < 1:
        raise ValueError("invalid training prefix or requested block size")
    episodes = [episode_id(row) for row in rows]
    training_episodes = set(episodes[: args.train_limit])
    excluded_episodes = set(training_episodes)
    for path in args.exclude_manifest:
        payload = json.loads(path.read_text())
        for state in payload["states"]:
            value = state.get("episode_id")
            if value is None:
                value = episode_id(state)
            excluded_episodes.add(str(value))
    episode_indices: dict[str, list[int]] = defaultdict(list)
    for index, episode in enumerate(episodes):
        episode_indices[episode].append(index)

    selected_episodes = []
    selected_count = 0
    for episode in episodes[args.train_limit :]:
        if episode in excluded_episodes or episode in selected_episodes:
            continue
        selected_episodes.append(episode)
        selected_count += len(episode_indices[episode])
        if selected_count >= args.minimum_states:
            break
    if selected_count < args.minimum_states:
        raise ValueError("dataset has too few unseen-episode states")

    selected_set = set(selected_episodes)
    indices = [index for index, episode in enumerate(episodes) if episode in selected_set]
    if set(episodes[index] for index in indices) & excluded_episodes:
        raise AssertionError("prospective block overlaps a frozen or prior target episode")
    payload = {
        "schema_version": "vera-prospective-episode-block-v1",
        "selection_policy": "first complete unseen episodes after the frozen prefix",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256(args.dataset),
        "train_limit": args.train_limit,
        "training_episodes": len(training_episodes),
        "excluded_manifests": [str(path.resolve()) for path in args.exclude_manifest],
        "excluded_episodes": len(excluded_episodes),
        "minimum_states": args.minimum_states,
        "selected_states": len(indices),
        "selected_episodes": len(selected_episodes),
        "source_index_min": min(indices),
        "source_index_max": max(indices),
        "states": [
            {
                "source_index": index,
                "state_id": str(rows[index].get("id")),
                "episode_id": episodes[index],
                "image": rows[index].get("image"),
            }
            for index in indices
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
