#!/usr/bin/env python3
"""Create deterministic state-balanced GUI-Odyssey episode shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odyssey-root", type=Path, required=True)
    parser.add_argument("--split", choices=["task", "app", "device", "random"], required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.num_shards < 1:
        raise ValueError("num-shards must be positive")

    data = args.odyssey_root / "data"
    split = json.loads((data / "splits" / f"{args.split}_split.json").read_text())
    episodes = []
    for order, name in enumerate(split["test"]):
        annotation = json.loads((data / "annotations" / name).read_text())
        episodes.append((str(name), len(annotation.get("steps") or []), order))
    loads = [0] * args.num_shards
    assignments: list[list[tuple[str, int, int]]] = [[] for _ in range(args.num_shards)]
    for item in sorted(episodes, key=lambda value: (-value[1], value[2])):
        shard = min(range(args.num_shards), key=lambda index: (loads[index], index))
        assignments[shard].append(item)
        loads[shard] += item[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_reports = []
    for shard, values in enumerate(assignments):
        values.sort(key=lambda value: value[2])
        path = args.output_dir / f"shard{shard}.txt"
        path.write_text("".join(f"{name}\n" for name, _, _ in values))
        shard_reports.append(
            {
                "shard_id": shard,
                "episodes": len(values),
                "states": sum(value[1] for value in values),
                "episode_list": str(path.resolve()),
            }
        )
    report = {
        "schema_version": "vera-odyssey-episode-shards-v1",
        "split": args.split,
        "test_episodes": len(episodes),
        "test_states": sum(value[1] for value in episodes),
        "num_shards": args.num_shards,
        "shards": shard_reports,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
