#!/usr/bin/env python3
"""Select gold-free natural P/E action-family conflicts for the J pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ALIASES = {
    "tap": "click",
    "left_click": "click",
    "type_text": "type",
    "type_in": "type",
    "input_text": "type",
    "swipe": "scroll",
    "scroll_down": "scroll",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--require-valid",
        action="store_true",
        help="require both P and E to materialize executable actions before disagreement",
    )
    parser.add_argument(
        "--one-per-episode",
        action="store_true",
        help="retain the first conflict from each episode before applying --limit",
    )
    parser.add_argument(
        "--all-states",
        action="store_true",
        help="materialize a full-coverage manifest instead of filtering conflicts",
    )
    return parser.parse_args()


def family(row: dict, source: str) -> str:
    action = row["atomic"][source].get("details", {}).get("predicted_action")
    if not action:
        return "invalid"
    name = str(action.get("action_type", "invalid")).lower()
    return ALIASES.get(name, name)


def main() -> None:
    args = parse_args()
    rows = [json.loads(line) for line in args.cache.read_text().splitlines() if line.strip()]
    selected = []
    for row in rows:
        procedural = family(row, "P")
        episodic = family(row, "E")
        if not args.all_states and args.require_valid and "invalid" in {procedural, episodic}:
            continue
        if not args.all_states and procedural == episodic:
            continue
        selected.append(
            {
                "source_index": int(row["metadata"]["index"]),
                "state_id": row["state_id"],
                "image_id": row["metadata"]["image_id"],
                "procedural_family": procedural,
                "episodic_family": episodic,
            }
        )
    total = len(selected)
    if args.one_per_episode:
        seen_episodes = set()
        deduplicated = []
        for item in selected:
            image_id = item["image_id"]
            episode = image_id.split("episode_", 1)[-1].split("_screenshot_", 1)[0]
            if episode in seen_episodes:
                continue
            seen_episodes.add(episode)
            deduplicated.append(item)
        selected = deduplicated
    post_episode_filter = len(selected)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        selected = selected[: args.limit]
    payload = {
        "schema_version": "cuma-j-conflict-manifest-v1",
        "selection_rule": (
            "all aligned atomic-cache states"
            if args.all_states
            else (
                "both P/E parsed and normalized predicted action families differ"
                if args.require_valid
                else "normalized predicted P action family != normalized predicted E action family"
            )
        ),
        "all_states": args.all_states,
        "require_valid": args.require_valid,
        "uses_gold_outcomes": False,
        "source_cache": str(args.cache.resolve()),
        "natural_conflicts": total,
        "one_per_episode": args.one_per_episode,
        "post_episode_filter": post_episode_filter,
        "selected": len(selected),
        "states": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
