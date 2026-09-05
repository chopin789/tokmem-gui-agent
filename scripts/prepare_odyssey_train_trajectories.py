#!/usr/bin/env python3
"""Build a split-safe GUI-Odyssey trajectory bank for episodic retrieval.

GUI-Odyssey annotations already store action coordinates in the official
0--1000 coordinate system.  This adapter keeps those coordinates unchanged
and renders actions in the Android-Control JSON dialect consumed by the
frozen Qwen3-VL memory encoder.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


SPECIAL_KEYS = {
    "KEY_BACK": {"action_type": "navigate_back"},
    "KEY_HOME": {"action_type": "home"},
    "KEY_APPSELECT": {"action_type": "press_recent"},
}


def normalized_point(info: Any) -> tuple[int, int]:
    if not isinstance(info, list) or not info or not isinstance(info[0], list):
        raise ValueError(f"coordinate action lacks a point: {info!r}")
    x, y = info[0]
    x, y = int(round(float(x))), int(round(float(y)))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        raise ValueError(f"GUI-Odyssey coordinate is outside [0,1000]: {(x, y)}")
    return x, y


def content_scroll_direction(info: Any) -> str:
    if (
        not isinstance(info, list)
        or len(info) < 2
        or not all(isinstance(point, list) and len(point) >= 2 for point in info[:2])
    ):
        raise ValueError(f"scroll action lacks two points: {info!r}")
    start, end = info[:2]
    dx = float(end[0]) - float(start[0])
    dy = float(end[1]) - float(start[1])
    if abs(dx) > abs(dy):
        return "right" if dx < 0 else "left"
    return "down" if dy < 0 else "up"


def canonical_action(step: dict[str, Any]) -> dict[str, Any]:
    action = str(step.get("action", "")).upper()
    info = step.get("info", "")
    if action in {"CLICK", "LONG_PRESS"}:
        if isinstance(info, str) and info in SPECIAL_KEYS:
            return dict(SPECIAL_KEYS[info])
        x, y = normalized_point(info)
        return {
            "action_type": "click" if action == "CLICK" else "long_press",
            "x": x,
            "y": y,
        }
    if action == "TEXT":
        return {"action_type": "type", "text": str(info)}
    if action == "SCROLL":
        return {"action_type": "scroll", "direction": content_scroll_direction(info)}
    if action == "COMPLETE":
        return {"action_type": "complete"}
    if action == "INCOMPLETE":
        return {"action_type": "incomplete"}
    raise ValueError(f"unsupported GUI-Odyssey action: {action!r}")


def action_text(step: dict[str, Any]) -> str:
    thought = str(
        step.get("low_level_instruction")
        or step.get("intention")
        or step.get("description")
        or "Execute the next demonstrated action."
    ).strip()
    action = json.dumps(canonical_action(step), ensure_ascii=False, separators=(",", ":"))
    return f"Low-level thought: {thought}\naction: {action}"


def build_trajectory(
    episode: dict[str, Any], screenshot_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    episode_id = str(episode["episode_id"])
    task_info = episode.get("task_info") or {}
    device_info = episode.get("device_info") or {}
    task = str(task_info.get("instruction") or task_info.get("task") or "").strip()
    if not task:
        raise ValueError(f"episode {episode_id} has no instruction")
    steps = []
    for expected_step, step in enumerate(episode.get("steps") or []):
        if int(step.get("step", expected_step)) != expected_step:
            raise ValueError(f"episode {episode_id} has non-contiguous steps")
        image = screenshot_dir / str(step["screenshot"])
        if not image.is_file():
            raise FileNotFoundError(image)
        steps.append(
            {
                "image": str(image.resolve()),
                "action": action_text(step),
            }
        )
    if not steps:
        raise ValueError(f"episode {episode_id} has no steps")
    trajectory = {
        "task_description": task,
        "episode_id": episode_id,
        "steps": steps,
        "num_steps": len(steps),
    }
    metadata = {
        "episode_id": episode_id,
        "task_description": task,
        "category": str(task_info.get("category", "")),
        "apps": list(map(str, task_info.get("app") or [])),
        "device_name": str(device_info.get("device_name", "")),
        "width": int(device_info.get("w", 0)),
        "height": int(device_info.get("h", 0)),
        "num_steps": len(steps),
    }
    return trajectory, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odyssey-root", type=Path, required=True)
    parser.add_argument("--split", choices=("task", "app", "device", "random"), default="task")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.odyssey_root / "data"
    split_payload = json.loads(
        (data_root / "splits" / f"{args.split}_split.json").read_text(encoding="utf-8")
    )
    train_names = list(map(str, split_payload["train"]))
    test_names = set(map(str, split_payload["test"]))
    overlap = sorted(set(train_names) & test_names)
    if overlap:
        raise ValueError(f"train/test episode overlap: {overlap[:5]}")

    trajectories = []
    metadata = []
    action_counts: Counter[str] = Counter()
    for name in train_names:
        episode = json.loads((data_root / "annotations" / name).read_text(encoding="utf-8"))
        trajectory, meta = build_trajectory(episode, data_root / "screenshots")
        trajectories.append(trajectory)
        metadata.append(meta)
        for step in episode["steps"]:
            action_counts[str(step["action"]).upper()] += 1

    if len({row["episode_id"] for row in trajectories}) != len(trajectories):
        raise ValueError("duplicate train episode IDs")
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.output_prefix.with_suffix(".trajectories.json")
    metadata_path = args.output_prefix.with_suffix(".metas.json")
    trajectory_path.write_text(json.dumps(trajectories, ensure_ascii=False), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    report = {
        "schema_version": "vera-odyssey-trajectory-bank-v1",
        "split": args.split,
        "selection": "official train episodes only",
        "train_episodes": len(trajectories),
        "test_episodes_excluded": len(test_names),
        "states": sum(row["num_steps"] for row in trajectories),
        "unique_tasks": len({row["task_description"] for row in trajectories}),
        "action_counts": dict(sorted(action_counts.items())),
        "trajectory_file": str(trajectory_path.resolve()),
        "metadata_file": str(metadata_path.resolve()),
    }
    manifest_path = args.output_prefix.with_suffix(".source_manifest.json")
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
