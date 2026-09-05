#!/usr/bin/env python3
"""Audit complete cached GUI-Odyssey annotations, splits, and screenshots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--screenshot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    annotations = args.metadata_dir / "annotations"
    splits_dir = args.metadata_dir / "splits"
    all_metadata = json.loads((args.metadata_dir / "all_annot.json").read_text())
    metadata_by_id = {str(row["episode_id"]): row for row in all_metadata}
    if len(metadata_by_id) != len(all_metadata):
        raise ValueError("all_annot contains duplicate episode IDs")

    split_reports = {}
    for split in ("task", "app", "device", "random"):
        payload = json.loads((splits_dir / f"{split}_split.json").read_text())
        test_episodes = [str(value) for value in payload["test"]]
        annotation_missing = []
        screenshot_missing = []
        states = 0
        apps = set()
        devices = set()
        categories = set()
        for episode_name in test_episodes:
            episode_id = Path(episode_name).stem
            path = annotations / episode_name
            if not path.is_file():
                annotation_missing.append(episode_name)
                continue
            episode = json.loads(path.read_text())
            steps = episode.get("steps") or []
            states += len(steps)
            for step in steps:
                screenshot = args.screenshot_dir / str(step["screenshot"])
                if not screenshot.is_file():
                    screenshot_missing.append(str(step["screenshot"]))
            metadata = metadata_by_id.get(episode_id, episode)
            apps.update(map(str, metadata.get("app") or []))
            if metadata.get("device_name") is not None:
                devices.add(str(metadata["device_name"]))
            if metadata.get("category") is not None:
                categories.add(str(metadata["category"]))
        split_reports[split] = {
            "train_episodes": len(payload["train"]),
            "test_episodes": len(test_episodes),
            "test_states": states,
            "apps": len(apps),
            "devices": len(devices),
            "categories": len(categories),
            "missing_annotations": len(annotation_missing),
            "missing_screenshots": len(screenshot_missing),
            "first_missing_annotations": annotation_missing[:5],
            "first_missing_screenshots": screenshot_missing[:5],
            "complete": not annotation_missing and not screenshot_missing,
        }

    screenshot_count = sum(1 for path in args.screenshot_dir.iterdir() if path.is_file())
    report = {
        "schema_version": "vera-gui-odyssey-official-audit-v1",
        "metadata_dir": str(args.metadata_dir.resolve()),
        "screenshot_dir": str(args.screenshot_dir.resolve()),
        "official_episodes": len(all_metadata),
        "annotation_files": sum(1 for path in annotations.glob("*.json")),
        "screenshot_files": screenshot_count,
        "splits": split_reports,
        "all_test_splits_complete": all(
            value["complete"] for value in split_reports.values()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
