#!/usr/bin/env python3
"""Materialize Multimodal-Mind2Web as leakage-safe offline GUI episodes."""

from __future__ import annotations

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

from cuma.mind2web_eval import candidate_bbox, parse_candidate, parse_operation


SPLIT_RE = re.compile(r"^(train|test_task|test_website|test_domain)-")
COLUMNS = [
    "action_uid",
    "operation",
    "pos_candidates",
    "website",
    "domain",
    "subdomain",
    "annotation_id",
    "confirmed_task",
    "screenshot",
    "action_reprs",
    "target_action_index",
    "target_action_reprs",
]


def split_name(path: Path) -> str:
    match = SPLIT_RE.match(path.name)
    if match is None:
        raise ValueError(f"unrecognized Mind2Web parquet file: {path.name}")
    return match.group(1)


def choose_positive_candidate(values: list[Any]) -> dict[str, Any] | None:
    candidates = [parse_candidate(value) for value in values]
    candidates = [value for value in candidates if value and candidate_bbox(value) is not None]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda value: (
            not bool(value.get("is_original_target")),
            not bool(value.get("is_top_level_target")),
        ),
    )


def compact_candidate(value: Any) -> dict[str, Any] | None:
    candidate = parse_candidate(value)
    bbox = candidate_bbox(candidate)
    if not candidate or bbox is None:
        return None
    return {
        "backend_node_id": str(candidate.get("backend_node_id") or ""),
        "bbox": list(bbox),
    }


def gold_action(
    row: dict[str, Any], *, image_width: int, image_height: int
) -> dict[str, Any] | None:
    candidates = [parse_candidate(value) for value in row.get("pos_candidates") or []]
    candidates = [value for value in candidates if value and candidate_bbox(value) is not None]
    visible = []
    for value in candidates:
        bbox = candidate_bbox(value)
        assert bbox is not None
        left, top, width, height = bbox
        center_x, center_y = left + width / 2.0, top + height / 2.0
        if 0.0 <= center_x <= image_width and 0.0 <= center_y <= image_height:
            visible.append(value)
    if not visible:
        return None
    candidate = min(
        visible,
        key=lambda value: (
            not bool(value.get("is_original_target")),
            not bool(value.get("is_top_level_target")),
        ),
    )
    bbox = candidate_bbox(candidate)
    assert bbox is not None
    left, top, width, height = bbox
    x = round((left + width / 2.0) / image_width * 1000.0, 3)
    y = round((top + height / 2.0) / image_height * 1000.0, 3)
    operation, value = parse_operation(row)
    action: dict[str, Any] = {
        "action_type": operation.casefold(),
        "x": x,
        "y": y,
    }
    if operation == "TYPE":
        action["text"] = value
    elif operation == "SELECT":
        action["option"] = value
    return action


def build_prompt(row: dict[str, Any]) -> str:
    index = int(row["target_action_index"])
    action_reprs = [str(value) for value in row.get("action_reprs") or []]
    history = action_reprs[:index]
    history_text = "\n".join(
        f"{position + 1}. {action}" for position, action in enumerate(history[-8:])
    ) or "None"
    return (
        "<image>\n"
        "You are controlling a webpage from a full-page screenshot.\n"
        f"High-level instruction: {row['confirmed_task']}\n\n"
        f"Action history:\n{history_text}\n\n"
        "Predict only the next single action as JSON after `action:`. Examples:\n"
        'action: {"action_type":"click","x":500,"y":500}\n'
        'action: {"action_type":"type","x":500,"y":500,"text":"search text"}\n'
        'action: {"action_type":"select","x":500,"y":500,"option":"choice"}\n'
        "Allowed action_type values are click, type, and select. Coordinates are "
        "normalized to the entire screenshot: x and y are both in [0,1000]. "
        "For type and select, include the target coordinate and exact text or option."
    )


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def process_split(paths: list[Path], split: str, output_dir: Path) -> dict[str, Any]:
    image_dir = output_dir / "screenshots" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    trajectory_rows: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    operations: Counter[str] = Counter()
    unscorable = 0
    duplicate_ids = 0
    unreadable_screenshots = 0
    seen_ids: set[str] = set()
    placeholder_path = image_dir / "__invalid_placeholder.png"

    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=COLUMNS, batch_size=64):
            for row in batch.to_pylist():
                action_uid = str(row["action_uid"])
                duplicate_ids += action_uid in seen_ids
                seen_ids.add(action_uid)
                screenshot = row.get("screenshot") or {}
                image_bytes = screenshot.get("bytes")
                valid_screenshot = True
                try:
                    if not image_bytes:
                        raise OSError("missing screenshot bytes")
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        image.load()
                        image_width, image_height = image.size
                        suffix = {
                            "JPEG": ".jpg",
                            "JPG": ".jpg",
                            "PNG": ".png",
                            "WEBP": ".webp",
                        }.get(str(image.format).upper(), ".img")
                    image_path = image_dir / f"{action_uid}{suffix}"
                    if not image_path.exists():
                        image_path.write_bytes(image_bytes)
                except OSError:
                    valid_screenshot = False
                    unreadable_screenshots += 1
                    image_width, image_height = 1, 1
                    if not placeholder_path.exists():
                        Image.new("RGB", (1, 1)).save(placeholder_path)
                    image_path = placeholder_path

                target = (
                    gold_action(row, image_width=image_width, image_height=image_height)
                    if valid_screenshot
                    else None
                )
                unscorable += target is None
                operation, operation_value = parse_operation(row)
                operations[operation] += 1
                positives = [
                    compact
                    for value in row.get("pos_candidates") or []
                    if (compact := compact_candidate(value)) is not None
                ]
                state_id = f"mind2web:{split}:{action_uid}"
                prompt = build_prompt(row)
                record = {
                    "id": state_id,
                    "image": str(image_path.resolve()),
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {
                            "from": "gpt",
                            "value": "action: " + json.dumps(target or {}, ensure_ascii=False),
                        },
                    ],
                    "mind2web": {
                        "split": split,
                        "action_uid": action_uid,
                        "annotation_id": str(row["annotation_id"]),
                        "target_action_index": int(row["target_action_index"]),
                        "instruction": str(row["confirmed_task"]),
                        "website": str(row["website"]),
                        "domain": str(row["domain"]),
                        "subdomain": str(row["subdomain"]),
                        "operation": operation,
                        "operation_value": operation_value,
                        "pos_candidates": positives,
                        "image_width": image_width,
                        "image_height": image_height,
                        "valid_screenshot": valid_screenshot,
                        "scorable_coordinate_target": target is not None,
                    },
                }
                records.append(record)
                if target is not None:
                    trajectory_rows[str(row["annotation_id"])].append(
                        (
                            int(row["target_action_index"]),
                            {
                                "image": str(image_path.resolve()),
                                "action": record["conversations"][1]["value"],
                            },
                        )
                    )

    if duplicate_ids:
        raise ValueError(f"{split} contains {duplicate_ids} duplicate action UIDs")
    dataset_path = output_dir / f"{split}.jsonl"
    write_jsonl(dataset_path, records)
    episodes = []
    episode_metadata = []
    for annotation_id, values in trajectory_rows.items():
        selected = next(
            row for row in records if row["mind2web"]["annotation_id"] == annotation_id
        )
        episodes.append(
            {
                "task_description": selected["mind2web"]["instruction"],
                "episode_id": annotation_id,
                "steps": [step for _, step in sorted(values)],
            }
        )
        episode_metadata.append(
            {
                "episode_id": annotation_id,
                "task_description": selected["mind2web"]["instruction"],
                "website": selected["mind2web"]["website"],
                "domain": selected["mind2web"]["domain"],
                "subdomain": selected["mind2web"]["subdomain"],
                "split": split,
            }
        )
    trajectory_path = output_dir / f"{split}.trajectories.json"
    trajectory_path.write_text(json.dumps(episodes, ensure_ascii=False))
    metadata_path = output_dir / f"{split}.metas.json"
    metadata_path.write_text(json.dumps(episode_metadata, ensure_ascii=False))
    return {
        "states": len(records),
        "episodes": len({row["mind2web"]["annotation_id"] for row in records}),
        "scorable_states": len(records) - unscorable,
        "unscorable_states": unscorable,
        "unreadable_screenshots": unreadable_screenshots,
        "operations": dict(sorted(operations.items())),
        "dataset": str(dataset_path.resolve()),
        "screenshots": str(image_dir.resolve()),
        "trajectories": str(trajectory_path.resolve()),
        "trajectory_metadata": str(metadata_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "test_task", "test_website", "test_domain"],
        default=["train", "test_task", "test_website", "test_domain"],
    )
    args = parser.parse_args()

    paths_by_split: dict[str, list[Path]] = defaultdict(list)
    for path in sorted((args.dataset_dir / "data").glob("*.parquet")):
        paths_by_split[split_name(path)].append(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": "vera-mind2web-offline-v1",
        "dataset_dir": str(args.dataset_dir.resolve()),
        "coordinate_convention": "full-screenshot normalized [0,1000]",
        "splits": {},
    }
    for split in args.splits:
        if not paths_by_split[split]:
            raise ValueError(f"no parquet shards found for {split}")
        report["splits"][split] = process_split(
            paths_by_split[split], split, args.output_dir
        )
        print(json.dumps({split: report["splits"][split]}, indent=2), flush=True)
    manifest = args.output_dir / "manifest.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
