#!/usr/bin/env python3
"""Summarize aligned offline Mind2Web atomic predictions and oracle union."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cuma.mind2web_eval import score_mind2web_prediction


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def aligned_metadata(path: Path, dataset: list[dict]) -> list[dict]:
    states = len(dataset)
    rows = read_jsonl(path)
    rows.sort(key=lambda row: int(row["metadata"]["source_index"]))
    if [int(row["metadata"]["source_index"]) for row in rows] != list(range(states)):
        raise ValueError(f"{path} does not cover all source indices")
    output = []
    for index, row in enumerate(rows):
        metadata = dict(row["metadata"])
        if not {
            "step_success",
            "element_correct",
            "operation_f1",
            "parse_valid",
        }.issubset(metadata):
            record = dataset[index]
            target = record["mind2web"]
            _, details = score_mind2web_prediction(
                str(row.get("pred", "")),
                record,
                image_width=float(target["image_width"]),
                image_height=float(target["image_height"]),
            )
            metadata.update(details)
        output.append(metadata)
    return output


def subset_metrics(
    metadata: list[dict], mask: np.ndarray, episode_ids: np.ndarray
) -> dict:
    step = np.asarray([bool(row["step_success"]) for row in metadata])
    element = np.asarray([bool(row["element_correct"]) for row in metadata])
    operation = np.asarray([float(row["operation_f1"]) for row in metadata])
    parse = np.asarray([bool(row["parse_valid"]) for row in metadata])
    selected_episodes = list(dict.fromkeys(episode_ids[mask].tolist()))
    episode_success = sum(
        bool(step[(episode_ids == episode) & mask].all()) for episode in selected_episodes
    )
    return {
        "states": int(mask.sum()),
        "episodes": len(selected_episodes),
        "step_success_count": int(step[mask].sum()),
        "step_success_rate": float(step[mask].mean()),
        "element_success_count": int(element[mask].sum()),
        "element_accuracy": float(element[mask].mean()),
        "mean_operation_f1": float(operation[mask].mean()),
        "parse_valid_rate": float(parse[mask].mean()),
        "episode_success_count": episode_success,
        "episode_success_rate": (
            float(episode_success / len(selected_episodes)) if selected_episodes else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources: dict[str, Path] = {}
    for value in args.source:
        name, separator, path = value.partition("=")
        if not separator or not name or name in sources:
            raise ValueError("sources must be unique NAME=PATH values")
        sources[name] = Path(path)
    dataset = read_jsonl(args.dataset)
    states = len(dataset)
    episode_ids = np.asarray(
        [str(row["mind2web"]["annotation_id"]) for row in dataset], dtype=object
    )
    scorable = np.asarray(
        [bool(row["mind2web"]["scorable_coordinate_target"]) for row in dataset]
    )
    source_metadata = {
        name: aligned_metadata(path, dataset) for name, path in sources.items()
    }
    masks = {
        "all": np.ones(states, dtype=bool),
        "coordinate_scorable": scorable,
    }
    source_reports = {
        name: {
            subset: subset_metrics(metadata, mask, episode_ids)
            for subset, mask in masks.items()
        }
        for name, metadata in source_metadata.items()
    }

    step = np.stack(
        [
            np.asarray([bool(row["step_success"]) for row in metadata])
            for metadata in source_metadata.values()
        ],
        axis=1,
    )
    element = np.stack(
        [
            np.asarray([bool(row["element_correct"]) for row in metadata])
            for metadata in source_metadata.values()
        ],
        axis=1,
    )
    oracle = {}
    for subset, mask in masks.items():
        oracle_step = step.max(axis=1)
        oracle_element = element.max(axis=1)
        oracle[subset] = {
            "states": int(mask.sum()),
            "step_success_count": int(oracle_step[mask].sum()),
            "step_success_rate": float(oracle_step[mask].mean()),
            "element_success_count": int(oracle_element[mask].sum()),
            "element_accuracy": float(oracle_element[mask].mean()),
        }
    unique = {}
    for index, name in enumerate(source_metadata):
        others = (
            np.delete(step, index, axis=1).max(axis=1)
            if len(sources) > 1
            else np.zeros(states, dtype=bool)
        )
        unique[name] = int(np.sum((step[:, index] == 1) & (others == 0)))

    payload = {
        "schema_version": "mind2web-atomic-summary-v1",
        "sources": source_reports,
        "oracle": oracle,
        "unique_step_successes": unique,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
