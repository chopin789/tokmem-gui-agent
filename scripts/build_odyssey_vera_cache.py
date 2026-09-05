#!/usr/bin/env python3
"""Build a VERA-compatible counterfactual cache with GUI-Odyssey scoring."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.ac_eval import read_jsonl
from cuma.cache import SCHEMA_VERSION, write_cache
from cuma.odyssey_eval import (
    convert_odyssey_prediction,
    score_converted_odyssey_prediction,
)
from cuma.versioning import build_intervention_version


def parse_source(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or name not in {"0", "P", "E"}:
        raise argparse.ArgumentTypeError("source must be 0|P|E=PATH")
    return name, Path(path)


def parse_joint(value: str) -> tuple[tuple[float, float], Path]:
    gains, separator, path = value.partition("=")
    if not separator or "," not in gains:
        raise argparse.ArgumentTypeError("joint must be P_GAIN,E_GAIN=PATH")
    return tuple(map(float, gains.split(",", 1))), Path(path)


def prediction_map(rows: list[dict]) -> dict[int, dict]:
    mapped = {int(row["metadata"]["source_index"]): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError("duplicate prediction source_index")
    return mapped


def converted_prediction_map(
    rows: list[dict], dataset: list[dict], repeat_complete_threshold: int = 3
) -> dict[int, tuple[str, dict | None, str]]:
    """Apply the preserved Odyssey parser and its episode-local repeat rule."""

    raw_map = prediction_map(rows)
    last_by_episode: dict[str, tuple[str, int]] = {}
    converted = {}
    for index, record in enumerate(dataset):
        prediction = raw_map[index]
        action, parsed, parse_method = convert_odyssey_prediction(
            str(prediction.get("pred", ""))
        )
        episode = str(record["odyssey"]["episode_id"])
        previous_action, previous_count = last_by_episode.get(episode, ("", 0))
        repeat_count = previous_count + 1 if action == previous_action else 1
        if (
            repeat_count >= repeat_complete_threshold
            and action not in {"COMPLETE", "IMPOSSIBLE"}
        ):
            action = "COMPLETE"
            parsed = {"action_type": "complete"}
            parse_method += "+repeat_complete"
        last_by_episode[episode] = (action, repeat_count)
        converted[index] = (action, parsed, parse_method)
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--odyssey-root", type=Path, required=True)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--joint", type=parse_joint, action="append", required=True)
    parser.add_argument("--environment-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = dict(args.source)
    joints = dict(args.joint)
    if set(sources) != {"0", "P", "E"} or len(joints) != 9:
        raise ValueError("Odyssey VERA cache requires 0/P/E and the nine J points")
    sys.path.insert(0, str(args.odyssey_root / "src" / "eval_mm"))
    matcher = importlib.import_module("GUIOdyssey_action_matching")
    dataset = read_jsonl(args.dataset)
    source_rows = {name: read_jsonl(path) for name, path in sources.items()}
    joint_rows = {gain: read_jsonl(path) for gain, path in joints.items()}
    source_maps = {name: prediction_map(rows) for name, rows in source_rows.items()}
    joint_maps = {gain: prediction_map(rows) for gain, rows in joint_rows.items()}
    source_converted = {
        name: converted_prediction_map(rows, dataset) for name, rows in source_rows.items()
    }
    joint_converted = {
        gain: converted_prediction_map(rows, dataset) for gain, rows in joint_rows.items()
    }
    expected = set(range(len(dataset)))
    for name, mapping in {**source_maps, **{str(k): v for k, v in joint_maps.items()}}.items():
        if set(mapping) != expected:
            raise ValueError(f"{name} prediction indices do not match the Odyssey block")

    version = build_intervention_version(
        [("dataset", args.dataset), ("environment", args.environment_manifest)]
        + [(f"prediction_{name}", path) for name, path in sources.items()]
        + [(f"joint_{gain[0]:g}_{gain[1]:g}", path) for gain, path in joints.items()]
        + [("odyssey_matcher", args.odyssey_root / "src" / "eval_mm" / "GUIOdyssey_action_matching.py")]
    )
    rows = []
    for index, record in enumerate(dataset):
        state_id = str(record["id"])
        target = record["odyssey"]
        atomic = {}
        for source, mapping in source_maps.items():
            prediction = mapping[index]
            if str(prediction["question_id"]) != state_id:
                raise ValueError(f"question ID mismatch at {index} for {source}")
            converted_action, parsed, parse_method = source_converted[source][index]
            outcome, details = score_converted_odyssey_prediction(
                converted_action,
                parsed,
                str(target["gold_action"]),
                target.get("sam2_bbox", []),
                matcher,
                parse_method=parse_method,
            )
            atomic[source] = {
                "outcome": outcome,
                "prediction": prediction.get("pred", ""),
                "raw_prediction": prediction.get("raw_pred", ""),
                "details": details,
                "metadata": prediction.get("metadata", {}),
            }
        lattice = []
        for gains, mapping in sorted(joint_maps.items()):
            prediction = mapping[index]
            converted_action, parsed, parse_method = joint_converted[gains][index]
            outcome, details = score_converted_odyssey_prediction(
                converted_action,
                parsed,
                str(target["gold_action"]),
                target.get("sam2_bbox", []),
                matcher,
                parse_method=parse_method,
            )
            lattice.append(
                {
                    "gains": list(gains),
                    "outcome": outcome,
                    "prediction": prediction.get("pred", ""),
                    "raw_prediction": prediction.get("raw_pred", ""),
                    "details": details,
                    "metadata": prediction.get("metadata", {}),
                }
            )
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "state_id": state_id,
                "benchmark": "GUI-Odyssey",
                "split": "task-split-pilot",
                "intervention_version": version.digest,
                "atomic": atomic,
                "joint_lattice": lattice,
                "metadata": {
                    "index": index,
                    "image_id": record["image"],
                    "episode_id": str(target["episode_id"]),
                    "step": int(target["step"]),
                },
            }
        )
    summary = write_cache(args.output, rows, require_full=True)
    report = {
        "schema_version": "vera-odyssey-cache-v1",
        "summary": summary.__dict__,
        "intervention_version": version.digest,
        "source_success": {
            name: int(sum(row["atomic"][name]["outcome"][0] for row in rows))
            for name in ("0", "P", "E")
        },
        "joint_success": [int(sum(row["joint_lattice"][j]["outcome"][0] for row in rows)) for j in range(9)],
        "atomic_oracle": int(sum(max(row["atomic"][name]["outcome"][0] for name in ("0", "P", "E")) for row in rows)),
        "bank_oracle": int(sum(max([row["atomic"][name]["outcome"][0] for name in ("0", "P", "E")] + [item["outcome"][0] for item in row["joint_lattice"]]) for row in rows)),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
