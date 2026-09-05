#!/usr/bin/env python3
"""Build a full VERA cache with normalized, bbox-aware MobiBench scoring."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.ac_eval import read_jsonl
from cuma.cache import SCHEMA_VERSION, write_cache
from cuma.mobibench_eval import score_prediction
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--joint", type=parse_joint, action="append", required=True)
    parser.add_argument("--environment-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = dict(args.source)
    joints = dict(args.joint)
    if set(sources) != {"0", "P", "E"} or len(joints) != 9:
        raise ValueError("MobiBench VERA cache requires 0/P/E and nine J files")
    dataset = read_jsonl(args.dataset)
    source_maps = {
        name: prediction_map(read_jsonl(path)) for name, path in sources.items()
    }
    joint_maps = {
        gains: prediction_map(read_jsonl(path)) for gains, path in joints.items()
    }
    expected = set(range(len(dataset)))
    for name, mapping in {
        **source_maps,
        **{str(gains): mapping for gains, mapping in joint_maps.items()},
    }.items():
        if set(mapping) != expected:
            raise ValueError(f"{name} prediction indices do not match target block")

    version = build_intervention_version(
        [("dataset", args.dataset), ("environment", args.environment_manifest)]
        + [(f"prediction_{name}", path) for name, path in sources.items()]
        + [
            (f"joint_{gains[0]:g}_{gains[1]:g}", path)
            for gains, path in sorted(joints.items())
        ]
        + [("scorer", PROJECT_ROOT / "src/cuma/mobibench_eval.py")]
    )
    rows = []
    for index, record in enumerate(dataset):
        state_id = str(record["id"])
        atomic = {}
        for source, mapping in source_maps.items():
            prediction = mapping[index]
            if str(prediction["question_id"]) != state_id:
                raise ValueError(f"question ID mismatch at {index} for {source}")
            outcome, details = score_prediction(prediction, record)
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
            if str(prediction["question_id"]) != state_id:
                raise ValueError(f"question ID mismatch at {index} for J{gains}")
            outcome, details = score_prediction(prediction, record)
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
                "benchmark": "MobiBench",
                "split": "base-canonical-trajectory",
                "intervention_version": version.digest,
                "atomic": atomic,
                "joint_lattice": lattice,
                "metadata": {
                    "image_id": record["image"],
                    "episode_id": str(record["mobibench"]["episode_id"]),
                    "step": int(record["mobibench"]["step"]),
                },
            }
        )

    summary = write_cache(args.output, rows, require_full=True)
    counts = {
        name: int(sum(row["atomic"][name]["outcome"][0] for row in rows))
        for name in ("0", "P", "E")
    }
    joint_counts = [
        int(sum(row["joint_lattice"][position]["outcome"][0] for row in rows))
        for position in range(9)
    ]
    report = {
        "schema_version": "vera-mobibench-cache-v1",
        "summary": summary.__dict__,
        "intervention_version": version.digest,
        "source_success": counts,
        "joint_success": joint_counts,
        "atomic_oracle": int(
            sum(
                max(row["atomic"][name]["outcome"][0] for name in ("0", "P", "E"))
                for row in rows
            )
        ),
        "bank_oracle": int(
            sum(
                max(
                    [row["atomic"][name]["outcome"][0] for name in ("0", "P", "E")]
                    + [item["outcome"][0] for item in row["joint_lattice"]]
                )
                for row in rows
            )
        ),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
