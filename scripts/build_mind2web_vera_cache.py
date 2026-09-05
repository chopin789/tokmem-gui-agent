#!/usr/bin/env python3
"""Build a VERA counterfactual cache with Mind2Web offline scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuma.ac_eval import read_jsonl
from cuma.cache import SCHEMA_VERSION, write_cache
from cuma.mind2web_eval import score_mind2web_prediction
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


def prediction_map(path: Path) -> dict[int, dict]:
    rows = read_jsonl(path)
    mapped = {int(row["metadata"]["source_index"]): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"duplicate prediction source index in {path}")
    return mapped


def selected_indices(path: Path | None, total: int) -> list[int]:
    if path is None:
        return list(range(total))
    payload = json.loads(path.read_text())
    indices = [int(row["source_index"]) for row in payload["states"]]
    if not indices or indices != sorted(set(indices)):
        raise ValueError("indices manifest must contain sorted unique source indices")
    if indices[-1] >= total:
        raise ValueError("indices manifest exceeds dataset")
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--joint", type=parse_joint, action="append", required=True)
    parser.add_argument("--indices-manifest", type=Path)
    parser.add_argument("--environment-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = dict(args.source)
    joints = dict(args.joint)
    if set(sources) != {"0", "P", "E"} or len(joints) != 9:
        raise ValueError("Mind2Web VERA cache requires 0/P/E and nine joint points")
    dataset = read_jsonl(args.dataset)
    indices = selected_indices(args.indices_manifest, len(dataset))
    source_maps = {name: prediction_map(path) for name, path in sources.items()}
    joint_maps = {gains: prediction_map(path) for gains, path in joints.items()}
    expected = set(indices)
    for name, mapping in {
        **source_maps,
        **{f"J_{gains[0]:g}_{gains[1]:g}": mapping for gains, mapping in joint_maps.items()},
    }.items():
        if set(mapping) != expected:
            missing = sorted(expected - set(mapping))[:5]
            extra = sorted(set(mapping) - expected)[:5]
            raise ValueError(f"{name} index mismatch: missing={missing}, extra={extra}")

    version = build_intervention_version(
        [("dataset", args.dataset), ("environment", args.environment_manifest)]
        + [(f"prediction_{name}", path) for name, path in sources.items()]
        + [
            (f"joint_{gains[0]:g}_{gains[1]:g}", path)
            for gains, path in joints.items()
        ]
        + [("evaluator", Path(__file__).resolve().parents[1] / "src/cuma/mind2web_eval.py")]
    )
    cache_rows = []
    for source_index in indices:
        record = dataset[source_index]
        target = record["mind2web"]
        state_id = str(record["id"])

        def score(prediction: dict) -> dict:
            if str(prediction.get("question_id")) != state_id:
                raise ValueError(f"question ID mismatch at source index {source_index}")
            outcome, details = score_mind2web_prediction(
                str(prediction.get("pred", "")),
                record,
                image_width=float(target["image_width"]),
                image_height=float(target["image_height"]),
            )
            return {
                "outcome": outcome,
                "prediction": prediction.get("pred", ""),
                "raw_prediction": prediction.get("raw_pred", ""),
                "details": details,
                "metadata": prediction.get("metadata", {}),
            }

        atomic = {name: score(mapping[source_index]) for name, mapping in source_maps.items()}
        lattice = [
            {"gains": list(gains), **score(mapping[source_index])}
            for gains, mapping in sorted(joint_maps.items())
        ]
        cache_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "state_id": state_id,
                "benchmark": "Multimodal-Mind2Web",
                "split": str(target["split"]),
                "intervention_version": version.digest,
                "atomic": atomic,
                "joint_lattice": lattice,
                "metadata": {
                    "index": source_index,
                    "image_id": record["image"],
                    "episode_id": str(target["annotation_id"]),
                    "step": int(target["target_action_index"]),
                    "website": str(target["website"]),
                    "domain": str(target["domain"]),
                },
            }
        )

    summary = write_cache(args.output, cache_rows, require_full=True)
    names = ("0", "P", "E")
    report = {
        "schema_version": "vera-mind2web-cache-v1",
        "summary": summary.__dict__,
        "source_step_success": {
            name: int(sum(row["atomic"][name]["outcome"][0] for row in cache_rows))
            for name in names
        },
        "source_element_success": {
            name: int(sum(row["atomic"][name]["outcome"][2] for row in cache_rows))
            for name in names
        },
        "joint_step_success": [
            int(sum(row["joint_lattice"][index]["outcome"][0] for row in cache_rows))
            for index in range(9)
        ],
        "atomic_oracle": int(
            sum(max(row["atomic"][name]["outcome"][0] for name in names) for row in cache_rows)
        ),
        "bank_oracle": int(
            sum(
                max(
                    [row["atomic"][name]["outcome"][0] for name in names]
                    + [candidate["outcome"][0] for candidate in row["joint_lattice"]]
                )
                for row in cache_rows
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
