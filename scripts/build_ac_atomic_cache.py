#!/usr/bin/env python3
"""Build an aligned partial/full CUMA atomic cache from AC prediction JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.ac_eval import read_jsonl, score_prediction, sort_predictions
from cuma.cache import SCHEMA_VERSION, write_cache
from cuma.versioning import build_intervention_version


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source must be NAME=prediction.jsonl")
    name, path = value.split("=", 1)
    if name not in {"0", "P", "E"}:
        raise argparse.ArgumentTypeError("source name must be 0, P, or E")
    return name, Path(path)


def parse_joint(value: str) -> tuple[tuple[float, float], Path]:
    if "=" not in value or "," not in value.split("=", 1)[0]:
        raise argparse.ArgumentTypeError(
            "joint must be P_GAIN,E_GAIN=prediction.jsonl"
        )
    gains_text, path = value.split("=", 1)
    procedural, episodic = (float(item) for item in gains_text.split(",", 1))
    if not (0.0 < procedural <= 1.0 and 0.0 < episodic <= 1.0):
        raise argparse.ArgumentTypeError("joint gains must lie in (0, 1]")
    return (procedural, episodic), Path(path)


def parse_version_artifact(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("version artifact must be ROLE=PATH")
    role, path = value.split("=", 1)
    if not role:
        raise argparse.ArgumentTypeError("version artifact role cannot be empty")
    return role, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--source", type=parse_source, action="append", required=True)
    parser.add_argument("--joint", type=parse_joint, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", default="AndroidControl-v2")
    parser.add_argument("--split", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--indices-manifest",
        type=Path,
        help="build a sparse cache using source_index values from a J conflict manifest",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--version-artifact", type=parse_version_artifact, action="append", default=[])
    parser.add_argument(
        "--require-full",
        action="store_true",
        help="require 0/P/E and at least one joint point in every output row",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sources = dict(args.source)
    if "0" not in sources:
        raise ValueError("an atomic cache must contain explicit source 0")
    if len(sources) != len(args.source):
        raise ValueError("duplicate --source name")
    joints = dict(args.joint)
    if len(joints) != len(args.joint):
        raise ValueError("duplicate --joint gains")
    if args.require_full and (set(sources) != {"0", "P", "E"} or not joints):
        raise ValueError("--require-full needs sources 0/P/E and at least one --joint")
    if len({role for role, _ in args.version_artifact}) != len(args.version_artifact):
        raise ValueError("duplicate --version-artifact role")

    gold = read_jsonl(args.gt)
    predictions = {
        source: sort_predictions(read_jsonl(path)) for source, path in sources.items()
    }
    joint_predictions = {
        gains: sort_predictions(read_jsonl(path)) for gains, path in joints.items()
    }
    lengths = {
        "gt": len(gold),
        **{source: len(rows) for source, rows in predictions.items()},
        **{f"joint_{gains[0]}_{gains[1]}": len(rows) for gains, rows in joint_predictions.items()},
    }
    if args.indices_manifest is not None and args.limit is not None:
        raise ValueError("--indices-manifest and --limit are mutually exclusive")
    if args.indices_manifest is not None:
        payload = json.loads(args.indices_manifest.read_text())
        selected_indices = [int(row["source_index"]) for row in payload["states"]]
        if not selected_indices or len(set(selected_indices)) != len(selected_indices):
            raise ValueError("indices manifest must contain unique selected states")
        if selected_indices != sorted(selected_indices):
            raise ValueError("indices manifest must be sorted by source_index")
        if selected_indices[-1] >= len(gold):
            raise ValueError("indices manifest exceeds ground-truth rows")
        count = len(selected_indices)
    elif args.limit is None:
        if len(set(lengths.values())) != 1:
            raise ValueError(f"row-count mismatch: {lengths}")
        count = len(gold)
    else:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        count = args.limit
        too_short = {name: length for name, length in lengths.items() if length < count}
        if too_short:
            raise ValueError(
                f"artifacts shorter than requested --limit={count}: {too_short}"
            )

    version = build_intervention_version(
        [("ground_truth", args.gt)]
        + [(f"prediction_{source}", path) for source, path in sources.items()]
        + [
            (f"joint_{gains[0]:g}_{gains[1]:g}", path)
            for gains, path in joints.items()
        ]
        + args.version_artifact
        + [("evaluator", PROJECT_ROOT / "src/cuma/ac_eval.py")]
    )

    def prediction_map(rows: list[dict]) -> dict[int, dict]:
        if all(row.get("metadata", {}).get("source_index") is not None for row in rows):
            mapped = {int(row["metadata"]["source_index"]): row for row in rows}
            if len(mapped) != len(rows):
                raise ValueError("duplicate prediction source_index")
            return mapped
        return dict(enumerate(rows))

    prediction_maps = {source: prediction_map(values) for source, values in predictions.items()}
    joint_maps = {gains: prediction_map(values) for gains, values in joint_predictions.items()}
    row_indices = selected_indices if args.indices_manifest is not None else list(range(count))
    missing = {
        name: [index for index in row_indices if index not in mapping]
        for name, mapping in {
            **prediction_maps,
            **{f"joint_{gains[0]}_{gains[1]}": mapping for gains, mapping in joint_maps.items()},
        }.items()
        if any(index not in mapping for index in row_indices)
    }
    if missing:
        raise ValueError(f"prediction artifacts miss selected source indices: {missing}")

    rows = []
    for index in row_indices:
        reference = prediction_maps["0"][index]
        state_id = str(reference.get("question_id", index))
        image_id = str(reference.get("image_id", ""))
        atomic = {}
        for source, source_rows in prediction_maps.items():
            prediction = source_rows[index]
            if str(prediction.get("question_id", index)) != state_id:
                raise ValueError(f"question_id mismatch at row {index} for source {source}")
            if str(prediction.get("image_id", "")) != image_id:
                raise ValueError(f"image_id mismatch at row {index} for source {source}")
            outcome, details = score_prediction(prediction, gold[index])
            atomic[source] = {
                "outcome": outcome,
                "prediction": prediction.get("pred", ""),
                "raw_prediction": prediction.get("raw_pred", ""),
                "details": details,
                # Preserve intervention-side descriptors (retrieval scores,
                # parse flags, gains, source indices, etc.) so the frozen
                # counterfactual cache can train the controller without
                # reopening or silently changing upstream artifacts.
                "metadata": prediction.get("metadata", {}),
            }
        joint_lattice = []
        for gains, source_rows in joint_maps.items():
            prediction = source_rows[index]
            if str(prediction.get("question_id", index)) != state_id:
                raise ValueError(f"question_id mismatch at row {index} for joint {gains}")
            if str(prediction.get("image_id", "")) != image_id:
                raise ValueError(f"image_id mismatch at row {index} for joint {gains}")
            outcome, details = score_prediction(prediction, gold[index])
            joint_lattice.append(
                {
                    "gains": list(gains),
                    "outcome": outcome,
                    "prediction": prediction.get("pred", ""),
                    "raw_prediction": prediction.get("raw_pred", ""),
                    "details": details,
                    "metadata": prediction.get("metadata", {}),
                }
            )
        joint_lattice.sort(key=lambda item: tuple(item["gains"]))
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "state_id": state_id,
                "benchmark": args.benchmark,
                "split": args.split,
                "intervention_version": version.digest,
                "atomic": atomic,
                "joint_lattice": joint_lattice,
                "metadata": {"index": index, "image_id": image_id},
            }
        )
    summary = write_cache(args.output, rows, require_full=args.require_full)
    manifest_path = args.manifest or args.output.with_suffix(".manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cache": str(args.output.resolve()),
        "summary": summary.__dict__,
        "version": {
            "digest": version.digest,
            "artifacts": [artifact.__dict__ for artifact in version.artifacts],
        },
        "source_paths": {source: str(path.resolve()) for source, path in sources.items()},
        "joint_paths": {
            f"{gains[0]:g},{gains[1]:g}": str(path.resolve())
            for gains, path in joints.items()
        },
        "ground_truth": str(args.gt.resolve()),
        "version_artifacts": {
            role: str(path.resolve()) for role, path in args.version_artifact
        },
        "indices_manifest": (
            str(args.indices_manifest.resolve()) if args.indices_manifest is not None else None
        ),
        "partial": not (set(sources) == {"0", "P", "E"} and bool(joints)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
