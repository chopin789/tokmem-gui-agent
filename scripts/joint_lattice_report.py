#!/usr/bin/env python3
"""Report calibrated J* against every fixed gain and the atomic oracle."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.cache import read_cache
from cuma.utility import lexicographic_preferences, select_joint_lattice_teacher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--minimum-source-index", type=int)
    parser.add_argument("--maximum-source-index", type=int)
    return parser.parse_args()


def interval(values: torch.Tensor, samples: int, seed: int) -> list[float]:
    values = values.float().cpu()
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(values), (samples, len(values)), generator=generator)
    estimates = values[indices].mean(1)
    return [float(value) for value in torch.quantile(estimates, torch.tensor([0.025, 0.975]))]


def main() -> None:
    args = parse_args()
    rows = list(read_cache(args.cache))
    rows = [
        row
        for row in rows
        if (
            args.minimum_source_index is None
            or int(row.get("metadata", {}).get("index", -1)) >= args.minimum_source_index
        )
        and (
            args.maximum_source_index is None
            or int(row.get("metadata", {}).get("index", -1)) <= args.maximum_source_index
        )
    ]
    if not rows:
        raise ValueError("source-index filter selected no cache rows")
    gain_rows = [tuple(float(value) for value in point["gains"]) for point in rows[0]["joint_lattice"]]
    if any(
        [tuple(float(value) for value in point["gains"]) for point in row["joint_lattice"]]
        != gain_rows
        for row in rows
    ):
        raise ValueError("joint gain order differs across cache rows")
    outcomes = torch.tensor(
        [[point["outcome"] for point in row["joint_lattice"]] for row in rows],
        dtype=torch.float32,
    )
    gains = torch.tensor(gain_rows, dtype=torch.float32)
    teacher_indices, teacher_gains, teacher_outcomes = select_joint_lattice_teacher(outcomes, gains)
    atomic = torch.tensor(
        [[row["atomic"][source]["outcome"] for source in ("0", "P", "E")] for row in rows],
        dtype=torch.float32,
    )
    atomic_success = atomic[:, :, 0].max(1).values
    teacher_success = teacher_outcomes[:, 0]
    added_success = teacher_success.gt(atomic_success).float()
    preferences = lexicographic_preferences(torch.cat([atomic, teacher_outcomes[:, None]], dim=1))
    synergy = preferences[:, 3, :3].eq(1).all(1)

    per_gain = {}
    for index, gain in enumerate(gain_rows):
        points = [row["joint_lattice"][index] for row in rows]
        values = outcomes[:, index]
        key = f"{gain[0]:g},{gain[1]:g}"
        per_gain[key] = {
            "parse_valid": sum(bool(point["details"].get("parse_valid")) for point in points),
            "success_count": int(values[:, 0].sum()),
            "success_rate": float(values[:, 0].mean()),
            "type_correct_rate": float(values[:, 1].mean()),
            "grounding_correct_rate": float(values[:, 2].mean()),
        }

    selected_counts = Counter(f"{p:g},{e:g}" for p, e in teacher_gains.tolist())
    successful_selected_counts = Counter(
        f"{p:g},{e:g}"
        for (p, e), successful in zip(teacher_gains.tolist(), teacher_success.tolist())
        if successful > 0.5
    )
    synergy_states = []
    for row_index in synergy.nonzero(as_tuple=False).flatten().tolist():
        row = rows[row_index]
        lattice_index = int(teacher_indices[row_index])
        synergy_states.append(
            {
                "source_index": int(row["metadata"]["index"]),
                "state_id": row["state_id"],
                "image_id": row["metadata"]["image_id"],
                "teacher_gains": row["joint_lattice"][lattice_index]["gains"],
                "teacher_prediction": row["joint_lattice"][lattice_index]["prediction"],
                "atomic_success": {
                    source: row["atomic"][source]["outcome"][0] for source in ("0", "P", "E")
                },
            }
        )

    full_gain = per_gain["1,1"]
    report = {
        "schema_version": "cuma-joint-lattice-report-v1",
        "states": len(rows),
        "gain_points": len(gain_rows),
        "per_gain": per_gain,
        "fixed_full_gain_success": full_gain["success_rate"],
        "teacher_success_count": int(teacher_success.sum()),
        "teacher_success_rate": float(teacher_success.mean()),
        "teacher_gain_counts": dict(sorted(selected_counts.items())),
        "successful_teacher_gain_counts": dict(sorted(successful_selected_counts.items())),
        "atomic_oracle_success": float(atomic_success.mean()),
        "joint_increment_count": int(added_success.sum()),
        "joint_increment_rate": float(added_success.mean()),
        "joint_increment_ci95": interval(added_success, args.bootstrap_samples, args.seed),
        "lexicographic_synergy_count": int(synergy.sum()),
        "lexicographic_synergy_rate": float(synergy.float().mean()),
        "lexicographic_synergy_ci95": interval(
            synergy.float(), args.bootstrap_samples, args.seed + 1
        ),
        "synergy_states": synergy_states,
        "cache": str(args.cache.resolve()),
        "source_index_filter": {
            "minimum": args.minimum_source_index,
            "maximum": args.maximum_source_index,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
