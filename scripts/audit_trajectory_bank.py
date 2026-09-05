#!/usr/bin/env python3
"""Audit the preserved AndroidControl trajectory bank and its image closure."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    trajectory_path = Path(f"{args.prefix}.trajectories.json")
    metadata_path = Path(f"{args.prefix}.metas.json")
    embedding_path = Path(f"{args.prefix}.embeddings.npy")

    trajectories = json.loads(trajectory_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    embeddings = np.load(embedding_path, mmap_mode="r")

    image_names: list[str] = []
    step_count = 0
    malformed: list[int] = []
    for index, trajectory in enumerate(trajectories):
        steps = trajectory.get("steps", [])
        declared = trajectory.get("num_steps")
        if not isinstance(steps, list) or declared != len(steps):
            malformed.append(index)
            continue
        step_count += len(steps)
        image_names.extend(
            Path(step["image"]).name
            for step in steps
            if isinstance(step, dict) and step.get("image")
        )

    unique_images = sorted(set(image_names))
    missing = [name for name in unique_images if not (args.image_dir / name).is_file()]
    copied = sorted(path.name for path in args.image_dir.iterdir() if path.is_file())
    unreferenced = sorted(set(copied) - set(unique_images))

    aligned = (
        len(trajectories) == len(metadata) == embeddings.shape[0]
        and not malformed
    )
    report = {
        "schema_version": "cuma-trajectory-audit-v1",
        "prefix": str(args.prefix.resolve()),
        "image_dir": str(args.image_dir.resolve()),
        "trajectory_count": len(trajectories),
        "metadata_count": len(metadata),
        "embedding_shape": list(embeddings.shape),
        "step_count": step_count,
        "image_references": len(image_names),
        "unique_referenced_images": len(unique_images),
        "copied_images": len(copied),
        "missing_images": missing,
        "unreferenced_images": unreferenced,
        "malformed_trajectory_indices": malformed,
        "row_alignment_valid": aligned,
        "sha256": {
            "trajectories": sha256(trajectory_path),
            "metadata": sha256(metadata_path),
            "embeddings": sha256(embedding_path),
        },
    }

    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")
    if not aligned or missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
