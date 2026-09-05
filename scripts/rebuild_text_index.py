#!/usr/bin/env python3
"""Rebuild a trajectory text index without mutating preserved legacy assets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cuma.episodic.retrieval import CLIPTextEncoder


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-prefix", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    trajectory_path = args.source_prefix.with_suffix(".trajectories.json")
    metadata_path = args.source_prefix.with_suffix(".metas.json")
    trajectories = json.loads(trajectory_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if len(trajectories) != len(metadata):
        raise ValueError("trajectory and metadata counts differ")
    texts = [
        str(
            trajectory.get("task_description")
            or trajectory.get("goal")
            or meta.get("task_description")
            or meta.get("goal")
            or ""
        ).strip()
        for trajectory, meta in zip(trajectories, metadata)
    ]
    if any(not text for text in texts):
        raise ValueError("every trajectory needs a nonempty task description")

    encoder = CLIPTextEncoder(args.clip_model, args.device)
    embeddings = encoder.encode(texts, batch_size=args.batch_size)
    if embeddings.shape != (len(texts), 512):
        raise ValueError(f"unexpected embedding shape: {embeddings.shape}")

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    output_embeddings = args.output_prefix.with_suffix(".embeddings.npy")
    output_trajectories = args.output_prefix.with_suffix(".trajectories.json")
    output_metadata = args.output_prefix.with_suffix(".metas.json")
    np.save(output_embeddings, embeddings)
    output_trajectories.write_text(json.dumps(trajectories, ensure_ascii=False))
    output_metadata.write_text(json.dumps(metadata, ensure_ascii=False))
    report = {
        "schema_version": "cuma-trajectory-index-v1",
        "clip_model": args.clip_model,
        "source_prefix": str(args.source_prefix.resolve()),
        "source_sha256": {
            "trajectories": sha256(trajectory_path),
            "metadata": sha256(metadata_path),
        },
        "output_prefix": str(args.output_prefix.resolve()),
        "embedding_shape": list(embeddings.shape),
        "embedding_dtype": str(embeddings.dtype),
        "self_cosine_min": float(np.min(np.sum(embeddings * embeddings, axis=1))),
        "self_cosine_max": float(np.max(np.sum(embeddings * embeddings, axis=1))),
    }
    manifest = Path(f"{args.output_prefix}.manifest.json")
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
