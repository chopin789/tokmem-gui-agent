#!/usr/bin/env python3
"""Create fixed, orthogonal, versionable P/E type embeddings for composition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-size", type=int, default=2560)
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--procedural-checkpoint", type=Path, required=True)
    parser.add_argument("--episodic-reference-rms", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hidden_size < 2 or args.scale <= 0:
        raise ValueError("require hidden-size >= 2 and scale > 0")
    generator = torch.Generator().manual_seed(args.seed)
    procedural = torch.randn(args.hidden_size, generator=generator)
    episodic = torch.randn(args.hidden_size, generator=generator)
    procedural = procedural / procedural.norm()
    episodic = episodic - torch.dot(episodic, procedural) * procedural
    episodic = episodic / episodic.norm()
    procedural = procedural * (args.scale * args.hidden_size**0.5)
    episodic = episodic * (args.scale * args.hidden_size**0.5)
    procedural_payload = torch.load(
        args.procedural_checkpoint / "tokmem_embeddings.pt", map_location="cpu"
    )
    procedural_reference_rms = float(
        procedural_payload["input_embeddings"].float().square().mean().sqrt()
    )
    if procedural_reference_rms <= 0 or args.episodic_reference_rms <= 0:
        raise ValueError("source reference RMS values must be positive")
    payload = {
        "schema_version": "cuma-fixed-type-embeddings-v1",
        "seed": args.seed,
        "scale": args.scale,
        "hidden_size": args.hidden_size,
        "procedural_reference_rms": procedural_reference_rms,
        "episodic_reference_rms": args.episodic_reference_rms,
        "procedural": procedural,
        "episodic": episodic,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    report = {
        "schema_version": payload["schema_version"],
        "output": str(args.output.resolve()),
        "hidden_size": args.hidden_size,
        "scale": args.scale,
        "seed": args.seed,
        "procedural_reference_rms": procedural_reference_rms,
        "episodic_reference_rms": args.episodic_reference_rms,
        "cosine": float(torch.nn.functional.cosine_similarity(procedural, episodic, dim=0)),
        "procedural_rms": float(procedural.square().mean().sqrt()),
        "episodic_rms": float(episodic.square().mean().sqrt()),
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
