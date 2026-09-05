#!/usr/bin/env python3
"""Create an episode-defined VERA bank subset without changing row values."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


STATE_FIELDS = (
    "state_ids",
    "episode_ids",
    "folds",
    "state_context",
    "candidate_features",
    "outcomes",
    "candidate_valid_mask",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def subset_bank(bank: dict, selected: torch.Tensor) -> dict:
    states = len(bank["state_ids"])
    if selected.dtype != torch.bool or selected.shape != (states,):
        raise ValueError("selected must be a boolean mask over all states")
    indices = selected.nonzero(as_tuple=False).flatten()
    output = dict(bank)
    for field in STATE_FIELDS:
        if field not in bank:
            continue
        value = bank[field]
        if isinstance(value, list):
            if len(value) != states:
                raise ValueError(f"state field {field} has the wrong length")
            output[field] = [value[index] for index in indices.tolist()]
        elif torch.is_tensor(value):
            if value.shape[0] != states:
                raise ValueError(f"state field {field} has the wrong first dimension")
            output[field] = value[indices]
        else:
            raise TypeError(f"unsupported state field type for {field}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--episode-bank", type=Path, required=True)
    parser.add_argument("--mode", choices=("include", "exclude"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    episode_bank = torch.load(args.episode_bank, map_location="cpu", weights_only=False)
    frozen_episodes = set(map(str, episode_bank["episode_ids"]))
    present = torch.tensor(
        [str(episode) in frozen_episodes for episode in bank["episode_ids"]],
        dtype=torch.bool,
    )
    selected = present if args.mode == "include" else ~present
    if not bool(selected.any()):
        raise ValueError("episode selection is empty")
    output = subset_bank(bank, selected)
    output["provenance"] = {
        **dict(bank.get("provenance", {})),
        "subset_source_bank": str(args.bank.resolve()),
        "subset_source_sha256": sha256(args.bank),
        "episode_identity_bank": str(args.episode_bank.resolve()),
        "episode_identity_bank_sha256": sha256(args.episode_bank),
        "episode_subset_mode": args.mode,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    report = {
        "schema_version": "vera-episode-subset-v1",
        "mode": args.mode,
        "source_states": len(bank["state_ids"]),
        "source_episodes": len(set(map(str, bank["episode_ids"]))),
        "identity_episodes": len(frozen_episodes),
        "selected_states": len(output["state_ids"]),
        "selected_episodes": len(set(map(str, output["episode_ids"]))),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
