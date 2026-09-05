#!/usr/bin/env python3
"""Hash the complete frozen CUMA intervention environment once for all shards."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.versioning import build_intervention_version


def parse_artifact(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("artifact must be ROLE=PATH")
    role, path = value.split("=", 1)
    if not role:
        raise argparse.ArgumentTypeError("artifact role cannot be empty")
    return role, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=parse_artifact, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len({role for role, _ in args.artifact}) != len(args.artifact):
        raise ValueError("artifact roles must be unique")
    version = build_intervention_version(args.artifact)
    payload = {
        "schema_version": "cuma-frozen-environment-v1",
        "digest": version.digest,
        "artifacts": [asdict(artifact) for artifact in version.artifacts],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
