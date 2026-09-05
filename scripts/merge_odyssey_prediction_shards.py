#!/usr/bin/env python3
"""Merge and re-evaluate complete GUI-Odyssey prediction shards."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = PROJECT_ROOT / "legacy" / "procedural"
if str(LEGACY_ROOT) not in sys.path:
    sys.path.insert(0, str(LEGACY_ROOT))

from scripts.odyssey_inference import evaluate_records  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odyssey-root", type=Path, required=True)
    parser.add_argument("--split", choices=["task", "app", "device", "random"], required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for path in args.input:
        payload = json.loads(path.read_text())
        values = payload.get("pred") if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            raise ValueError(f"{path} does not contain a prediction list")
        rows.extend(values)
    by_key = {}
    for row in rows:
        key = (str(row["episode_id"]), int(row["step"]))
        if key in by_key:
            raise ValueError(f"duplicate episode/step prediction: {key}")
        by_key[key] = row

    data = args.odyssey_root / "data"
    split = json.loads((data / "splits" / f"{args.split}_split.json").read_text())
    ordered = []
    missing = []
    for episode_name in split["test"]:
        annotation = json.loads((data / "annotations" / episode_name).read_text())
        episode_id = str(annotation.get("episode_id") or Path(episode_name).stem)
        for step in range(len(annotation.get("steps") or [])):
            key = (episode_id, step)
            if key not in by_key:
                missing.append(key)
            else:
                ordered.append(by_key[key])
    if missing or len(ordered) != len(by_key):
        extras = sorted(set(by_key) - {(str(row["episode_id"]), int(row["step"])) for row in ordered})
        raise ValueError(f"coverage mismatch: missing={missing[:5]}, extra={extras[:5]}")

    metrics = evaluate_records(ordered)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2)
    )
    (args.output_dir / "results.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {
                "split": args.split,
                "inputs": len(args.input),
                "episodes": len(split["test"]),
                "states": len(ordered),
                **metrics["info"],
                "output": str((args.output_dir / "results.json").resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
