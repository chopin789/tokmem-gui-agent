#!/usr/bin/env python3
"""Require exact row-level parity with preserved GUI-Odyssey evaluations."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuma.odyssey_eval import (
    convert_odyssey_prediction,
    score_converted_odyssey_prediction,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, action="append", required=True)
    parser.add_argument("--odyssey-root", type=Path, required=True)
    parser.add_argument("--repeat-complete-threshold", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.odyssey_root / "src" / "eval_mm"))
    matcher = importlib.import_module("GUIOdyssey_action_matching")

    reports = []
    total_mismatches = 0
    for path in args.result:
        rows = json.loads(path.read_text())["pred"]
        last_by_episode: dict[str, tuple[str, int]] = {}
        mismatches = []
        reproduced = 0
        official = 0
        for index, row in enumerate(rows):
            action, parsed, parse_method = convert_odyssey_prediction(str(row["raw_pred"]))
            episode = str(row["episode_id"])
            previous, previous_count = last_by_episode.get(episode, ("", 0))
            repeat_count = previous_count + 1 if action == previous else 1
            if (
                repeat_count >= args.repeat_complete_threshold
                and action not in {"COMPLETE", "IMPOSSIBLE"}
            ):
                action = "COMPLETE"
                parsed = {"action_type": "complete"}
                parse_method += "+repeat_complete"
            last_by_episode[episode] = (action, repeat_count)
            outcome, _ = score_converted_odyssey_prediction(
                action,
                parsed,
                str(row["gold_action"]),
                row.get("more_info", {}).get("sam2_bbox", []),
                matcher,
                parse_method=parse_method,
            )
            actual = bool(outcome[0])
            expected = row.get("is_correct") == "yes"
            reproduced += int(actual)
            official += int(expected)
            if actual != expected:
                mismatches.append(
                    {
                        "index": index,
                        "episode_id": episode,
                        "step": int(row["step"]),
                        "converted_action": action,
                        "preserved_action": row.get("pred_action"),
                        "gold_action": row["gold_action"],
                    }
                )
        total_mismatches += len(mismatches)
        reports.append(
            {
                "result": str(path.resolve()),
                "rows": len(rows),
                "reproduced_successes": reproduced,
                "official_successes": official,
                "mismatches": len(mismatches),
                "first_mismatches": mismatches[:10],
            }
        )
    payload = {
        "schema_version": "vera-odyssey-evaluator-audit-v1",
        "status": "PASS" if total_mismatches == 0 else "FAIL",
        "total_mismatches": total_mismatches,
        "reports": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if total_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
