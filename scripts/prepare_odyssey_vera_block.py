#!/usr/bin/env python3
"""Prepare aligned GUI-Odyssey states and frozen 0/P drafts for VERA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


TOKEN_PATTERN = re.compile(r"<(?:ACT|ROLE)_[^>]+>")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-results", type=Path, required=True)
    parser.add_argument("--procedural-results", type=Path, required=True)
    parser.add_argument("--minimum-states", type=int, required=True)
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="previous block manifest(s) whose complete episodes must be skipped",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    base = json.loads(args.base_results.read_text())["pred"]
    procedural = json.loads(args.procedural_results.read_text())["pred"]
    p_by_key = {(str(row["episode_id"]), int(row["step"])): row for row in procedural}
    if len(p_by_key) != len(procedural):
        raise ValueError("procedural results contain duplicate episode/step keys")

    excluded_episodes: set[str] = set()
    for path in args.exclude_manifest:
        manifest = json.loads(path.read_text())
        excluded_episodes.update(map(str, manifest["episodes"]))
    ordered_episodes = [
        episode
        for episode in dict.fromkeys(str(row["episode_id"]) for row in base)
        if episode not in excluded_episodes
    ]
    counts = {
        episode: sum(str(row["episode_id"]) == episode for row in base)
        for episode in ordered_episodes
    }
    selected_episodes = []
    selected_states = 0
    for episode in ordered_episodes:
        selected_episodes.append(episode)
        selected_states += counts[episode]
        if selected_states >= args.minimum_states:
            break
    selected_set = set(selected_episodes)
    selected = [row for row in base if str(row["episode_id"]) in selected_set]
    if len(selected) != selected_states:
        raise AssertionError("episode selection is not complete")

    dataset_rows = []
    base_rows = []
    procedural_rows = []
    manifest_states = []
    for source_index, base_row in enumerate(selected):
        key = (str(base_row["episode_id"]), int(base_row["step"]))
        p_row = p_by_key.get(key)
        if p_row is None:
            raise ValueError(f"procedural predictions miss {key}")
        for field in ("screenshot", "prompt", "gold_action"):
            if str(base_row[field]) != str(p_row[field]):
                raise ValueError(f"0/P alignment mismatch for {key}: {field}")
        state_id = f"odyssey:{key[0]}:{key[1]}"
        screenshot = str(base_row["screenshot"])
        dataset_rows.append(
            {
                "id": state_id,
                "image": screenshot,
                "conversations": [{"from": "human", "value": str(base_row["prompt"])}],
                "odyssey": {
                    "episode_id": key[0],
                    "step": key[1],
                    "step_length": int(base_row["step_length"]),
                    "gold_action": str(base_row["gold_action"]),
                    "sam2_bbox": base_row.get("more_info", {}).get("sam2_bbox", []),
                    "instruction": str(base_row.get("instruction", "")),
                    "category": str(base_row.get("category", "")),
                },
            }
        )

        def prediction_row(row: dict, source: str) -> dict:
            raw = str(row.get("raw_pred", ""))
            output = {
                "question_id": state_id,
                "image_id": screenshot,
                "prompt": str(row["prompt"]),
                "pred": raw,
                "raw_pred": raw,
                "model_id": f"qwen3vl_odyssey_{source}",
                "metadata": {
                    "source_index": source_index,
                    "source": source,
                    "episode_id": key[0],
                    "step": key[1],
                },
            }
            if source == "P":
                tokens = TOKEN_PATTERN.findall(str(row.get("route_prefix", "")) or raw)
                if not tokens:
                    raise ValueError(f"procedural draft lacks routed tokens for {key}")
                output["tokmem_tokens"] = tokens
                output["metadata"]["routing"] = row.get("routing")
            return output

        base_rows.append(prediction_row(base_row, "0"))
        procedural_rows.append(prediction_row(p_row, "P"))
        manifest_states.append(
            {
                "source_index": source_index,
                "state_id": state_id,
                "episode_id": key[0],
                "step": key[1],
                "image": screenshot,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "odyssey_eval.jsonl"
    base_path = args.output_dir / "odyssey_0.jsonl"
    p_path = args.output_dir / "odyssey_P.jsonl"
    write_jsonl(dataset_path, dataset_rows)
    write_jsonl(base_path, base_rows)
    write_jsonl(p_path, procedural_rows)
    manifest = {
        "schema_version": "vera-odyssey-block-v1",
        "selection_policy": (
            "first complete non-excluded episodes in the preserved task-split evaluation order"
        ),
        "base_results": str(args.base_results.resolve()),
        "base_results_sha256": sha256(args.base_results),
        "procedural_results": str(args.procedural_results.resolve()),
        "procedural_results_sha256": sha256(args.procedural_results),
        "minimum_states": args.minimum_states,
        "exclude_manifests": [str(path.resolve()) for path in args.exclude_manifest],
        "excluded_episodes": sorted(excluded_episodes),
        "selected_states": len(dataset_rows),
        "selected_episodes": len(selected_episodes),
        "episodes": selected_episodes,
        "states": manifest_states,
        "outputs": {
            "dataset": str(dataset_path.resolve()),
            "0": str(base_path.resolve()),
            "P": str(p_path.resolve()),
        },
    }
    manifest_path = args.output_dir / "block_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
