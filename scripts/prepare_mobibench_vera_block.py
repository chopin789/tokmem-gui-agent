#!/usr/bin/env python3
"""Create a target-blind, teacher-forced MobiBench block for VERA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from PIL import Image


FRAME_ACTIONS = {"click", "swipe", "input", "wait", "done"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def natural_key(path: Path) -> tuple:
    pieces = re.split(r"(\d+)", path.name)
    return tuple(int(piece) if piece.isdigit() else piece for piece in pieces)


def normalized_action(action: dict, width: int, height: int) -> dict:
    action_type = str(action.get("type", "")).casefold()
    if action_type == "click":
        output = {
            "action_type": "click",
            "x": float(action["position_x"]) / width * 1000.0,
            "y": float(action["position_y"]) / height * 1000.0,
        }
        bounds = action.get("bounds")
        if isinstance(bounds, list) and len(bounds) >= 4:
            output["bounds"] = [
                float(bounds[0]) / width * 1000.0,
                float(bounds[1]) / height * 1000.0,
                float(bounds[2]) / width * 1000.0,
                float(bounds[3]) / height * 1000.0,
            ]
        else:
            output["bounds"] = None
        return output
    if action_type == "input":
        return {"action_type": "type", "text": str(action.get("text", ""))}
    if action_type == "swipe":
        return {
            "action_type": "scroll",
            "direction": str(action.get("direction", "down")).casefold(),
        }
    if action_type == "wait":
        return {"action_type": "wait"}
    if action_type == "done":
        return {"action_type": "complete"}
    raise ValueError(f"unsupported frame action: {action_type}")


def prompt(instruction: str, history: list[dict]) -> str:
    history_text = "\n".join(
        f"step {index}: action: {json.dumps(action, ensure_ascii=False)}"
        for index, action in enumerate(history, 1)
    )
    return (
        f"Task: {instruction}\n\n"
        f"Previous actions:\n{history_text}\n\n"
        "Accessibility tree: {}\n\n"
        "Predict only the next single action. Use Android Control JSON, exactly like:\n"
        'action: {"action_type":"click","x":500,"y":500}\n'
        'action: {"action_type":"type","text":"search text"}\n'
        'action: {"action_type":"scroll","direction":"down"}\n'
        'action: {"action_type":"wait"}\n'
        'action: {"action_type":"complete"}\n'
        "Allowed action_type values: click, type, scroll, wait, complete.\n"
        "Use normalized coordinates: x in [0,1000] and y in [0,1000]. "
        "For type actions, include the text field. For scroll actions, direction "
        "is one of up, down, left, right. If the task is done, output complete."
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--minimum-states",
        type=int,
        help="stop after the first complete canonical episodes reaching this size",
    )
    parser.add_argument(
        "--all-trajectories",
        action="store_true",
        help="use every recorded trajectory rather than one canonical trajectory per task type",
    )
    parser.add_argument(
        "--skip-canonical",
        action="store_true",
        help="exclude the numerically first trajectory of every task type",
    )
    parser.add_argument(
        "--skip-unaligned",
        action="store_true",
        help="record and skip trajectories whose image/action counts are unaligned",
    )
    args = parser.parse_args()
    if args.skip_canonical and not args.all_trajectories:
        raise ValueError("--skip-canonical requires --all-trajectories")

    split = json.loads(args.split_json.read_text(encoding="utf-8"))
    rows: list[dict] = []
    episodes: list[dict] = []
    skipped_trajectories: list[dict] = []
    stop = False
    for app, task_types in split.items():
        if stop:
            break
        for task_type in task_types:
            task_root = args.data_root / app / task_type
            trajectories = sorted(
                [
                    path
                    for path in task_root.iterdir()
                    if path.is_dir() and (path / "actions.json").is_file()
                ],
                key=natural_key,
            )
            if not args.all_trajectories:
                trajectories = trajectories[:1]
            elif args.skip_canonical:
                trajectories = trajectories[1:]
            for trajectory in trajectories:
                payload = json.loads(
                    (trajectory / "actions.json").read_text(encoding="utf-8")
                )
                instruction = str(payload.get("task_description", "")).strip()
                actions = [
                    action
                    for action in payload.get("actions", [])
                    if str(action.get("type", "")).casefold() in FRAME_ACTIONS
                ]
                images = sorted(trajectory.glob("*.jpg"), key=natural_key)
                if not instruction or len(images) != len(actions) or not images:
                    if args.skip_unaligned:
                        skipped_trajectories.append(
                            {
                                "trajectory": str(trajectory.resolve()),
                                "instruction_present": bool(instruction),
                                "images": len(images),
                                "actions": len(actions),
                            }
                        )
                        continue
                    raise ValueError(
                        f"unaligned MobiBench trajectory {trajectory}: "
                        f"instruction={bool(instruction)}, images={len(images)}, actions={len(actions)}"
                    )
                episode_id = f"{app}/{task_type}/{trajectory.name}"
                history: list[dict] = []
                episode_start = len(rows)
                for step, (image_path, raw_action) in enumerate(
                    zip(images, actions), start=1
                ):
                    with Image.open(image_path) as image:
                        width, height = image.size
                    gold = normalized_action(raw_action, width, height)
                    model_gold = {
                        key: value for key, value in gold.items() if key != "bounds"
                    }
                    state_id = f"mobibench:{app}:{task_type}:{trajectory.name}:{step}"
                    text = prompt(instruction, history)
                    rows.append(
                        {
                            "id": state_id,
                            "image": str(image_path.resolve()),
                            "conversations": [
                                {"from": "human", "value": text},
                                {
                                    "from": "gpt",
                                    "value": "actions:\n"
                                    + json.dumps(model_gold, ensure_ascii=False),
                                },
                            ],
                            "mobibench": {
                                "episode_id": episode_id,
                                "step": step,
                                "instruction": instruction,
                                "gold_action": gold,
                                "original_action": raw_action,
                                "original_width": width,
                                "original_height": height,
                            },
                        }
                    )
                    history.append(model_gold)
                episodes.append(
                    {
                        "episode_id": episode_id,
                        "app": app,
                        "task_type": task_type,
                        "trajectory": str(trajectory.resolve()),
                        "states": len(rows) - episode_start,
                    }
                )
                if args.minimum_states is not None and len(rows) >= args.minimum_states:
                    stop = True
                    break
            if stop:
                break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "mobibench_eval.jsonl"
    write_jsonl(dataset_path, rows)
    state_manifest_path = args.output_dir / "all_states_manifest.json"
    state_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "vera-mobibench-state-selection-v1",
                "selection_policy": "all states from the immutable complete-episode block",
                "states": [
                    {
                        "source_index": index,
                        "state_id": row["id"],
                        "episode_id": row["mobibench"]["episode_id"],
                    }
                    for index, row in enumerate(rows)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "vera-mobibench-block-v1",
        "selection_policy": (
            "base-split order; one numerically first complete trajectory per task type"
            if not args.all_trajectories
            else (
                "base-split order; all non-canonical aligned trajectories"
                if args.skip_canonical
                else "base-split order; every complete trajectory"
            )
        ),
        "coordinate_protocol": "original pixels mapped independently to [0,1000]^2",
        "data_root": str(args.data_root.resolve()),
        "split_json": str(args.split_json.resolve()),
        "split_sha256": sha256(args.split_json),
        "states": len(rows),
        "episodes": len(episodes),
        "apps": len({item["app"] for item in episodes}),
        "episode_records": episodes,
        "skipped_trajectories": skipped_trajectories,
        "dataset": str(dataset_path.resolve()),
        "dataset_sha256": sha256(dataset_path),
        "state_manifest": str(state_manifest_path.resolve()),
        "state_manifest_sha256": sha256(state_manifest_path),
    }
    manifest_path = args.output_dir / "block_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {key: value for key, value in manifest.items() if key != "episode_records"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
