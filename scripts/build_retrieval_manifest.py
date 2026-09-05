#!/usr/bin/env python3
"""Build a leak-auditable top-k episodic retrieval manifest for AC JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from cuma.episodic.retrieval import CLIPTextEncoder, TrajectoryIndex


HIGH_LEVEL_PATTERNS = (
    re.compile(r"High-level instruction:\s*(.*?)(?:\n\n|$)", re.I | re.S),
    re.compile(r"Task:\s*([^\n]*)", re.I),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def instruction_from_record(record: dict) -> str:
    prompt = str((record.get("conversations") or [{}])[0].get("value", ""))
    for pattern in HIGH_LEVEL_PATTERNS:
        match = pattern.search(prompt)
        if match:
            return " ".join(match.group(1).split())
    # Low-level AC records can omit the instruction. Their raw_uid pair shares
    # the instruction with the preceding high-level record, handled in main.
    return ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--index-prefix",
        type=Path,
        default=Path("legacy/episodic/data/trajectory_db/ac_traj"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--indices-manifest",
        type=Path,
        help="optional JSON manifest whose states carry global source_index values",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--allow-empty-trajectories", action="store_true")
    args = parser.parse_args()

    if args.indices_manifest is not None and args.limit is not None:
        raise ValueError("--indices-manifest and --limit are mutually exclusive")
    selected_indices = None
    selected_set = None
    if args.indices_manifest is not None:
        payload = json.loads(args.indices_manifest.read_text())
        selected_indices = [int(row["source_index"]) for row in payload["states"]]
        if not selected_indices or selected_indices != sorted(set(selected_indices)):
            raise ValueError("indices manifest must contain sorted unique source_index values")
        selected_set = set(selected_indices)

    records = []
    previous_instruction = ""
    with args.dataset.open() as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            instruction = instruction_from_record(record)
            if instruction:
                previous_instruction = instruction
            elif previous_instruction:
                instruction = previous_instruction
            else:
                raise ValueError(f"cannot recover instruction for {record.get('id')}")
            if selected_set is None or source_index in selected_set:
                records.append((source_index, record, instruction))
            if selected_indices is not None and source_index >= selected_indices[-1]:
                break
            if selected_indices is None and args.limit is not None and len(records) >= args.limit:
                break
    if selected_indices is not None and [index for index, _, _ in records] != selected_indices:
        raise ValueError("dataset does not cover every requested source_index")

    unique = list(dict.fromkeys(instruction for _, _, instruction in records))
    encoder = CLIPTextEncoder(args.clip_model, args.device)
    embeddings = encoder.encode(unique)
    embedding_by_instruction = dict(zip(unique, embeddings))
    index = TrajectoryIndex.load(args.index_prefix)

    # GUI trajectory datasets repeat one high-level instruction for every
    # state in an episode. Retrieval and the exact-task exclusion count depend
    # only on that instruction, so compute them once per unique instruction.
    # This preserves row order and values while avoiding an O(states x index)
    # Python scan followed by the same repeated nearest-neighbour query.
    normalized_train_tasks = [
        " ".join(trajectory.get("task_description", "").casefold().split())
        for trajectory in index.trajectories
    ]
    results_by_instruction = {}
    exact_exclusions_by_instruction = {}
    for instruction in unique:
        normalized = " ".join(instruction.casefold().split())
        exact_exclusions_by_instruction[instruction] = sum(
            task == normalized for task in normalized_train_tasks
        )
        results_by_instruction[instruction] = index.search(
            embedding_by_instruction[instruction],
            top_k=args.top_k,
            exclude_task_descriptions=[instruction],
            require_nonempty_steps=not args.allow_empty_trajectories,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    exact_exclusions = 0
    with args.output.open("w") as handle:
        for source_index, record, instruction in records:
            exact_exclusions += exact_exclusions_by_instruction[instruction]
            results = results_by_instruction[instruction]
            row = {
                "id": record.get("id"),
                "raw_uid": record.get("raw_uid"),
                "source_index": source_index,
                "instruction": instruction,
                "retrieval": [
                    {
                        "trajectory_index": result.index,
                        "score": result.score,
                        "task_description": result.trajectory.get("task_description"),
                    }
                    for result in results
                ],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "schema_version": "cuma-retrieval-manifest-v1",
        "dataset": str(args.dataset.resolve()),
        "dataset_sha256": sha256(args.dataset),
        "index_prefix": str(args.index_prefix.resolve()),
        "clip_model": args.clip_model,
        "top_k": args.top_k,
        "records": len(records),
        "unique_instructions": len(unique),
        "exact_task_exclusions": exact_exclusions,
        "require_nonempty_steps": not args.allow_empty_trajectories,
        "indices_manifest": (
            str(args.indices_manifest.resolve()) if args.indices_manifest is not None else None
        ),
        "source_index_min": min(index for index, _, _ in records),
        "source_index_max": max(index for index, _, _ in records),
        "output": str(args.output.resolve()),
    }
    report_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
