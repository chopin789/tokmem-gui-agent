#!/usr/bin/env python3
"""Audit the official Multimodal-Mind2Web parquet splits for VERA."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from cuma.mind2web_eval import candidate_bbox, parse_candidate, parse_operation


SPLIT_RE = re.compile(r"^(train|test_task|test_website|test_domain)-")
COLUMNS = [
    "action_uid",
    "operation",
    "pos_candidates",
    "neg_candidates",
    "website",
    "domain",
    "subdomain",
    "annotation_id",
    "confirmed_task",
    "target_action_index",
]


def split_name(path: Path) -> str:
    match = SPLIT_RE.match(path.name)
    if match is None:
        raise ValueError(f"unrecognized Mind2Web parquet file: {path.name}")
    return match.group(1)


def audit_split(paths: list[Path]) -> dict:
    operations: Counter[str] = Counter()
    websites: set[str] = set()
    domains: set[str] = set()
    subdomains: set[str] = set()
    episodes: set[str] = set()
    action_uids: set[str] = set()
    duplicate_action_uids = 0
    indices: dict[str, list[int]] = defaultdict(list)
    states = 0
    positive_candidates = 0
    negative_candidates = 0
    empty_positive_states = 0
    positive_bbox_states = 0
    valid_positive_bboxes = 0
    invalid_candidate_json = 0
    invalid_operations = 0

    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=COLUMNS, batch_size=512):
            for row in batch.to_pylist():
                states += 1
                action_uid = str(row.get("action_uid") or "")
                if action_uid in action_uids:
                    duplicate_action_uids += 1
                action_uids.add(action_uid)
                episode = str(row.get("annotation_id") or "")
                episodes.add(episode)
                try:
                    indices[episode].append(int(row.get("target_action_index")))
                except (TypeError, ValueError):
                    indices[episode].append(-1)
                websites.add(str(row.get("website") or ""))
                domains.add(str(row.get("domain") or ""))
                subdomains.add(str(row.get("subdomain") or ""))
                operation, _ = parse_operation(row)
                operations[operation] += 1
                invalid_operations += operation not in {"CLICK", "TYPE", "SELECT"}

                positive = row.get("pos_candidates") or []
                negative = row.get("neg_candidates") or []
                positive_candidates += len(positive)
                negative_candidates += len(negative)
                empty_positive_states += not positive
                has_positive_bbox = False
                for value in positive:
                    candidate = parse_candidate(value)
                    invalid_candidate_json += not candidate
                    if candidate_bbox(candidate) is not None:
                        valid_positive_bboxes += 1
                        has_positive_bbox = True
                for value in negative:
                    invalid_candidate_json += not parse_candidate(value)
                positive_bbox_states += has_positive_bbox

    sequence_violations = 0
    for values in indices.values():
        ordered = sorted(values)
        if ordered != list(range(len(ordered))):
            sequence_violations += 1
    return {
        "states": states,
        "episodes": len(episodes),
        "websites": sorted(websites),
        "domains": sorted(domains),
        "subdomains": sorted(subdomains),
        "operations": dict(sorted(operations.items())),
        "positive_candidates": positive_candidates,
        "negative_candidates": negative_candidates,
        "empty_positive_states": empty_positive_states,
        "positive_bbox_states": positive_bbox_states,
        "positive_bbox_state_rate": positive_bbox_states / states if states else 0.0,
        "valid_positive_bboxes": valid_positive_bboxes,
        "invalid_candidate_json": invalid_candidate_json,
        "duplicate_action_uids": duplicate_action_uids,
        "invalid_operations": invalid_operations,
        "episode_sequence_violations": sequence_violations,
        "_episode_ids": sorted(episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths_by_split: dict[str, list[Path]] = defaultdict(list)
    for path in sorted((args.dataset_dir / "data").glob("*.parquet")):
        paths_by_split[split_name(path)].append(path)
    expected = {"train", "test_task", "test_website", "test_domain"}
    if set(paths_by_split) != expected:
        raise ValueError(f"expected {sorted(expected)}, found {sorted(paths_by_split)}")

    splits = {name: audit_split(paths) for name, paths in sorted(paths_by_split.items())}
    episode_sets = {
        name: set(split.pop("_episode_ids")) for name, split in splits.items()
    }
    split_pairs = [
        (left, right)
        for position, left in enumerate(sorted(episode_sets))
        for right in sorted(episode_sets)[position + 1 :]
    ]
    episode_overlap = {
        f"{left}__{right}": len(episode_sets[left] & episode_sets[right])
        for left, right in split_pairs
    }
    train_websites = set(splits["train"]["websites"])
    train_domains = set(splits["train"]["domains"])
    overlap = {}
    for name in ("test_task", "test_website", "test_domain"):
        overlap[name] = {
            "websites_seen_in_train": sorted(train_websites & set(splits[name]["websites"])),
            "domains_seen_in_train": sorted(train_domains & set(splits[name]["domains"])),
        }
    report = {
        "schema_version": "vera-multimodal-mind2web-audit-v1",
        "dataset_dir": str(args.dataset_dir.resolve()),
        "parquet_files": sum(len(paths) for paths in paths_by_split.values()),
        "compressed_bytes": sum(
            path.stat().st_size for paths in paths_by_split.values() for path in paths
        ),
        "splits": splits,
        "cross_split_episode_overlap": episode_overlap,
        "train_test_overlap": overlap,
        "vera_feasibility_gate": {
            "offline_screenshots": True,
            "episode_sequences_complete": all(
                split["episode_sequence_violations"] == 0 for split in splits.values()
            ),
            "cross_split_episode_ids_disjoint": all(
                count == 0 for count in episode_overlap.values()
            ),
            "supported_operations": all(
                split["invalid_operations"] == 0 for split in splits.values()
            ),
            "coordinate_grounding_coverage": {
                name: split["positive_bbox_state_rate"] for name, split in splits.items()
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
