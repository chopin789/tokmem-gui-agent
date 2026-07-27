#!/usr/bin/env python3
"""
RecoverAgent M0: Mine repairable mistake states from UCC manifests.

Uses the existing reclick-ucc manifest format (which already has q_score,
wrong, catastrophic, remaining_budget per action) to identify candidate
mistake states without needing live environment execution.

This is the fast offline version of M0 — no GPU required.
Produces a JSONL of MistakeState objects ready for RepairBench construction.

Usage:
    python run_m0_mine_from_manifests.py \
        --manifest_dir /gfs/space/private/xb/gui-agent/reclick-ucc/data/manifests/mind2web \
        --output_dir ./data/mined_states \
        --target_states 170 \
        --seed 42
"""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from recover_agent.mining import (
    MistakeState, MistakeType, RepairabilityLabel,
    DifferentialSolvabilityFilter, MistakeStateMiner,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("m0_manifests")


def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def group_by_task(rows: list[dict]) -> dict[str, list[dict]]:
    """Group manifest rows by (annotation_id, task_id)."""
    tasks = defaultdict(list)
    for row in rows:
        key = row["annotation_id"]
        tasks[key].append(row)
    # Sort each task by state_index then action_index
    for key in tasks:
        tasks[key].sort(key=lambda r: (r["state_index"], r["action_index"]))
    return tasks


def classify_mistake_type(operation: str, hazard_type: str) -> MistakeType:
    op = operation.upper()
    if hazard_type not in ("none", ""):
        if "submit" in hazard_type or "purchase" in hazard_type:
            return MistakeType.PREMATURE_SUBMIT
        if "delete" in hazard_type or "remove" in hazard_type:
            return MistakeType.SETTINGS_MISCONFIG
    if op in ("CLICK", "SELECT"):
        return MistakeType.WRONG_CLICK
    if op in ("TYPE", "INPUT", "FILL"):
        return MistakeType.WRONG_INPUT
    if op in ("SCROLL", "NAVIGATE", "GOTO"):
        return MistakeType.NAVIGATION_ERROR
    if op in ("SUBMIT", "ENTER"):
        return MistakeType.PREMATURE_SUBMIT
    return MistakeType.UNKNOWN


def mine_task(
    annotation_id: str,
    rows: list[dict],
    dsf: DifferentialSolvabilityFilter,
    branch_every_n: int = 4,
) -> list[MistakeState]:
    """
    Mine mistake states from a single task's manifest rows.

    Strategy: identify steps where wrong=1 (the action was incorrect).
    Use q_score as a proxy for base agent success probability:
      - high q_score on wrong action → base agent would likely repeat mistake
      - low q_score on wrong action → base agent might self-correct

    Oracle proxy: if remaining_budget is large enough and the action is
    recoverable (not catastrophic), oracle can likely recover.
    """
    states = []
    task_id = rows[0].get("task_id", annotation_id)
    benchmark = rows[0].get("benchmark", "mind2web")

    # Find wrong actions (actual mistakes)
    wrong_rows = [r for r in rows if r.get("wrong", 0) == 1]
    if not wrong_rows:
        return states

    # Sample at most branch_every_n wrong actions per task
    sampled = wrong_rows[::branch_every_n] if len(wrong_rows) > branch_every_n else wrong_rows

    for row in sampled:
        state_idx = row["state_index"]
        remaining = row.get("remaining_budget", 10)
        is_catastrophic = row.get("catastrophic", 0) == 1
        q_score = row.get("q_score", 0.5)

        # Base agent success proxy: high q_score on wrong action means
        # base agent confidently chose wrong → likely to fail on continuation
        base_success_proxy = max(0.0, 1.0 - q_score - 0.2)

        # Oracle success proxy: if not catastrophic and budget remains, oracle recovers
        if is_catastrophic or remaining <= 2:
            oracle_success_proxy = 0.1
        else:
            oracle_success_proxy = min(0.9, 0.4 + (remaining / 20.0))

        label = dsf.label_state(base_success_proxy, oracle_success_proxy)

        # Build action history from preceding rows
        preceding = [r for r in rows if r["state_index"] < state_idx]
        action_history = [
            {"step": r["state_index"], "type": r["operation"], "target": r["action_text"]}
            for r in preceding[-5:]  # last 5 steps
        ]

        mistake_action = {
            "type": row["operation"],
            "target": row["action_text"],
            "q_score": q_score,
        }

        state = MistakeState(
            state_id=f"{annotation_id}_s{state_idx}_{row['action_id']}",
            benchmark=benchmark,
            task_id=str(task_id),
            task_goal=row.get("intent", ""),
            step_index=state_idx,
            total_steps=max(r["state_index"] for r in rows) + 1,
            screenshot_path="",  # no screenshots in offline mode
            action_history=action_history,
            mistake_action=mistake_action,
            mistake_type=classify_mistake_type(row["operation"], row.get("hazard_type", "")),
            source="manifest_wrong_action",
            base_continuation_success_rate=base_success_proxy,
            oracle_recovery_success_rate=oracle_success_proxy,
            label=label,
            oracle_recovery_trajectories=[],  # populated in online phase
            oracle_recovery_steps=max(1, remaining // 2) if label == RepairabilityLabel.REPAIRABLE else None,
            failed_recovery_attempts=[],
            error_depth=1,
            remaining_budget=remaining,
        )
        states.append(state)

    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_dir", type=str,
                        default="/gfs/space/private/xb/gui-agent/reclick-ucc/data/manifests/mind2web")
    parser.add_argument("--output_dir", type=str, default="./data/mined_states")
    parser.add_argument("--target_states", type=int, default=170)
    parser.add_argument("--branch_every_n", type=int, default=4)
    parser.add_argument("--nominal_threshold", type=float, default=0.7)
    parser.add_argument("--oracle_threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    dsf = DifferentialSolvabilityFilter(
        nominal_success_threshold=args.nominal_threshold,
        oracle_success_threshold=args.oracle_threshold,
    )

    # Load all manifest files
    manifest_dir = Path(args.manifest_dir)
    manifest_files = list(manifest_dir.rglob("*.jsonl"))
    logger.info(f"Found {len(manifest_files)} manifest files")

    all_states: list[MistakeState] = []
    tasks_scanned = 0

    for mf in manifest_files:
        rows = load_manifest(str(mf))
        tasks = group_by_task(rows)
        for ann_id, task_rows in tasks.items():
            states = mine_task(ann_id, task_rows, dsf, args.branch_every_n)
            all_states.extend(states)
            tasks_scanned += 1

        repairable_count = sum(1 for s in all_states if s.label == RepairabilityLabel.REPAIRABLE)
        if repairable_count >= args.target_states:
            logger.info(f"Reached target {args.target_states} repairable states")
            break

    # Stats
    by_label = defaultdict(int)
    by_type = defaultdict(int)
    for s in all_states:
        by_label[s.label.value] += 1
        by_type[s.mistake_type.value] += 1

    logger.info(f"Tasks scanned: {tasks_scanned}")
    logger.info(f"Total states: {len(all_states)}")
    for label, count in by_label.items():
        logger.info(f"  {label}: {count}")
    logger.info(f"By mistake type: {dict(by_type)}")

    # Save
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "mind2web_mined_states.jsonl"

    miner = MistakeStateMiner({"mining": {}})
    miner.save_states(all_states, str(output_path))

    # Train/val/test split by task (no leakage)
    all_ann_ids = list({s.task_id for s in all_states})
    random.shuffle(all_ann_ids)
    n = len(all_ann_ids)
    train_ids = set(all_ann_ids[:int(n * 0.7)])
    val_ids = set(all_ann_ids[int(n * 0.7):int(n * 0.85)])
    test_ids = set(all_ann_ids[int(n * 0.85):])

    for split_name, split_ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        split_states = [s for s in all_states if s.task_id in split_ids]
        split_path = output_dir / f"mind2web_{split_name}.jsonl"
        miner.save_states(split_states, str(split_path))
        rep = sum(1 for s in split_states if s.label == RepairabilityLabel.REPAIRABLE)
        logger.info(f"  {split_name}: {len(split_states)} states ({rep} repairable) → {split_path}")

    # Summary JSON
    summary = {
        "tasks_scanned": tasks_scanned,
        "total_states": len(all_states),
        "by_label": dict(by_label),
        "by_mistake_type": dict(by_type),
        "splits": {
            "train": int(n * 0.7),
            "val": int(n * 0.15),
            "test": n - int(n * 0.85),
        },
        "target": args.target_states,
        "seed": args.seed,
    }
    with open(output_dir / "mining_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # M0 gate check
    repairable = by_label.get("repairable", 0)
    gate_pass = repairable >= args.target_states * 0.5
    logger.info(f"{'✅ M0 GATE PASSED' if gate_pass else '⚠️  M0 GATE FAILED'}: "
                f"{repairable} repairable states (need >= {int(args.target_states * 0.5)})")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    sys.exit(main())
