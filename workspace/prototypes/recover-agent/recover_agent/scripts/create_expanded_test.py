#!/usr/bin/env python3
"""
Create an expanded, leakage-free test set (~100 repairable states) for RepairBench.

Strategy:
  1. Load all splits and identify task_id families.
  2. Current test task_ids are sacred -- never mix with train.
  3. Move additional repairable states from train (whole task_id families)
     into the expanded test set until we reach ~100 repairable states.
  4. Save expanded test and reduced training set.
  5. Enrich expanded test with synthetic oracle demos.

Outputs:
  - data/repairbench/repairbench_test_expanded.jsonl
  - data/mined_states/mind2web_train_reduced.jsonl
"""

import argparse
import json
import logging
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("create_expanded_test")

ROOT = Path(__file__).resolve().parent.parent.parent


def load_jsonl(path: str | Path) -> list[dict]:
    items = []
    with open(path) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def save_jsonl(items: list[dict], path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    logger.info(f"Saved {len(items)} states to {path}")


def main():
    parser = argparse.ArgumentParser(description="Create expanded leakage-free test set")
    parser.add_argument("--target_repairable", type=int, default=100,
                        help="Target number of repairable states in expanded test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_demos", action="store_true",
                        help="Skip synthetic demo enrichment")
    args = parser.parse_args()

    random.seed(args.seed)

    # ------------------------------------------------------------------
    # 1. Load all splits
    # ------------------------------------------------------------------
    train_path = ROOT / "data/mined_states/mind2web_train_with_demos.jsonl"
    val_path = ROOT / "data/mined_states/mind2web_val_with_demos.jsonl"
    test_full_path = ROOT / "data/mined_states/mind2web_test.jsonl"
    repairbench_path = ROOT / "data/repairbench/repairbench_test.jsonl"

    train = load_jsonl(train_path)
    val = load_jsonl(val_path)
    test_full = load_jsonl(test_full_path)
    repairbench = load_jsonl(repairbench_path)

    logger.info(f"Train: {len(train)} states")
    logger.info(f"Val: {len(val)} states")
    logger.info(f"Test full: {len(test_full)} states")
    logger.info(f"RepairBench: {len(repairbench)} states")

    # ------------------------------------------------------------------
    # 2. Identify task_id families
    # ------------------------------------------------------------------
    test_task_ids = {s["task_id"] for s in test_full}
    val_task_ids = {s["task_id"] for s in val}

    # Group train states by task_id
    train_by_task = defaultdict(list)
    for s in train:
        train_by_task[s["task_id"]].append(s)

    # Count repairable per task in train
    train_task_repairable = {}
    for tid, states in train_by_task.items():
        rep_count = sum(1 for s in states if s.get("label") == "repairable")
        train_task_repairable[tid] = rep_count

    logger.info(f"\nTrain task_ids: {len(train_by_task)}")
    logger.info(f"Test task_ids: {test_task_ids}")
    logger.info(f"Val task_ids: {val_task_ids}")

    # Verify no overlap (sanity)
    assert not (test_task_ids & set(train_by_task.keys())), "Train-test task_id overlap!"
    assert not (val_task_ids & set(train_by_task.keys())), "Train-val task_id overlap!"

    # ------------------------------------------------------------------
    # 3. Select task_ids to move from train to expanded test
    # ------------------------------------------------------------------
    # Current repairable in test
    current_test_repairable = [s for s in test_full if s.get("label") == "repairable"]
    current_count = len(current_test_repairable)
    needed = args.target_repairable - current_count

    logger.info(f"\nCurrent test repairable: {current_count}")
    logger.info(f"Need {needed} more repairable states")

    # Sort train tasks by repairable count (largest first for efficiency)
    candidate_tasks = sorted(
        train_task_repairable.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    # Greedily pick task_ids until we reach the target
    selected_task_ids = set()
    selected_repairable = 0
    for tid, rep_count in candidate_tasks:
        if selected_repairable >= needed:
            break
        if rep_count > 0:  # Only pick tasks with repairable states
            selected_task_ids.add(tid)
            selected_repairable += rep_count

    logger.info(f"Selected {len(selected_task_ids)} task_ids from train "
                f"({selected_repairable} repairable states)")

    # ------------------------------------------------------------------
    # 4. Build expanded test and reduced train
    # ------------------------------------------------------------------
    # Move ALL states (not just repairable) from selected tasks to test
    moved_states = []
    remaining_train = []
    for s in train:
        if s["task_id"] in selected_task_ids:
            moved_states.append(s)
        else:
            remaining_train.append(s)

    # Expanded test = existing test_full + moved states from train
    expanded_test_all = test_full + moved_states

    # RepairBench expanded = only repairable states from expanded test
    expanded_repairable = [s for s in expanded_test_all if s.get("label") == "repairable"]

    logger.info(f"\n--- Expanded Test Set ---")
    logger.info(f"Total states: {len(expanded_test_all)}")
    logger.info(f"Repairable: {len(expanded_repairable)}")
    logger.info(f"Irrecoverable: {sum(1 for s in expanded_test_all if s.get('label') == 'irrecoverable')}")
    logger.info(f"Nominal: {sum(1 for s in expanded_test_all if s.get('label') == 'nominal')}")

    logger.info(f"\n--- Reduced Training Set ---")
    logger.info(f"Total states: {len(remaining_train)}")
    rep_remaining = sum(1 for s in remaining_train if s.get("label") == "repairable")
    logger.info(f"Repairable: {rep_remaining}")

    # Verify no leakage in final splits
    expanded_task_ids = {s["task_id"] for s in expanded_test_all}
    reduced_train_task_ids = {s["task_id"] for s in remaining_train}
    assert not (expanded_task_ids & reduced_train_task_ids), \
        "LEAKAGE: expanded test and reduced train share task_ids!"
    assert not (expanded_task_ids & val_task_ids), \
        "LEAKAGE: expanded test and val share task_ids!"
    logger.info("\nLeakage check: PASSED (no task_id overlap between splits)")

    # ------------------------------------------------------------------
    # 5. Save files
    # ------------------------------------------------------------------
    expanded_out = ROOT / "data/repairbench/repairbench_test_expanded.jsonl"
    reduced_train_out = ROOT / "data/mined_states/mind2web_train_reduced.jsonl"

    save_jsonl(expanded_repairable, expanded_out)
    save_jsonl(remaining_train, reduced_train_out)

    # ------------------------------------------------------------------
    # 6. Enrich with synthetic oracle demos
    # ------------------------------------------------------------------
    if not args.skip_demos:
        logger.info("\nEnriching expanded test with synthetic oracle demos...")
        demo_script = ROOT / "recover_agent/scripts/generate_synthetic_demos.py"
        enriched_out = str(expanded_out)  # overwrite in-place

        cmd = [
            sys.executable, str(demo_script),
            "--input", str(expanded_out),
            "--output", enriched_out,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"Demo enrichment failed:\n{result.stderr}")
        else:
            logger.info(result.stderr if result.stderr else result.stdout)
            logger.info("Demo enrichment complete.")
    else:
        logger.info("Skipping demo enrichment (--skip_demos)")

    # ------------------------------------------------------------------
    # 7. Final summary
    # ------------------------------------------------------------------
    # Re-read to confirm
    final_expanded = load_jsonl(expanded_out)
    final_train = load_jsonl(reduced_train_out)

    print("\n" + "=" * 60)
    print("EXPANDED TEST SET CREATION REPORT")
    print("=" * 60)
    print(f"\nOriginal splits:")
    print(f"  Train:       {len(train):>4} states ({sum(1 for s in train if s.get('label')=='repairable')} repairable)")
    print(f"  Val:         {len(val):>4} states")
    print(f"  Test (full): {len(test_full):>4} states ({sum(1 for s in test_full if s.get('label')=='repairable')} repairable)")
    print(f"  RepairBench: {len(repairbench):>4} states (repairable only)")
    print(f"\nNew splits:")
    print(f"  Reduced train: {len(final_train):>4} states "
          f"({sum(1 for s in final_train if s.get('label')=='repairable')} repairable)")
    print(f"  Expanded test: {len(final_expanded):>4} states (repairable only)")
    print(f"  Val (unchanged): {len(val):>4} states")
    print(f"\nTask ID families moved from train: {len(selected_task_ids)}")
    print(f"  Moved task_ids: {sorted(selected_task_ids)}")
    print(f"\nLeakage check: CLEAN")

    # Check demos
    with_demos = sum(1 for s in final_expanded if s.get("oracle_recovery_trajectories"))
    print(f"States with oracle demos: {with_demos}/{len(final_expanded)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
