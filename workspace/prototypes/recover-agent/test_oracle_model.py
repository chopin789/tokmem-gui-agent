#!/usr/bin/env python3
"""Quick test to verify oracle model loads and generates recovery plans."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from recover_agent.scripts.run_m1_5_collect_oracle_demos import OracleAgent

def test_oracle():
    print("Testing oracle model...")

    model_path = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # Load oracle
    oracle = OracleAgent(model_path)

    # Test case
    task_goal = "Find and click on the 'Beef Sirloin' recipe"
    action_history = [
        {"type": "CLICK", "target": "INGREDIENTS menu"},
        {"type": "CLICK", "target": "Beef category"},
    ]
    mistake_action = {"type": "CLICK", "target": "Chicken category"}  # Wrong!

    print("\n" + "="*60)
    print("Test Case:")
    print(f"Goal: {task_goal}")
    print(f"Mistake: Clicked on '{mistake_action['target']}' instead of correct target")
    print("="*60 + "\n")

    # Generate recovery
    recovery = oracle.generate_recovery_plan(
        task_goal=task_goal,
        action_history=action_history,
        mistake_action=mistake_action,
        max_steps=5,
    )

    print("Generated Recovery Plan:")
    for i, action in enumerate(recovery, 1):
        print(f"  {i}. {action['type']}: {action['target']}")

    if recovery:
        print(f"\n✅ Oracle model working! Generated {len(recovery)} recovery steps.")
    else:
        print("\n⚠️  No recovery actions generated.")

    return len(recovery) > 0

if __name__ == "__main__":
    success = test_oracle()
    sys.exit(0 if success else 1)
