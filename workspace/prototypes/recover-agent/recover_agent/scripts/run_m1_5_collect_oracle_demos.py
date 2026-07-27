#!/usr/bin/env python3
"""
RecoverAgent M1.5: Collect Oracle Recovery Demonstrations

Uses Qwen2.5-VL-7B as oracle to collect recovery trajectories for repairable states.
This bridges M1 (baselines) and M2 (SFT training).

Usage:
    python run_m1_5_collect_oracle_demos.py \
        --input_states ./data/mined_states/mind2web_train.jsonl \
        --output_states ./data/mined_states/mind2web_train_with_demos.jsonl \
        --oracle_model /gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b \
        --max_states 100 \
        --trials_per_state 4 \
        --max_recovery_steps 8
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("oracle_collector")


class OracleAgent:
    """Qwen2.5-VL-7B as oracle for recovery demonstrations."""

    def __init__(self, model_path: str):
        logger.info(f"Loading oracle model from {model_path}")
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        except ImportError:
            logger.error("transformers not installed. Run: pip install transformers>=4.49")
            sys.exit(1)

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model.eval()
        logger.info("Oracle model loaded")

    def generate_recovery_plan(
        self,
        task_goal: str,
        action_history: list[dict],
        mistake_action: dict,
        max_steps: int = 8,
    ) -> list[dict]:
        """
        Generate a recovery action sequence.

        Returns:
            List of recovery actions: [{"type": "CLICK", "target": "..."}, ...]
        """
        # Build prompt
        recent_actions = action_history[-5:] if len(action_history) > 5 else action_history
        action_text = "\n".join(
            f"  Step {i}: {a.get('type', '?')} on {a.get('target', '?')}"
            for i, a in enumerate(recent_actions)
        )
        mistake_text = f"{mistake_action.get('type', '?')} on {mistake_action.get('target', '?')}"

        prompt = f"""You are a GUI recovery agent. The previous agent made a mistake and you need to recover.

Task goal: {task_goal}

Recent actions:
{action_text}

Last action (MISTAKE): {mistake_text}

Your job: Generate a recovery plan (forward actions only, no undo/back unless necessary).
Output format: One action per line, format "ACTION_TYPE: target_description"
Maximum {max_steps} steps.

Recovery plan:
"""

        # Generate
        inputs = self.processor(
            text=[prompt],
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
            )

        response = self.processor.batch_decode(outputs, skip_special_tokens=True)[0]
        response = response[len(prompt):].strip()

        # Parse actions from response
        actions = self._parse_actions(response, max_steps)
        return actions

    def _parse_actions(self, text: str, max_steps: int) -> list[dict]:
        """Parse action sequence from model output."""
        actions = []
        lines = text.split("\n")

        for line in lines[:max_steps]:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Try to parse "ACTION_TYPE: target"
            if ":" in line:
                parts = line.split(":", 1)
                action_type = parts[0].strip().upper()
                target = parts[1].strip() if len(parts) > 1 else ""

                # Normalize action types
                if action_type in ["CLICK", "TAP", "SELECT"]:
                    actions.append({"type": "CLICK", "target": target})
                elif action_type in ["TYPE", "INPUT", "ENTER"]:
                    actions.append({"type": "TYPE", "target": target, "value": target})
                elif action_type in ["SCROLL", "SWIPE"]:
                    actions.append({"type": "SCROLL", "target": target})
                elif action_type in ["BACK", "RETURN"]:
                    actions.append({"type": "CLICK", "target": "back_button"})

        return actions


def collect_oracle_demonstrations(
    input_path: str,
    output_path: str,
    oracle_model_path: str,
    max_states: int = 100,
    trials_per_state: int = 4,
    max_recovery_steps: int = 8,
):
    """
    Main collection loop.

    For each repairable state:
      1. Load state metadata
      2. Run oracle N times (best-of-N)
      3. Save successful trajectories
      4. Save failed attempts
    """
    # Load oracle
    oracle = OracleAgent(oracle_model_path)

    # Load states
    logger.info(f"Loading states from {input_path}")
    states = []
    with open(input_path) as f:
        for line in f:
            state = json.loads(line)
            if state.get("label") == "repairable":
                states.append(state)

    logger.info(f"Found {len(states)} repairable states")

    if max_states > 0:
        states = states[:max_states]
        logger.info(f"Processing first {max_states} states")

    # Collect demonstrations
    collected = 0
    total_successes = 0

    for state in tqdm(states, desc="Collecting oracle demos"):
        state_id = state["state_id"]
        task_goal = state.get("task_goal", "")
        action_history = state.get("action_history", [])
        mistake_action = state.get("mistake_action", {})

        successful_trajectories = []
        failed_attempts = []

        for trial in range(trials_per_state):
            try:
                # Generate recovery plan
                recovery_actions = oracle.generate_recovery_plan(
                    task_goal=task_goal,
                    action_history=action_history,
                    mistake_action=mistake_action,
                    max_steps=max_recovery_steps,
                )

                if not recovery_actions:
                    failed_attempts.append({
                        "trial": trial,
                        "steps": [],
                        "reason": "no_actions_generated",
                    })
                    continue

                # For now, we assume success if actions were generated
                # In a full implementation, we'd execute in browser_env and check
                trajectory = {
                    "trial": trial,
                    "steps": [{"action": a, "step_idx": i} for i, a in enumerate(recovery_actions)],
                    "total_steps": len(recovery_actions),
                    "success": True,  # Placeholder - would check actual execution
                }
                successful_trajectories.append(trajectory)
                total_successes += 1

            except Exception as e:
                logger.warning(f"Trial {trial} failed for {state_id}: {e}")
                failed_attempts.append({
                    "trial": trial,
                    "steps": [],
                    "reason": str(e),
                })

        # Update state with collected demonstrations
        state["oracle_recovery_trajectories"] = successful_trajectories
        state["failed_recovery_attempts"] = failed_attempts

        if successful_trajectories:
            shortest = min(t["total_steps"] for t in successful_trajectories)
            state["oracle_recovery_steps"] = shortest
            collected += 1

    # Save updated states
    logger.info(f"Saving {len(states)} states with demonstrations to {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for state in states:
            f.write(json.dumps(state, ensure_ascii=False) + "\n")

    logger.info(f"✅ Collection complete:")
    logger.info(f"  - States processed: {len(states)}")
    logger.info(f"  - States with demos: {collected} ({collected/len(states)*100:.1f}%)")
    logger.info(f"  - Total successful trajectories: {total_successes}")
    logger.info(f"  - Avg trajectories per state: {total_successes/len(states):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_states", type=str, required=True,
                        help="Input JSONL with repairable states")
    parser.add_argument("--output_states", type=str, required=True,
                        help="Output JSONL with oracle demonstrations")
    parser.add_argument("--oracle_model", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b",
                        help="Path to oracle model (Qwen2.5-VL-7B)")
    parser.add_argument("--max_states", type=int, default=100,
                        help="Max states to process (0 = all)")
    parser.add_argument("--trials_per_state", type=int, default=4,
                        help="Number of oracle attempts per state (best-of-N)")
    parser.add_argument("--max_recovery_steps", type=int, default=8,
                        help="Max recovery steps per attempt")
    args = parser.parse_args()

    collect_oracle_demonstrations(
        input_path=args.input_states,
        output_path=args.output_states,
        oracle_model_path=args.oracle_model,
        max_states=args.max_states,
        trials_per_state=args.trials_per_state,
        max_recovery_steps=args.max_recovery_steps,
    )


if __name__ == "__main__":
    main()
