#!/usr/bin/env python3
"""
Multi-seed M2 evaluation: re-runs run_m2_eval_sft.py with 3 seeds and
averages the results.

Usage:
    CUDA_VISIBLE_DEVICES=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        python recover_agent/scripts/run_multi_seed_eval.py
"""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, stdev

SEEDS = [42, 123, 456]
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_SCRIPT = PROJECT_ROOT / "recover_agent" / "scripts" / "run_m2_eval_sft.py"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "m2_repair_sft" / "best_checkpoint"
TEST_DATA = PROJECT_ROOT / "data" / "repairbench" / "repairbench_test_with_demos.jsonl"
MODEL_PATH = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"
BASE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "m2_eval_multiseed"


def run_single_seed(seed: int) -> dict:
    """Run M2 eval with a single seed and return the metrics dict."""
    output_dir = BASE_OUTPUT_DIR / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(EVAL_SCRIPT),
        "--checkpoint_dir", str(CHECKPOINT_DIR),
        "--test_data", str(TEST_DATA),
        "--output_dir", str(output_dir),
        "--model_path", MODEL_PATH,
        "--budgets", "5,8",
        "--seed", str(seed),
    ]

    print(f"\n{'='*60}")
    print(f"Running M2 eval with seed={seed}")
    print(f"Output dir: {output_dir}")
    print(f"{'='*60}")

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=False,  # let output stream to console
    )

    if result.returncode != 0:
        print(f"WARNING: seed={seed} exited with code {result.returncode}")

    results_file = output_dir / "eval_results.json"
    if results_file.exists():
        with open(results_file) as f:
            data = json.load(f)
        return data.get("metrics", {})
    else:
        print(f"ERROR: {results_file} not found after eval run")
        return {}


def main():
    BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    per_seed_metrics = {}

    for seed in SEEDS:
        metrics = run_single_seed(seed)
        per_seed_metrics[seed] = metrics
        for key, val in metrics.items():
            all_metrics.setdefault(key, []).append(val)

    # Compute mean and stdev
    print(f"\n{'='*70}")
    print(f"Multi-Seed M2 Evaluation Summary (seeds={SEEDS})")
    print(f"{'='*70}")

    aggregated = {}
    print(f"\n{'Metric':<30} {'Mean':>10} {'Std':>10}   Per-seed values")
    print("-" * 70)

    for key in sorted(all_metrics.keys()):
        values = all_metrics[key]
        m = mean(values)
        s = stdev(values) if len(values) > 1 else 0.0
        aggregated[key] = {"mean": m, "std": s, "values": values}
        vals_str = ", ".join(f"{v:.3f}" for v in values)
        print(f"{key:<30} {m:>10.3f} {s:>10.3f}   [{vals_str}]")

    # Save aggregated results
    summary = {
        "seeds": SEEDS,
        "aggregated": aggregated,
        "per_seed": {str(s): m for s, m in per_seed_metrics.items()},
    }
    summary_file = BASE_OUTPUT_DIR / "multiseed_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved aggregated results to {summary_file}")


if __name__ == "__main__":
    main()
