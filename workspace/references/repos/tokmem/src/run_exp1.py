"""
Experiment 1: Atomic Memory Recall (Full Training + Evaluation)
TokMem-GUI on Multimodal-Mind2Web with Qwen2.5-VL-7B backbone.
"""

import os
import json
import torch
import time

from comparison_common import (
    MAX_LENGTH,
    SCHEDULER_NAME,
    WARMUP_RATIO,
    load_comparison_splits,
    save_comparison_metadata,
)
from data_preprocessing import (
    save_procedure_map,
)
from model import TokMemGUIModel
from dataset import create_dataloaders
from training import train_tokmem
from evaluation import evaluate_routing, evaluate_generation


def main():
    torch.manual_seed(42)
    output_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/outputs/exp1_atomic"
    os.makedirs(output_dir, exist_ok=True)

    data_dir = "/gfs/space/private/xb/gui-agent/workspace/references/repos/tokmem/data/multimodal_mind2web"
    model_name = "/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b"

    # ── Step 1: Data ──
    print("=" * 60)
    print("Step 1: Loading data")
    print("=" * 60)

    splits = load_comparison_splits(data_dir)
    procedure_map = splits["procedure_map"]
    save_procedure_map(procedure_map, os.path.join(output_dir, "procedure_map.json"))
    procedure_tokens = sorted(procedure_map.keys())
    train_samples = splits["train_samples"]
    val_samples = splits["val_samples"]
    test_samples = splits["test_samples"]
    comparison_meta = dict(splits["metadata"])
    comparison_meta.update({
        "experiment": "exp1_tokmem_atomic",
        "optimizer": "AdamW",
        "lr": 5e-3,
        "weight_decay": 0.0,
        "gradient_accumulation_steps": 1,
        "scheduler": SCHEDULER_NAME,
        "warmup_ratio": WARMUP_RATIO,
        "train_target": "memory_token_plus_action_json_plus_eos",
        "memory_embeddings_init": "random_normalized_to_median_pretrained_norm",
        "decouple_embeddings": False,
        "memory_loss_note": "monitor_only_from_same_logits_not_extra_optimization_term",
    })
    save_comparison_metadata(output_dir, "comparison_setup.json", comparison_meta)
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")

    # ── Step 2: Model ──
    print("\n" + "=" * 60)
    print("Step 2: Initializing model")
    print("=" * 60)

    model = TokMemGUIModel(
        model_name=model_name,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )

    # ── Step 3: Train ──
    print("\n" + "=" * 60)
    print("Step 3: Training")
    print("=" * 60)

    train_loader, val_loader, _ = create_dataloaders(
        model, model.processor,
        train_samples=train_samples,
        val_samples=val_samples,
        batch_size=4,
        max_length=MAX_LENGTH,
    )

    t0 = time.time()
    result = train_tokmem(
        model, train_loader, val_loader,
        num_epochs=1,
        lr=5e-3,
        weight_decay=0.0,
        gradient_accumulation_steps=1,
        device="cuda",
        save_dir=os.path.join(output_dir, "checkpoints"),
        log_interval=100,
        val_interval=500,
    )
    train_time = time.time() - t0
    print(f"\nTraining time: {train_time / 60:.1f} minutes")

    # Save training result
    with open(os.path.join(output_dir, "train_result.json"), "w") as f:
        json.dump(
            {
                **result,
                "train_time_sec": train_time,
                "scheduler": SCHEDULER_NAME,
                "warmup_ratio": WARMUP_RATIO,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
            },
            f,
            indent=2,
            default=str,
        )

    # ── Step 4: Evaluate on test_task ──
    print("\n" + "=" * 60)
    print("Step 4: Evaluating on test_task")
    print("=" * 60)

    print(f"test_task valid samples: {len(test_samples)}")

    if test_samples:
        _, _, test_loader = create_dataloaders(
            model, model.processor,
            train_samples=None,
            test_samples=test_samples,
            eval_batch_size=8,
            max_length=MAX_LENGTH,
        )

        # Routing accuracy (fast)
        routing_results = evaluate_routing(model, test_loader)
        with open(os.path.join(output_dir, "routing_test_task.json"), "w") as f:
            json.dump(routing_results, f, indent=2, default=str)

        # Full generation evaluation (slower)
        gen_results = evaluate_generation(model, test_loader, max_new_tokens=128)
        with open(os.path.join(output_dir, "generation_test_task.json"), "w") as f:
            json.dump(gen_results, f, indent=2, default=str)
    else:
        print("No valid test_task samples (all websites/ops unseen)")

    print("\n" + "=" * 60)
    print("Experiment 1 complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
