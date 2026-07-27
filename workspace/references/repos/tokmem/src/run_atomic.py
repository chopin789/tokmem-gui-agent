"""
TokMem-GUI: Atomic Memory Recall Experiment (Experiment 1)
Trains and evaluates TokMem on single-step GUI actions from Multimodal-Mind2Web.
"""

import os
import sys
import json
import argparse
import torch

from data_preprocessing import (
    load_multimodal_mind2web,
    build_procedure_map,
    prepare_single_step_samples,
    save_procedure_map,
)
from model import TokMemGUIModel
from dataset import create_dataloaders
from training import train_tokmem, train_continual
from evaluation import evaluate_generation, evaluate_routing


def parse_args():
    parser = argparse.ArgumentParser(description="TokMem-GUI Atomic Memory Recall")

    # Data
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing Multimodal-Mind2Web parquet files")
    parser.add_argument("--test_data_dir", type=str, default=None,
                        help="Directory containing test parquet files (if different from data_dir)")
    parser.add_argument("--min_count", type=int, default=5,
                        help="Minimum samples per procedure to include")
    parser.add_argument("--k_candidates", type=int, default=20,
                        help="Number of HTML candidates to include")

    # Model
    parser.add_argument("--model_name", type=str,
                        default="/gfs/space/private/xb/gui-agent/workspace/models/qwen2.5-vl-7b",
                        help="Backbone model path")

    # Training
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)

    # Continual learning
    parser.add_argument("--continual", action="store_true",
                        help="Use continual learning (introduce websites in batches)")
    parser.add_argument("--num_batches", type=int, default=5,
                        help="Number of website batches for continual learning")

    # Output
    parser.add_argument("--output_dir", type=str, default="./outputs/atomic")
    parser.add_argument("--seed", type=int, default=42)

    # Eval only
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Save args
    with open(os.path.join(args.output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # 1. Load and preprocess data
    print("=" * 60)
    print("Step 1: Loading and preprocessing data")
    print("=" * 60)

    train_data = load_multimodal_mind2web(args.data_dir, split="train")
    procedure_map = build_procedure_map(train_data, min_count=args.min_count)
    save_procedure_map(procedure_map, os.path.join(args.output_dir, "procedure_map.json"))

    procedure_tokens = sorted(procedure_map.keys())
    print(f"\nTotal procedures: {len(procedure_tokens)}")

    train_samples = prepare_single_step_samples(
        train_data, procedure_map, k_candidates=args.k_candidates
    )

    # 2. Initialize model
    print("\n" + "=" * 60)
    print("Step 2: Initializing TokMem-GUI model")
    print("=" * 60)

    model = TokMemGUIModel(
        model_name=args.model_name,
        procedure_tokens=procedure_tokens,
        device="cuda",
        dtype=torch.bfloat16,
    )

    if args.checkpoint:
        model.load_memory_bank(args.checkpoint)

    # 3. Create data loaders
    print("\n" + "=" * 60)
    print("Step 3: Creating data loaders")
    print("=" * 60)

    # Split some training data for validation
    val_size = min(500, len(train_samples) // 10)
    val_samples = train_samples[:val_size]
    train_samples_final = train_samples[val_size:]

    train_loader, val_loader, _ = create_dataloaders(
        model, model.processor,
        train_samples=train_samples_final,
        val_samples=val_samples,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    # 4. Training
    if not args.eval_only:
        print("\n" + "=" * 60)
        print("Step 4: Training")
        print("=" * 60)

        if args.continual:
            # Group websites alphabetically into batches
            websites = sorted(set(s["website"] for s in train_samples_final))
            batch_size_w = len(websites) // args.num_batches
            website_batches = []
            for i in range(args.num_batches):
                start = i * batch_size_w
                end = start + batch_size_w if i < args.num_batches - 1 else len(websites)
                website_batches.append(websites[start:end])

            def make_loader(ws):
                subset = [s for s in train_samples_final if s["website"] in ws]
                loader, _, _ = create_dataloaders(
                    model, model.processor,
                    train_samples=subset,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                )
                return loader

            train_continual(
                model, make_loader, website_batches, procedure_map,
                val_loader=val_loader,
                num_epochs=args.num_epochs,
                lr=args.lr,
                save_dir=os.path.join(args.output_dir, "checkpoints"),
            )
        else:
            train_tokmem(
                model, train_loader, val_loader,
                num_epochs=args.num_epochs,
                lr=args.lr,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                save_dir=os.path.join(args.output_dir, "checkpoints"),
            )

    # 5. Evaluation
    print("\n" + "=" * 60)
    print("Step 5: Evaluation")
    print("=" * 60)

    test_dir = args.test_data_dir or args.data_dir
    for split in ["test_task", "test_website", "test_domain"]:
        print(f"\n--- {split} ---")
        try:
            test_data = load_multimodal_mind2web(test_dir, split=split)
            test_samples = prepare_single_step_samples(
                test_data, procedure_map, k_candidates=args.k_candidates
            )
            if not test_samples:
                print(f"  No valid samples for {split}")
                continue

            _, _, test_loader = create_dataloaders(
                model, model.processor,
                train_samples=None,
                test_samples=test_samples,
                eval_batch_size=8,
                max_length=args.max_length,
            )

            # Routing accuracy
            routing_results = evaluate_routing(model, test_loader)

            # Full generation evaluation
            gen_results = evaluate_generation(model, test_loader)

            # Save results
            results = {**routing_results, **gen_results}
            with open(os.path.join(args.output_dir, f"results_{split}.json"), "w") as f:
                json.dump(results, f, indent=2, default=str)

        except FileNotFoundError:
            print(f"  Test split '{split}' not found in {test_dir}")
        except Exception as e:
            print(f"  Error: {e}")

    print("\nDone!")


if __name__ == "__main__":
    main()
