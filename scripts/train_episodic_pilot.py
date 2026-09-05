#!/usr/bin/env python3
"""Short multi-sample E-source training pilot with parseable logs."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from cuma.episodic.encoder import EpisodicTrajectoryEncoder
from cuma.episodic.injection import forward_with_memory, prefix_aligned_cross_entropy
from cuma.episodic.qformer import QFormer
from train_episodic_sanity import prepare_supervised_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=Path("legacy/procedural/data/os_genesis_ac_training_data.jsonl"),
    )
    parser.add_argument(
        "--train-image-dir",
        type=Path,
        default=Path(
            "/gemini/space/private/xb/gui-agent/OS-Genesis-mobile-data/"
            "os_genesis_mobile_screenshots"
        ),
    )
    parser.add_argument("--retrieval-manifest", type=Path, required=True)
    parser.add_argument(
        "--trajectory-prefix",
        type=Path,
        default=Path("artifacts/indices/ac_train_clip_v5"),
    )
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-trajectory-steps", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/pilot/episodic_train_16")
    )
    return parser.parse_args()


def read_rows(path: Path, limit: int) -> list[dict]:
    rows: list[dict] = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) == limit:
                break
    if len(rows) != limit:
        raise ValueError(f"requested {limit} rows, found {len(rows)}")
    return rows


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    torch.manual_seed(args.seed)
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    records = read_rows(args.train_jsonl, args.steps)
    manifest_rows = {
        str(row["id"]): row for row in read_rows(args.retrieval_manifest, args.steps)
    }
    if {str(row.get("id")) for row in records} != set(manifest_rows):
        raise ValueError("training records and retrieval manifest IDs differ")
    trajectories = json.loads(args.trajectory_prefix.with_suffix(".trajectories.json").read_text())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "steps.jsonl"
    started = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    backbone.eval().requires_grad_(False)
    qformer = QFormer().to(device=args.device, dtype=torch.bfloat16)
    encoder = EpisodicTrajectoryEncoder(backbone, qformer, freeze_backbone=True)
    optimizer = torch.optim.AdamW(
        qformer.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    step_results: list[dict] = []
    with log_path.open("w") as log:
        for step, record in enumerate(records, start=1):
            retrieval = manifest_rows[str(record.get("id"))]
            retrieved = retrieval["retrieval"][: args.top_k]
            if len(retrieved) != args.top_k:
                raise ValueError(f"sample {record.get('id')} lacks top-k retrieval")
            selected = []
            for item in retrieved:
                trajectory = dict(trajectories[int(item["trajectory_index"])])
                trajectory["steps"] = trajectory.get("steps", [])[
                    : args.max_trajectory_steps
                ]
                selected.append(trajectory)

            policy_inputs, labels = prepare_supervised_inputs(
                processor, record, args.train_image_dir
            )
            policy_inputs = {key: value.to(args.device) for key, value in policy_inputs.items()}
            labels = labels.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            memory = encoder.encode_retrieved(processor, selected, image_dir=None)
            logits = forward_with_memory(backbone, policy_inputs, memory)
            loss = prefix_aligned_cross_entropy(
                logits, labels, prefix_length=memory.shape[1]
            )
            loss.backward()
            raw_gradient_norm = float(
                torch.nn.utils.clip_grad_norm_(qformer.parameters(), args.max_grad_norm).item()
            )
            finite = bool(math.isfinite(float(loss.detach().item())))
            finite &= all(
                parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                for parameter in qformer.parameters()
            )
            if not finite:
                raise FloatingPointError(f"non-finite state at step {step}")
            optimizer.step()
            row = {
                "step": step,
                "sample_id": record.get("id"),
                "loss": float(loss.detach().item()),
                "raw_gradient_norm": raw_gradient_norm,
                "supervised_tokens": int((labels != -100).sum().item()),
                "sequence_length": int(labels.shape[1]),
                "retrieved_trajectory_indices": [
                    int(item["trajectory_index"]) for item in retrieved
                ],
                "elapsed_seconds": time.time() - started,
            }
            step_results.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            if step % args.save_every == 0:
                torch.save(
                    {
                        "completed_steps": step,
                        "qformer": qformer.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "seed": args.seed,
                    },
                    args.output_dir / f"training_state_step_{step:06d}.pt",
                )

    checkpoint = args.output_dir / "qformer.pt"
    torch.save(qformer.state_dict(), checkpoint)
    losses = [row["loss"] for row in step_results]
    result = {
        "schema_version": "cuma-episodic-pilot-v1",
        "steps": args.steps,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "top_k": args.top_k,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_mean": sum(losses) / len(losses),
        "all_finite": all(math.isfinite(loss) for loss in losses),
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "checkpoint": str(checkpoint.resolve()),
        "step_log": str(log_path.resolve()),
        "passed": all(math.isfinite(loss) for loss in losses),
    }
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
