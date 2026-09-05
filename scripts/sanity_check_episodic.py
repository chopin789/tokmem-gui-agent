#!/usr/bin/env python3
"""Run the M1 Qwen3-VL + Q-Former episodic-source sanity check."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cuma.episodic.encoder import EpisodicTrajectoryEncoder
from cuma.episodic.injection import forward_with_memory
from cuma.episodic.qformer import QFormer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument(
        "--trajectory-file",
        type=Path,
        default=Path("legacy/episodic/data/trajectory_db/ac_traj.trajectories.json"),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("legacy/episodic/data/trajectory_images"),
    )
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--check-injection", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sanity/episodic_encoder.json")
    )
    return parser.parse_args()


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    trajectories = json.loads(args.trajectory_file.read_text())
    trajectory = dict(trajectories[args.trajectory_index])
    trajectory["steps"] = trajectory["steps"][: args.max_steps]
    trajectory["num_steps"] = len(trajectory["steps"])

    started = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(args.device)
    backbone.eval()
    qformer = QFormer().to(device=args.device, dtype=torch.bfloat16)
    encoder = EpisodicTrajectoryEncoder(backbone, qformer, freeze_backbone=True)

    memory = encoder.encode_trajectory(
        processor, trajectory, None if args.text_only else args.image_dir
    )
    objective = memory.float().square().mean()
    objective.backward()

    policy_logits_shape = None
    policy_logits_finite = None
    if args.check_injection:
        from qwen_vl_utils import process_vision_info

        first_step = trajectory["steps"][0]
        policy_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": str(args.image_dir / Path(first_step["image"]).name),
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Task: {trajectory['task_description']}\n"
                            "Predict the next GUI action as JSON."
                        ),
                    },
                ],
            }
        ]
        policy_text = processor.apply_chat_template(
            policy_messages, tokenize=False, add_generation_prompt=True
        )
        policy_images, policy_videos = process_vision_info(
            policy_messages, image_patch_size=16
        )
        policy_inputs = dict(
            processor(
                text=[policy_text],
                images=policy_images or None,
                videos=policy_videos or None,
                padding=True,
                return_tensors="pt",
            )
        )
        policy_inputs = {key: value.to(args.device) for key, value in policy_inputs.items()}
        with torch.no_grad():
            # Shape-level closure for the intended top-3 retrieval object.
            memory_24 = memory.detach().repeat(1, 3, 1)
            policy_logits = forward_with_memory(backbone, policy_inputs, memory_24)
        policy_logits_shape = list(policy_logits.shape)
        policy_logits_finite = bool(torch.isfinite(policy_logits).all().item())

    qformer_gradients = [
        parameter.grad
        for parameter in qformer.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    finite = bool(torch.isfinite(memory).all().item())
    gradients_finite = bool(
        qformer_gradients
        and all(torch.isfinite(gradient).all().item() for gradient in qformer_gradients)
    )
    backbone_gradients = sum(parameter.grad is not None for parameter in backbone.parameters())
    trainable_qformer = sum(
        parameter.numel() for parameter in qformer.parameters() if parameter.requires_grad
    )
    result = {
        "schema_version": "cuma-episodic-sanity-v1",
        "seed": args.seed,
        "trajectory_index": args.trajectory_index,
        "trajectory_steps": len(trajectory["steps"]),
        "text_only": args.text_only,
        "memory_shape": list(memory.shape),
        "memory_dtype": str(memory.dtype),
        "memory_finite": finite,
        "qformer_trainable_parameters": trainable_qformer,
        "qformer_gradients_finite": gradients_finite,
        "backbone_gradient_tensors": backbone_gradients,
        "policy_logits_shape": policy_logits_shape,
        "policy_logits_finite": policy_logits_finite,
        "max_pixels": args.max_pixels,
        "device": args.device,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": (
            torch.cuda.max_memory_allocated(torch.device(args.device)) / 2**30
            if args.device.startswith("cuda")
            else 0.0
        ),
        "passed": (
            finite
            and gradients_finite
            and backbone_gradients == 0
            and (not args.check_injection or policy_logits_finite is True)
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
