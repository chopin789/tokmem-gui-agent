#!/usr/bin/env python3
"""One real optimizer step through frozen Qwen3-VL and the E source.

This is the R010 training sanity gate: three retrieved trajectories are encoded
to 24 tokens, injected into the same policy object used at inference, and AC
assistant-token CE is backpropagated only into the Q-Former.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from cuma.episodic.encoder import EpisodicTrajectoryEncoder
from cuma.episodic.injection import forward_with_memory, prefix_aligned_cross_entropy
from cuma.episodic.qformer import QFormer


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
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-trajectory-steps", type=int, default=8)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/sanity/episodic_train_step")
    )
    return parser.parse_args()


def load_jsonl_row(path: Path, index: int) -> dict[str, Any]:
    with path.open() as handle:
        for row_index, line in enumerate(handle):
            if row_index == index:
                return json.loads(line)
    raise IndexError(index)


def load_manifest_row(path: Path, sample_id: Any) -> dict[str, Any]:
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if str(row.get("id")) == str(sample_id):
                return row
    raise KeyError(f"sample {sample_id} is absent from {path}")


def user_content(prompt: str, image_path: Path) -> list[dict[str, Any]]:
    before, marker, after = prompt.partition("<image>")
    content: list[dict[str, Any]] = []
    if before:
        content.append({"type": "text", "text": before})
    content.append({"type": "image", "image": str(image_path)})
    if marker and after:
        content.append({"type": "text", "text": after})
    elif not marker and prompt:
        content.append({"type": "text", "text": prompt})
    return content


def prepare_supervised_inputs(
    processor: Any, record: dict[str, Any], image_dir: Path
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    from qwen_vl_utils import process_vision_info

    conversations = record.get("conversations") or []
    if len(conversations) < 2:
        raise ValueError("supervised AC record needs user and assistant turns")
    prompt = str(conversations[0].get("value", ""))
    target = str(conversations[1].get("value", ""))
    image_path = image_dir / Path(str(record["image"])).name
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    prompt_messages = [{"role": "user", "content": user_content(prompt, image_path)}]
    full_messages = prompt_messages + [
        {"role": "assistant", "content": [{"type": "text", "text": target}]}
    ]
    prompt_text = processor.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    images, videos = process_vision_info(prompt_messages, image_patch_size=16)
    prompt_inputs = processor(
        text=[prompt_text],
        images=images or None,
        videos=videos or None,
        padding=False,
        return_tensors="pt",
    )
    inputs = dict(
        processor(
            text=[full_text],
            images=images or None,
            videos=videos or None,
            padding=True,
            return_tensors="pt",
        )
    )
    labels = inputs["input_ids"].clone()
    labels[:, : int(prompt_inputs["input_ids"].shape[-1])] = -100
    return inputs, labels


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    torch.manual_seed(args.seed)
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("this sanity is defined for one CUDA device")

    record = load_jsonl_row(args.train_jsonl, args.sample_index)
    retrieval = load_manifest_row(args.retrieval_manifest, record.get("id"))
    indices = [int(item["trajectory_index"]) for item in retrieval["retrieval"][: args.top_k]]
    if len(indices) != args.top_k:
        raise ValueError(f"expected {args.top_k} retrieved trajectories")
    trajectories = json.loads(args.trajectory_prefix.with_suffix(".trajectories.json").read_text())
    selected = []
    for index in indices:
        trajectory = dict(trajectories[index])
        trajectory["steps"] = trajectory.get("steps", [])[: args.max_trajectory_steps]
        if not trajectory["steps"]:
            raise ValueError(f"trajectory {index} has no encodable steps")
        selected.append(trajectory)

    started = time.time()
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(args.device)
    backbone.eval().requires_grad_(False)
    qformer = QFormer().to(device=args.device, dtype=torch.bfloat16)
    encoder = EpisodicTrajectoryEncoder(backbone, qformer, freeze_backbone=True)
    optimizer = torch.optim.AdamW(
        qformer.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    policy_inputs, labels = prepare_supervised_inputs(processor, record, args.train_image_dir)
    policy_inputs = {key: value.to(args.device) for key, value in policy_inputs.items()}
    labels = labels.to(args.device)
    optimizer.zero_grad(set_to_none=True)
    memory = encoder.encode_retrieved(processor, selected, image_dir=None)
    logits = forward_with_memory(backbone, policy_inputs, memory)
    loss = prefix_aligned_cross_entropy(logits, labels, prefix_length=memory.shape[1])
    loss.backward()

    squared_norm = 0.0
    gradient_tensors = 0
    gradients_finite = True
    for parameter in qformer.parameters():
        if parameter.grad is None:
            continue
        gradient_tensors += 1
        gradients_finite &= bool(torch.isfinite(parameter.grad).all().item())
        squared_norm += float(parameter.grad.float().square().sum().item())
    gradient_norm = math.sqrt(squared_norm)
    before = qformer.latents.detach().float().clone()
    optimizer.step()
    latent_update_norm = float((qformer.latents.detach().float() - before).norm().item())
    backbone_gradient_tensors = sum(
        parameter.grad is not None for parameter in backbone.parameters()
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(qformer.state_dict(), args.output_dir / "qformer.pt")
    result = {
        "schema_version": "cuma-episodic-train-sanity-v1",
        "seed": args.seed,
        "sample_id": record.get("id"),
        "retrieved_trajectory_indices": indices,
        "retrieved_scores": [item["score"] for item in retrieval["retrieval"][: args.top_k]],
        "memory_shape": list(memory.shape),
        "policy_sequence_length": int(labels.shape[1]),
        "supervised_tokens": int((labels != -100).sum().item()),
        "loss": float(loss.detach().item()),
        "qformer_gradient_tensors": gradient_tensors,
        "qformer_gradient_norm": gradient_norm,
        "qformer_gradients_finite": gradients_finite,
        "latent_update_norm": latent_update_norm,
        "backbone_gradient_tensors": backbone_gradient_tensors,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "checkpoint": str((args.output_dir / "qformer.pt").resolve()),
    }
    result["passed"] = bool(
        math.isfinite(result["loss"])
        and gradient_tensors > 0
        and gradients_finite
        and gradient_norm > 0
        and latent_update_norm > 0
        and backbone_gradient_tensors == 0
        and result["memory_shape"][1] == args.top_k * 8
        and result["supervised_tokens"] > 0
    )
    (args.output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
