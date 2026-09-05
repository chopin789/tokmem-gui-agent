#!/usr/bin/env python3
"""Generate aligned E-source predictions from a frozen pilot checkpoint."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cuma.ac_eval import extract_action_json
from cuma.episodic.encoder import EpisodicTrajectoryEncoder
from cuma.episodic.injection import (
    greedy_generate_from_prepared_with_memory_cached,
    greedy_generate_with_memory,
    prepare_qwen3vl_policy_input,
)
from cuma.episodic.qformer import QFormer
from train_episodic_sanity import user_content


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--eval-image-dir", type=Path, required=True)
    parser.add_argument("--retrieval-manifest", type=Path, required=True)
    parser.add_argument("--qformer-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--trajectory-prefix",
        type=Path,
        default=Path("artifacts/indices/ac_train_clip_v5"),
    )
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument(
        "--indices-manifest",
        type=Path,
        help="optional JSON manifest whose states carry global source_index values",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument(
        "--shard-by-retrieval",
        action="store_true",
        help="keep identical retrieval tuples on one greedily balanced shard",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-trajectory-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--use-kv-cache",
        action="store_true",
        help="use the separately versioned cached executor for autoregressive decoding",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) == limit:
                break
    return rows


def prepare_generation_inputs(processor, record: dict, image_dir: Path) -> dict:
    from qwen_vl_utils import process_vision_info

    prompt = str(record["conversations"][0]["value"])
    recorded_path = Path(str(record["image"]))
    image_path = recorded_path if recorded_path.is_file() else image_dir / recorded_path.name
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    messages = [{"role": "user", "content": user_content(prompt, image_path)}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    images, videos = process_vision_info(messages, image_patch_size=16)
    return dict(
        processor(
            text=[text],
            images=images or None,
            videos=videos or None,
            padding=True,
            return_tensors="pt",
        )
    )


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("require num_shards >= 1 and 0 <= shard_id < num_shards")
    manifest = {str(row["id"]): row for row in read_jsonl(args.retrieval_manifest)}
    all_records = read_jsonl(args.eval_jsonl, None if args.indices_manifest else args.limit)
    if args.indices_manifest is not None:
        payload = json.loads(args.indices_manifest.read_text())
        selected_indices = [int(row["source_index"]) for row in payload["states"]]
        if not selected_indices or selected_indices != sorted(set(selected_indices)):
            raise ValueError("indices manifest must contain sorted unique source_index values")
        if selected_indices[-1] >= len(all_records):
            raise ValueError("indices manifest exceeds evaluation dataset")
        base_records = [(index, all_records[index]) for index in selected_indices]
    else:
        base_records = list(enumerate(all_records))
    if args.shard_by_retrieval:
        groups: dict[tuple[int, ...], list[tuple[int, dict]]] = {}
        for index, record in base_records:
            retrieval = manifest[str(record.get("id"))]["retrieval"][: args.top_k]
            key = tuple(int(item["trajectory_index"]) for item in retrieval)
            groups.setdefault(key, []).append((index, record))
        shard_loads = [0] * args.num_shards
        key_shards: dict[tuple[int, ...], int] = {}
        for key in sorted(groups, key=lambda item: (-len(groups[item]), item)):
            shard = min(range(args.num_shards), key=lambda item: (shard_loads[item], item))
            key_shards[key] = shard
            shard_loads[shard] += len(groups[key])
        records = [pair for key, pairs in groups.items() if key_shards[key] == args.shard_id for pair in pairs]
        records.sort(key=lambda item: item[0])
    else:
        shard_loads = None
        records = [
            pair for order, pair in enumerate(base_records) if order % args.num_shards == args.shard_id
        ]
    trajectories = json.loads(args.trajectory_prefix.with_suffix(".trajectories.json").read_text())
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    backbone.eval().requires_grad_(False)
    qformer = QFormer().to(device=args.device, dtype=torch.bfloat16)
    qformer.load_state_dict(torch.load(args.qformer_checkpoint, map_location="cpu"))
    qformer.eval()
    encoder = EpisodicTrajectoryEncoder(backbone, qformer, freeze_backbone=True)
    tokenizer = getattr(processor, "tokenizer", processor)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")
    outputs = []
    memory_cache: dict[tuple[int, ...], torch.Tensor] = {}
    started = time.time()
    for source_index, record in records:
        retrieval = manifest[str(record.get("id"))]["retrieval"][: args.top_k]
        retrieval_key = tuple(int(item["trajectory_index"]) for item in retrieval)
        memory = memory_cache.get(retrieval_key)
        if memory is None:
            selected = []
            for item in retrieval:
                trajectory = dict(trajectories[int(item["trajectory_index"])])
                trajectory["steps"] = trajectory.get("steps", [])[
                    : args.max_trajectory_steps
                ]
                selected.append(trajectory)
            memory = encoder.encode_retrieved(processor, selected, image_dir=None)
            memory_cache[retrieval_key] = memory
        inputs = prepare_generation_inputs(processor, record, args.eval_image_dir)
        inputs = {key: value.to(args.device) for key, value in inputs.items()}
        if args.use_kv_cache:
            prepared = prepare_qwen3vl_policy_input(backbone, inputs)
            generated_ids = greedy_generate_from_prepared_with_memory_cached(
                backbone,
                prepared,
                memory,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
        else:
            generated_ids = greedy_generate_with_memory(
                backbone,
                inputs,
                memory,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
        raw = processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        action = extract_action_json(raw)
        row = {
            "question_id": record.get("id"),
            "image_id": record.get("image"),
            "prompt": record["conversations"][0]["value"],
            "pred": raw,
            "raw_pred": raw,
            "model_id": "qwen3vl_cuma_E_pilot",
            "metadata": {
                "source_index": source_index,
                "source": "E",
                "retrieved_trajectory_indices": [
                    int(item["trajectory_index"]) for item in retrieval
                ],
                "retrieved_scores": [float(item["score"]) for item in retrieval],
                "parse_valid": action is not None,
            },
        }
        outputs.append(row)
        with args.output.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    report = {
        "schema_version": "cuma-E-inference-pilot-v1",
        "predictions": len(outputs),
        "global_limit": args.limit,
        "indices_manifest": (
            str(args.indices_manifest.resolve()) if args.indices_manifest is not None else None
        ),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "unique_memories": len(memory_cache),
        "parse_valid": sum(row["metadata"]["parse_valid"] for row in outputs),
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "use_kv_cache": args.use_kv_cache,
        "shard_by_retrieval": args.shard_by_retrieval,
        "planned_shard_loads": shard_loads,
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
