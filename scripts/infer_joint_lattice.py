#!/usr/bin/env python3
"""Generate the nine calibrated J gain interventions on selected AC states."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cuma.ac_eval import extract_action_json
from cuma.composition import compose_memory_blocks
from cuma.episodic.encoder import EpisodicTrajectoryEncoder
from cuma.episodic.injection import (
    greedy_generate_from_prepared_with_memory,
    greedy_generate_from_prepared_with_memory_cached,
    prepare_qwen3vl_policy_input,
    repeat_prepared_policy_input,
)
from cuma.episodic.qformer import QFormer
from infer_episodic_pilot import prepare_generation_inputs, read_jsonl


GAIN_VALUES = (0.25, 0.5, 1.0)
GAIN_LATTICE = tuple((procedural, episodic) for procedural in GAIN_VALUES for episodic in GAIN_VALUES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--eval-image-dir", type=Path, required=True)
    parser.add_argument("--retrieval-manifest", type=Path, required=True)
    parser.add_argument("--conflict-manifest", type=Path, required=True)
    parser.add_argument("--procedural-predictions", type=Path, required=True)
    parser.add_argument("--procedural-checkpoint", type=Path, required=True)
    parser.add_argument("--qformer-checkpoint", type=Path, required=True)
    parser.add_argument("--type-embeddings", type=Path, required=True)
    parser.add_argument("--environment-manifest", type=Path, required=True)
    parser.add_argument(
        "--trajectory-prefix",
        type=Path,
        default=Path("artifacts/indices/ac_train_clip_v5"),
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument(
        "--gain-pairs",
        type=Path,
        help=(
            "optional JSON list (or object with gain_pairs) of explicit [P,E] "
            "doses; defaults to the registered 3x3 positive lattice"
        ),
    )
    parser.add_argument(
        "--batch-gain-lattice",
        action="store_true",
        help="decode all nine gain interventions in one policy batch",
    )
    parser.add_argument(
        "--use-kv-cache",
        action="store_true",
        help="use the separately versioned incremental greedy executor",
    )
    return parser.parse_args()


def load_gain_lattice(path: Path | None) -> tuple[tuple[float, float], ...]:
    """Load an explicit probe lattice without changing the default intervention."""

    if path is None:
        return GAIN_LATTICE
    payload = json.loads(path.read_text())
    values = payload.get("gain_pairs") if isinstance(payload, dict) else payload
    if not isinstance(values, list) or not values:
        raise ValueError("gain-pairs must contain a non-empty JSON list")
    pairs = []
    for value in values:
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError("every gain pair must be a two-element JSON list")
        pair = (float(value[0]), float(value[1]))
        if not all(0.0 <= item <= 1.0 for item in pair):
            raise ValueError("gain pairs must lie in [0,1]^2")
        pairs.append(pair)
    if len(set(pairs)) != len(pairs):
        raise ValueError("gain pairs must be unique")
    return tuple(pairs)


def load_procedural_checkpoint(model, processor, checkpoint: Path) -> tuple[list[str], dict[str, int]]:
    checkpoint_file = checkpoint if checkpoint.is_file() else checkpoint / "tokmem_embeddings.pt"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(checkpoint_file)
    payload = torch.load(checkpoint_file, map_location="cpu")
    tokens = [str(token) for token in payload["tokens"]]
    tokenizer = getattr(processor, "tokenizer", processor)
    tokenizer.add_special_tokens({"additional_special_tokens": tokens})
    model.resize_token_embeddings(len(tokenizer))
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    ids = torch.tensor(token_ids, dtype=torch.long)
    with torch.no_grad():
        input_weight = model.get_input_embeddings().weight
        input_weight.index_copy_(
            0,
            ids.to(input_weight.device),
            payload["input_embeddings"].to(input_weight.device, input_weight.dtype),
        )
        output_weight = model.get_output_embeddings().weight
        if "output_embeddings" in payload:
            output_weight.index_copy_(
                0,
                ids.to(output_weight.device),
                payload["output_embeddings"].to(output_weight.device, output_weight.dtype),
            )
    return tokens, dict(zip(tokens, token_ids))


def output_path(args: argparse.Namespace, gains: tuple[float, float]) -> Path:
    return args.output_dir / (
        f"{args.output_prefix}_g{gains[0]:g}_{gains[1]:g}_shard{args.shard_id}.jsonl"
    )


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    gain_lattice = load_gain_lattice(args.gain_pairs)
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("require num_shards >= 1 and 0 <= shard_id < num_shards")
    environment = json.loads(args.environment_manifest.read_text())
    if environment.get("schema_version") != "cuma-frozen-environment-v1":
        raise ValueError("unsupported frozen environment manifest")
    environment_digest = str(environment.get("digest", ""))
    if len(environment_digest) != 64:
        raise ValueError("frozen environment manifest lacks a valid digest")
    eval_rows = read_jsonl(args.eval_jsonl)
    conflicts = json.loads(args.conflict_manifest.read_text())["states"]
    retrieval = {str(row["id"]): row for row in read_jsonl(args.retrieval_manifest)}
    if args.shard_by_retrieval:
        groups: dict[tuple[int, ...], list[dict]] = {}
        for item in conflicts:
            record = eval_rows[int(item["source_index"])]
            values = retrieval[str(record.get("id"))]["retrieval"][: args.top_k]
            key = tuple(int(value["trajectory_index"]) for value in values)
            groups.setdefault(key, []).append(item)
        shard_loads = [0] * args.num_shards
        key_shards: dict[tuple[int, ...], int] = {}
        for key in sorted(groups, key=lambda item: (-len(groups[item]), item)):
            shard = min(range(args.num_shards), key=lambda item: (shard_loads[item], item))
            key_shards[key] = shard
            shard_loads[shard] += len(groups[key])
        selected = [item for key, values in groups.items() if key_shards[key] == args.shard_id for item in values]
        selected.sort(key=lambda item: int(item["source_index"]))
    else:
        shard_loads = None
        selected = [
            item for order, item in enumerate(conflicts) if order % args.num_shards == args.shard_id
        ]
    trajectories = json.loads(args.trajectory_prefix.with_suffix(".trajectories.json").read_text())
    procedural_rows = {
        int(row["metadata"]["source_index"]): row
        for row in read_jsonl(args.procedural_predictions)
    }

    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    backbone = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    _, token_ids = load_procedural_checkpoint(backbone, processor, args.procedural_checkpoint)
    backbone.eval().requires_grad_(False)
    qformer = QFormer().to(device=args.device, dtype=torch.bfloat16)
    qformer.load_state_dict(torch.load(args.qformer_checkpoint, map_location="cpu"))
    qformer.eval()
    encoder = EpisodicTrajectoryEncoder(backbone, qformer, freeze_backbone=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    types = torch.load(args.type_embeddings, map_location="cpu")
    hidden = backbone.config.text_config.hidden_size
    if int(types["hidden_size"]) != hidden:
        raise ValueError("type-embedding hidden size does not match policy")
    procedural_type = types["procedural"].to(args.device, torch.bfloat16).view(1, 1, -1)
    episodic_type = types["episodic"].to(args.device, torch.bfloat16).view(1, 1, -1)
    source_scales = torch.tensor(
        [[types["procedural_reference_rms"], types["episodic_reference_rms"]]],
        device=args.device,
        dtype=torch.bfloat16,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {gains: output_path(args, gains) for gains in gain_lattice}
    for path in paths.values():
        path.write_text("")
    memory_cache: dict[tuple[int, ...], torch.Tensor] = {}
    parse_counts = {gains: 0 for gains in gain_lattice}
    generate = (
        greedy_generate_from_prepared_with_memory_cached
        if args.use_kv_cache
        else greedy_generate_from_prepared_with_memory
    )
    started = time.time()
    for item in selected:
        source_index = int(item["source_index"])
        record = eval_rows[source_index]
        retrieval_items = retrieval[str(record.get("id"))]["retrieval"][: args.top_k]
        retrieval_key = tuple(int(value["trajectory_index"]) for value in retrieval_items)
        episodic_memory = memory_cache.get(retrieval_key)
        if episodic_memory is None:
            chosen = []
            for value in retrieval_items:
                trajectory = dict(trajectories[int(value["trajectory_index"])])
                trajectory["steps"] = trajectory.get("steps", [])[: args.max_trajectory_steps]
                chosen.append(trajectory)
            episodic_memory = encoder.encode_retrieved(processor, chosen, image_dir=None)
            memory_cache[retrieval_key] = episodic_memory

        procedural_tokens = procedural_rows[source_index].get("tokmem_tokens") or []
        if not procedural_tokens or any(token not in token_ids for token in procedural_tokens):
            raise ValueError(f"state {source_index} lacks a valid frozen procedural token block")
        ids = torch.tensor(
            [[token_ids[token] for token in procedural_tokens]], device=args.device
        )
        procedural_memory = backbone.get_input_embeddings()(ids)
        inputs = prepare_generation_inputs(processor, record, args.eval_image_dir)
        inputs = {key: value.to(args.device) for key, value in inputs.items()}
        prepared = prepare_qwen3vl_policy_input(backbone, inputs)

        if args.batch_gain_lattice:
            gain_tensor = torch.tensor(gain_lattice, device=args.device, dtype=torch.bfloat16)
            joint_memory = compose_memory_blocks(
                procedural_memory.expand(len(gain_lattice), -1, -1),
                episodic_memory.expand(len(gain_lattice), -1, -1),
                gain_tensor,
                procedural_type_embedding=procedural_type,
                episodic_type_embedding=episodic_type,
                source_scales=source_scales.expand(len(gain_lattice), -1),
            )
            generated = generate(
                backbone,
                repeat_prepared_policy_input(prepared, len(gain_lattice)),
                joint_memory,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
            decoded = processor.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            decoded_by_gain = dict(zip(gain_lattice, decoded))
        else:
            decoded_by_gain = {}
            for gains in gain_lattice:
                gain_tensor = torch.tensor([gains], device=args.device, dtype=torch.bfloat16)
                joint_memory = compose_memory_blocks(
                    procedural_memory,
                    episodic_memory,
                    gain_tensor,
                    procedural_type_embedding=procedural_type,
                    episodic_type_embedding=episodic_type,
                    source_scales=source_scales,
                )
                generated = generate(
                    backbone,
                    prepared,
                    joint_memory,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                )
                decoded_by_gain[gains] = processor.batch_decode(
                    generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]

        for gains, raw in decoded_by_gain.items():
            action = extract_action_json(raw)
            parse_counts[gains] += action is not None
            row = {
                "question_id": record.get("id"),
                "image_id": record.get("image"),
                "prompt": record["conversations"][0]["value"],
                "pred": raw,
                "raw_pred": raw,
                "model_id": "qwen3vl_cuma_J_lattice",
                "metadata": {
                    "source_index": source_index,
                    "source": "J",
                    "gains": list(gains),
                    "procedural_tokens": procedural_tokens,
                    "retrieved_trajectory_indices": list(retrieval_key),
                    "parse_valid": action is not None,
                    "num_shards": args.num_shards,
                    "shard_id": args.shard_id,
                    "intervention_environment": environment_digest,
                },
            }
            with paths[gains].open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            json.dumps(
                {"source_index": source_index, "completed_gain_points": len(gain_lattice)}
            ),
            flush=True,
        )

    report = {
        "schema_version": "cuma-J-lattice-inference-v1",
        "states": len(selected),
        "gain_points": len(gain_lattice),
        "predictions": len(selected) * len(gain_lattice),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "unique_episodic_memories": len(memory_cache),
        "parse_valid": {f"{p:g},{e:g}": parse_counts[(p, e)] for p, e in gain_lattice},
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "intervention_environment": environment_digest,
        "environment_manifest": str(args.environment_manifest.resolve()),
        "batch_gain_lattice": args.batch_gain_lattice,
        "use_kv_cache": args.use_kv_cache,
        "shard_by_retrieval": args.shard_by_retrieval,
        "planned_shard_loads": shard_loads,
        "gain_pairs_manifest": str(args.gain_pairs.resolve()) if args.gain_pairs else None,
        "outputs": {f"{p:g},{e:g}": str(paths[(p, e)].resolve()) for p, e in gain_lattice},
    }
    manifest = args.output_dir / f"{args.output_prefix}_shard{args.shard_id}.manifest.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
