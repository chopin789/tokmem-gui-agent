#!/usr/bin/env python3
"""Run Qwen3-VL AC inference and write JSONL compatible with ac_eval.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from tqdm import tqdm

from scripts.data_utils import (
    AC_HIGH_JSONL,
    AC_LOW_JSONL,
    BACKBONE_PATH,
    EXPERIMENTS_DIR,
    build_generation_messages,
    build_generation_inputs,
    extract_mem_role,
    extract_mem_tokens,
    extract_mem_token,
    load_ac_samples,
    normalize_pred_for_ac_eval,
    write_jsonl,
)
from scripts.auto_label import consecutive_scroll_lengths, next_context, route_label_for_record
from scripts.model_utils import (
    load_base_model,
    load_lora_checkpoint,
    load_processor,
    load_tokmem_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "lora", "tokmem", "flat12", "bank12"], required=True)
    parser.add_argument("--eval_split", "--split", dest="eval_split", choices=["ac_high", "ac_low"], required=True)
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--output_file", type=Path, default=None)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--device_map", type=str, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--routing", choices=["none", "oracle"], default="none")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    fallback = PROJECT_ROOT.parent / "model" / "Qwen3-VL-4B-Instruct"
    if not args.model_path.exists() and fallback.exists():
        args.model_path = fallback
    if args.checkpoint_dir is None and args.mode != "base":
        args.checkpoint_dir = EXPERIMENTS_DIR / args.mode / "checkpoint"
    if args.output_file is None:
        args.output_file = EXPERIMENTS_DIR / args.mode / "predictions" / f"{args.eval_split}_predictions.jsonl"
    if args.debug:
        args.limit = 5 if args.limit is None else min(args.limit, 5)
        args.output_file = args.output_file.with_name(args.output_file.stem + "_debug" + args.output_file.suffix)
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards")
    return args


def eval_jsonl_for_split(split: str) -> Path:
    return AC_HIGH_JSONL if split == "ac_high" else AC_LOW_JSONL


def tensor_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def move_inputs(inputs: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


def load_runtime(args: argparse.Namespace) -> tuple[Any, torch.nn.Module]:
    processor_path = args.model_path
    if args.mode != "base" and args.checkpoint_dir is not None and (args.checkpoint_dir / "processor").exists():
        processor_path = args.checkpoint_dir / "processor"
    processor = load_processor(processor_path, max_pixels=args.max_pixels)
    tokenizer = getattr(processor, "tokenizer", processor)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"

    model = load_base_model(args.model_path, dtype=torch.bfloat16, device_map=args.device_map)
    if args.mode == "lora":
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required for LoRA inference")
        load_lora_checkpoint(model, args.checkpoint_dir)
    elif args.mode in {"tokmem", "flat12", "bank12"}:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required for TokMem inference")
        load_tokmem_checkpoint(model, processor, args.checkpoint_dir)

    if args.device_map is None:
        device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model.to(device)
    model.eval()
    return processor, model


@torch.no_grad()
def generate_one(args: argparse.Namespace, processor: Any, model: torch.nn.Module, sample: Any) -> str:
    inputs = build_generation_inputs(processor, sample)
    inputs = move_inputs(inputs, tensor_device(model))
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id
    if args.temperature and args.temperature > 0:
        generation_kwargs["temperature"] = args.temperature

    generated_ids = model.generate(**inputs, **generation_kwargs)
    prompt_len = int(inputs["input_ids"].shape[-1])
    generated_ids = generated_ids[:, prompt_len:]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]


def build_batch_inputs(processor: Any, samples: list[Any]) -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    texts = []
    all_images = []
    all_videos = []
    for sample in samples:
        messages = build_generation_messages(sample.prompt, sample.image_path)
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        image_inputs, video_inputs = process_vision_info(messages)
        all_images.extend(image_inputs or [])
        all_videos.extend(video_inputs or [])
    return processor(
        text=texts,
        images=all_images or None,
        videos=all_videos or None,
        padding=True,
        return_tensors="pt",
    )


def token_prefix_for_label(mode: str, label: Any) -> str:
    if label is None or mode not in {"tokmem", "flat12", "bank12"}:
        return ""
    if mode == "tokmem":
        return f"<MEM_{label.family}>"
    if mode == "flat12":
        return label.flat_token
    return "".join(label.bank_tokens)


def build_oracle_labels(samples: list[Any]) -> list[Any]:
    records = [sample.raw for sample in samples]
    scroll_lengths = consecutive_scroll_lengths(records)
    labels = []
    for index, record in enumerate(records):
        action_type, same_instruction = next_context(records, index)
        labels.append(
            route_label_for_record(
                record,
                next_action_type=action_type,
                next_same_instruction=same_instruction,
                consecutive_scroll_count=scroll_lengths.get(index, 1),
            )
        )
    return labels


def build_batch_inputs_with_prefixes(processor: Any, samples: list[Any], prefixes: list[str]) -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    texts = []
    all_images = []
    all_videos = []
    for sample, prefix in zip(samples, prefixes):
        messages = build_generation_messages(sample.prompt, sample.image_path)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        texts.append(text + (prefix or ""))
        image_inputs, video_inputs = process_vision_info(messages)
        all_images.extend(image_inputs or [])
        all_videos.extend(video_inputs or [])
    return processor(
        text=texts,
        images=all_images or None,
        videos=all_videos or None,
        padding=True,
        return_tensors="pt",
    )


@torch.no_grad()
def generate_batch(args: argparse.Namespace, processor: Any, model: torch.nn.Module, samples: list[Any]) -> list[str]:
    if len(samples) == 1:
        return [generate_one(args, processor, model, samples[0])]

    inputs = build_batch_inputs(processor, samples)
    inputs = move_inputs(inputs, tensor_device(model))
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id
    if args.temperature and args.temperature > 0:
        generation_kwargs["temperature"] = args.temperature

    generated_ids = model.generate(**inputs, **generation_kwargs)
    prompt_width = int(inputs["input_ids"].shape[-1])
    generated_ids = generated_ids[:, prompt_width:]
    return processor.batch_decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


@torch.no_grad()
def generate_batch_with_prefixes(
    args: argparse.Namespace,
    processor: Any,
    model: torch.nn.Module,
    samples: list[Any],
    prefixes: list[str],
) -> list[str]:
    inputs = build_batch_inputs_with_prefixes(processor, samples, prefixes)
    inputs = move_inputs(inputs, tensor_device(model))
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    tokenizer = getattr(processor, "tokenizer", processor)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id
    if args.temperature and args.temperature > 0:
        generation_kwargs["temperature"] = args.temperature

    generated_ids = model.generate(**inputs, **generation_kwargs)
    prompt_width = int(inputs["input_ids"].shape[-1])
    generated_ids = generated_ids[:, prompt_width:]
    decoded = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return [(prefix or "") + text for prefix, text in zip(prefixes, decoded)]


def build_prediction_record(
    args: argparse.Namespace,
    sample: Any,
    raw_text: str,
    source_index: int | None = None,
) -> Dict[str, Any]:
    pred_text, action = normalize_pred_for_ac_eval(raw_text)
    return {
        "question_id": sample.item_id,
        "image_id": sample.image,
        "prompt": sample.prompt,
        "pred": pred_text,
        "raw_pred": raw_text,
        "tokmem_pred": extract_mem_token(raw_text),
        "tokmem_tokens": extract_mem_tokens(raw_text),
        "tokmem_role": extract_mem_role(raw_text),
        "model_id": f"qwen3vl_{args.mode}",
        "metadata": {
            "eval_split": args.eval_split,
            "action_type": action.get("action_type") if action else None,
            "source_index": source_index,
            "num_shards": args.num_shards,
            "shard_id": args.shard_id,
        },
        "task_name": "task2action",
        "string_format": "CSV_String",
        "position_format": "related",
    }


def main() -> None:
    args = configure_args(parse_args())
    samples = load_ac_samples(
        eval_jsonl_for_split(args.eval_split),
        image_root="eval",
        limit=args.limit,
        require_images=True,
    )
    indexed_samples = [(index, sample) for index, sample in enumerate(samples)]
    oracle_labels = build_oracle_labels(samples) if args.routing == "oracle" else []
    if args.num_shards > 1:
        indexed_samples = [
            item for item in indexed_samples if item[0] % args.num_shards == args.shard_id
        ]
    processor, model = load_runtime(args)
    records = []
    progress = tqdm(total=len(indexed_samples), desc=f"{args.mode}:{args.eval_split}:shard{args.shard_id}")
    for start in range(0, len(indexed_samples), args.batch_size):
        batch = indexed_samples[start : start + args.batch_size]
        batch_indices = [item[0] for item in batch]
        batch_samples = [item[1] for item in batch]
        if args.routing == "oracle":
            prefixes = [token_prefix_for_label(args.mode, oracle_labels[index]) for index in batch_indices]
            raw_texts = generate_batch_with_prefixes(args, processor, model, batch_samples, prefixes)
        else:
            raw_texts = generate_batch(args, processor, model, batch_samples)
        for source_index, sample, raw_text in zip(batch_indices, batch_samples, raw_texts):
            records.append(build_prediction_record(args, sample, raw_text, source_index=source_index))
        progress.update(len(batch))
    progress.close()
    write_jsonl(args.output_file, records)
    print(json.dumps({"output_file": str(args.output_file), "num_predictions": len(records)}, indent=2))


if __name__ == "__main__":
    main()
