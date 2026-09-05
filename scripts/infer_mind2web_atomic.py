#!/usr/bin/env python3
"""Generate aligned base or procedural drafts on offline Mind2Web states."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from cuma.mind2web_eval import parse_web_action, score_mind2web_prediction
from infer_joint_lattice import load_procedural_checkpoint
from train_episodic_sanity import user_content


ACT_TOKENS = ("<ACT_click>", "<ACT_type>")
ROLE_TOKENS = (
    "<ROLE_select>",
    "<ROLE_confirm>",
    "<ROLE_enter>",
    "<ROLE_navigate>",
    "<ROLE_search>",
    "<ROLE_explore>",
)
TOKEN_RE = re.compile(r"<(?:ACT|ROLE)_[^>]+>")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", choices=["0", "P"], required=True)
    parser.add_argument("--procedural-checkpoint", type=Path)
    parser.add_argument("--indices-manifest", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-pixels", type=int, default=1003520)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def selected_indices(args: argparse.Namespace, total: int) -> list[int]:
    if args.indices_manifest is not None and args.limit is not None:
        raise ValueError("--indices-manifest and --limit are mutually exclusive")
    if args.indices_manifest is not None:
        payload = json.loads(args.indices_manifest.read_text())
        indices = [int(row["source_index"]) for row in payload["states"]]
        if indices != sorted(set(indices)) or not indices:
            raise ValueError("indices manifest must contain sorted unique source indices")
    else:
        stop = total if args.limit is None else min(total, args.limit)
        indices = list(range(stop))
    if indices[-1] >= total:
        raise ValueError("selected index exceeds dataset")
    return [index for order, index in enumerate(indices) if order % args.num_shards == args.shard_id]


def prepare_inputs(
    processor: Any,
    record: dict[str, Any],
    *,
    assistant_prefix: str = "",
) -> dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    image_path = Path(str(record["image"]))
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    prompt = str(record["conversations"][0]["value"])
    messages = [{"role": "user", "content": user_content(prompt, image_path)}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    text += assistant_prefix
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


@torch.no_grad()
def choose_token(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    candidates: tuple[str, ...],
    *,
    assistant_prefix: str = "",
    device: str,
) -> str:
    tokenizer = getattr(processor, "tokenizer", processor)
    inputs = prepare_inputs(processor, record, assistant_prefix=assistant_prefix)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    logits = model(**inputs).logits[0, -1]
    token_ids = tokenizer.convert_tokens_to_ids(list(candidates))
    best = max(range(len(candidates)), key=lambda index: float(logits[token_ids[index]]))
    return candidates[best]


@torch.no_grad()
def generate(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    *,
    prefix: str,
    device: str,
    max_new_tokens: int,
) -> str:
    inputs = prepare_inputs(processor, record, assistant_prefix=prefix)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    tokenizer = getattr(processor, "tokenizer", processor)
    generated = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    prompt_length = int(inputs["input_ids"].shape[-1])
    decoded = processor.batch_decode(
        generated[:, prompt_length:],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return prefix + decoded


def main() -> None:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    args = parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("require num_shards >= 1 and 0 <= shard-id < num-shards")
    if args.source == "P" and args.procedural_checkpoint is None:
        raise ValueError("P inference requires --procedural-checkpoint")
    records = read_jsonl(args.dataset)
    indices = selected_indices(args, len(records))

    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device)
    if args.source == "P":
        load_procedural_checkpoint(model, processor, args.procedural_checkpoint)
    model.eval().requires_grad_(False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[int] = set()
    if args.resume and args.output.is_file():
        completed = {
            int(row["metadata"]["source_index"]) for row in read_jsonl(args.output)
        }
    else:
        args.output.write_text("")
    started = time.time()
    parse_valid = 0
    success = 0
    written = 0
    for source_index in indices:
        if source_index in completed:
            continue
        record = records[source_index]
        prefix = ""
        if args.source == "P":
            act = choose_token(
                model,
                processor,
                record,
                ACT_TOKENS,
                device=args.device,
            )
            role = choose_token(
                model,
                processor,
                record,
                ROLE_TOKENS,
                assistant_prefix=act,
                device=args.device,
            )
            prefix = act + role
        raw = generate(
            model,
            processor,
            record,
            prefix=prefix,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        target = record["mind2web"]
        outcome, details = score_mind2web_prediction(
            raw,
            record,
            image_width=float(target["image_width"]),
            image_height=float(target["image_height"]),
        )
        parse_valid += details["parse_valid"]
        success += outcome[0]
        row = {
            "question_id": record["id"],
            "image_id": record["image"],
            "prompt": record["conversations"][0]["value"],
            "pred": raw,
            "raw_pred": raw,
            "model_id": f"qwen3vl_mind2web_{args.source}",
            "tokmem_tokens": TOKEN_RE.findall(prefix),
            "metadata": {
                "source_index": source_index,
                "source": args.source,
                "episode_id": target["annotation_id"],
                "parse_valid": details["parse_valid"],
                "step_success": bool(outcome[0]),
                "element_correct": details["element_correct"],
                "operation_f1": details["operation_f1"],
            },
        }
        with args.output.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
        print(
            json.dumps(
                {
                    "source_index": source_index,
                    "source": args.source,
                    "parse_valid": details["parse_valid"],
                    "step_success": bool(outcome[0]),
                }
            ),
            flush=True,
        )

    report = {
        "schema_version": "vera-mind2web-atomic-inference-v1",
        "source": args.source,
        "selected_states": len(indices),
        "previously_completed": len(completed & set(indices)),
        "written": written,
        "parse_valid_new": parse_valid,
        "step_success_new": success,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "max_pixels": args.max_pixels,
        "elapsed_seconds": time.time() - started,
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
