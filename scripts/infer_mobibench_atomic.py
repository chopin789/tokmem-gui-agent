#!/usr/bin/env python3
"""Generate aligned 0 or P drafts on teacher-forced MobiBench states."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = PROJECT_ROOT / "legacy" / "procedural"
ODYSSEY_EVAL = PROJECT_ROOT / "external" / "GUI-Odyssey" / "src" / "eval_mm"
sys.path.insert(0, str(ODYSSEY_EVAL))
sys.path.insert(0, str(LEGACY_ROOT))

from scripts.odyssey_inference import (  # noqa: E402
    generate_one,
    load_runtime,
    logit_route_prefix,
)


TOKEN_PATTERN = re.compile(r"<(?:ACT|ROLE)_[^>]+>")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", choices=("0", "P"), required=True)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/gemini/space/private/xb/model/Qwen3-VL-4B-Instruct"),
    )
    parser.add_argument(
        "--procedural-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "legacy/procedural/experiments/bank12/checkpoint",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--max-pixels", type=int, default=200704)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("invalid shard specification")

    mode = "base" if args.source == "0" else "bank12"
    runtime_args = argparse.Namespace(
        mode=mode,
        model_path=args.model_path,
        checkpoint_dir=(None if mode == "base" else args.procedural_checkpoint),
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        device_map=None,
    )
    records = read_jsonl(args.dataset)
    selected = [
        (index, record)
        for index, record in enumerate(records)
        if index % args.num_shards == args.shard_id
    ]
    processor, model = load_runtime(runtime_args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("", encoding="utf-8")
    started = time.time()
    parse_tokens = 0
    for order, (source_index, record) in enumerate(selected, start=1):
        image_path = Path(str(record["image"]))
        prompt = str(record["conversations"][0]["value"])
        prefix = (
            ""
            if args.source == "0"
            else logit_route_prefix(
                runtime_args, processor, model, prompt, image_path
            )
        )
        raw = generate_one(
            runtime_args,
            processor,
            model,
            prompt,
            image_path,
            assistant_prefix=prefix,
        )
        tokens = TOKEN_PATTERN.findall(prefix)
        parse_tokens += bool(tokens) if args.source == "P" else 0
        row = {
            "question_id": record["id"],
            "image_id": record["image"],
            "prompt": prompt,
            "pred": raw,
            "raw_pred": raw,
            "route_prefix": prefix,
            "tokmem_tokens": tokens,
            "model_id": f"qwen3vl_mobibench_{args.source}",
            "metadata": {
                "source_index": source_index,
                "source": args.source,
                "num_shards": args.num_shards,
                "shard_id": args.shard_id,
            },
        }
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if order % 20 == 0 or order == len(selected):
            print(
                json.dumps(
                    {"source": args.source, "completed": order, "total": len(selected)}
                ),
                flush=True,
            )
    report = {
        "schema_version": "vera-mobibench-atomic-inference-v1",
        "source": args.source,
        "states": len(selected),
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "routed_states": parse_tokens,
        "elapsed_seconds": time.time() - started,
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
