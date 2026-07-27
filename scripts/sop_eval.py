#!/usr/bin/env python3
"""Sequential offline-policy (SOP) evaluation for AC-HL and GUI-Odyssey."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ODYSSEY_EVAL = PROJECT_ROOT / "GUI-Odyssey" / "src" / "eval_mm"
if str(ODYSSEY_EVAL) not in sys.path:
    sys.path.insert(0, str(ODYSSEY_EVAL))

from GUIOdyssey_action_matching import action_matching

from scripts.data_utils import (
    AC_GT_JSONL,
    AC_HIGH_JSONL,
    BACKBONE_PATH,
    EVAL_IMAGE_DIR,
    EXPERIMENTS_DIR,
    build_generation_messages,
    extract_action_json,
    extract_mem_role,
    extract_mem_token,
    extract_mem_tokens,
    normalize_pred_for_ac_eval,
    read_jsonl,
    resolve_eval_image,
    strip_mem_token,
    write_jsonl,
)
from scripts.eval import full_matches, parse_gt_action, type_matches
from scripts.model_utils import (
    load_base_model,
    load_lora_checkpoint,
    load_processor,
    load_tokmem_checkpoint,
)
from scripts.odyssey_inference import (
    ODYSSEY_ROOT,
    annotation_file,
    build_messages as odyssey_build_messages,
    build_prompt as odyssey_build_prompt,
    convert_ac_to_odyssey,
    decode_gold_action,
    evaluate_records as evaluate_odyssey_records,
    logit_route_prefix,
    screenshot_file,
    simple_decode,
)


AC_EPISODE_RE = re.compile(r"episode_(\d+)_screenshot_(\d+)")
AC_HISTORY_RE = re.compile(r"Action history:\s*(.*?)\n\nAccessibility tree:", re.S)
ACTION_PREFIX_RE = re.compile(r"\baction:\s*", re.I)
LOW_THOUGHT_RE = re.compile(r"^\s*(?:low-level thought|thoughts?|thought)\s*:\s*", re.I)
MODEL_MODE_BY_CLI = {"7token": "tokmem", "tokmem": "tokmem", "bank12": "bank12", "lora": "lora", "base": "base"}
TABLE_MODES = ["base", "7token", "bank12", "lora"]
FALLBACK_BACKBONE_PATH = PROJECT_ROOT.parent / "model" / "Qwen3-VL-4B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["ac", "odyssey"], default=None)
    parser.add_argument("--mode", choices=["base", "7token", "tokmem", "bank12", "lora"], default=None)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--limit_episodes", type=int, default=None)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--repeat_complete_threshold", type=int, default=3)
    parser.add_argument("--odyssey_root", type=Path, default=ODYSSEY_ROOT)
    parser.add_argument("--odyssey_level", choices=["high", "low"], default="high")
    parser.add_argument("--coord_width", type=float, default=1080.0)
    parser.add_argument("--coord_height", type=float, default=2400.0)
    parser.add_argument("--coord_mode", choices=["auto", "fixed", "none"], default="auto")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--print_steps", action="store_true")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate finished SOP runs and draw the decay plot.")
    return parser.parse_args()


def runtime_mode(mode: str) -> str:
    return MODEL_MODE_BY_CLI[mode]


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.aggregate:
        return args
    if args.benchmark is None or args.mode is None:
        raise ValueError("--benchmark and --mode are required unless --aggregate is used")
    if not args.model_path.exists() and FALLBACK_BACKBONE_PATH.exists():
        args.model_path = FALLBACK_BACKBONE_PATH
    run_mode = runtime_mode(args.mode)
    if args.checkpoint_dir is None and run_mode != "base":
        args.checkpoint_dir = EXPERIMENTS_DIR / run_mode / "checkpoint"
    if args.output_dir is None:
        args.output_dir = EXPERIMENTS_DIR / "sop" / args.benchmark / args.mode
    if args.max_new_tokens is None:
        args.max_new_tokens = 256 if args.benchmark == "ac" else 192
    return args


def tensor_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def move_inputs(inputs: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


def load_runtime(args: argparse.Namespace) -> Tuple[Any, torch.nn.Module]:
    run_mode = runtime_mode(args.mode)
    processor_path = args.model_path
    if run_mode != "base" and args.checkpoint_dir is not None and (args.checkpoint_dir / "processor").exists():
        processor_path = args.checkpoint_dir / "processor"
    processor = load_processor(processor_path, max_pixels=args.max_pixels)
    tokenizer = getattr(processor, "tokenizer", processor)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"

    model = load_base_model(args.model_path, dtype=torch.bfloat16, device_map=None)
    if run_mode == "lora":
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required for LoRA")
        load_lora_checkpoint(model, args.checkpoint_dir)
    elif run_mode in {"tokmem", "bank12"}:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required for token-memory modes")
        load_tokmem_checkpoint(model, processor, args.checkpoint_dir)

    if args.gpu is not None and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return processor, model


def build_inputs_from_messages(
    processor: Any,
    messages: List[Dict[str, Any]],
    assistant_prefix: str = "",
) -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if assistant_prefix:
        text += assistant_prefix
    image_inputs, video_inputs = process_vision_info(messages)
    return processor(
        text=[text],
        images=image_inputs or None,
        videos=video_inputs or None,
        padding=True,
        return_tensors="pt",
    )


@torch.no_grad()
def generate_from_messages(
    args: argparse.Namespace,
    processor: Any,
    model: torch.nn.Module,
    messages: List[Dict[str, Any]],
    assistant_prefix: str = "",
) -> str:
    inputs = build_inputs_from_messages(processor, messages, assistant_prefix=assistant_prefix)
    inputs = move_inputs(inputs, tensor_device(model))
    tokenizer = getattr(processor, "tokenizer", processor)
    generation_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
    }
    if getattr(tokenizer, "eos_token_id", None) is not None:
        generation_kwargs["pad_token_id"] = tokenizer.eos_token_id
    generated_ids = model.generate(**inputs, **generation_kwargs)
    prompt_len = int(inputs["input_ids"].shape[-1])
    generated_ids = generated_ids[:, prompt_len:]
    decoded = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return assistant_prefix + decoded


def load_ac_episodes(limit_episodes: Optional[int] = None) -> OrderedDict[str, List[Dict[str, Any]]]:
    route_records = list(read_jsonl(AC_HIGH_JSONL))
    gt_records = list(read_jsonl(AC_GT_JSONL))[: len(route_records)]
    episodes: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
    for index, (route_record, gt_record) in enumerate(zip(route_records, gt_records)):
        image = str(route_record.get("image", ""))
        match = AC_EPISODE_RE.search(image)
        episode_id = match.group(1) if match else f"row_{index}"
        step_index = int(match.group(2)) if match else len(episodes.get(episode_id, []))
        prompt = route_record["conversations"][0]["value"]
        row = {
            "source_index": index,
            "episode_id": episode_id,
            "step": step_index,
            "image": image,
            "image_path": str(resolve_eval_image(image)),
            "original_prompt": prompt,
            "gold_action": parse_gt_action(gt_record),
            "route_target": route_record["conversations"][1]["value"],
            "gt_target": gt_record["conversations"][1]["value"],
        }
        episodes.setdefault(episode_id, []).append(row)
    for rows in episodes.values():
        rows.sort(key=lambda row: row["step"])
        step_length = len(rows)
        for row in rows:
            row["step_length"] = step_length
    if limit_episodes is not None:
        episodes = OrderedDict(list(episodes.items())[:limit_episodes])
    return episodes


def replace_ac_history(prompt: str, history_entries: Sequence[str]) -> str:
    history = "\n".join(history_entries)
    replacement = f"Action history: {history}\n\nAccessibility tree:"
    if not history:
        replacement = "Action history: \n\nAccessibility tree:"
    new_prompt, count = AC_HISTORY_RE.subn(replacement, prompt, count=1)
    if count:
        return new_prompt
    marker = "\n\nAccessibility tree:"
    if marker in prompt:
        before, after = prompt.split(marker, 1)
        before = re.sub(r"Action history:.*$", f"Action history: {history}", before, flags=re.S)
        return before + marker + after
    return prompt


def compact_text(text: str, max_chars: int = 600) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def action_history_entry(step_number: int, raw_text: str, pred_text: str) -> str:
    stripped = strip_mem_token(raw_text or "").strip()
    parts = ACTION_PREFIX_RE.split(stripped, maxsplit=1)
    thought = LOW_THOUGHT_RE.sub("", parts[0]).strip() if parts else ""
    thought = compact_text(thought, max_chars=360)
    action_text = pred_text if pred_text.startswith("action:") else compact_text(stripped, max_chars=360)
    if thought and action_text.startswith("action:"):
        body = f"{thought} {action_text}"
    else:
        body = action_text
    return f"step {step_number}: {body}"


def evaluate_ac_prediction(prompt: str, gold_action: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    pred_text, normalized_action = normalize_pred_for_ac_eval(raw_text)
    pred_action, parse_method = extract_action_json(pred_text)
    if pred_action is None:
        pred_action = normalized_action
    parse_valid = bool(pred_action and pred_action.get("action_type"))
    is_type_match = bool(parse_valid and type_matches(gold_action, pred_action))
    is_full_match = bool(parse_valid and full_matches(prompt, gold_action, pred_action))
    if is_full_match:
        info = "correct"
    elif not parse_valid:
        info = "parse_fail"
    elif is_type_match:
        info = "coord_or_param_fail"
    else:
        info = "action_type_fail"
    return {
        "pred": pred_text,
        "pred_action_json": pred_action,
        "parse_method": parse_method,
        "parse_valid": parse_valid,
        "is_type_correct": is_type_match,
        "is_correct": "yes" if is_full_match else "no",
        "info": info,
    }


def run_ac_sop(args: argparse.Namespace) -> Dict[str, Any]:
    episodes = load_ac_episodes(args.limit_episodes)
    processor, model = load_runtime(args)
    output_rows: List[Dict[str, Any]] = []
    iterator = tqdm(episodes.items(), desc=f"ac-sop:{args.mode}", disable=args.quiet)
    for episode_id, rows in iterator:
        history_entries: List[str] = []
        parse_fail_streak = 0
        terminated = False
        for step_pos, row in enumerate(rows):
            if terminated:
                skipped = dict(row)
                skipped.update(
                    {
                        "prompt": replace_ac_history(row["original_prompt"], history_entries),
                        "raw_pred": "",
                        "pred": "",
                        "pred_action_json": None,
                        "parse_method": "early_terminated",
                        "parse_valid": False,
                        "is_type_correct": False,
                        "is_correct": "no",
                        "info": "early_terminated_after_3_parse_fail",
                        "tokmem_pred": None,
                        "tokmem_tokens": [],
                        "tokmem_role": None,
                    }
                )
                output_rows.append(skipped)
                continue
            prompt = replace_ac_history(row["original_prompt"], history_entries)
            messages = build_generation_messages(prompt, Path(row["image_path"]))
            raw = generate_from_messages(args, processor, model, messages)
            eval_info = evaluate_ac_prediction(prompt, row["gold_action"], raw)
            parse_fail_streak = parse_fail_streak + 1 if not eval_info["parse_valid"] else 0
            if parse_fail_streak >= 3:
                terminated = True
            history_entries.append(action_history_entry(step_pos + 1, raw, eval_info["pred"]))
            out = dict(row)
            out.update(eval_info)
            out.update(
                {
                    "prompt": prompt,
                    "raw_pred": raw,
                    "tokmem_pred": extract_mem_token(raw),
                    "tokmem_tokens": extract_mem_tokens(raw),
                    "tokmem_role": extract_mem_role(raw),
                }
            )
            output_rows.append(out)
            if args.print_steps and len(output_rows) <= 80:
                print(
                    json.dumps(
                        {
                            "episode_id": episode_id,
                            "step": row["step"],
                            "image": row["image"],
                            "raw_pred": raw,
                            "pred": eval_info["pred"],
                            "gold": row["gold_action"],
                            "info": eval_info["info"],
                        },
                        ensure_ascii=False,
                    )
                )
    return write_run_outputs(args, output_rows, benchmark="ac")


def existing_odyssey_episode_names() -> List[str]:
    candidates = [
        EXPERIMENTS_DIR / "odyssey" / "base" / "task_split" / "predictions.json",
        EXPERIMENTS_DIR / "odyssey" / "base" / "task_split_fixed" / "predictions.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        seen: OrderedDict[str, None] = OrderedDict()
        for row in rows:
            episode_file = row.get("episode_file")
            if episode_file:
                seen.setdefault(episode_file, None)
        if seen:
            return list(seen.keys())
    split_path = ODYSSEY_ROOT / "data" / "splits" / "task_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    return list(split["test"])[:200]


def load_odyssey_episodes(args: argparse.Namespace) -> OrderedDict[str, List[Dict[str, Any]]]:
    data_root = args.odyssey_root / "data"
    names = existing_odyssey_episode_names()
    if args.limit_episodes is not None:
        names = names[: args.limit_episodes]
    episodes: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
    for episode_name in names:
        episode_path = annotation_file(data_root, episode_name)
        if not episode_path.exists():
            continue
        episode = json.loads(episode_path.read_text(encoding="utf-8"))
        instruction = episode["task_info"]["instruction"]
        rows: List[Dict[str, Any]] = []
        for step in episode["steps"]:
            image_path = screenshot_file(data_root, step["screenshot"])
            if not image_path.exists():
                rows = []
                break
            low_instruction = step.get("low_level_instruction", "")
            rows.append(
                {
                    "episode_file": episode_name,
                    "episode_id": episode["episode_id"],
                    "step": step["step"],
                    "step_length": episode["step_length"],
                    "category": episode["task_info"]["category"],
                    "apps": episode["task_info"]["app"],
                    "instruction": instruction,
                    "low_level_instruction": low_instruction,
                    "image": str(image_path),
                    "screenshot": step["screenshot"],
                    "gold_action": decode_gold_action(step["action"], step["info"]),
                    "more_info": {
                        "category": episode["task_info"]["category"],
                        "step_length": episode["step_length"],
                        "sam2_bbox": step.get("sam2_bbox", []),
                    },
                }
            )
        if rows:
            episodes[episode["episode_id"]] = rows
    return episodes


def odyssey_logit_prefix(
    args: argparse.Namespace,
    processor: Any,
    model: torch.nn.Module,
    prompt: str,
    image_path: Path,
) -> str:
    if args.mode not in {"7token", "bank12", "tokmem"}:
        return ""
    route_args = argparse.Namespace(**vars(args))
    route_args.mode = runtime_mode(args.mode)
    return logit_route_prefix(route_args, processor, model, prompt, image_path)


def run_odyssey_sop(args: argparse.Namespace) -> Dict[str, Any]:
    episodes = load_odyssey_episodes(args)
    processor, model = load_runtime(args)
    output_rows: List[Dict[str, Any]] = []
    iterator = tqdm(episodes.items(), desc=f"odyssey-sop:{args.mode}", disable=args.quiet)
    for episode_id, rows in iterator:
        history_actions: List[str] = []
        previous_action = ""
        repeat_count = 0
        for row in rows:
            prompt = odyssey_build_prompt(
                row["instruction"],
                history_actions,
                args.odyssey_level,
                row.get("low_level_instruction", ""),
            )
            image_path = Path(row["image"])
            assistant_prefix = odyssey_logit_prefix(args, processor, model, prompt, image_path)
            messages = odyssey_build_messages(prompt, image_path)
            raw = generate_from_messages(args, processor, model, messages, assistant_prefix=assistant_prefix)
            pred_action, ac_action, parse_method = convert_ac_to_odyssey(raw, args)
            if pred_action == previous_action:
                repeat_count += 1
            else:
                repeat_count = 1
            if (
                args.repeat_complete_threshold > 0
                and repeat_count >= args.repeat_complete_threshold
                and pred_action not in {"COMPLETE", "IMPOSSIBLE"}
            ):
                pred_action = "COMPLETE"
            previous_action = pred_action
            history_actions.append(pred_action)
            out = dict(row)
            out.update(
                {
                    "prompt": prompt,
                    "raw_pred": raw,
                    "route_prefix": assistant_prefix,
                    "routing": "logit" if assistant_prefix else "none",
                    "pred_action": pred_action,
                    "ac_action": ac_action,
                    "parse_method": parse_method,
                }
            )
            output_rows.append(out)
            if args.print_steps and len(output_rows) <= 80:
                print(
                    json.dumps(
                        {
                            "episode_id": episode_id,
                            "step": row["step"],
                            "screenshot": row["screenshot"],
                            "raw_pred": raw,
                            "pred_action": pred_action,
                            "gold_action": row["gold_action"],
                        },
                        ensure_ascii=False,
                    )
                )
    metrics = evaluate_odyssey_records(output_rows)
    return write_run_outputs(args, metrics["pred"], benchmark="odyssey", odyssey_info=metrics["info"])


def length_bucket(step_length: int) -> str:
    if step_length <= 3:
        return "1-3"
    if step_length <= 6:
        return "4-6"
    if step_length <= 10:
        return "7-10"
    return "11+"


def is_row_correct(row: Dict[str, Any]) -> bool:
    return row.get("is_correct") == "yes"


def sop_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    episodes: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
    for row in rows:
        episodes.setdefault(str(row["episode_id"]), []).append(row)
    total_steps = len(rows)
    correct_steps = sum(1 for row in rows if is_row_correct(row))
    parse_valid = sum(1 for row in rows if row.get("parse_valid", row.get("parse_method") != "fail"))
    per_episode = []
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for episode_id, episode_rows in episodes.items():
        episode_rows.sort(key=lambda item: int(item.get("step", 0)))
        step_length = int(episode_rows[0].get("step_length", len(episode_rows))) if episode_rows else 0
        prefix_correct = 0
        for row in episode_rows:
            if is_row_correct(row):
                prefix_correct += 1
            else:
                break
        all_correct = step_length > 0 and len(episode_rows) == step_length and prefix_correct == step_length
        step_correct = sum(1 for row in episode_rows if is_row_correct(row))
        record = {
            "episode_id": episode_id,
            "step_length": step_length,
            "bucket": length_bucket(step_length),
            "prefix_correct": prefix_correct,
            "progress": prefix_correct / step_length if step_length else 0.0,
            "success": all_correct,
            "step_sr": step_correct / len(episode_rows) if episode_rows else 0.0,
            "num_rows": len(episode_rows),
        }
        per_episode.append(record)
        buckets[record["bucket"]].append(record)

    bucket_summary = {}
    for bucket in ["1-3", "4-6", "7-10", "11+"]:
        items = buckets.get(bucket, [])
        bucket_summary[bucket] = {
            "episodes": len(items),
            "mean_length": sum(item["step_length"] for item in items) / len(items) if items else 0.0,
            "sop_progress": sum(item["progress"] for item in items) / len(items) if items else 0.0,
            "sop_sr": sum(1 for item in items if item["success"]) / len(items) if items else 0.0,
            "sequential_step_sr": sum(item["step_sr"] for item in items) / len(items) if items else 0.0,
        }

    episode_count = len(per_episode)
    return {
        "total_steps": total_steps,
        "correct_steps": correct_steps,
        "sequential_step_sr": correct_steps / total_steps if total_steps else 0.0,
        "parse_valid_rate": parse_valid / total_steps if total_steps else 0.0,
        "episode_count": episode_count,
        "sop_progress": sum(item["progress"] for item in per_episode) / episode_count if episode_count else 0.0,
        "sop_sr": sum(1 for item in per_episode if item["success"]) / episode_count if episode_count else 0.0,
        "per_episode": per_episode,
        "by_length_bucket": bucket_summary,
    }


def load_standard_step_sr(benchmark: str, mode: str) -> Optional[float]:
    run_mode = runtime_mode(mode)
    if benchmark == "ac":
        result_path = EXPERIMENTS_DIR / run_mode / "results.json"
        if not result_path.exists():
            return None
        result = json.loads(result_path.read_text(encoding="utf-8"))
        value = result.get("ac_high", {}).get("extra_metrics", {}).get("full_accuracy")
        return float(value) if value is not None else None

    if mode == "bank12":
        result_path = EXPERIMENTS_DIR / "odyssey" / "bank12" / "task_split_logit" / "results.json"
    elif mode in {"7token", "tokmem"}:
        result_path = EXPERIMENTS_DIR / "odyssey" / "tokmem" / "task_split" / "results.json"
    else:
        result_path = EXPERIMENTS_DIR / "odyssey" / run_mode / "task_split" / "results.json"
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text(encoding="utf-8"))
    info = result.get("info", result)
    value = info.get("AMS")
    return float(value) / 100.0 if value is not None else None


def ac_prediction_record(args: argparse.Namespace, row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "question_id": row.get("source_index"),
        "image_id": row.get("image"),
        "prompt": row.get("prompt"),
        "pred": row.get("pred", ""),
        "raw_pred": row.get("raw_pred", ""),
        "tokmem_pred": row.get("tokmem_pred"),
        "tokmem_tokens": row.get("tokmem_tokens", []),
        "tokmem_role": row.get("tokmem_role"),
        "model_id": f"qwen3vl_{args.mode}_sop",
        "metadata": {
            "benchmark": "ac",
            "episode_id": row.get("episode_id"),
            "step": row.get("step"),
            "step_length": row.get("step_length"),
            "info": row.get("info"),
        },
        "task_name": "task2action",
        "string_format": "CSV_String",
        "position_format": "related",
    }


def write_run_outputs(
    args: argparse.Namespace,
    rows: List[Dict[str, Any]],
    benchmark: str,
    odyssey_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / ("predictions.json" if benchmark == "odyssey" else "predictions.jsonl")
    if benchmark == "ac":
        write_jsonl(rows_path, (ac_prediction_record(args, row) for row in rows))
        detail_path = args.output_dir / "details.json"
        detail_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        rows_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        detail_path = rows_path

    metrics = sop_metrics(rows)
    standard = load_standard_step_sr(benchmark, args.mode)
    summary = {
        "benchmark": benchmark,
        "mode": args.mode,
        "gpu": args.gpu,
        "output_dir": str(args.output_dir),
        "predictions": str(rows_path),
        "details": str(detail_path),
        "standard_step_sr": standard,
        "standard_step_sr_percent": None if standard is None else standard * 100.0,
        "sop_progress": metrics["sop_progress"],
        "sop_progress_percent": metrics["sop_progress"] * 100.0,
        "sop_sr": metrics["sop_sr"],
        "sop_sr_percent": metrics["sop_sr"] * 100.0,
        "sr_to_sop_progress_decay": None if standard is None else standard - metrics["sop_progress"],
        "sr_to_sop_progress_decay_percent": None if standard is None else (standard - metrics["sop_progress"]) * 100.0,
        "sequential_step_sr": metrics["sequential_step_sr"],
        "sequential_step_sr_percent": metrics["sequential_step_sr"] * 100.0,
        "parse_valid_rate": metrics["parse_valid_rate"],
        "episode_count": metrics["episode_count"],
        "total_steps": metrics["total_steps"],
        "correct_steps": metrics["correct_steps"],
        "by_length_bucket": metrics["by_length_bucket"],
        "per_episode": metrics["per_episode"],
        "odyssey_single_step_info": odyssey_info,
    }
    results_path = args.output_dir / "results.json"
    results_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    printable = dict(summary)
    printable.pop("per_episode", None)
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return summary


def percent(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value * 100.0:.2f}"


def markdown_table(benchmark: str, summaries: Dict[str, Dict[str, Any]]) -> str:
    lines = [
        f"### {benchmark.upper()} SOP",
        "| 模式 | 标准 Step-SR | SOP-Progress | SOP-SR | SR->SOP 衰减 |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in TABLE_MODES:
        summary = summaries.get(mode)
        if not summary:
            lines.append(f"| {mode} |  |  |  |  |")
            continue
        lines.append(
            "| {mode} | {std} | {progress} | {sr} | {decay} |".format(
                mode="7-token" if mode == "7token" else ("bank-12" if mode == "bank12" else mode),
                std=percent(summary.get("standard_step_sr")),
                progress=percent(summary.get("sop_progress")),
                sr=percent(summary.get("sop_sr")),
                decay=percent(summary.get("sr_to_sop_progress_decay")),
            )
        )
    return "\n".join(lines)


def aggregate_outputs() -> Dict[str, Any]:
    base_dir = EXPERIMENTS_DIR / "sop"
    summaries: Dict[str, Dict[str, Dict[str, Any]]] = {"ac": {}, "odyssey": {}}
    for benchmark in ["ac", "odyssey"]:
        for mode in TABLE_MODES:
            path = base_dir / benchmark / mode / "results.json"
            if path.exists():
                summaries[benchmark][mode] = json.loads(path.read_text(encoding="utf-8"))

    report_lines = [
        "# SOP Evaluation Summary",
        "",
        markdown_table("ac", summaries["ac"]),
        "",
        markdown_table("odyssey", summaries["odyssey"]),
        "",
        "SR->SOP 衰减 = 标准 Step-SR - SOP-Progress.",
    ]
    report_path = base_dir / "sop_summary.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    plot_path: Optional[Path] = base_dir / "sop_progress_by_length.png"
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        x_labels = ["1-3", "4-6", "7-10", "11+"]
        for axis, benchmark in zip(axes, ["ac", "odyssey"]):
            for mode in TABLE_MODES:
                summary = summaries[benchmark].get(mode)
                if not summary:
                    continue
                y = [
                    summary.get("by_length_bucket", {}).get(bucket, {}).get("sop_progress", 0.0) * 100.0
                    for bucket in x_labels
                ]
                label = "7-token" if mode == "7token" else ("bank-12" if mode == "bank12" else mode)
                axis.plot(x_labels, y, marker="o", label=label)
            axis.set_title(benchmark.upper())
            axis.set_xlabel("episode length")
            axis.grid(True, alpha=0.3)
        axes[0].set_ylabel("SOP-Progress (%)")
        axes[1].legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
    except Exception as exc:
        (base_dir / "plot_error.txt").write_text(str(exc), encoding="utf-8")
        plot_path = base_dir / "sop_progress_by_length.svg"
        write_svg_decay_plot(summaries, plot_path)

    compact = compact_aggregate_payload(summaries)

    payload = {
        "report": str(report_path),
        "plot": None if plot_path is None else str(plot_path),
        "metrics": compact,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def compact_aggregate_payload(summaries: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    for benchmark, by_mode in summaries.items():
        compact[benchmark] = {}
        for mode, summary in by_mode.items():
            compact[benchmark][mode] = {
                "standard_step_sr_percent": summary.get("standard_step_sr_percent"),
                "sop_progress_percent": summary.get("sop_progress_percent"),
                "sop_sr_percent": summary.get("sop_sr_percent"),
                "sr_to_sop_progress_decay_percent": summary.get("sr_to_sop_progress_decay_percent"),
                "sequential_step_sr_percent": summary.get("sequential_step_sr_percent"),
                "by_length_bucket": summary.get("by_length_bucket"),
            }
    return compact


def write_svg_decay_plot(summaries: Dict[str, Dict[str, Dict[str, Any]]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buckets = ["1-3", "4-6", "7-10", "11+"]
    colors = {
        "base": "#1f77b4",
        "7token": "#2ca02c",
        "bank12": "#d62728",
        "lora": "#9467bd",
    }
    labels = {"base": "base", "7token": "7-token", "bank12": "bank-12", "lora": "lora"}
    width, height = 1180, 420
    panel_w, panel_h = 500, 300
    margin_x, margin_y = 70, 60
    gap = 70
    max_y = 10.0
    for benchmark in ["ac", "odyssey"]:
        for mode in TABLE_MODES:
            summary = summaries.get(benchmark, {}).get(mode)
            if not summary:
                continue
            for bucket in buckets:
                max_y = max(
                    max_y,
                    100.0 * float(summary.get("by_length_bucket", {}).get(bucket, {}).get("sop_progress", 0.0)),
                )
    top = min(100.0, max(10.0, math.ceil(max_y / 5.0) * 5.0))

    def panel_origin(index: int) -> Tuple[float, float]:
        return margin_x + index * (panel_w + gap), margin_y

    def point(panel_index: int, bucket_index: int, value: float) -> Tuple[float, float]:
        ox, oy = panel_origin(panel_index)
        x = ox + bucket_index * (panel_w / (len(buckets) - 1))
        y = oy + panel_h - (value / top) * panel_h
        return x, y

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:13px;fill:#222}.title{font-size:17px;font-weight:bold}.axis{stroke:#222;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}.line{fill:none;stroke-width:2.5}.dot{stroke:white;stroke-width:1.5}</style>',
    ]
    for panel_index, benchmark in enumerate(["ac", "odyssey"]):
        ox, oy = panel_origin(panel_index)
        title = "AC SOP" if benchmark == "ac" else "GUI-Odyssey SOP"
        parts.append(f'<text class="title" x="{ox + panel_w / 2}" y="{oy - 25}" text-anchor="middle">{title}</text>')
        for tick in range(0, int(top) + 1, max(1, int(top // 5))):
            y = oy + panel_h - (tick / top) * panel_h
            parts.append(f'<line class="grid" x1="{ox}" y1="{y:.1f}" x2="{ox + panel_w}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{ox - 10}" y="{y + 4:.1f}" text-anchor="end">{tick}</text>')
        parts.append(f'<line class="axis" x1="{ox}" y1="{oy + panel_h}" x2="{ox + panel_w}" y2="{oy + panel_h}"/>')
        parts.append(f'<line class="axis" x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy + panel_h}"/>')
        for i, bucket in enumerate(buckets):
            x, _ = point(panel_index, i, 0.0)
            parts.append(f'<text x="{x:.1f}" y="{oy + panel_h + 25}" text-anchor="middle">{bucket}</text>')
        parts.append(f'<text x="{ox + panel_w / 2}" y="{oy + panel_h + 50}" text-anchor="middle">episode length</text>')
        if panel_index == 0:
            parts.append(
                f'<text transform="translate({ox - 50},{oy + panel_h / 2}) rotate(-90)" text-anchor="middle">SOP-Progress (%)</text>'
            )
        for mode in TABLE_MODES:
            summary = summaries.get(benchmark, {}).get(mode)
            if not summary:
                continue
            values = [
                100.0 * float(summary.get("by_length_bucket", {}).get(bucket, {}).get("sop_progress", 0.0))
                for bucket in buckets
            ]
            coords = [point(panel_index, i, value) for i, value in enumerate(values)]
            coord_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            color = colors[mode]
            parts.append(f'<polyline class="line" stroke="{color}" points="{coord_text}"/>')
            for x, y in coords:
                parts.append(f'<circle class="dot" cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        legend_x = ox + panel_w - 110
        legend_y = oy + 12
        for offset, mode in enumerate(TABLE_MODES):
            y = legend_y + offset * 20
            parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 22}" y2="{y}" stroke="{colors[mode]}" stroke-width="3"/>')
            parts.append(f'<text x="{legend_x + 28}" y="{y + 4}">{labels[mode]}</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    args = configure_args(parse_args())
    if args.aggregate:
        aggregate_outputs()
        return
    if args.benchmark == "ac":
        run_ac_sop(args)
    elif args.benchmark == "odyssey":
        run_odyssey_sop(args)
    else:
        raise ValueError(f"unknown benchmark: {args.benchmark}")


if __name__ == "__main__":
    main()
