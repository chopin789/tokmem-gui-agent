#!/usr/bin/env python3
"""Evaluate Qwen3-VL AC models on MobiBench's offline FSM benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import types
from contextlib import contextmanager, nullcontext, redirect_stdout
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts.data_utils import BACKBONE_PATH, EXPERIMENTS_DIR, extract_action_json, strip_mem_token
from scripts.inference import move_inputs, tensor_device
from scripts.model_utils import load_base_model, load_lora_checkpoint, load_processor, load_tokmem_checkpoint


MOBIBENCH_ROOT = PROJECT_ROOT / "MobiBench"
MOBIBENCH_DATA = MOBIBENCH_ROOT / "data"
BASE_SPLIT_JSON = MOBIBENCH_DATA / "base.json"
LORA_CHECKPOINT = EXPERIMENTS_DIR / "lora" / "checkpoint"
ACTION_TYPES = ("click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait")


@dataclass(frozen=True)
class MobiTask:
    app: str
    task_type: str
    instruction_index: int
    instruction: str

    @property
    def task_id(self) -> str:
        return f"{self.app}/{self.task_type}/{self.instruction_index}"


def install_mobibench_dependency_stubs() -> None:
    """Avoid heavyweight optional imports during FSM construction.

    MobiBench imports OmniParser and a sentence-transformer at module import
    time. The offline FSM only needs those paths when a recorded click lacks a
    bounds box, where the original code already has a coordinate fallback. The
    stubs keep that fallback available without pulling unavailable models.
    """

    if "MobiBench.utils.parse_omni" not in sys.modules:
        parse_omni = types.ModuleType("MobiBench.utils.parse_omni")
        parse_omni.extract_all_bounds = lambda screenshot_path: []

        def find_clicked_element(bounds_list: Sequence[Sequence[float]], x: float, y: float) -> Optional[List[int]]:
            best = None
            best_area = float("inf")
            for bounds in bounds_list:
                if len(bounds) < 4:
                    continue
                x1, y1, x2, y2 = bounds[:4]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    area = max(0.0, (x2 - x1) * (y2 - y1))
                    if area < best_area:
                        best = [int(x1), int(y1), int(x2), int(y2)]
                        best_area = area
            return best

        parse_omni.find_clicked_element = find_clicked_element
        sys.modules["MobiBench.utils.parse_omni"] = parse_omni

    if "MobiBench.utils.models.text_match" not in sys.modules:
        text_match = types.ModuleType("MobiBench.utils.models.text_match")

        def semantic_similarity(text1: str, text2: str) -> Dict[str, float]:
            s1 = set(str(text1 or "").lower())
            s2 = set(str(text2 or "").lower())
            score = 0.0 if not s1 or not s2 else len(s1 & s2) / len(s1 | s2)
            return {"cosine_similarity": score, "dot_score": score}

        text_match.semantic_similarity = semantic_similarity
        sys.modules["MobiBench.utils.models.text_match"] = text_match


def import_mobibench_runtime() -> Tuple[Any, Any]:
    install_mobibench_dependency_stubs()
    from MobiBench.env.fsm import build_AppFSM
    from MobiBench.env.type_spaces import Action

    return build_AppFSM, Action


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_mobibench_tasks(
    split_json: Path = BASE_SPLIT_JSON,
    apps: Optional[set[str]] = None,
    limit_tasks: Optional[int] = None,
    num_shards: int = 1,
    shard_id: int = 0,
) -> List[MobiTask]:
    split = read_json(split_json)
    tasks: List[MobiTask] = []
    for app, task_types in split.items():
        if apps and app not in apps:
            continue
        for task_type in task_types:
            task_file = MOBIBENCH_DATA / "rawdata" / app / task_type / "task.json"
            instructions = read_json(task_file)
            for instruction_index, instruction in enumerate(instructions):
                tasks.append(
                    MobiTask(
                        app=app,
                        task_type=task_type,
                        instruction_index=instruction_index,
                        instruction=str(instruction),
                    )
                )
    if limit_tasks is not None:
        tasks = tasks[:limit_tasks]
    if num_shards > 1:
        tasks = [task for index, task in enumerate(tasks) if index % num_shards == shard_id]
    return tasks


def print_task_list(tasks: Sequence[MobiTask]) -> None:
    by_app = Counter(task.app for task in tasks)
    print(
        json.dumps(
            {
                "tasks": len(tasks),
                "apps": len(by_app),
                "app_distribution": dict(by_app),
                "first_tasks": [
                    {
                        "task_id": task.task_id,
                        "instruction": task.instruction,
                    }
                    for task in tasks[:20]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def format_history(history: Sequence[Dict[str, Any]]) -> str:
    if not history:
        return ""
    lines = []
    for index, item in enumerate(history, 1):
        action = item.get("ac_action") or item.get("mobibench_action") or {}
        lines.append(f"step {index}: action: {json.dumps(action, ensure_ascii=False)}")
    return "\n".join(lines)


def build_mobibench_prompt(instruction: str, history: Sequence[Dict[str, Any]], width: int, height: int) -> str:
    history_text = format_history(history)
    return f"""<image>
You are a GUI task expert, I will provide you with a high-level instruction, an action history, and a screenshot.

High-level instruction: {instruction}

Action history: {history_text}

Accessibility tree: {{}}

The screenshot resolution is {width}x{height}. Please generate the low-level thought and action for the next step.
Use this exact action schema after the thought:
action: {{"action_type":"click","x":123,"y":456}}
or action: {{"action_type":"type","text":"..."}}
or action: {{"action_type":"scroll","direction":"up"}}
or action: {{"action_type":"navigate_back"}}
or action: {{"action_type":"wait"}}

Allowed action_type values: {", ".join(ACTION_TYPES)}.
"""


def image_size(path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


class QwenMobiBenchAgent:
    def __init__(
        self,
        mode: str,
        model_path: Path,
        checkpoint_dir: Optional[Path],
        device: Optional[str],
        device_map: Optional[str],
        max_pixels: int,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        self.mode = mode
        self.model_path = model_path
        self.checkpoint_dir = checkpoint_dir
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        processor_path = model_path
        if mode in {"lora", "tokmem"} and checkpoint_dir is not None and (checkpoint_dir / "processor").exists():
            processor_path = checkpoint_dir / "processor"
        self.processor = load_processor(processor_path, max_pixels=max_pixels)
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = "left"
        self.model = load_base_model(model_path, dtype=torch.bfloat16, device_map=device_map)
        if mode == "lora":
            if checkpoint_dir is None:
                raise ValueError("--checkpoint_dir is required for lora mode")
            load_lora_checkpoint(self.model, checkpoint_dir)
        elif mode == "tokmem":
            if checkpoint_dir is None:
                raise ValueError("--checkpoint_dir is required for tokmem mode")
            load_tokmem_checkpoint(self.model, self.processor, checkpoint_dir)
        elif mode != "base":
            raise ValueError(f"unsupported mode for MobiBench: {mode}")
        if device_map is None:
            target = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model.to(target)
        self.model.eval()

    def build_inputs(self, image_path: Path, instruction: str, history: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
        from qwen_vl_utils import process_vision_info

        width, height = image_size(image_path)
        prompt = build_mobibench_prompt(instruction, history, width, height)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": prompt.replace("<image>\n", "", 1)},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs or None,
            videos=video_inputs or None,
            padding=True,
            return_tensors="pt",
        )
        return inputs, prompt

    @torch.no_grad()
    def generate(self, image_path: Path, instruction: str, history: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        inputs, prompt = self.build_inputs(image_path, instruction, history)
        inputs = move_inputs(inputs, tensor_device(self.model))
        kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
        }
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            kwargs["pad_token_id"] = tokenizer.eos_token_id
        if self.temperature and self.temperature > 0:
            kwargs["temperature"] = self.temperature
        generated = self.model.generate(**inputs, **kwargs)
        prompt_len = int(inputs["input_ids"].shape[-1])
        generated = generated[:, prompt_len:]
        raw_text = self.processor.batch_decode(
            generated,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )[0]
        stripped = strip_mem_token(raw_text or "").strip()
        action, parse_method = extract_action_json(stripped)
        return {
            "prompt": prompt,
            "raw_output": raw_text,
            "parsed_action": action,
            "parse_method": parse_method,
        }


def coerce_number(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except Exception:
        return None


def clip_xy(x: float, y: float, width: int, height: int) -> Tuple[int, int]:
    return int(max(0, min(width - 1, round(x)))), int(max(0, min(height - 1, round(y))))


def bbox_center(action: Dict[str, Any], width: int, height: int) -> Optional[Tuple[int, int]]:
    bbox = action.get("bbox") or action.get("box") or action.get("bounds")
    if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
        return None
    nums = [coerce_number(v) for v in bbox[:4]]
    if any(v is None for v in nums):
        return None
    x1, y1, x2, y2 = [float(v) for v in nums if v is not None]
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    elif max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1000 and (x2 > width or y2 > height):
        x1, x2 = x1 / 1000 * width, x2 / 1000 * width
        y1, y2 = y1 / 1000 * height, y2 / 1000 * height
    return clip_xy((x1 + x2) / 2, (y1 + y2) / 2, width, height)


def convert_ac_to_mobibench_action(action_cls: Any, ac_action: Optional[Dict[str, Any]], image_path: Path) -> Tuple[Any, Dict[str, Any]]:
    width, height = image_size(image_path)
    if not ac_action:
        converted = {"action": "wait", "parameters": {}, "reason": "parse_fail"}
        return action_cls(act_type="wait", parameters={}), converted

    action_type = str(ac_action.get("action_type", "")).strip().lower()
    if action_type in {"click", "long_press"}:
        x = coerce_number(ac_action.get("x"))
        y = coerce_number(ac_action.get("y"))
        if x is None or y is None:
            center = bbox_center(ac_action, width, height)
            if center is not None:
                x, y = center
        if x is None or y is None:
            converted = {"action": "wait", "parameters": {}, "reason": f"{action_type}_missing_xy"}
            return action_cls(act_type="wait", parameters={}), converted
        px, py = clip_xy(float(x), float(y), width, height)
        params = {"position_x": px, "position_y": py}
        converted = {"action": "click", "parameters": params, "reason": action_type}
        return action_cls(act_type="click", parameters=params), converted

    if action_type in {"type", "input_text", "input"}:
        text = str(ac_action.get("text", ""))
        params = {"text": text}
        converted = {"action": "input", "parameters": params, "reason": action_type}
        return action_cls(act_type="input", parameters=params), converted

    if action_type in {"scroll", "swipe"}:
        direction = str(ac_action.get("direction", "down")).strip().lower()
        direction_map = {
            "up": "up",
            "down": "down",
            "left": "left",
            "right": "right",
            "scroll up": "up",
            "scroll down": "down",
            "scroll left": "left",
            "scroll right": "right",
        }
        direction = direction_map.get(direction, direction if direction in {"up", "down", "left", "right"} else "down")
        params = {"direction": direction}
        converted = {"action": "swipe", "parameters": params, "reason": action_type}
        return action_cls(act_type="swipe", parameters=params), converted

    if action_type in {"navigate_back", "back"}:
        converted = {"action": "back", "parameters": {}, "reason": action_type}
        return action_cls(act_type="back", parameters={}), converted

    if action_type == "open_app":
        converted = {"action": "home", "parameters": {"app_name": ac_action.get("app_name")}, "reason": action_type}
        return action_cls(act_type="home", parameters={}), converted

    if action_type in {"wait", "pause"}:
        converted = {"action": "wait", "parameters": {}, "reason": action_type}
        return action_cls(act_type="wait", parameters={}), converted

    if action_type in {"done", "stop", "finish"}:
        converted = {"action": "done", "parameters": {"status": "success"}, "reason": action_type}
        return action_cls(act_type="done", parameters={}), converted

    converted = {"action": "wait", "parameters": {}, "reason": f"unsupported_{action_type}"}
    return action_cls(act_type="wait", parameters={}), converted


def action_signature(converted: Dict[str, Any]) -> str:
    return json.dumps(converted, ensure_ascii=False, sort_keys=True)


@contextmanager
def suppress_stdout(enabled: bool):
    if not enabled:
        with nullcontext():
            yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink:
        with redirect_stdout(sink):
            yield


def run_one_task(
    agent: QwenMobiBenchAgent,
    task: MobiTask,
    data_path: Path,
    max_steps: int,
    debug_steps: bool,
    done_after_repeats: int,
    quiet_fsm: bool,
) -> Dict[str, Any]:
    build_app_fsm, action_cls = import_mobibench_runtime()
    with suppress_stdout(quiet_fsm):
        fsm = build_app_fsm(app=task.app, task=task.task_type, data_path=str(data_path))
        fsm._reset()
    trace: List[Dict[str, Any]] = []
    history: List[Dict[str, Any]] = []
    repeat_count = 0
    last_sig = None
    success = False
    error = None
    start_time = time.time()

    for step_index in range(1, max_steps + 1):
        cur_state = fsm.cur_state
        if cur_state is not None and str(cur_state.cluster_class).upper() == "DONE":
            success = True
            break
        image_path = Path(cur_state.img_path)
        model_result = agent.generate(image_path, task.instruction, history)
        std_action, converted = convert_ac_to_mobibench_action(action_cls, model_result["parsed_action"], image_path)
        sig = action_signature(converted)
        repeat_count = repeat_count + 1 if sig == last_sig else 1
        last_sig = sig
        if converted["action"] == "done" or (done_after_repeats > 0 and repeat_count >= done_after_repeats):
            trace.append(
                {
                    "step": step_index,
                    "prev_img": cur_state.img_path,
                    "prev_label": cur_state.cluster_class,
                    "prompt": model_result["prompt"],
                    "raw_output": model_result["raw_output"],
                    "parse_method": model_result["parse_method"],
                    "ac_action": model_result["parsed_action"],
                    "mobibench_action": converted,
                    "new_img": cur_state.img_path,
                    "new_label": cur_state.cluster_class,
                    "stopped": True,
                }
            )
            break

        prev_state = fsm.cur_state
        try:
            with suppress_stdout(quiet_fsm):
                new_state = fsm.action(std_action)
        except Exception as exc:
            error = repr(exc)
            trace.append(
                {
                    "step": step_index,
                    "prev_img": prev_state.img_path,
                    "prev_label": prev_state.cluster_class,
                    "prompt": model_result["prompt"],
                    "raw_output": model_result["raw_output"],
                    "parse_method": model_result["parse_method"],
                    "ac_action": model_result["parsed_action"],
                    "mobibench_action": converted,
                    "error": error,
                }
            )
            break

        step_record = {
            "step": step_index,
            "prev_img": prev_state.img_path,
            "prev_label": prev_state.cluster_class,
            "prompt": model_result["prompt"],
            "raw_output": model_result["raw_output"],
            "parse_method": model_result["parse_method"],
            "ac_action": model_result["parsed_action"],
            "mobibench_action": converted,
            "new_img": new_state.img_path,
            "new_label": new_state.cluster_class,
            "fsm_is_failed": fsm.is_failed,
            "undefined_op_times": fsm.undefine_op_times,
        }
        trace.append(step_record)
        history.append(step_record)
        if debug_steps:
            print("=" * 100)
            print(json.dumps(
                {
                    "task_id": task.task_id,
                    "step": step_index,
                    "prompt": model_result["prompt"],
                    "raw_output": model_result["raw_output"],
                    "parsed_action": model_result["parsed_action"],
                    "converted": converted,
                    "prev_label": prev_state.cluster_class,
                    "new_label": new_state.cluster_class,
                    "prev_img": prev_state.img_path,
                    "new_img": new_state.img_path,
                },
                ensure_ascii=False,
                indent=2,
            ))
        if str(new_state.cluster_class).upper() == "DONE":
            success = True
            break
        if fsm.is_failed:
            break

    with suppress_stdout(quiet_fsm):
        score = fsm.get_score()
    return {
        "task_id": task.task_id,
        "app": task.app,
        "task_type": task.task_type,
        "instruction_index": task.instruction_index,
        "instruction": task.instruction,
        "success": success,
        "steps": len(trace),
        "op_times": fsm.op_times,
        "state_score": score,
        "state_matching_rate": score / 100.0,
        "final_label": getattr(fsm.cur_state, "cluster_class", None),
        "final_img": getattr(fsm.cur_state, "img_path", None),
        "max_trace_step": getattr(fsm, "max_trace_step", None),
        "min_trace_step": getattr(fsm, "min_trace_step", None),
        "error": error,
        "trace": trace,
        "time_sec": time.time() - start_time,
    }


def summarize_results(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"num_tasks": 0}
    by_app: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_app[row["app"]].append(row)

    def safe_mean(values: Iterable[float]) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    summary = {
        "num_tasks": len(rows),
        "successes": sum(1 for row in rows if row["success"]),
        "success_rate": safe_mean(1.0 if row["success"] else 0.0 for row in rows),
        "average_steps": safe_mean(float(row["steps"]) for row in rows),
        "average_op_times": safe_mean(float(row["op_times"]) for row in rows),
        "state_matching_rate": safe_mean(float(row["state_matching_rate"]) for row in rows),
        "average_state_score": safe_mean(float(row["state_score"]) for row in rows),
        "by_app": {},
    }
    for app, app_rows in by_app.items():
        summary["by_app"][app] = {
            "num_tasks": len(app_rows),
            "success_rate": safe_mean(1.0 if row["success"] else 0.0 for row in app_rows),
            "average_steps": safe_mean(float(row["steps"]) for row in app_rows),
            "state_matching_rate": safe_mean(float(row["state_matching_rate"]) for row in app_rows),
        }
    return summary


def write_outputs(output_dir: Path, results: Sequence[Dict[str, Any]], summary: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "task_results.jsonl").open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_fields = [
        "task_id",
        "app",
        "task_type",
        "instruction",
        "success",
        "steps",
        "op_times",
        "state_score",
        "state_matching_rate",
        "final_label",
        "time_sec",
        "error",
    ]
    with (output_dir / "task_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({field: row.get(field) for field in csv_fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "lora", "tokmem"], required=True)
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--data_path", type=Path, default=MOBIBENCH_DATA)
    parser.add_argument("--split_json", type=Path, default=BASE_SPLIT_JSON)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--apps", type=str, default=None, help="comma-separated app filter")
    parser.add_argument("--limit_tasks", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=30)
    parser.add_argument("--done_after_repeats", type=int, default=4)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--device_map", type=str, default=None)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--print_tasks", action="store_true")
    parser.add_argument("--list_only", action="store_true")
    parser.add_argument("--debug_steps", action="store_true")
    parser.add_argument("--verbose_fsm", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.checkpoint_dir is None:
        if args.mode == "lora":
            args.checkpoint_dir = LORA_CHECKPOINT
        elif args.mode == "tokmem":
            args.checkpoint_dir = EXPERIMENTS_DIR / "tokmem" / "checkpoint"
    if args.output_dir is None:
        shard_suffix = "" if args.num_shards == 1 else f"_shard{args.shard_id}"
        args.output_dir = EXPERIMENTS_DIR / "mobibench" / args.mode / f"base_split{shard_suffix}"
    if args.num_shards < 1:
        raise ValueError("--num_shards must be >= 1")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard_id must satisfy 0 <= shard_id < num_shards")
    return args


def main() -> None:
    args = configure_args(parse_args())
    apps = set(args.apps.split(",")) if args.apps else None
    tasks = load_mobibench_tasks(
        split_json=args.split_json,
        apps=apps,
        limit_tasks=args.limit_tasks,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
    )
    if args.print_tasks:
        print_task_list(tasks)
        if args.list_only:
            return
    if not tasks:
        raise RuntimeError("no MobiBench tasks selected")

    agent = QwenMobiBenchAgent(
        mode=args.mode,
        model_path=args.model_path,
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        device_map=args.device_map,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    results: List[Dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, task in enumerate(tasks, 1):
        print(json.dumps(
            {
                "event": "task_start",
                "mode": args.mode,
                "index": index,
                "total": len(tasks),
                "task_id": task.task_id,
                "instruction": task.instruction,
            },
            ensure_ascii=False,
        ))
        result = run_one_task(
            agent=agent,
            task=task,
            data_path=args.data_path,
            max_steps=args.max_steps,
            debug_steps=args.debug_steps,
            done_after_repeats=args.done_after_repeats,
            quiet_fsm=not args.verbose_fsm,
        )
        results.append(result)
        partial_summary = summarize_results(results)
        write_outputs(args.output_dir, results, partial_summary)
        print(json.dumps(
            {
                "event": "task_end",
                "task_id": task.task_id,
                "success": result["success"],
                "steps": result["steps"],
                "state_score": result["state_score"],
                "running_success_rate": partial_summary["success_rate"],
                "running_state_matching_rate": partial_summary["state_matching_rate"],
            },
            ensure_ascii=False,
        ))

    summary = summarize_results(results)
    write_outputs(args.output_dir, results, summary)
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
