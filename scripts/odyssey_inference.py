#!/usr/bin/env python3
"""Run AC-style Qwen3-VL models on GUI-Odyssey and evaluate offline."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FALLBACK_BACKBONE_PATH = PROJECT_ROOT.parent / "model" / "Qwen3-VL-4B-Instruct"
ODYSSEY_ROOT = PROJECT_ROOT / "GUI-Odyssey"
ODYSSEY_DATA = ODYSSEY_ROOT / "data"
ODYSSEY_EVAL = ODYSSEY_ROOT / "src" / "eval_mm"
if str(ODYSSEY_EVAL) not in sys.path:
    sys.path.insert(0, str(ODYSSEY_EVAL))

from GUIOdyssey_action_matching import action_matching

from scripts.data_utils import BACKBONE_PATH, EXPERIMENTS_DIR, extract_action_json, strip_mem_token
from scripts.model_utils import (
    load_base_model,
    load_lora_checkpoint,
    load_processor,
    load_tokmem_checkpoint,
)


ACTION_RE = re.compile(r"^\s*([^:]+?)(?:\s*:\s*(.*))?\s*$", re.S)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "lora", "tokmem", "flat12", "bank12"], required=True)
    parser.add_argument("--model_path", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--odyssey_root", type=Path, default=ODYSSEY_ROOT)
    parser.add_argument("--split", choices=["task", "app", "device", "random"], default="task")
    parser.add_argument("--level", choices=["high", "low"], default="high")
    parser.add_argument("--episode_list", type=Path, default=None)
    parser.add_argument("--limit_episodes", type=int, default=None)
    parser.add_argument("--sample_episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260601)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--max_pixels", type=int, default=1024 * 1024)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--device_map", type=str, default=None)
    parser.add_argument("--coord_width", type=float, default=1080.0)
    parser.add_argument("--coord_height", type=float, default=2400.0)
    parser.add_argument("--coord_mode", choices=["auto", "fixed", "none"], default="auto")
    parser.add_argument("--routing", choices=["none", "oracle", "logit"], default="none")
    parser.add_argument("--repeat_complete_threshold", type=int, default=3)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--print_steps", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    if not args.model_path.exists() and FALLBACK_BACKBONE_PATH.exists():
        args.model_path = FALLBACK_BACKBONE_PATH
    if args.checkpoint_dir is None and args.mode != "base":
        args.checkpoint_dir = EXPERIMENTS_DIR / args.mode / "checkpoint"
    if args.output_dir is None:
        args.output_dir = EXPERIMENTS_DIR / "odyssey" / args.mode / f"{args.split}_split"
    if args.debug:
        args.limit_episodes = 5 if args.limit_episodes is None else min(args.limit_episodes, 5)
        args.print_steps = True
    return args


def split_file(data_root: Path, split: str) -> Path:
    return data_root / "splits" / f"{split}_split.json"


def annotation_file(data_root: Path, episode_name: str) -> Path:
    return data_root / "annotations" / episode_name


def screenshot_file(data_root: Path, screenshot_name: str) -> Path:
    return data_root / "screenshots" / screenshot_name


def load_episode_names(args: argparse.Namespace, data_root: Path) -> List[str]:
    if args.episode_list is not None:
        names = [line.strip() for line in args.episode_list.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        split = json.loads(split_file(data_root, args.split).read_text(encoding="utf-8"))
        names = list(split["test"])

    available = []
    missing = []
    for name in names:
        ann_path = annotation_file(data_root, name)
        if not ann_path.exists():
            missing.append((name, "annotation"))
            continue
        episode = json.loads(ann_path.read_text(encoding="utf-8"))
        absent = [
            step["screenshot"]
            for step in episode["steps"]
            if not screenshot_file(data_root, step["screenshot"]).exists()
        ]
        if absent:
            missing.append((name, f"{len(absent)} screenshots"))
            continue
        available.append(name)

    if args.sample_episodes is not None and args.sample_episodes < len(available):
        rng = random.Random(args.seed)
        available = rng.sample(available, args.sample_episodes)
    if args.limit_episodes is not None:
        available = available[: args.limit_episodes]
    print(
        json.dumps(
            {
                "requested_episodes": len(names),
                "available_complete_episodes": len(available),
                "skipped_incomplete_or_missing": len(missing),
                "first_skipped": missing[:5],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return available


def decode_gold_action(action: str, info: Any) -> str:
    if action in {"CLICK", "LONG_PRESS"}:
        if info == "KEY_HOME":
            return "PRESS_HOME"
        if info == "KEY_BACK":
            return "PRESS_BACK"
        if info == "KEY_APPSELECT":
            return "PRESS_RECENT"
        if isinstance(info, list):
            return f"{action}: {tuple(info[0])}"
        raise ValueError(f"unknown {action} info: {info!r}")
    if action == "SCROLL":
        start = info[0]
        end = info[1]
        dx = float(end[0]) - float(start[0])
        dy = float(end[1]) - float(start[1])
        if abs(dx) > abs(dy):
            direction = "LEFT" if dx < 0 else "RIGHT"
        else:
            direction = "UP" if dy < 0 else "DOWN"
        return f"SCROLL: {direction}"
    if action == "TEXT":
        return f"TYPE: {info}"
    if action == "COMPLETE":
        return "COMPLETE"
    if action == "INCOMPLETE":
        return "IMPOSSIBLE"
    raise ValueError(f"unknown GUI-Odyssey action: {action!r}")


def build_prompt(instruction: str, history_actions: Sequence[str], level: str, low_level_instruction: str = "") -> str:
    task_text = instruction if level == "high" else low_level_instruction
    history = "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(history_actions[-4:])) or "None"
    return (
        "You are controlling an Android phone from the current screenshot.\n"
        f"Task: {task_text}\n"
        f"Previous actions:\n{history}\n\n"
        "Predict only the next single action. Use Android Control JSON, exactly like:\n"
        'action: {"action_type":"click","x":500,"y":500}\n'
        'action: {"action_type":"type","text":"search text","x":500,"y":500}\n'
        'action: {"action_type":"scroll","direction":"down"}\n'
        'action: {"action_type":"long_press","x":500,"y":500}\n'
        "Allowed action_type values: click, type, scroll, navigate_back, long_press, complete, incomplete.\n"
        "Do not use open_app; click the visible app icon instead. "
        "Use GUI-Odyssey normalized coordinates: x in [0,1000] and y in [0,1000], not phone pixels. "
        "For type actions, include the text field. "
        "For scroll actions, direction is the page/content movement: down means scroll down to lower content. "
        "If the task is done, output action_type complete. If impossible, output incomplete."
    )


def build_messages(prompt: str, image_path: Path) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def build_inputs(processor: Any, prompt: str, image_path: Path, assistant_prefix: str = "") -> Dict[str, Any]:
    from qwen_vl_utils import process_vision_info

    messages = build_messages(prompt, image_path)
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


def tensor_device(model: torch.nn.Module) -> torch.device:
    device = getattr(model, "device", None)
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def move_inputs(inputs: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


def load_runtime(args: argparse.Namespace) -> Tuple[Any, torch.nn.Module]:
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
            raise ValueError("--checkpoint_dir is required for LoRA")
        load_lora_checkpoint(model, args.checkpoint_dir)
    elif args.mode in {"tokmem", "flat12", "bank12"}:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint_dir is required for TokMem")
        load_tokmem_checkpoint(model, processor, args.checkpoint_dir)

    if args.device_map is None:
        if args.device is not None:
            device = torch.device(args.device)
        elif torch.cuda.is_available() and torch.cuda.device_count() > 4:
            device = torch.device("cuda:4")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    model.eval()
    return processor, model


@torch.no_grad()
def generate_one(
    args: argparse.Namespace,
    processor: Any,
    model: torch.nn.Module,
    prompt: str,
    image_path: Path,
    assistant_prefix: str = "",
) -> str:
    inputs = build_inputs(processor, prompt, image_path, assistant_prefix=assistant_prefix)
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


def normalize_coord(value: Any, denom: float) -> int:
    try:
        x = float(value)
    except Exception:
        return -100
    if not math.isfinite(x):
        return -100
    return int(round(x / denom * 1000.0))


def number_from_action(text: str, key: str) -> Optional[float]:
    match = re.search(rf"[\"']?{re.escape(key)}[\"']?\s*:\s*(-?\d+(?:\.\d+)?)", text)
    if not match:
        return None
    return float(match.group(1))


def repair_action_from_text(text: str, action: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    repaired: Dict[str, Any] = dict(action or {})
    if "action_type" not in repaired:
        match = re.search(r'"action_type"\s*:\s*"([^"]+)"', text)
        if match:
            repaired["action_type"] = match.group(1)
    action_type = str(repaired.get("action_type", "")).lower()
    if action_type in {"click", "tap", "long_press", "longpress"}:
        x = number_from_action(text, "x")
        y = number_from_action(text, "y")
        if y is None and x is not None:
            # Common malformed output: {"action_type":"click","x":499, 940}
            after_x = re.search(r"[\"']?x[\"']?\s*:\s*-?\d+(?:\.\d+)?\s*,\s*(-?\d+(?:\.\d+)?)", text)
            if after_x:
                y = float(after_x.group(1))
        if x is not None:
            repaired["x"] = x
        if y is not None:
            repaired["y"] = y
    if action_type in {"type", "input", "input_text"} and "text" not in repaired:
        match = re.search(r'"text"\s*:\s*"([^"]*)"', text)
        if match:
            repaired["text"] = match.group(1)
    if action_type == "scroll" and "direction" not in repaired:
        match = re.search(r'"direction"\s*:\s*"([^"]*)"', text)
        if match:
            repaired["direction"] = match.group(1)
    return repaired if "action_type" in repaired else None


def normalize_xy(action: Dict[str, Any], args: argparse.Namespace) -> Tuple[int, int]:
    try:
        x = float(action.get("x", -100))
        y = float(action.get("y", -100))
    except Exception:
        return -100, -100
    if not math.isfinite(x) or not math.isfinite(y):
        return -100, -100
    if args.coord_mode == "none":
        return int(round(x)), int(round(y))
    if args.coord_mode == "auto" and 0 <= x <= 1000 and 0 <= y <= 1000:
        return int(round(x)), int(round(y))
    return normalize_coord(x, args.coord_width), normalize_coord(y, args.coord_height)


def convert_ac_to_odyssey(raw_text: str, args: argparse.Namespace) -> Tuple[str, Optional[Dict[str, Any]], str]:
    stripped = strip_mem_token(raw_text or "").strip()
    action, parse_method = extract_action_json(stripped)
    repaired = repair_action_from_text(stripped, action)
    if repaired is not None and repaired != action:
        action = repaired
        parse_method = "regex_repair" if parse_method == "fail" else f"{parse_method}+repair"
    lower = stripped.lower()
    if action is None:
        if "complete" in lower or "task is done" in lower or "task completed" in lower:
            return "COMPLETE", None, parse_method
        if "impossible" in lower:
            return "IMPOSSIBLE", None, parse_method
        return "INVALID", None, parse_method

    action_type = str(action.get("action_type", "")).lower()
    if action_type in {"click", "tap"}:
        x, y = normalize_xy(action, args)
        return f"CLICK: ({x}, {y})", action, parse_method
    if action_type in {"long_press", "longpress"}:
        x, y = normalize_xy(action, args)
        return f"LONG_PRESS: ({x}, {y})", action, parse_method
    if action_type in {"type", "input", "input_text"}:
        return f"TYPE: {action.get('text', '')}", action, parse_method
    if action_type == "scroll":
        # AC-style scroll direction describes content movement. GUI-Odyssey
        # evaluates finger gesture direction, which is the opposite.
        direction_raw = str(action.get("direction", "")).lower()
        direction = {
            "down": "UP",
            "up": "DOWN",
            "left": "RIGHT",
            "right": "LEFT",
        }.get(direction_raw, "")
        if not direction:
            direction = "UP"
        return f"SCROLL: {direction}", action, parse_method
    if action_type in {"navigate_back", "back", "press_back"}:
        return "PRESS_BACK", action, parse_method
    if action_type in {"home", "press_home"}:
        return "PRESS_HOME", action, parse_method
    if action_type in {"complete", "done", "stop", "finish", "finished"}:
        return "COMPLETE", action, parse_method
    if action_type in {"incomplete", "impossible"}:
        return "IMPOSSIBLE", action, parse_method
    if action_type == "open_app":
        return f"OPEN_APP: {action.get('app_name', '')}", action, parse_method
    if action_type == "wait":
        return "WAIT", action, parse_method
    return f"{action_type.upper() or 'INVALID'}", action, parse_method


def simple_decode(action_str: str) -> Dict[str, Any]:
    match = ACTION_RE.match(action_str or "")
    if not match:
        return {"action": "INVALID", "info": ""}
    action = match.group(1).strip()
    info = (match.group(2) or "").strip()
    if action in {"CLICK", "LONG_PRESS"} and info:
        info = eval(info)
    return {"action": action, "info": info}


def role_from_text_for_odyssey(family: str, text: str, next_gold_action: str = "") -> Optional[str]:
    lower = (text or "").lower()
    next_action = simple_decode(next_gold_action).get("action") if next_gold_action else ""
    if family == "click":
        if any(word in lower for word in ["save", "ok", "done", "next", "allow", "submit", "send", "apply", "login", "continue", "yes", "confirm", "保存", "确认", "下一步", "允许", "发送"]):
            return "confirm"
        if next_action == "TYPE" or any(word in lower for word in ["input", "field", "search box", "text", "type", "enter"]):
            return "enter"
        if any(word in lower for word in ["tab", "menu", "settings", "navigate", "open", "go to", "switch", "section", "category", "drawer", "toolbar", "打开", "进入", "切换", "导航", "菜单", "设置"]):
            return "navigate"
        return "select"
    if family == "type":
        return "search" if any(word in lower for word in ["search", "find", "look for", "搜索", "查找"]) else "enter"
    if family == "scroll":
        return "navigate" if any(word in lower for word in ["next page", "previous page", "turn page", "page down", "page up", "上一页", "下一页", "翻页"]) else "explore"
    return None


def ac_family_from_odyssey_action(action: str) -> Optional[str]:
    mapping = {
        "CLICK": "click",
        "TYPE": "type",
        "SCROLL": "scroll",
        "LONG_PRESS": "long_press",
        "PRESS_BACK": "navigate_back",
    }
    return mapping.get(action)


def flat_token_for_family_role(family: str, role: Optional[str]) -> str:
    if family == "click":
        flat_role = "focus_input" if role == "enter" else (role or "select")
        return f"<MEM_click_{flat_role}>"
    if family == "type":
        return "<MEM_type_search>" if role == "search" else "<MEM_type_form>"
    if family == "scroll":
        return "<MEM_scroll_navigate>" if role == "navigate" else "<MEM_scroll_explore>"
    return f"<MEM_{family}>"


def route_prefix_for_family_role(mode: str, family: Optional[str], role: Optional[str]) -> str:
    if family is None or mode not in {"tokmem", "flat12", "bank12"}:
        return ""
    if mode == "tokmem":
        return f"<MEM_{family}>"
    if mode == "flat12":
        return flat_token_for_family_role(family, role)
    tokens = [f"<ACT_{family}>"]
    if role is not None:
        tokens.append(f"<ROLE_{role}>")
    return "".join(tokens)


def oracle_route_prefix(row: Dict[str, Any], mode: str, next_gold_action: str = "") -> str:
    gold = simple_decode(row["gold_action"])
    family = ac_family_from_odyssey_action(gold["action"])
    context = " ".join(
        [
            str(row.get("instruction", "")),
            str(row.get("low_level_instruction", "")),
            str(row.get("gold_action", "")),
        ]
    )
    role = role_from_text_for_odyssey(family or "", context, next_gold_action=next_gold_action)
    return route_prefix_for_family_role(mode, family, role)


def candidate_token_ids(tokenizer: Any, tokens: Sequence[str]) -> List[Tuple[str, int]]:
    pairs = []
    for token in tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if isinstance(token_id, int) and token_id >= 0 and token_id != getattr(tokenizer, "unk_token_id", -1):
            pairs.append((token, token_id))
    return pairs


@torch.no_grad()
def choose_next_special_token(
    processor: Any,
    model: torch.nn.Module,
    prompt: str,
    image_path: Path,
    candidates: Sequence[str],
    assistant_prefix: str = "",
) -> str:
    tokenizer = getattr(processor, "tokenizer", processor)
    pairs = candidate_token_ids(tokenizer, candidates)
    if not pairs:
        return ""
    inputs = build_inputs(processor, prompt, image_path, assistant_prefix=assistant_prefix)
    inputs = move_inputs(inputs, tensor_device(model))
    logits = model(**inputs).logits[0, -1].detach().float().cpu()
    best_token, best_id = max(pairs, key=lambda item: float(logits[item[1]]))
    return best_token


def token_family(token: str) -> Optional[str]:
    if token.startswith("<ACT_"):
        return token[len("<ACT_") : -1]
    if token.startswith("<MEM_"):
        body = token[len("<MEM_") : -1]
        for family in ["click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait"]:
            if body == family or body.startswith(family + "_"):
                return family
    return None


def logit_route_prefix(args: argparse.Namespace, processor: Any, model: torch.nn.Module, prompt: str, image_path: Path) -> str:
    if args.mode == "tokmem":
        return choose_next_special_token(
            processor,
            model,
            prompt,
            image_path,
            [f"<MEM_{name}>" for name in ["click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait"]],
        )
    if args.mode == "flat12":
        return choose_next_special_token(
            processor,
            model,
            prompt,
            image_path,
            [
                "<MEM_click_select>",
                "<MEM_click_confirm>",
                "<MEM_click_focus_input>",
                "<MEM_click_navigate>",
                "<MEM_type_search>",
                "<MEM_type_form>",
                "<MEM_scroll_explore>",
                "<MEM_scroll_navigate>",
                "<MEM_open_app>",
                "<MEM_navigate_back>",
                "<MEM_wait>",
                "<MEM_long_press>",
            ],
        )
    if args.mode == "bank12":
        act = choose_next_special_token(
            processor,
            model,
            prompt,
            image_path,
            [f"<ACT_{name}>" for name in ["click", "type", "scroll", "open_app", "navigate_back", "long_press", "wait"]],
        )
        family = token_family(act)
        if family in {"click", "type", "scroll"}:
            role = choose_next_special_token(
                processor,
                model,
                prompt,
                image_path,
                ["<ROLE_select>", "<ROLE_confirm>", "<ROLE_enter>", "<ROLE_navigate>", "<ROLE_search>", "<ROLE_explore>"],
                assistant_prefix=act,
            )
            return act + role
        return act
    return ""


def strict_text_matching(gt_info: str, pred_info: str) -> bool:
    """Mirror GUI-Odyssey text matching but do not accept empty predictions."""
    gt = str(gt_info).strip()
    pred = str(pred_info).strip()
    if not pred:
        return False
    if gt in pred or pred in gt:
        return True
    from GUIOdyssey_action_matching import TEXT_ANLS_THRESHOLD, levenshtein_distance

    dist = levenshtein_distance(gt, pred)
    length = max(len(gt), len(pred))
    value = 0.0 if length == 0 else 1 - float(dist) / float(length)
    return value >= TEXT_ANLS_THRESHOLD


def evaluate_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    eval_rows = []
    per_action = defaultdict(lambda: Counter({"count": 0, "type_correct": 0, "exact_correct": 0}))
    for row in records:
        gold = simple_decode(row["gold_action"])
        pred = simple_decode(row["pred_action"])
        try:
            match = action_matching(
                pred["action"],
                pred["info"],
                gold["action"],
                gold["info"],
                row["more_info"]["sam2_bbox"],
            )
        except Exception as exc:
            match = {"is_correct": "no", "info": f"invalid:{type(exc).__name__}"}
        if gold["action"] == "TYPE" and pred["action"] == "TYPE":
            if strict_text_matching(gold["info"], pred["info"]):
                match = {"is_correct": "yes", "info": "type_correct"}
            else:
                match = {"is_correct": "no", "info": "type_fail"}
        info = str(match.get("info", ""))
        type_correct = info != "action_fail" and not info.startswith("invalid")
        exact_correct = match.get("is_correct") == "yes"
        action_key = gold["action"]
        per_action[action_key]["count"] += 1
        per_action[action_key]["type_correct"] += int(type_correct)
        per_action[action_key]["exact_correct"] += int(exact_correct)
        enriched = dict(row)
        enriched.update(match)
        eval_rows.append(enriched)

    total = len(eval_rows)
    exact = sum(1 for row in eval_rows if row.get("is_correct") == "yes")
    type_correct = sum(1 for row in eval_rows if row.get("info") != "action_fail" and not str(row.get("info", "")).startswith("invalid"))
    parse_valid = sum(1 for row in eval_rows if row.get("parse_method") != "fail")
    episodes = defaultdict(list)
    step_lengths = {}
    for row in eval_rows:
        episodes[row["episode_id"]].append(row)
        step_lengths[row["episode_id"]] = row["step_length"]
    ep_total = 0
    ep_success = 0
    for episode_id, rows in episodes.items():
        if len(rows) != step_lengths[episode_id]:
            continue
        ep_total += 1
        if all(row.get("is_correct") == "yes" for row in rows):
            ep_success += 1

    text_rows = [row for row in eval_rows if simple_decode(row["gold_action"])["action"] == "TYPE"]
    text_correct = sum(1 for row in text_rows if row.get("info") == "type_correct")
    breakdown = {}
    for action, stats in sorted(per_action.items()):
        count = stats["count"]
        breakdown[action] = {
            "count": count,
            "type_acc": stats["type_correct"] / count if count else 0.0,
            "exact_acc": stats["exact_correct"] / count if count else 0.0,
        }
    return {
        "info": {
            "AMS": round(exact / total * 100, 2) if total else 0.0,
            "SR": round(ep_success / ep_total * 100, 2) if ep_total else 0.0,
            "episode_success": ep_success,
            "episode_total": ep_total,
            "total": total,
            "action_type_acc": round(type_correct / total * 100, 2) if total else 0.0,
            "parse_valid_rate": round(parse_valid / total * 100, 2) if total else 0.0,
            "text_acc": round(text_correct / len(text_rows) * 100, 2) if text_rows else 0.0,
            "text_total": len(text_rows),
        },
        "per_action": breakdown,
        "pred": eval_rows,
    }


def build_step_rows(args: argparse.Namespace, data_root: Path, episode_names: Sequence[str]) -> List[Dict[str, Any]]:
    rows = []
    for episode_name in episode_names:
        episode = json.loads(annotation_file(data_root, episode_name).read_text(encoding="utf-8"))
        instruction = episode["task_info"]["instruction"]
        history_actions: List[str] = []
        for step in episode["steps"]:
            low_instruction = step.get("low_level_instruction", "")
            gold_action = decode_gold_action(step["action"], step["info"])
            image_path = screenshot_file(data_root, step["screenshot"])
            prompt = build_prompt(instruction, history_actions, args.level, low_instruction)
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
                    "prompt": prompt,
                    "gold_action": gold_action,
                    "more_info": {
                        "category": episode["task_info"]["category"],
                        "step_length": episode["step_length"],
                        "sam2_bbox": step.get("sam2_bbox", []),
                    },
                }
            )
            history_actions.append(gold_action)
    return rows


def print_step(row: Dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "episode": row["episode_id"],
                "step": row["step"],
                "screenshot": row["screenshot"],
                "raw": row.get("raw_pred", ""),
                "pred_action": row.get("pred_action"),
                "gold_action": row.get("gold_action"),
                "match": row.get("is_correct"),
                "match_info": row.get("info"),
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    args = configure_args(parse_args())
    data_root = args.odyssey_root / "data"
    episode_names = load_episode_names(args, data_root)
    if not episode_names:
        raise RuntimeError("no complete GUI-Odyssey episodes are available")
    rows = build_step_rows(args, data_root, episode_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for row in rows:
            row["raw_pred"] = ""
            row["pred_action"] = row["gold_action"]
            row["ac_action"] = None
            row["parse_method"] = "gold"
        metrics = evaluate_records(rows)
    else:
        processor, model = load_runtime(args)
        last_by_episode: Dict[str, Tuple[str, int]] = {}
        for row_index, row in enumerate(tqdm(rows, desc=f"odyssey:{args.mode}:{args.split}", disable=args.quiet)):
            assistant_prefix = ""
            if args.routing == "oracle":
                next_gold = ""
                if row_index + 1 < len(rows) and rows[row_index + 1]["episode_id"] == row["episode_id"]:
                    next_gold = rows[row_index + 1]["gold_action"]
                assistant_prefix = oracle_route_prefix(row, args.mode, next_gold_action=next_gold)
            elif args.routing == "logit":
                assistant_prefix = logit_route_prefix(args, processor, model, row["prompt"], Path(row["image"]))
            raw = generate_one(args, processor, model, row["prompt"], Path(row["image"]), assistant_prefix=assistant_prefix)
            pred_action, ac_action, parse_method = convert_ac_to_odyssey(raw, args)
            previous_action, repeat_count = last_by_episode.get(row["episode_id"], ("", 0))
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
            last_by_episode[row["episode_id"]] = (pred_action, repeat_count)
            row["raw_pred"] = raw
            row["route_prefix"] = assistant_prefix
            row["routing"] = args.routing
            row["pred_action"] = pred_action
            row["ac_action"] = ac_action
            row["parse_method"] = parse_method

        metrics = evaluate_records(rows)

    predictions_path = args.output_dir / ("predictions_debug.json" if args.debug else "predictions.json")
    results_path = args.output_dir / ("results_debug.json" if args.debug else "results.json")
    predictions_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    results_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.print_steps:
        for row in metrics["pred"][: min(len(metrics["pred"]), 80)]:
            print_step(row)
    print(json.dumps({"predictions": str(predictions_path), "results": str(results_path), **metrics["info"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
