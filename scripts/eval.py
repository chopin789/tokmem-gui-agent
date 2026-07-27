#!/usr/bin/env python3
"""Evaluate AC prediction JSONL with the official script plus extra diagnostics."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data_utils import (
    AC_ACTION_TYPES,
    AC_EVAL_SCRIPT,
    AC_GT_JSONL,
    AC_HIGH_JSONL,
    AC_LOW_JSONL,
    EVAL_ROOT,
    EXPERIMENTS_DIR,
    extract_action_json,
    extract_mem_action,
    extract_mem_role,
    read_jsonl,
)
from scripts.auto_label import consecutive_scroll_lengths, next_context, route_label_for_record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["base", "lora", "tokmem", "flat12", "bank12"], required=True)
    parser.add_argument("--eval_split", "--split", dest="eval_split", choices=["ac_high", "ac_low", "all"], default="all")
    parser.add_argument("--prediction_file", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--skip_official", action="store_true")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def configure_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.eval_split == "all":
        return args
    if args.prediction_file is None:
        suffix = "_debug" if args.debug else ""
        args.prediction_file = (
            EXPERIMENTS_DIR / args.mode / "predictions" / f"{args.eval_split}_predictions{suffix}.jsonl"
        )
    if args.output_dir is None:
        args.output_dir = EXPERIMENTS_DIR / args.mode
    if args.debug:
        args.skip_official = True
    return args


def calculate_f1(predicted: str, ground_truth: str) -> float:
    pred_tokens = set((predicted or "").lower().split())
    gt_tokens = set((ground_truth or "").lower().split())
    if not pred_tokens or not gt_tokens:
        return 0.0
    common = pred_tokens.intersection(gt_tokens)
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def parse_gt_action(gt_record: Dict[str, Any]) -> Dict[str, Any]:
    target = gt_record["conversations"][1]["value"]
    return json.loads(target.split("actions:\n", 1)[1])


def route_labels_for_records(records: List[Dict[str, Any]]) -> List[Any]:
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


def type_matches(gt_action: Dict[str, Any], pred_action: Dict[str, Any]) -> bool:
    gt_type = gt_action.get("action_type")
    pred_type = pred_action.get("action_type")
    return gt_type == pred_type or (gt_type == "type" and pred_type == "input_text")


def full_matches(prompt: str, gt_action: Dict[str, Any], pred_action: Dict[str, Any]) -> bool:
    gt_type = gt_action.get("action_type")
    pred_type = pred_action.get("action_type")
    if not type_matches(gt_action, pred_action):
        return False
    if gt_type in {"click", "long_press"}:
        try:
            pred_x, pred_y = int(pred_action["x"]), int(pred_action["y"])
            gt_x, gt_y = int(gt_action["x"]), int(gt_action["y"])
        except Exception:
            return False
        threshold = math.sqrt((1080 * 0.14) ** 2 + (2400 * 0.14) ** 2)
        return math.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2) <= threshold
    if gt_type == "type" and pred_type in {"type", "input_text"}:
        return gt_action.get("text") == pred_action.get("text") or calculate_f1(
            str(pred_action.get("text", "")), str(gt_action.get("text", ""))
        ) > 0.5
    if gt_type == "scroll":
        if "Scroll up" in prompt and pred_action.get("direction") == "up":
            return True
        if "Scroll down" in prompt and pred_action.get("direction") == "down":
            return True
        return pred_action == gt_action
    return pred_action == gt_action


def trajectory_key(gt_record: Dict[str, Any], fallback_index: int) -> str:
    image = str(gt_record.get("image", ""))
    match = re.search(r"episode_(\d+)_screenshot_\d+", image)
    if match:
        return match.group(1)
    return f"row_{fallback_index}"


def safe_rate(num: int, den: int) -> Optional[float]:
    return None if den == 0 else num / den


def extra_metrics(
    predictions: List[Dict[str, Any]],
    gt_records: List[Dict[str, Any]],
    mode: str,
    route_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    totals = defaultdict(int)
    valid = defaultdict(int)
    type_match = defaultdict(int)
    full_match = defaultdict(int)
    family_routing_total = 0
    family_routing_correct = 0
    role_routing_total = 0
    role_routing_correct = 0
    pair_routing_total = 0
    pair_routing_correct = 0
    error_buckets = defaultdict(int)
    per_action_buckets: Dict[str, Any] = defaultdict(lambda: defaultdict(int))
    trajectory_success: Dict[str, bool] = {}
    route_labels = route_labels_for_records(route_records or []) if route_records else []

    for row_index, (pred_record, gt_record) in enumerate(zip(predictions, gt_records)):
        gt_action = parse_gt_action(gt_record)
        gt_type = gt_action.get("action_type", "unknown")
        totals[gt_type] += 1
        totals["overall"] += 1
        traj_id = trajectory_key(gt_record, row_index)
        trajectory_success.setdefault(traj_id, True)

        pred_action, parse_method = extract_action_json(pred_record.get("pred", ""))
        if pred_action and pred_action.get("action_type"):
            valid[gt_type] += 1
            valid["overall"] += 1
            is_type_match = type_matches(gt_action, pred_action)
            if is_type_match:
                type_match[gt_type] += 1
                type_match["overall"] += 1
            is_full_match = full_matches(pred_record.get("prompt", ""), gt_action, pred_action)
            if is_full_match:
                full_match[gt_type] += 1
                full_match["overall"] += 1
                error_buckets["correct"] += 1
                per_action_buckets[gt_type]["correct"] += 1
            else:
                trajectory_success[traj_id] = False
                if is_type_match:
                    error_buckets["coord_wrong"] += 1
                    per_action_buckets[gt_type]["coord_wrong"] += 1
                else:
                    error_buckets["action_type_wrong"] += 1
                    per_action_buckets[gt_type]["action_type_wrong"] += 1
        else:
            trajectory_success[traj_id] = False
            error_buckets["parse_fail"] += 1
            per_action_buckets[gt_type]["parse_fail"] += 1

        if mode in {"tokmem", "flat12", "bank12"}:
            mem_action = extract_mem_action(pred_record.get("raw_pred", "") or pred_record.get("pred", ""))
            mem_role = extract_mem_role(pred_record.get("raw_pred", "") or pred_record.get("pred", ""))
            label = route_labels[row_index] if row_index < len(route_labels) else None
            gold_family = label.family if label is not None else gt_type
            gold_role = label.role if label is not None else None
            if mem_action is not None:
                family_routing_total += 1
                if mem_action == gold_family:
                    family_routing_correct += 1
            elif parse_method != "fail":
                family_routing_total += 1
            if gold_role is not None:
                role_routing_total += 1
                pair_routing_total += 1
                if mem_role == gold_role:
                    role_routing_correct += 1
                if mem_action == gold_family and mem_role == gold_role:
                    pair_routing_correct += 1

    action_breakdown: Dict[str, Any] = {}
    for action_type in list(AC_ACTION_TYPES) + ["overall"]:
        action_breakdown[action_type] = {
            "total": totals[action_type],
            "parse_valid": valid[action_type],
            "parse_valid_rate": safe_rate(valid[action_type], totals[action_type]),
            "type_match": type_match[action_type],
            "type_accuracy": safe_rate(type_match[action_type], totals[action_type]),
            "full_match": full_match[action_type],
            "full_accuracy": safe_rate(full_match[action_type], totals[action_type]),
            "error_buckets": dict(per_action_buckets[action_type]),
        }

    return {
        "num_predictions": len(predictions),
        "num_ground_truth": len(gt_records),
        "num_scored": min(len(predictions), len(gt_records)),
        "parse_valid_rate": action_breakdown["overall"]["parse_valid_rate"],
        "type_accuracy": action_breakdown["overall"]["type_accuracy"],
        "full_accuracy": action_breakdown["overall"]["full_accuracy"],
        "trajectory_count": len(trajectory_success),
        "trajectory_success": sum(1 for success in trajectory_success.values() if success),
        "traj_success_rate": safe_rate(
            sum(1 for success in trajectory_success.values() if success), len(trajectory_success)
        ),
        "routing_accuracy": safe_rate(family_routing_correct, family_routing_total)
        if mode in {"tokmem", "flat12", "bank12"}
        else None,
        "family_routing_accuracy": safe_rate(family_routing_correct, family_routing_total)
        if mode in {"tokmem", "flat12", "bank12"}
        else None,
        "family_routing_total": family_routing_total if mode in {"tokmem", "flat12", "bank12"} else None,
        "role_routing_accuracy": safe_rate(role_routing_correct, role_routing_total)
        if mode in {"flat12", "bank12"}
        else None,
        "role_routing_total": role_routing_total if mode in {"flat12", "bank12"} else None,
        "pair_routing_accuracy": safe_rate(pair_routing_correct, pair_routing_total)
        if mode in {"flat12", "bank12"}
        else None,
        "pair_routing_total": pair_routing_total if mode in {"flat12", "bank12"} else None,
        "error_buckets": dict(error_buckets),
        "per_action": action_breakdown,
    }


def ensure_official_eval_workbook() -> None:
    workbook_path = EVAL_ROOT / "android_control_eval.xlsx"
    if workbook_path.exists():
        return
    try:
        import openpyxl
    except ImportError:
        return
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.cell(row=1, column=1, value="model")
    sheet.cell(row=1, column=2, value="SR_acc")
    sheet.cell(row=1, column=3, value="Type_acc")
    workbook.save(workbook_path)


def official_eval_env(output_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    if importlib.util.find_spec("openpyxl") is not None:
        ensure_official_eval_workbook()
        return env

    stub_dir = output_dir / "_ac_eval_stubs"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "openpyxl.py").write_text(
        "\n".join(
            [
                "class _Cell:",
                "    def __init__(self, value=None):",
                "        self.value = value",
                "",
                "class _Sheet:",
                "    def __init__(self):",
                "        self.max_row = 1",
                "        self._cells = {}",
                "    def cell(self, row, column, value=None):",
                "        self.max_row = max(self.max_row, row)",
                "        cell = self._cells.setdefault((row, column), _Cell())",
                "        if value is not None:",
                "            cell.value = value",
                "        return cell",
                "",
                "class Workbook:",
                "    def __init__(self):",
                "        self.active = _Sheet()",
                "    def save(self, file_path):",
                "        open(file_path, 'a').close()",
                "",
                "def load_workbook(file_path):",
                "    return Workbook()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (EVAL_ROOT / "android_control_eval.xlsx").touch(exist_ok=True)
    env["PYTHONPATH"] = str(stub_dir) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_official_eval(args: argparse.Namespace) -> Dict[str, Any]:
    score_dir = args.output_dir / "score" / args.eval_split
    score_dir.mkdir(parents=True, exist_ok=True)
    env = official_eval_env(args.output_dir)
    command = [
        args.python,
        str(AC_EVAL_SCRIPT.relative_to(EVAL_ROOT)),
        "--prediction_file_path",
        str(args.prediction_file.resolve()),
        "--output_path",
        str(score_dir.resolve()) + "/",
    ]
    completed = subprocess.run(
        command,
        cwd=EVAL_ROOT,
        check=True,
        text=True,
        capture_output=True,
        env=env,
    )
    return {
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "score_dir": str(score_dir),
    }


def update_results_json(args: argparse.Namespace, result: Dict[str, Any]) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "results.json"
    existing: Dict[str, Any] = {}
    if result_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
    existing[args.eval_split] = result
    result_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    return result_path


def main() -> None:
    args = parse_args()
    if args.eval_split == "all":
        outputs = {}
        for split in ["ac_high", "ac_low"]:
            split_args = argparse.Namespace(**vars(args))
            split_args.eval_split = split
            split_args.prediction_file = None if args.prediction_file is None else args.prediction_file
            split_args = configure_args(split_args)
            outputs[split] = evaluate_one(split_args)
        print(json.dumps(outputs, ensure_ascii=False, indent=2))
        return
    args = configure_args(args)
    print(json.dumps(evaluate_one(args), ensure_ascii=False, indent=2))


def evaluate_one(args: argparse.Namespace) -> Dict[str, Any]:
    predictions = list(read_jsonl(args.prediction_file))
    gt_records = list(read_jsonl(AC_GT_JSONL))[: len(predictions)]
    route_jsonl = AC_HIGH_JSONL if args.eval_split == "ac_high" else AC_LOW_JSONL
    route_records = list(read_jsonl(route_jsonl))[: len(predictions)]
    result: Dict[str, Any] = {
        "mode": args.mode,
        "eval_split": args.eval_split,
        "prediction_file": str(args.prediction_file),
        "official_eval": None,
        "extra_metrics": extra_metrics(predictions, gt_records, args.mode, route_records=route_records),
    }
    if not args.skip_official:
        result["official_eval"] = run_official_eval(args)
    result_path = update_results_json(args, result)
    return {"result_path": str(result_path), "extra_metrics": result["extra_metrics"]}


if __name__ == "__main__":
    main()
