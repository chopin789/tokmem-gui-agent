#!/usr/bin/env python3
"""Build a detailed bad-case report for AC and MobiBench experiments."""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_utils import (
    AC_ACTION_TYPES,
    AC_GT_JSONL,
    EVAL_JSON_DIR,
    EXPERIMENTS_DIR,
    extract_action_json,
    extract_mem_action,
    read_jsonl,
)
from scripts.eval import full_matches, parse_gt_action, type_matches
from scripts.mobibench_agent import import_mobibench_runtime, suppress_stdout


OUT = EXPERIMENTS_DIR / "analysis"
MOBI_OUT = EXPERIMENTS_DIR / "mobibench"
RNG = random.Random(20260531)


def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def short_path(path: str | Path) -> str:
    parts = Path(str(path)).parts
    if len(parts) >= 4:
        return "/".join(parts[-4:])
    return str(path)


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(out)


def fenced_json(obj: Any) -> str:
    return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"


def fenced_text(text: str) -> str:
    return "```text\n" + str(text or "").strip() + "\n```"


def load_predictions(mode: str) -> List[Dict[str, Any]]:
    rows = list(read_jsonl(EXPERIMENTS_DIR / mode / "predictions" / "ac_high_predictions.jsonl"))
    rows.sort(key=lambda row: int(row.get("metadata", {}).get("source_index", 0)))
    return rows


def classify_ac(pred_row: Dict[str, Any], gt_action: Dict[str, Any]) -> Dict[str, Any]:
    action, parse_method = extract_action_json(pred_row.get("pred", ""))
    if not action or not action.get("action_type"):
        return {
            "bucket": "parse_fail",
            "action": None,
            "parse_method": parse_method,
            "type_correct": False,
            "full_correct": False,
        }
    if not type_matches(gt_action, action):
        return {
            "bucket": "action_type_wrong",
            "action": action,
            "parse_method": parse_method,
            "type_correct": False,
            "full_correct": False,
        }
    full = full_matches(pred_row.get("prompt", ""), gt_action, action)
    return {
        "bucket": "correct" if full else "coord_wrong",
        "action": action,
        "parse_method": parse_method,
        "type_correct": True,
        "full_correct": full,
    }


def parse_a11y_tree(prompt: str) -> Dict[str, str]:
    marker = "Accessibility tree: "
    if marker not in prompt:
        return {}
    text = prompt.split(marker, 1)[1].split("\n\nPlease", 1)[0].strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def parse_center(value: str) -> Optional[Tuple[float, float]]:
    if not isinstance(value, str):
        return None
    match = re.search(r"\(([-0-9.]+),\s*([-0-9.]+)\)", value)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2))


def target_a11y_hint(prompt: str, gt_action: Dict[str, Any]) -> Dict[str, Any]:
    gt_type = gt_action.get("action_type")
    if gt_type == "open_app":
        return {"target": "app", "app_name": gt_action.get("app_name")}
    if gt_type in {"scroll", "wait", "navigate_back"}:
        return {"target": gt_type, "note": "no coordinate target"}
    x = gt_action.get("x")
    y = gt_action.get("y")
    if x is None or y is None:
        return {"target": gt_type, "note": "gold action has no x/y"}
    tree = parse_a11y_tree(prompt)
    best = None
    for key, value in tree.items():
        center = parse_center(value)
        if center is None:
            continue
        dist = math.hypot(float(x) - center[0], float(y) - center[1])
        if best is None or dist < best["distance_px"]:
            best = {"text": key, "center": center, "distance_px": dist}
    if best is None:
        return {"target": gt_type, "note": "empty or unparsable a11y tree"}
    best["distance_px"] = round(best["distance_px"], 2)
    return best


def sample_indices(indices: Sequence[int], k: int = 3) -> List[int]:
    indices = list(indices)
    if len(indices) <= k:
        return indices
    return RNG.sample(indices, k)


def ac_case_block(
    idx: int,
    title: str,
    gt_actions: Sequence[Dict[str, Any]],
    eval_rows: Sequence[Dict[str, Any]],
    tok_rows: Sequence[Dict[str, Any]],
    lora_rows: Sequence[Dict[str, Any]],
    tok_cls: Sequence[Dict[str, Any]],
    lora_cls: Sequence[Dict[str, Any]],
) -> str:
    gt = gt_actions[idx]
    eval_prompt = eval_rows[idx]["conversations"][0]["value"]
    tok_raw = tok_rows[idx].get("raw_pred") or tok_rows[idx].get("pred")
    lora_raw = lora_rows[idx].get("raw_pred") or lora_rows[idx].get("pred")
    mem = extract_mem_action(tok_raw or "") or str(tok_rows[idx].get("tokmem_pred") or "")
    body = [
        f"#### {title} idx={idx} image={Path(eval_rows[idx].get('image', tok_rows[idx].get('image_id', ''))).name}",
        f"- gold_type: `{gt.get('action_type')}`",
        f"- tokmem_bucket: `{tok_cls[idx]['bucket']}`; lora_bucket: `{lora_cls[idx]['bucket']}`",
        f"- tokmem_mem: `{mem}`",
        "- gold action:",
        fenced_json(gt),
        "- target a11y hint:",
        fenced_json(target_a11y_hint(eval_prompt, gt)),
        "- tokmem full output:",
        fenced_text(tok_raw),
        "- lora full output:",
        fenced_text(lora_raw),
    ]
    return "\n".join(body)


def build_ac_section() -> Tuple[str, Dict[str, Any]]:
    tok_rows = load_predictions("tokmem")
    lora_rows = load_predictions("lora")
    gt_records = list(read_jsonl(AC_GT_JSONL))[: len(tok_rows)]
    eval_rows = list(read_jsonl(EVAL_JSON_DIR / "ac_high_processing.jsonl"))[: len(tok_rows)]
    gt_actions = [parse_gt_action(row) for row in gt_records]
    n = len(gt_actions)
    tok_cls = [classify_ac(pred, gt) for pred, gt in zip(tok_rows, gt_actions)]
    lora_cls = [classify_ac(pred, gt) for pred, gt in zip(lora_rows, gt_actions)]

    tok_fail_lora_ok = [
        idx for idx in range(n) if (not tok_cls[idx]["full_correct"]) and lora_cls[idx]["full_correct"]
    ]
    bucketed: Dict[str, List[int]] = defaultdict(list)
    for idx in tok_fail_lora_ok:
        gt_type = gt_actions[idx].get("action_type")
        route = extract_mem_action(tok_rows[idx].get("raw_pred", "") or tok_rows[idx].get("pred", ""))
        if tok_cls[idx]["bucket"] == "parse_fail":
            bucket = "parse_fail"
        elif route != gt_type:
            bucket = "routing_wrong"
        elif not tok_cls[idx]["type_correct"]:
            bucket = "action_type_wrong"
        else:
            bucket = "coord_wrong"
        bucketed[bucket].append(idx)

    tok_ok_lora_fail = [
        idx for idx in range(n) if tok_cls[idx]["full_correct"] and (not lora_cls[idx]["full_correct"])
    ]
    unique_success_by_type = Counter(gt_actions[idx].get("action_type") for idx in tok_ok_lora_fail)

    lowfreq = {}
    for action_type in ["wait", "long_press", "navigate_back"]:
        ids = [
            idx for idx in range(n)
            if gt_actions[idx].get("action_type") == action_type and not tok_cls[idx]["full_correct"]
        ]
        route_wrong = [
            idx for idx in ids
            if extract_mem_action(tok_rows[idx].get("raw_pred", "") or tok_rows[idx].get("pred", "")) != action_type
        ]
        lowfreq[action_type] = {
            "total_gold": sum(1 for gt in gt_actions if gt.get("action_type") == action_type),
            "tokmem_bad": len(ids),
            "routing_wrong": len(route_wrong),
            "routing_correct_but_generation_wrong": len(ids) - len(route_wrong),
            "ids": ids,
        }

    coord_wrong_ids = [idx for idx in range(n) if tok_cls[idx]["bucket"] == "coord_wrong"]
    screen_w, screen_h = 1080, 2400
    coord_distance_ids = []
    in_screen_coord_ids = []
    absurd_coord_ids = []
    dists = []
    dxs = []
    dys = []
    in_screen_dists = []
    in_screen_dxs = []
    in_screen_dys = []
    out_of_screen_pred = 0
    for idx in coord_wrong_ids:
        gt = gt_actions[idx]
        pred = tok_cls[idx]["action"] or {}
        if gt.get("action_type") not in {"click", "long_press"}:
            continue
        try:
            gx, gy = float(gt["x"]), float(gt["y"])
            px, py = float(pred["x"]), float(pred["y"])
        except Exception:
            continue
        dist = math.hypot(px - gx, py - gy)
        coord_distance_ids.append(idx)
        dists.append(dist)
        dxs.append(px - gx)
        dys.append(py - gy)
        pred_in_screen = 0 <= px <= screen_w and 0 <= py <= screen_h
        if pred_in_screen:
            in_screen_coord_ids.append(idx)
            in_screen_dists.append(dist)
            in_screen_dxs.append(px - gx)
            in_screen_dys.append(py - gy)
        else:
            out_of_screen_pred += 1
        if abs(px) > 10000 or abs(py) > 10000:
            absurd_coord_ids.append(idx)

    dist_buckets = Counter()
    for dist in dists:
        if dist < 50:
            dist_buckets["<50px"] += 1
        elif dist < 150:
            dist_buckets["50-150px"] += 1
        elif dist < 300:
            dist_buckets["150-300px"] += 1
        else:
            dist_buckets[">300px"] += 1
    direction_counts = Counter()
    for dx, dy in zip(dxs, dys):
        direction_counts["pred_left_of_gold" if dx < 0 else "pred_right_of_gold"] += 1
        direction_counts["pred_above_gold" if dy < 0 else "pred_below_gold"] += 1
    in_screen_direction_counts = Counter()
    for dx, dy in zip(in_screen_dxs, in_screen_dys):
        in_screen_direction_counts["pred_left_of_gold" if dx < 0 else "pred_right_of_gold"] += 1
        in_screen_direction_counts["pred_above_gold" if dy < 0 else "pred_below_gold"] += 1

    lines = ["## 一、AC bad case 分析"]
    lines += [
        "### 1. TokMem 特有失败：TokMem 错但 LoRA 对",
        f"- 总数: **{len(tok_fail_lora_ok)} / {n} ({pct(len(tok_fail_lora_ok) / n)})**",
        md_table(
            ["failure_bucket", "count", "rate_of_all", "rate_within_subset"],
            [
                [bucket, len(bucketed[bucket]), pct(len(bucketed[bucket]) / n), pct(len(bucketed[bucket]) / max(1, len(tok_fail_lora_ok)))]
                for bucket in ["routing_wrong", "action_type_wrong", "coord_wrong", "parse_fail"]
            ],
        ),
    ]
    for bucket in ["routing_wrong", "action_type_wrong", "coord_wrong", "parse_fail"]:
        lines.append(f"#### {bucket} sampled cases")
        for idx in sample_indices(bucketed[bucket], 3):
            lines.append(ac_case_block(idx, bucket, gt_actions, eval_rows, tok_rows, lora_rows, tok_cls, lora_cls))

    lines += [
        "### 2. TokMem 独有成功：TokMem 对但 LoRA 错",
        f"- 总数: **{len(tok_ok_lora_fail)} / {n} ({pct(len(tok_ok_lora_fail) / n)})**",
        "- 按 gold action_type 分布:",
        md_table(
            ["action_type", "count", "rate_within_unique_success"],
            [
                [action_type, count, pct(count / max(1, len(tok_ok_lora_fail)))]
                for action_type, count in unique_success_by_type.most_common()
            ],
        ),
        f"- type 动作占比: **{unique_success_by_type.get('type', 0)} / {len(tok_ok_lora_fail)} ({pct(unique_success_by_type.get('type', 0) / max(1, len(tok_ok_lora_fail)))})**",
    ]
    for idx in sample_indices(tok_ok_lora_fail, 3):
        lines.append(ac_case_block(idx, "tokmem_unique_success", gt_actions, eval_rows, tok_rows, lora_rows, tok_cls, lora_cls))

    lines += [
        "### 3. 低频动作深挖：wait / long_press / navigate_back",
        md_table(
            ["gold_action_type", "total_gold", "tokmem_bad", "routing_wrong", "routing_correct_but_generation_wrong"],
            [
                [a, lowfreq[a]["total_gold"], lowfreq[a]["tokmem_bad"], lowfreq[a]["routing_wrong"], lowfreq[a]["routing_correct_but_generation_wrong"]]
                for a in ["wait", "long_press", "navigate_back"]
            ],
        ),
    ]
    for action_type in ["wait", "long_press", "navigate_back"]:
        lines.append(f"#### {action_type} bad cases")
        for idx in sample_indices(lowfreq[action_type]["ids"], 3):
            route = extract_mem_action(tok_rows[idx].get("raw_pred", "") or tok_rows[idx].get("pred", ""))
            verdict = "routing_wrong" if route != action_type else "routing_correct_generation_wrong"
            lines.append(ac_case_block(idx, verdict, gt_actions, eval_rows, tok_rows, lora_rows, tok_cls, lora_cls))

    coord_stats = {
        "tokmem_coord_wrong_total": len(coord_wrong_ids),
        "coordinate_distance_applicable": len(dists),
        "screen_size_assumption": [screen_w, screen_h],
        "pred_out_of_screen": out_of_screen_pred,
        "absurd_coord_abs_gt_10000": len(absurd_coord_ids),
        "pred_in_screen_distance_applicable": len(in_screen_dists),
        "distance_buckets": dict(dist_buckets),
        "mean_dx_pred_minus_gold": statistics.mean(dxs) if dxs else None,
        "mean_dy_pred_minus_gold": statistics.mean(dys) if dys else None,
        "median_dx_pred_minus_gold": statistics.median(dxs) if dxs else None,
        "median_dy_pred_minus_gold": statistics.median(dys) if dys else None,
        "mean_distance": statistics.mean(dists) if dists else None,
        "median_distance": statistics.median(dists) if dists else None,
        "direction_counts": dict(direction_counts),
        "in_screen_mean_dx_pred_minus_gold": statistics.mean(in_screen_dxs) if in_screen_dxs else None,
        "in_screen_mean_dy_pred_minus_gold": statistics.mean(in_screen_dys) if in_screen_dys else None,
        "in_screen_median_dx_pred_minus_gold": statistics.median(in_screen_dxs) if in_screen_dxs else None,
        "in_screen_median_dy_pred_minus_gold": statistics.median(in_screen_dys) if in_screen_dys else None,
        "in_screen_mean_distance": statistics.mean(in_screen_dists) if in_screen_dists else None,
        "in_screen_median_distance": statistics.median(in_screen_dists) if in_screen_dists else None,
        "in_screen_direction_counts": dict(in_screen_direction_counts),
    }
    lines += [
        "### 4. Coord 错误模式",
        f"- TokMem type_correct 但 full/coord 错的样本: **{len(coord_wrong_ids)}**",
        f"- 其中 click/long_press 且可计算坐标距离的样本: **{len(dists)}**",
        f"- 预测坐标落在 1080x2400 屏幕外: **{out_of_screen_pred} / {len(dists)} ({pct(out_of_screen_pred / max(1, len(dists)))})**；绝对值大于 10000 的离谱坐标: **{len(absurd_coord_ids)}**",
        md_table(
            ["distance_bucket", "count", "rate_in_coord_distance_subset"],
            [[bucket, dist_buckets[bucket], pct(dist_buckets[bucket] / max(1, len(dists)))] for bucket in ["<50px", "50-150px", "150-300px", ">300px"]],
        ),
        f"- 全量中位偏移 dx: **{coord_stats['median_dx_pred_minus_gold']:.2f}px**; dy: **{coord_stats['median_dy_pred_minus_gold']:.2f}px**；全量中位距离: **{coord_stats['median_distance']:.2f}px**" if dists else "- 无可计算坐标距离样本。",
        f"- 屏幕内鲁棒子集: **{len(in_screen_dists)}**；平均偏移 dx=**{coord_stats['in_screen_mean_dx_pred_minus_gold']:.2f}px**, dy=**{coord_stats['in_screen_mean_dy_pred_minus_gold']:.2f}px**；中位偏移 dx=**{coord_stats['in_screen_median_dx_pred_minus_gold']:.2f}px**, dy=**{coord_stats['in_screen_median_dy_pred_minus_gold']:.2f}px**；中位距离=**{coord_stats['in_screen_median_distance']:.2f}px**" if in_screen_dists else "",
        "- 全量方向计数: " + json.dumps(coord_stats["direction_counts"], ensure_ascii=False),
        "- 屏幕内方向计数: " + json.dumps(coord_stats["in_screen_direction_counts"], ensure_ascii=False),
    ]
    def coord_dist(idx: int) -> float:
        pred = tok_cls[idx]["action"] or {}
        return math.hypot(float(pred["x"]) - float(gt_actions[idx]["x"]), float(pred["y"]) - float(gt_actions[idx]["y"]))

    example_ids: List[int] = []
    if absurd_coord_ids:
        example_ids.append(max(absurd_coord_ids, key=coord_dist))
    large_in_screen = [idx for idx in in_screen_coord_ids if coord_dist(idx) > 300]
    if large_in_screen:
        large_in_screen.sort(key=coord_dist)
        example_ids.append(large_in_screen[len(large_in_screen) // 2])
    near_miss = [idx for idx in in_screen_coord_ids if coord_dist(idx) < 50]
    if near_miss:
        example_ids.append(near_miss[0])
    for idx in sorted(coord_distance_ids, key=coord_dist, reverse=True):
        if len(example_ids) >= 3:
            break
        if idx not in example_ids:
            example_ids.append(idx)

    for idx in example_ids[:3]:
        gt = gt_actions[idx]
        pred = tok_cls[idx]["action"] or {}
        dist = math.hypot(float(pred["x"]) - float(gt["x"]), float(pred["y"]) - float(gt["y"]))
        lines.append(f"#### coord typical idx={idx} dist={dist:.2f}px image={Path(eval_rows[idx].get('image', '')).name}")
        lines.append(f"- gold_xy: ({gt.get('x')}, {gt.get('y')}); pred_xy: ({pred.get('x')}, {pred.get('y')}); dx={float(pred['x']) - float(gt['x']):.2f}; dy={float(pred['y']) - float(gt['y']):.2f}")
        lines.append(f"- tokmem_mem: `{extract_mem_action(tok_rows[idx].get('raw_pred', ''))}`")
        lines.append("- target a11y hint:")
        lines.append(fenced_json(target_a11y_hint(eval_rows[idx]["conversations"][0]["value"], gt)))
        lines.append("- tokmem output:")
        lines.append(fenced_text(tok_rows[idx].get("raw_pred") or tok_rows[idx].get("pred")))

    stats = {
        "n": n,
        "tokmem_fail_lora_correct": len(tok_fail_lora_ok),
        "tokmem_fail_lora_correct_buckets": {bucket: len(bucketed[bucket]) for bucket in ["routing_wrong", "action_type_wrong", "coord_wrong", "parse_fail"]},
        "tokmem_correct_lora_fail": len(tok_ok_lora_fail),
        "tokmem_unique_success_by_type": dict(unique_success_by_type),
        "lowfreq": {k: {kk: vv for kk, vv in v.items() if kk != "ids"} for k, v in lowfreq.items()},
        "coord_stats": coord_stats,
    }
    return "\n\n".join(line for line in lines if line != ""), stats


class FsmCache:
    def __init__(self):
        self.build_app_fsm, _ = import_mobibench_runtime()
        self.cache: Dict[Tuple[str, str], Any] = {}

    def get(self, app: str, task_type: str) -> Any:
        key = (app, task_type)
        if key not in self.cache:
            with suppress_stdout(True):
                fsm = self.build_app_fsm(app=app, task=task_type, data_path=str(ROOT / "MobiBench/data"))
                fsm._reset()
            self.cache[key] = fsm
        return self.cache[key]


def bbox_hit_for_step(fsm: Any, step: Dict[str, Any]) -> Dict[str, Any]:
    action = step.get("mobibench_action") or {}
    if action.get("action") != "click":
        return {"bbox_hit": "n/a", "matched_bbox": None}
    params = action.get("parameters") or {}
    x, y = params.get("position_x"), params.get("position_y")
    state = fsm.hash_map.get(step.get("prev_img"))
    if state is None:
        return {"bbox_hit": False, "matched_bbox": None, "note": "prev state not found"}
    for bbox, target in state.map_info.get("click", {}).items():
        if bbox == "unknown" or not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
            continue
        if bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]:
            return {"bbox_hit": True, "matched_bbox": list(bbox), "target_img": short_path(target)}
    return {"bbox_hit": False, "matched_bbox": None}


def load_mobi_rows(mode: str) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in (MOBI_OUT / mode / "base_split" / "task_results.jsonl").open(encoding="utf-8")
        if line.strip()
    ]


def mobi_step_lines(row: Dict[str, Any], cache: FsmCache) -> List[str]:
    fsm = cache.get(row["app"], row["task_type"])
    lines = [
        f"### {row['task_id']}",
        f"- instruction: {row['instruction']}",
        f"- success: {row['success']}; steps: {row['steps']}; SMR: {pct(row['state_matching_rate'])}; final_label: {row.get('final_label')}",
    ]
    for step in row.get("trace", []):
        hit = bbox_hit_for_step(fsm, step)
        lines += [
            f"\nStep {step.get('step')}",
            f"- screenshot: {short_path(step.get('prev_img', ''))} -> {short_path(step.get('new_img', ''))}",
            f"- state: {step.get('prev_label')} -> {step.get('new_label')}",
            f"- bbox_hit: `{hit.get('bbox_hit')}`; matched_bbox: `{hit.get('matched_bbox')}`",
            "- raw_output:",
            fenced_text(step.get("raw_output", "")),
            "- converted_action:",
            fenced_json(step.get("mobibench_action")),
        ]
        if step.get("stopped"):
            lines.append("- stopped: true")
    return lines


def classify_mobi_failure(row: Dict[str, Any], cache: FsmCache) -> Tuple[str, str]:
    fsm = cache.get(row["app"], row["task_type"])
    trace = row.get("trace") or []
    if not trace:
        return "其他", "empty trace"
    for step in trace:
        action = step.get("mobibench_action") or {}
        if step.get("stopped"):
            return "done 时机错误", f"stopped at {step.get('prev_label')} before DONE"
        no_progress = step.get("prev_img") == step.get("new_img") or step.get("prev_label") == step.get("new_label")
        if no_progress:
            if action.get("action") == "click":
                hit = bbox_hit_for_step(fsm, step)
                if hit.get("bbox_hit") is False:
                    return "坐标偏移（点错位置）", f"step {step.get('step')} click missed all FSM bboxes"
            if action.get("action") in {"swipe", "input", "wait", "back", "home"}:
                return "action type 错（该 swipe/input 却 click 或反之）", f"step {step.get('step')} {action.get('action')} did not match expected transition"
            if not (step.get("ac_action") or {}).get("action_type"):
                return "其他", f"step {step.get('step')} parse/action schema failed"
    if re.search(r"[\u4e00-\u9fff]", row.get("instruction", "")):
        return "语言/UI 识别失败（不认识中文界面）", "Chinese UI task with path deviation and no clear bbox miss"
    return "其他", "multi-step strategy drift"


def expected_action_types_for_step(fsm: Any, step: Dict[str, Any]) -> set[str]:
    state = fsm.hash_map.get(step.get("prev_img"))
    if state is None:
        return set()
    expected = set()
    for key in ["click", "swipe", "input", "wait"]:
        if state.map_info.get(key):
            expected.add(key)
    return expected


def mobi_action_bias(rows: Sequence[Dict[str, Any]], cache: FsmCache) -> Dict[str, Any]:
    converted = Counter()
    mem = Counter()
    click_when_only_nonclick = 0
    only_nonclick_total = 0
    expected_counter = Counter()
    for row in rows:
        fsm = cache.get(row["app"], row["task_type"])
        for step in row.get("trace", []):
            action = (step.get("mobibench_action") or {}).get("action")
            converted[action] += 1
            route = extract_mem_action(step.get("raw_output", ""))
            if route:
                mem[route] += 1
            expected = expected_action_types_for_step(fsm, step)
            for item in expected:
                expected_counter[item] += 1
            if expected and "click" not in expected:
                only_nonclick_total += 1
                if action == "click":
                    click_when_only_nonclick += 1
    return {
        "converted_action_counts": dict(converted),
        "mem_token_counts": dict(mem),
        "expected_action_type_counts": dict(expected_counter),
        "click_when_expected_only_nonclick": click_when_only_nonclick,
        "expected_only_nonclick_steps": only_nonclick_total,
        "click_when_expected_only_nonclick_rate": click_when_only_nonclick / only_nonclick_total if only_nonclick_total else 0.0,
    }


def build_mobibench_section() -> Tuple[str, Dict[str, Any]]:
    rows = {mode: load_mobi_rows(mode) for mode in ["base", "lora", "tokmem"]}
    by_id = {mode: {row["task_id"]: row for row in mode_rows} for mode, mode_rows in rows.items()}
    cache = FsmCache()

    success_ids = ["网易云音乐/type3/0", "酷狗音乐/type2/0", "饿了么/type4/0"]
    lines = ["## 二、MobiBench bad case 分析", "### 5. LoRA 成功任务逐步日志"]
    for task_id in success_ids:
        lines.extend(mobi_step_lines(by_id["lora"][task_id], cache))
    lines.append("#### 成功原因总结")
    lines.append("- 三个任务都非常短，分别为 1/1/2 步。")
    lines.append("- 动作类型几乎全是 click，没有长链路输入、滚动或返回。")
    lines.append("- LoRA 输出的坐标都直接落入当前 FSM 的 click bbox；没有依赖 target_element grounding。")

    near = [row for row in rows["lora"] if (not row["success"]) and row["state_matching_rate"] > 0.5]
    near.sort(key=lambda row: row["state_matching_rate"], reverse=True)
    lines += [
        "### 6. LoRA 差一点成功的任务",
        f"- State Matching Rate > 50% 且失败的任务数: **{len(near)}**",
    ]
    near_details = []
    for row in near[:3]:
        category, reason = classify_mobi_failure(row, cache)
        near_details.append({"task_id": row["task_id"], "smr": row["state_matching_rate"], "category": category, "reason": reason})
        lines.append(f"#### near-success {row['task_id']} category={category}")
        lines.append(f"- reason: {reason}")
        lines.extend(mobi_step_lines(row, cache))
    if not near:
        lines.append("- 没有满足 SMR > 50% 但最终失败的 LoRA 任务。")

    ids = sorted(by_id["base"].keys())
    gt = []
    lt = []
    eq = []
    diffs = []
    for task_id in ids:
        base_smr = by_id["base"][task_id]["state_matching_rate"]
        tok_smr = by_id["tokmem"][task_id]["state_matching_rate"]
        if tok_smr > base_smr:
            gt.append(task_id)
        elif tok_smr < base_smr:
            lt.append(task_id)
        else:
            eq.append(task_id)
        diffs.append((base_smr - tok_smr, task_id, base_smr, tok_smr))
    diffs.sort(reverse=True)
    base_bias = mobi_action_bias(rows["base"], cache)
    tok_bias = mobi_action_bias(rows["tokmem"], cache)
    worse_ids = {task_id for _, task_id, _, _ in diffs if task_id in lt}
    tok_worse_bias = mobi_action_bias([by_id["tokmem"][task_id] for task_id in worse_ids], cache)

    lines += [
        "### 7. TokMem vs Base 在 MobiBench 上的对比",
        md_table(
            ["comparison", "count"],
            [["tokmem_smr > base_smr", len(gt)], ["tokmem_smr < base_smr", len(lt)], ["equal", len(eq)]],
        ),
        "- 全量 action 分布:",
        fenced_json({"base": base_bias, "tokmem": tok_bias}),
        "- TokMem 比 Base 更差任务集合上的 TokMem action/routing 分布:",
        fenced_json(tok_worse_bias),
        "- routing 偏向 click 的假设：**不成立**。TokMem 全量 mem token 中 `<MEM_scroll>` 多于 `<MEM_click>`，转换后 action 也以 swipe/wait 为主；在 TokMem 比 Base 更差的任务里，FSM 当前状态可用转移全部是 click，但 TokMem 多次 route 到 scroll/swipe，主要问题更像是 scroll 过度触发和 click grounding 缺失，而不是 click 过多。",
    ]
    lines.append("#### TokMem 明显更差的 3 个任务")
    for diff, task_id, base_smr, tok_smr in diffs[:3]:
        lines.append(f"### diff task {task_id}: base_smr={pct(base_smr)} tokmem_smr={pct(tok_smr)} gap={pct(diff)}")
        lines.append("#### base trace")
        lines.extend(mobi_step_lines(by_id["base"][task_id], cache))
        lines.append("#### tokmem trace")
        lines.extend(mobi_step_lines(by_id["tokmem"][task_id], cache))

    stats = {
        "lora_success_ids": success_ids,
        "lora_near_success_count": len(near),
        "lora_near_success_top3": near_details,
        "tokmem_vs_base": {"tokmem_gt_base": len(gt), "tokmem_lt_base": len(lt), "equal": len(eq)},
        "base_action_bias": base_bias,
        "tokmem_action_bias": tok_bias,
        "tokmem_worse_task_bias": tok_worse_bias,
        "tokmem_worse_top3": [
            {"task_id": task_id, "base_smr": base_smr, "tokmem_smr": tok_smr, "gap": diff}
            for diff, task_id, base_smr, tok_smr in diffs[:3]
        ],
    }
    return "\n\n".join(lines), stats


def build_summary(ac_stats: Dict[str, Any], mobi_stats: Dict[str, Any]) -> str:
    click_hint = (
        "- **拆分 click token**：AC 的 TokMem 特有失败里 coord_wrong 占比较高，MobiBench 也大量表现为 click 坐标未命中 bbox。"
        " 这说明单个 `<MEM_click>` 同时承担“找入口 / 点列表项 / 点按钮 / 点文本 / 点底部 tab”等多种角色，建议拆成"
        " `<MEM_click_nav>`、`<MEM_click_text>`、`<MEM_click_button>`、`<MEM_click_list_item>` 等。"
    )
    role_hint = (
        "- **增加 role token**：wait / navigate_back / long_press 的 routing 很差，且 MobiBench 中模型常把任务理解成“已完成”或重复同一动作。"
        " 建议加入状态角色 token，例如 `<ROLE_start>`、`<ROLE_search_box>`、`<ROLE_result_list>`、`<ROLE_confirm>`、`<ROLE_done_check>`，"
        " 把动作类型选择和当前 UI 角色绑定起来。"
    )
    param_hint = (
        "- **参数 token 或坐标约束**：TokMem 能改善格式和 action type，但坐标/参数仍落后 LoRA；需要把坐标生成从动作 token 中解耦，"
        " 加入 bbox/element-aware 的训练目标，或在解码后用 a11y/视觉 grounding 校正坐标。"
    )
    route_hint = (
        "- **低频动作重采样**：wait、long_press、navigate_back 在 AC 中 route accuracy 很低；训练时应对低频动作做过采样或引入 contrastive routing loss。"
    )
    return "\n\n".join([
        "## 三、汇总与 token 设计启示",
        "### 根因总结",
        f"- AC: TokMem 错但 LoRA 对的样本数为 **{ac_stats['tokmem_fail_lora_correct']}**；主要应关注 routing、action type 与坐标/参数三类错误的组合。",
        f"- AC: TokMem 对但 LoRA 错的样本数为 **{ac_stats['tokmem_correct_lora_fail']}**；其中 type 动作占 **{ac_stats['tokmem_unique_success_by_type'].get('type', 0)}** 个。",
        f"- MobiBench: TokMem 相比 Base，SMR 更高/更低/持平任务数分别为 **{mobi_stats['tokmem_vs_base']['tokmem_gt_base']} / {mobi_stats['tokmem_vs_base']['tokmem_lt_base']} / {mobi_stats['tokmem_vs_base']['equal']}**。",
        "- MobiBench: LoRA 成功样本都属于短链路、单一 click、bbox 命中明确的任务；长链路中文 UI、搜索输入和滚动任务仍不稳定。",
        "### 设计启示",
        click_hint,
        role_hint,
        param_hint,
        route_hint,
    ])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ac_md, ac_stats = build_ac_section()
    mobi_md, mobi_stats = build_mobibench_section()
    summary_md = build_summary(ac_stats, mobi_stats)
    report = "\n\n".join([
        "# AC 与 MobiBench Bad Case 详细分析",
        ac_md,
        mobi_md,
        summary_md,
    ])
    (OUT / "bad_case_report.md").write_text(report + "\n", encoding="utf-8")
    (OUT / "bad_case_report.json").write_text(
        json.dumps({"ac": ac_stats, "mobibench": mobi_stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "report": str(OUT / "bad_case_report.md"),
        "json": str(OUT / "bad_case_report.json"),
        "ac_tokmem_fail_lora_correct": ac_stats["tokmem_fail_lora_correct"],
        "ac_tokmem_correct_lora_fail": ac_stats["tokmem_correct_lora_fail"],
        "mobi_lora_near_success": mobi_stats["lora_near_success_count"],
        "mobi_tokmem_vs_base": mobi_stats["tokmem_vs_base"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
