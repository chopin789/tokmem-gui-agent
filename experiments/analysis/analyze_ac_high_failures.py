#!/usr/bin/env python3
"""Failure-mode analysis for AC high-level predictions."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data_utils import (
    AC_ACTION_TYPES,
    AC_GT_JSONL,
    EXPERIMENTS_DIR,
    extract_action_json as eval_extract_action_json,
    read_jsonl,
)
from scripts.eval import full_matches, parse_gt_action, type_matches


MODES = ("base", "tokmem", "lora")
BUCKETS = ("parse_fail", "action_type_wrong", "coord_wrong", "correct")
MEM_TO_ACTION = {f"<MEM_{name}>": name for name in AC_ACTION_TYPES}


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def load_predictions(mode: str) -> List[Dict[str, Any]]:
    path = EXPERIMENTS_DIR / mode / "predictions" / "ac_high_predictions.jsonl"
    rows = list(read_jsonl(path))
    if rows and rows[0].get("metadata", {}).get("source_index") is not None:
        rows.sort(key=lambda row: int(row.get("metadata", {}).get("source_index", 0)))
    return rows


def classify_prediction(pred_row: Dict[str, Any], gt_action: Dict[str, Any]) -> Dict[str, Any]:
    pred_action, parse_method = eval_extract_action_json(pred_row.get("pred", ""))
    if not pred_action or not pred_action.get("action_type"):
        return {
            "bucket": "parse_fail",
            "pred_action": None,
            "pred_action_type": None,
            "parse_method": parse_method,
            "type_correct": False,
            "full_correct": False,
        }

    pred_type = pred_action.get("action_type")
    if not type_matches(gt_action, pred_action):
        return {
            "bucket": "action_type_wrong",
            "pred_action": pred_action,
            "pred_action_type": pred_type,
            "parse_method": parse_method,
            "type_correct": False,
            "full_correct": False,
        }

    full_correct = full_matches(pred_row.get("prompt", ""), gt_action, pred_action)
    return {
        "bucket": "correct" if full_correct else "coord_wrong",
        "pred_action": pred_action,
        "pred_action_type": pred_type,
        "parse_method": parse_method,
        "type_correct": True,
        "full_correct": full_correct,
    }


def write_csv(path: Path, fieldnames: List[str], rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def markdown_table(headers: List[str], rows: Iterable[Iterable[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def main() -> None:
    out_dir = EXPERIMENTS_DIR / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = {mode: load_predictions(mode) for mode in MODES}
    n = len(predictions["base"])
    if n != 7708:
        raise RuntimeError(f"expected 7708 ac_high predictions, got {n}")
    for mode, rows in predictions.items():
        if len(rows) != n:
            raise RuntimeError(f"{mode} prediction count mismatch: {len(rows)} != {n}")

    gt_records = list(read_jsonl(AC_GT_JSONL))[:n]
    gt_actions = [parse_gt_action(record) for record in gt_records]
    gold_types = [action.get("action_type", "unknown") for action in gt_actions]

    per_step: List[Dict[str, Any]] = []
    classified: Dict[str, List[Dict[str, Any]]] = {}
    for mode in MODES:
        classified[mode] = [
            classify_prediction(pred_row, gt_action)
            for pred_row, gt_action in zip(predictions[mode], gt_actions)
        ]

    for idx in range(n):
        row: Dict[str, Any] = {
            "index": idx,
            "question_id": predictions["base"][idx].get("question_id"),
            "image_id": predictions["base"][idx].get("image_id"),
            "gold_action_type": gold_types[idx],
            "gold_action": gt_actions[idx],
        }
        for mode in MODES:
            info = classified[mode][idx]
            row[f"{mode}_bucket"] = info["bucket"]
            row[f"{mode}_pred_action_type"] = info["pred_action_type"]
            row[f"{mode}_pred_action"] = info["pred_action"]
            if mode == "tokmem":
                row["tokmem_route"] = MEM_TO_ACTION.get(predictions[mode][idx].get("tokmem_pred"))
        per_step.append(row)

    bucket_rows: List[Dict[str, Any]] = []
    bucket_summary: Dict[str, Dict[str, Any]] = {}
    for mode in MODES:
        counts = Counter(info["bucket"] for info in classified[mode])
        bucket_summary[mode] = {
            bucket: {"count": counts[bucket], "rate": counts[bucket] / n}
            for bucket in BUCKETS
        }
        for bucket in BUCKETS:
            bucket_rows.append(
                {
                    "mode": mode,
                    "bucket": bucket,
                    "count": counts[bucket],
                    "rate": counts[bucket] / n,
                    "percent": pct(counts[bucket] / n),
                }
            )

    base_parsefail_indices = [
        idx for idx, info in enumerate(classified["base"]) if info["bucket"] == "parse_fail"
    ]
    transition_counts = Counter(classified["tokmem"][idx]["bucket"] for idx in base_parsefail_indices)
    transition_total = len(base_parsefail_indices)
    transition_rows = []
    for bucket in BUCKETS:
        count = transition_counts[bucket]
        transition_rows.append(
            {
                "base_bucket": "parse_fail",
                "tokmem_bucket": bucket,
                "count": count,
                "rate_within_base_parse_fail": count / transition_total if transition_total else None,
                "percent": pct(count / transition_total) if transition_total else "n/a",
            }
        )
    unlock_count = transition_total - transition_counts["parse_fail"]
    direct_fix_count = transition_counts["correct"]

    gap_rows = []
    gap_summary: Dict[str, Dict[str, Any]] = {}
    for mode in ("tokmem", "lora"):
        type_correct = sum(1 for info in classified[mode] if info["type_correct"])
        full_correct = sum(1 for info in classified[mode] if info["full_correct"])
        coord_wrong = sum(1 for info in classified[mode] if info["bucket"] == "coord_wrong")
        coord_accuracy_given_type_correct = full_correct / type_correct if type_correct else None
        gap_summary[mode] = {
            "type_correct": type_correct,
            "full_correct": full_correct,
            "coord_wrong": coord_wrong,
            "type_accuracy": type_correct / n,
            "step_sr": full_correct / n,
            "coord_accuracy_given_type_correct": coord_accuracy_given_type_correct,
        }
        gap_rows.append(
            {
                "mode": mode,
                "type_correct": type_correct,
                "full_correct": full_correct,
                "coord_wrong": coord_wrong,
                "type_accuracy": type_correct / n,
                "type_accuracy_percent": pct(type_correct / n),
                "coord_accuracy_given_type_correct": coord_accuracy_given_type_correct,
                "coord_accuracy_given_type_correct_percent": pct(coord_accuracy_given_type_correct or 0.0),
                "step_sr": full_correct / n,
                "step_sr_percent": pct(full_correct / n),
            }
        )

    gap_decomposition = {
        "lora_minus_tokmem_step_sr": gap_summary["lora"]["step_sr"] - gap_summary["tokmem"]["step_sr"],
        "excess_tokmem_parse_fail_vs_lora": (
            bucket_summary["tokmem"]["parse_fail"]["count"] - bucket_summary["lora"]["parse_fail"]["count"]
        )
        / n,
        "excess_tokmem_action_type_wrong_vs_lora": (
            bucket_summary["tokmem"]["action_type_wrong"]["count"]
            - bucket_summary["lora"]["action_type_wrong"]["count"]
        )
        / n,
        "excess_tokmem_coord_wrong_vs_lora": (
            bucket_summary["tokmem"]["coord_wrong"]["count"] - bucket_summary["lora"]["coord_wrong"]["count"]
        )
        / n,
    }

    per_action_rows: List[Dict[str, Any]] = []
    per_action_summary: Dict[str, Dict[str, Any]] = defaultdict(dict)
    for action_type in AC_ACTION_TYPES:
        indices = [idx for idx, gold_type in enumerate(gold_types) if gold_type == action_type]
        for mode in MODES:
            correct = sum(1 for idx in indices if classified[mode][idx]["bucket"] == "correct")
            total = len(indices)
            rate = correct / total if total else None
            per_action_summary[action_type][mode] = {"correct": correct, "total": total, "step_sr": rate}
            per_action_rows.append(
                {
                    "gold_action_type": action_type,
                    "mode": mode,
                    "correct": correct,
                    "total": total,
                    "step_sr": rate,
                    "step_sr_percent": pct(rate or 0.0),
                }
            )

    routing_matrix: Dict[str, Dict[str, int]] = {
        gold: {pred: 0 for pred in AC_ACTION_TYPES} for gold in AC_ACTION_TYPES
    }
    for idx, gold_type in enumerate(gold_types):
        pred_route = MEM_TO_ACTION.get(predictions["tokmem"][idx].get("tokmem_pred"))
        if gold_type in routing_matrix and pred_route in routing_matrix[gold_type]:
            routing_matrix[gold_type][pred_route] += 1

    routing_rows = [
        {"gold_action_type": gold, **{pred: routing_matrix[gold][pred] for pred in AC_ACTION_TYPES}}
        for gold in AC_ACTION_TYPES
    ]

    routing_error_rows = []
    routing_error_summary = {}
    for gold in AC_ACTION_TYPES:
        total = sum(routing_matrix[gold].values())
        correct = routing_matrix[gold][gold]
        wrong = total - correct
        top_wrong = [
            {"pred_route": pred, "count": count, "rate": count / total if total else None}
            for pred, count in Counter(routing_matrix[gold]).most_common()
            if pred != gold and count
        ][:3]
        routing_error_summary[gold] = {
            "total": total,
            "correct": correct,
            "wrong": wrong,
            "route_accuracy": correct / total if total else None,
            "route_error_rate": wrong / total if total else None,
            "top_wrong": top_wrong,
        }
        routing_error_rows.append(
            {
                "gold_action_type": gold,
                "total": total,
                "correct_route": correct,
                "wrong_route": wrong,
                "route_accuracy": correct / total if total else None,
                "route_accuracy_percent": pct(correct / total) if total else "n/a",
                "route_error_rate": wrong / total if total else None,
                "route_error_percent": pct(wrong / total) if total else "n/a",
                "top_wrong_routes": json.dumps(top_wrong, ensure_ascii=False),
            }
        )

    write_csv(out_dir / "ac_high_bucket_distribution.csv", list(bucket_rows[0].keys()), bucket_rows)
    write_csv(out_dir / "ac_high_base_parsefail_to_tokmem.csv", list(transition_rows[0].keys()), transition_rows)
    write_csv(out_dir / "ac_high_type_coord_gap.csv", list(gap_rows[0].keys()), gap_rows)
    write_csv(out_dir / "ac_high_per_action_step_sr.csv", list(per_action_rows[0].keys()), per_action_rows)
    write_csv(
        out_dir / "ac_high_tokmem_routing_confusion_matrix.csv",
        ["gold_action_type", *AC_ACTION_TYPES],
        routing_rows,
    )
    write_csv(
        out_dir / "ac_high_tokmem_routing_errors.csv",
        list(routing_error_rows[0].keys()),
        routing_error_rows,
    )

    with (out_dir / "ac_high_step_buckets.jsonl").open("w", encoding="utf-8") as f:
        for row in per_step:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "num_steps": n,
        "bucket_summary": bucket_summary,
        "base_parsefail_to_tokmem": {
            "total": transition_total,
            "counts": dict(transition_counts),
            "unlock_count": unlock_count,
            "unlock_rate": unlock_count / transition_total if transition_total else None,
            "direct_fix_count": direct_fix_count,
            "direct_fix_rate": direct_fix_count / transition_total if transition_total else None,
        },
        "type_coord_gap": gap_summary,
        "gap_decomposition_lora_minus_tokmem": gap_decomposition,
        "per_action_step_sr": per_action_summary,
        "tokmem_routing_confusion_matrix": routing_matrix,
        "tokmem_routing_errors": routing_error_summary,
    }
    (out_dir / "ac_high_failure_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    bucket_md_rows = [
        [
            row["mode"],
            row["bucket"],
            row["count"],
            row["percent"],
        ]
        for row in bucket_rows
    ]
    transition_md_rows = [
        [row["tokmem_bucket"], row["count"], row["percent"]]
        for row in transition_rows
    ]
    gap_md_rows = [
        [
            row["mode"],
            row["type_correct"],
            row["type_accuracy_percent"],
            row["coord_accuracy_given_type_correct_percent"],
            row["full_correct"],
            row["step_sr_percent"],
        ]
        for row in gap_rows
    ]
    action_md_rows = []
    for action_type in AC_ACTION_TYPES:
        action_md_rows.append(
            [
                action_type,
                per_action_summary[action_type]["base"]["total"],
                pct(per_action_summary[action_type]["base"]["step_sr"] or 0.0),
                pct(per_action_summary[action_type]["tokmem"]["step_sr"] or 0.0),
                pct(per_action_summary[action_type]["lora"]["step_sr"] or 0.0),
            ]
        )
    route_md_rows = [
        [
            row["gold_action_type"],
            row["total"],
            row["route_accuracy_percent"],
            row["route_error_percent"],
            row["top_wrong_routes"],
        ]
        for row in routing_error_rows
    ]
    matrix_md_rows = [
        [row["gold_action_type"], *[row[col] for col in AC_ACTION_TYPES]]
        for row in routing_rows
    ]

    md = "\n\n".join(
        [
            "# AC High Failure Analysis",
            f"Total steps: {n}",
            "## Error Buckets",
            markdown_table(["mode", "bucket", "count", "rate"], bucket_md_rows),
            "## Base Parse-Fail -> TokMem",
            markdown_table(["tokmem_bucket", "count", "rate within base parse_fail"], transition_md_rows),
            (
                f"Unlock rate: {pct(unlock_count / transition_total if transition_total else 0.0)} "
                f"({unlock_count}/{transition_total}); direct fix rate: "
                f"{pct(direct_fix_count / transition_total if transition_total else 0.0)} "
                f"({direct_fix_count}/{transition_total})."
            ),
            "## TokMem vs LoRA Type/Coord Gap",
            markdown_table(
                [
                    "mode",
                    "type_correct",
                    "type_accuracy",
                    "coord_accuracy_given_type_correct",
                    "full_correct",
                    "Step-SR",
                ],
                gap_md_rows,
            ),
            (
                "LoRA - TokMem Step-SR gap decomposition: "
                f"parse_fail {pct(gap_decomposition['excess_tokmem_parse_fail_vs_lora'])}, "
                f"action_type_wrong {pct(gap_decomposition['excess_tokmem_action_type_wrong_vs_lora'])}, "
                f"coord/param_wrong {pct(gap_decomposition['excess_tokmem_coord_wrong_vs_lora'])}; "
                f"total {pct(gap_decomposition['lora_minus_tokmem_step_sr'])}."
            ),
            "## Per-Action Step-SR",
            markdown_table(["gold_action_type", "total", "base", "tokmem", "lora"], action_md_rows),
            "## TokMem Routing Errors",
            markdown_table(
                ["gold_action_type", "total", "route_accuracy", "route_error", "top_wrong_routes"],
                route_md_rows,
            ),
            "## TokMem Routing Confusion Matrix",
            markdown_table(["gold\\pred", *AC_ACTION_TYPES], matrix_md_rows),
        ]
    )
    (out_dir / "ac_high_failure_analysis.md").write_text(md + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
