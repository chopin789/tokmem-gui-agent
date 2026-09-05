#!/usr/bin/env python3
"""Analyze replicated same-interface memory interventions for the SCOPE-BR pilot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from cuma.ac_eval import extract_action_json, parse_gold_action, read_jsonl, score_prediction, type_matches


GAINS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)) + tuple(
    (p, e) for p in (0.25, 0.5, 1.0) for e in (0.25, 0.5, 1.0)
)


def gain_name(gain: tuple[float, float]) -> str:
    if gain == (0.0, 0.0):
        return "0"
    if gain == (1.0, 0.0):
        return "P"
    if gain == (0.0, 1.0):
        return "E"
    return f"J({gain[0]:g},{gain[1]:g})"


def prediction_path(directory: Path, prefix: str, gain: tuple[float, float]) -> Path:
    return directory / f"{prefix}_g{gain[0]:g}_{gain[1]:g}_shard0.jsonl"


def canonical(action: dict | None) -> str:
    if action is None:
        return "INVALID"
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def task_basin(action: dict | None, gold: dict, success: bool) -> str:
    """A task-relative equivalence class, finer only after leaving the correct basin."""

    if success:
        return f"correct:{gold.get('action_type')}"
    if action is None:
        return "invalid"
    action_type = str(action.get("action_type", "missing"))
    if not type_matches(gold, action):
        return f"wrong_type:{action_type}"
    if gold.get("action_type") in {"click", "long_press"}:
        try:
            dx = float(action["x"]) - float(gold["x"])
            dy = float(action["y"]) - float(gold["y"])
        except (KeyError, TypeError, ValueError):
            return f"missing_grounding:{action_type}"
        tolerance = math.hypot(1080 * 0.14, 2400 * 0.14)
        distance_band = int(math.hypot(dx, dy) // tolerance)
        sector = int(((math.atan2(dy, dx) + math.pi) / (2 * math.pi)) * 8) % 8
        return f"wrong_grounding:{action_type}:band{distance_band}:sector{sector}"
    if gold.get("action_type") == "type":
        text = " ".join(str(action.get("text", "")).lower().split())
        return f"wrong_text:{text}"
    if gold.get("action_type") == "scroll":
        return f"wrong_scroll:{action.get('direction')}"
    return f"wrong_payload:{canonical(action)}"


def auc(y: np.ndarray, score: np.ndarray) -> float | None:
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    start = 0
    while start < len(score):
        end = start + 1
        while end < len(score) and score[order[end]] == score[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    rank_sum = ranks[y.astype(bool)].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def cross_validated_linear_probability(rows: list[dict], *, basin: bool) -> dict:
    arms = sorted({row["arm"] for row in rows})
    arm_index = {arm: index for index, arm in enumerate(arms)}
    predictions = np.zeros(len(rows), dtype=float)
    targets = np.asarray([row["historical_success"] for row in rows], dtype=float)
    for fold in range(5):
        train = [index for index, row in enumerate(rows) if row["fold"] != fold]
        test = [index for index, row in enumerate(rows) if row["fold"] == fold]

        def features(index: int) -> list[float]:
            row = rows[index]
            scalar = [1.0, row["mean_success"], row["success_variance"], row["parse_rate"]]
            one_hot = [float(arm_index[row["arm"]] == position) for position in range(len(arms))]
            structured = (
                [row["task_basin_agreement"], row["exact_action_agreement"]]
                if basin
                else []
            )
            return scalar + one_hot + structured

        x_train = np.asarray([features(index) for index in train], dtype=float)
        y_train = targets[train]
        x_test = np.asarray([features(index) for index in test], dtype=float)
        ridge = np.eye(x_train.shape[1]) * 1e-3
        ridge[0, 0] = 0.0
        weights = np.linalg.pinv(x_train.T @ x_train + ridge) @ x_train.T @ y_train
        predictions[test] = np.clip(x_test @ weights, 0.0, 1.0)
    return {
        "rows": len(rows),
        "positive_rate": float(targets.mean()),
        "brier": float(np.mean((predictions - targets) ** 2)),
        "auc": auc(targets, predictions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--historical-cache", type=Path, required=True)
    parser.add_argument("--replica", nargs=3, action="append", metavar=("DIR", "PREFIX", "LABEL"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.replica) != 2:
        raise ValueError("the pilot analysis requires exactly two registered replicas")

    selection = json.loads(args.selection.read_text())
    indices = [int(state["source_index"]) for state in selection["states"]]
    gold_rows = read_jsonl(args.ground_truth)
    historical_rows = read_jsonl(args.historical_cache)
    historical = {int(row["metadata"]["index"]): row for row in historical_rows}
    replicas: list[dict[str, dict[int, dict]]] = []
    replica_labels = []
    for directory_text, prefix, label in args.replica:
        directory = Path(directory_text)
        arm_rows = {}
        for gain in GAINS:
            rows = read_jsonl(prediction_path(directory, prefix, gain))
            mapped = {int(row["metadata"]["source_index"]): row for row in rows}
            if set(mapped) != set(indices):
                raise ValueError(f"{label} gain {gain} does not exactly cover selection")
            arm_rows[gain_name(gain)] = mapped
        replicas.append(arm_rows)
        replica_labels.append(label)

    historical_by_arm: dict[int, dict[str, dict]] = {}
    for index in indices:
        row = historical[index]
        arms = {
            source: {
                "outcome": row["atomic"][source]["outcome"],
                "prediction": row["atomic"][source]["prediction"],
            }
            for source in ("0", "P", "E")
        }
        for joint in row["joint_lattice"]:
            name = gain_name(tuple(float(value) for value in joint["gains"]))
            arms[name] = {"outcome": joint["outcome"], "prediction": joint["prediction"]}
        historical_by_arm[index] = arms

    observations = []
    per_arm = {}
    state_details = []
    stable_over_p_states = set()
    stable_over_0_states = set()
    stable_basin_over_p_states = set()
    for state_order, index in enumerate(indices):
        state_arms = {}
        gold = parse_gold_action(gold_rows[index])
        for gain in GAINS:
            arm = gain_name(gain)
            scored = []
            for replica in replicas:
                prediction = replica[arm][index]
                outcome, _ = score_prediction(prediction, gold_rows[index])
                action = extract_action_json(prediction.get("pred", ""))
                scored.append(
                    {
                        "success": float(outcome[0]),
                        "parse": float(action is not None),
                        "canonical": canonical(action),
                        "basin": task_basin(action, gold, bool(outcome[0])),
                    }
                )
            successes = [item["success"] for item in scored]
            mean_success = float(np.mean(successes))
            success_variance = float(np.var(successes))
            basin_agreement = float(scored[0]["basin"] == scored[1]["basin"])
            exact_agreement = float(scored[0]["canonical"] == scored[1]["canonical"])
            hist = historical_by_arm[index][arm]
            row = {
                "source_index": index,
                "arm": arm,
                "fold": state_order % 5,
                "replica_success": successes,
                "mean_success": mean_success,
                "success_variance": success_variance,
                "parse_rate": float(np.mean([item["parse"] for item in scored])),
                "task_basin_agreement": basin_agreement,
                "exact_action_agreement": exact_agreement,
                "historical_success": float(hist["outcome"][0]),
            }
            observations.append(row)
            state_arms[arm] = row
        p = state_arms["P"]["replica_success"]
        zero = state_arms["0"]["replica_success"]
        for arm, row in state_arms.items():
            if arm in {"0", "P"}:
                continue
            if min(value - base for value, base in zip(row["replica_success"], p)) > 0:
                stable_over_p_states.add(index)
                if row["task_basin_agreement"]:
                    stable_basin_over_p_states.add(index)
            if min(value - base for value, base in zip(row["replica_success"], zero)) > 0:
                stable_over_0_states.add(index)
        state_details.append({"source_index": index, "arms": state_arms})

    for arm in sorted({row["arm"] for row in observations}):
        rows = [row for row in observations if row["arm"] == arm]
        per_arm[arm] = {
            "replica_success_rate": [
                float(np.mean([row["replica_success"][replica] for row in rows]))
                for replica in range(2)
            ],
            "success_agreement": float(np.mean([row["success_variance"] == 0 for row in rows])),
            "task_basin_agreement": float(np.mean([row["task_basin_agreement"] for row in rows])),
            "exact_action_agreement": float(np.mean([row["exact_action_agreement"] for row in rows])),
            "historical_success_rate": float(np.mean([row["historical_success"] for row in rows])),
        }

    all_scalar = cross_validated_linear_probability(observations, basin=False)
    all_basin = cross_validated_linear_probability(observations, basin=True)
    joint_rows = [row for row in observations if row["arm"].startswith("J(")]
    joint_scalar = cross_validated_linear_probability(joint_rows, basin=False)
    joint_basin = cross_validated_linear_probability(joint_rows, basin=True)
    report = {
        "schema_version": "scope-stability-pilot-analysis-v1",
        "development_only": True,
        "states": len(indices),
        "arms": len(GAINS),
        "replicas": replica_labels,
        "registered_success_gate_states": 8,
        "stable_nonprocedural_over_P_states": len(stable_over_p_states),
        "stable_basin_nonprocedural_over_P_states": len(stable_basin_over_p_states),
        "stable_nonprocedural_over_0_states": len(stable_over_0_states),
        "signal_gate_pass": len(stable_basin_over_p_states) >= 8,
        "per_arm": per_arm,
        "historical_transfer_prediction": {
            "all_arms_scalar": all_scalar,
            "all_arms_with_basin": all_basin,
            "joint_arms_scalar": joint_scalar,
            "joint_arms_with_basin": joint_basin,
            "basin_adds_predictive_value_all": all_basin["brier"] < all_scalar["brier"],
            "basin_adds_predictive_value_joint": joint_basin["brier"] < joint_scalar["brier"],
        },
        "stable_state_indices": {
            "over_P": sorted(stable_over_p_states),
            "basin_over_P": sorted(stable_basin_over_p_states),
            "over_0": sorted(stable_over_0_states),
        },
        "observations": observations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {key: value for key, value in report.items() if key not in {"observations", "per_arm"}}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
