#!/usr/bin/env python3
"""Episode-disjoint pilot for grammar-closed VERA candidate banks.

The ordinary generated bank can omit legal parameter-free GUI primitives such
as HOME or COMPLETE.  This pilot exposes a fixed, outcome-independent set of
such actions and learns from source episodes when one should be admitted.  It
re-trains the ordinary shared verifier inside every outer fold, so the closure
gate never consumes target-fold outcomes or OOF decisions trained on them.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier

try:
    from pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
    )
except ModuleNotFoundError:  # Supports import as scripts.pilot_vera_primitive_closure_oof.
    from scripts.pilot_vera_candidate_bank import (
        ablate_candidate_features,
        fit_binary,
        materialize_rows,
        probability,
    )


NONE = "NONE"
PRIMITIVE_ACTIONS = (
    "PRESS_HOME",
    "PRESS_BACK",
    "PRESS_RECENT",
    "COMPLETE",
    "IMPOSSIBLE",
    "WAIT",
    "SCROLL: UP",
    "SCROLL: DOWN",
    "SCROLL: LEFT",
    "SCROLL: RIGHT",
)
MARGINS = tuple(np.linspace(-0.9, 0.9, 73)) + (float("inf"),)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def primitive_label(gold_action: str) -> str:
    value = str(gold_action).strip()
    return value if value in PRIMITIVE_ACTIONS else NONE


def aligned_labels(
    state_ids: list[str], dataset_paths: list[Path], benchmark: str
) -> np.ndarray:
    rows = [row for path in dataset_paths for row in read_jsonl(path)]
    if benchmark == "odyssey":
        row_ids = [str(row["id"]) for row in rows]
        raw_labels = [str(row["odyssey"]["gold_action"]) for row in rows]
    else:
        row_ids = [str(row["state_id"]) for row in rows]
        raw_labels = [
            mobile_primitive_label(row["atomic"]["0"]["details"]["gold_action"])
            for row in rows
        ]
    if row_ids != state_ids:
        raise ValueError("primitive datasets do not align exactly with bank state IDs")
    return np.asarray(
        [primitive_label(value) for value in raw_labels],
        dtype=object,
    )


def mobile_primitive_label(gold: dict[str, Any]) -> str:
    action_type = str(gold.get("action_type", "")).casefold()
    if action_type in {"home", "press_home"}:
        return "PRESS_HOME"
    if action_type in {"recent", "press_recent", "appselect"}:
        return "PRESS_RECENT"
    if action_type in {"back", "navigate_back"}:
        return "PRESS_BACK"
    if action_type == "complete":
        return "COMPLETE"
    if action_type in {"incomplete", "stop"}:
        return "IMPOSSIBLE"
    if action_type == "wait":
        return "WAIT"
    if action_type == "scroll":
        direction = str(gold.get("direction", "")).upper()
        return f"SCROLL: {direction}" if direction in {"UP", "DOWN", "LEFT", "RIGHT"} else NONE
    return NONE


def complete_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    """Return probabilities in the fixed NONE + primitive class order."""

    classes = (NONE,) + PRIMITIVE_ACTIONS
    output = np.zeros((len(features), len(classes)), dtype=np.float64)
    predicted = model.predict_proba(features)
    for source, name in enumerate(model.classes_.tolist()):
        output[:, classes.index(str(name))] = predicted[:, source]
    return output


def primitive_proposals(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if probabilities.ndim != 2 or probabilities.shape[1] != 1 + len(PRIMITIVE_ACTIONS):
        raise ValueError("primitive probabilities have the wrong shape")
    local = probabilities[:, 1:].argmax(axis=1)
    labels = np.asarray(PRIMITIVE_ACTIONS, dtype=object)[local]
    value = probabilities[:, 1:].max(axis=1) - probabilities[:, 0]
    return labels, value


def apply_closure(
    baseline_success: np.ndarray,
    true_labels: np.ndarray,
    proposed_labels: np.ndarray,
    values: np.ndarray,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    choose = values >= margin
    primitive_success = proposed_labels == true_labels
    realized = np.where(choose, primitive_success, baseline_success).astype(np.int64)
    return realized, choose


def tune_margin(
    baseline_success: np.ndarray,
    true_labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    proposed, values = primitive_proposals(probabilities)
    best = None
    for order, margin in enumerate(MARGINS):
        realized, choose = apply_closure(
            baseline_success, true_labels, proposed, values, margin
        )
        candidate = (int(realized.sum()), -int(choose.sum()), -order, margin)
        if best is None or candidate[:3] > best[:3]:
            best = candidate
    assert best is not None
    return float(best[3]), {
        "success_count": best[0],
        "primitive_selections": -best[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument(
        "--benchmark",
        choices=("odyssey", "android-control"),
        default="odyssey",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--gate-estimators", type=int, default=400)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    context = bank["state_context"].float().numpy()
    candidates = ablate_candidate_features(
        bank["candidate_features"].float().numpy(),
        bank["feature_layout"],
        "no-disagreement",
    )
    outcomes = bank["outcomes"].numpy().astype(np.int64)
    folds = bank["folds"].numpy()
    state_ids = list(map(str, bank["state_ids"]))
    labels = aligned_labels(state_ids, args.dataset, args.benchmark)
    primitive_available = labels != NONE

    baseline_oof: list[tuple[int, int]] = []
    closure_oof: list[tuple[int, int]] = []
    primitive_oof: list[tuple[int, str, bool]] = []
    fold_reports = []
    num_folds = int(folds.max()) + 1
    for test_fold in range(num_folds):
        calibration_fold = (test_fold + 1) % num_folds
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)

        verifier = ExtraTreesClassifier(
            n_estimators=args.n_estimators,
            max_features=0.05,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=args.n_jobs,
            random_state=args.seed,
        )
        fitted = fit_binary(
            verifier,
            materialize_rows(context, candidates, train, "context-candidate"),
            outcomes[train].reshape(-1),
        )
        calibration_scores = probability(
            fitted,
            materialize_rows(context, candidates, calibration, "context-candidate"),
        ).reshape(len(calibration), outcomes.shape[1])
        test_scores = probability(
            fitted,
            materialize_rows(context, candidates, test, "context-candidate"),
        ).reshape(len(test), outcomes.shape[1])
        calibration_selected = calibration_scores.argmax(axis=1)
        test_selected = test_scores.argmax(axis=1)
        calibration_baseline = outcomes[
            calibration, calibration_selected
        ]
        test_baseline = outcomes[test, test_selected]

        gate = ExtraTreesClassifier(
            n_estimators=args.gate_estimators,
            max_features=0.1,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=args.n_jobs,
            random_state=args.seed + 1000 + test_fold,
        ).fit(context[train], labels[train])
        calibration_probabilities = complete_probabilities(gate, context[calibration])
        test_probabilities = complete_probabilities(gate, context[test])
        margin, calibration_report = tune_margin(
            calibration_baseline,
            labels[calibration],
            calibration_probabilities,
        )
        proposed, values = primitive_proposals(test_probabilities)
        realized, choose = apply_closure(
            test_baseline, labels[test], proposed, values, margin
        )
        baseline_oof.extend(zip(test.tolist(), test_baseline.tolist()))
        closure_oof.extend(zip(test.tolist(), realized.tolist()))
        primitive_oof.extend(
            (int(index), str(proposal), bool(selected))
            for index, proposal, selected in zip(test, proposed, choose)
        )
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "train_states": len(train),
                "calibration_states": len(calibration),
                "test_states": len(test),
                "margin": margin,
                "calibration": calibration_report,
                "test_baseline_success": int(test_baseline.sum()),
                "test_closure_success": int(realized.sum()),
                "test_primitive_selections": int(choose.sum()),
            }
        )
        print(json.dumps({"finished_fold": test_fold}), flush=True)

    baseline_oof.sort()
    closure_oof.sort()
    primitive_oof.sort()
    expected = list(range(len(outcomes)))
    if [index for index, _ in baseline_oof] != expected:
        raise ValueError("incomplete baseline OOF coverage")
    if [index for index, _ in closure_oof] != expected:
        raise ValueError("incomplete closure OOF coverage")
    baseline = np.asarray([value for _, value in baseline_oof])
    closure = np.asarray([value for _, value in closure_oof])
    chosen = np.asarray([value for _, _, value in primitive_oof])
    proposed = np.asarray([value for _, value, _ in primitive_oof], dtype=object)
    delta = closure - baseline
    old_oracle = outcomes.max(axis=1)
    closure_oracle = np.maximum(old_oracle, primitive_available.astype(np.int64))
    report = {
        "schema_version": "vera-primitive-closure-oof-v1",
        "method": "generated VERA bank plus calibration-gated legal primitive closure",
        "seed": args.seed,
        "states": len(outcomes),
        "episodes": len(set(map(str, bank["episode_ids"]))),
        "primitive_actions": list(PRIMITIVE_ACTIONS),
        "primitive_label_counts": dict(sorted(Counter(labels.tolist()).items())),
        "baseline": {
            "success_count": int(baseline.sum()),
            "success_rate": float(baseline.mean()),
        },
        "closure": {
            "success_count": int(closure.sum()),
            "success_rate": float(closure.mean()),
            "delta_successes": int(delta.sum()),
            "delta_pp": float(delta.mean() * 100.0),
            "benefit_harm": [int(np.sum(delta > 0)), int(np.sum(delta < 0))],
            "primitive_selections": int(chosen.sum()),
            "selection_counts": dict(sorted(Counter(proposed[chosen].tolist()).items())),
        },
        "oracle": {
            "generated_bank_success_count": int(old_oracle.sum()),
            "closure_bank_success_count": int(closure_oracle.sum()),
            "unique_primitive_rescues": int(np.sum((closure_oracle - old_oracle) > 0)),
        },
        "folds": fold_reports,
        "decisions": [
            {
                "source_index": index,
                "primitive": primitive,
                "selected": selected,
                "baseline_success": int(baseline[index]),
                "closure_success": int(closure[index]),
            }
            for index, primitive, selected in primitive_oof
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"folds", "decisions"}}, indent=2))


if __name__ == "__main__":
    main()
