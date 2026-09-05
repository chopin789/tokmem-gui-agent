#!/usr/bin/env python3
"""Episode-disjoint pilots for P-preserving 0/P/E candidate reranking."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


SOURCE_NAMES = ("0", "P", "E")
FEATURE_SETS = (
    "shared",
    "action-graph",
    "global-semantic",
    "full",
    "full-local-similarity",
    "full-local-raw",
    "full-local-fused",
    "ui-geometry",
    "full-ui-geometry",
    "full-ui-graph",
    "full-ui-graph-local-similarity",
)


class ConstantProbability:
    def __init__(self, value: float):
        self.value = float(value)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        positive = np.full(len(features), self.value)
        return np.stack([1.0 - positive, positive], axis=1)


def build_local_feature_groups(artifact: dict, local_artifact: dict) -> dict[str, torch.Tensor]:
    if list(map(str, artifact["state_ids"])) != list(map(str, local_artifact["state_ids"])):
        raise ValueError("local feature state IDs do not match descriptor order")
    descriptors = artifact["descriptors"].float()
    layout = artifact["feature_layout"]
    text_start, text_stop = layout["shared_text"]
    proposal_start, _ = layout["policy_proposal"]
    crops = local_artifact["crop_embeddings"].float()
    valid = local_artifact["coordinate_valid"].float()
    if crops.shape[:2] != descriptors.shape[:2] or crops.shape[2] != 2:
        raise ValueError("VERA pilot expects exactly two crop scales for 0/P/E")
    instruction = descriptors[:, 0, text_start:text_stop]
    proposals = descriptors[:, :, proposal_start : proposal_start + 512]
    small, large = crops[:, :, 0], crops[:, :, 1]
    instruction_rows = instruction[:, None, :].expand_as(small)

    similarities = torch.stack(
        [
            (instruction_rows * small).sum(dim=-1),
            (instruction_rows * large).sum(dim=-1),
            (proposals * small).sum(dim=-1),
            (proposals * large).sum(dim=-1),
            (small * large).sum(dim=-1),
            valid,
        ],
        dim=-1,
    ).flatten(1)
    raw = torch.cat([small, large, valid[..., None]], dim=-1).flatten(1)
    fused = torch.cat(
        [
            small,
            large,
            instruction_rows * small,
            instruction_rows * large,
            proposals * small,
            proposals * large,
            valid[..., None],
        ],
        dim=-1,
    ).flatten(1)
    return {"local_similarity": similarities, "local_raw": raw, "local_fused": fused}


def build_state_features(
    artifact: dict,
    feature_set: str,
    local_artifact: dict | None,
    ui_artifact: dict | None,
) -> np.ndarray:
    descriptors = artifact["descriptors"].float()
    layout = artifact["feature_layout"]
    shared_stop = layout["shared_interaction"][1]
    proposal_start, proposal_stop = layout["policy_proposal"]
    memory_start = layout["procedural_tokens"][0]
    memory_stop = layout["episodic_retrieval"][1]
    shared = descriptors[:, 0, :shared_stop]
    memory = torch.cat(
        [
            descriptors[:, 1, memory_start:memory_stop],
            descriptors[:, 2, memory_start:memory_stop],
        ],
        dim=-1,
    )
    proposal_text = torch.cat(
        [descriptors[:, source, proposal_start : proposal_start + 512] for source in range(3)],
        dim=-1,
    )
    proposal_full = torch.cat(
        [descriptors[:, source, proposal_start:proposal_stop] for source in range(3)],
        dim=-1,
    )
    action_graph = torch.cat(
        [descriptors[:, source, proposal_start + 512 : proposal_stop] for source in range(3)],
        dim=-1,
    )
    if feature_set == "shared":
        features = shared
    elif feature_set == "action-graph":
        features = action_graph
    elif feature_set == "global-semantic":
        features = torch.cat([shared, proposal_text], dim=-1)
    elif feature_set == "ui-geometry":
        if ui_artifact is None:
            raise ValueError("ui-geometry requires --ui-features")
        features = ui_artifact["geometry_features"].float().flatten(1)
    else:
        # Keep the historical full-feature ordering stable so comparisons to
        # the preregistered pilot do not change ExtraTrees' sampled columns.
        features = torch.cat([shared, memory, proposal_full], dim=-1)
        if feature_set.startswith("full-local-"):
            if local_artifact is None:
                raise ValueError(f"{feature_set} requires --local-features")
            local_groups = build_local_feature_groups(artifact, local_artifact)
            suffix = feature_set.removeprefix("full-local-")
            features = torch.cat([features, local_groups[f"local_{suffix}"]], dim=-1)
        elif feature_set.startswith("full-ui-"):
            if ui_artifact is None:
                raise ValueError(f"{feature_set} requires --ui-features")
            if list(map(str, artifact["state_ids"])) != list(map(str, ui_artifact["state_ids"])):
                raise ValueError("UI feature state IDs do not match descriptor order")
            features = torch.cat(
                [features, ui_artifact["geometry_features"].float().flatten(1)], dim=-1
            )
            if "graph" in feature_set:
                features = torch.cat(
                    [features, ui_artifact["semantic_features"].float().flatten(1)], dim=-1
                )
            if feature_set.endswith("local-similarity"):
                if local_artifact is None:
                    raise ValueError(f"{feature_set} requires --local-features")
                local_groups = build_local_feature_groups(artifact, local_artifact)
                features = torch.cat([features, local_groups["local_similarity"]], dim=-1)
    return features.numpy().astype(np.float32, copy=False)


def estimator(kind: str, seed: int):
    if kind == "linear":
        return LogisticRegression(
            C=0.25,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
    if kind == "trees":
        return ExtraTreesClassifier(
            n_estimators=400,
            max_features=0.2,
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(kind)


def fold_features(
    features: np.ndarray,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    *,
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if kind == "trees":
        return features[train], features[calibration], features[test], {"transform": "none"}
    svd = TruncatedSVD(n_components=128, random_state=seed)
    train_features = svd.fit_transform(features[train])
    calibration_features = svd.transform(features[calibration])
    test_features = svd.transform(features[test])
    scaler = StandardScaler().fit(train_features)
    return (
        scaler.transform(train_features),
        scaler.transform(calibration_features),
        scaler.transform(test_features),
        {
            "transform": "train-fold TruncatedSVD + StandardScaler",
            "components": 128,
            "explained_variance": float(svd.explained_variance_ratio_.sum()),
        },
    )


def fit_binary(model, features: np.ndarray, target: np.ndarray):
    unique = np.unique(target)
    if len(unique) == 1:
        return ConstantProbability(float(unique[0]))
    return clone(model).fit(features, target)


def probability(model, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]


def select_cascade(probabilities: np.ndarray, params: tuple[float, float, float]) -> np.ndarray:
    p_max, alternative_min, margin = params
    alternatives = probabilities[:, [0, 2]]
    alternative_local = alternatives.argmax(axis=1)
    alternative_source = np.where(alternative_local == 0, 0, 2)
    alternative_score = alternatives.max(axis=1)
    choose = (
        (probabilities[:, 1] <= p_max)
        & (alternative_score >= alternative_min)
        & ((alternative_score - probabilities[:, 1]) >= margin)
    )
    return np.where(choose, alternative_source, 1)


def tune_cascade(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[tuple[float, float, float], dict]:
    best = None
    for params in itertools.product(
        np.linspace(0.2, 1.0, 9),
        np.linspace(0.2, 0.8, 7),
        (-0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.3),
    ):
        selected = select_cascade(probabilities, params)
        realized = outcomes[np.arange(len(outcomes)), selected]
        switches = int(np.sum(selected != 1))
        candidate = (float(realized.mean()), -switches, params)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def tune_pairwise(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[tuple[float, float], dict]:
    best = None
    for thresholds in itertools.product(np.linspace(0.2, 0.9, 15), repeat=2):
        eligible = probabilities >= np.asarray(thresholds)[None]
        masked = np.where(eligible, probabilities, -1.0)
        local = masked.argmax(axis=1)
        choose = masked.max(axis=1) >= 0
        selected = np.where(choose, np.where(local == 0, 0, 2), 1)
        realized = outcomes[np.arange(len(outcomes)), selected]
        switches = int(np.sum(selected != 1))
        candidate = (float(realized.mean()), -switches, thresholds)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def select_pairwise(probabilities: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    eligible = probabilities >= np.asarray(thresholds)[None]
    masked = np.where(eligible, probabilities, -1.0)
    local = masked.argmax(axis=1)
    choose = masked.max(axis=1) >= 0
    return np.where(choose, np.where(local == 0, 0, 2), 1)


def select_dual_head(
    benefit_probabilities: np.ndarray,
    harm_probabilities: np.ndarray,
    params: tuple[float, float, float],
) -> np.ndarray:
    harm_weight, threshold_0, threshold_e = params
    utility = benefit_probabilities - harm_weight * harm_probabilities
    thresholds = np.asarray([threshold_0, threshold_e])[None]
    eligible = utility >= thresholds
    masked = np.where(eligible, utility, -np.inf)
    local = masked.argmax(axis=1)
    choose = np.isfinite(masked.max(axis=1))
    return np.where(choose, np.where(local == 0, 0, 2), 1)


def tune_dual_head(
    benefit_probabilities: np.ndarray,
    harm_probabilities: np.ndarray,
    outcomes: np.ndarray,
) -> tuple[tuple[float, float, float], dict]:
    best = None
    thresholds = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    for params in itertools.product((0.0, 0.25, 0.5, 1.0, 2.0, 4.0), thresholds, thresholds):
        selected = select_dual_head(benefit_probabilities, harm_probabilities, params)
        realized = outcomes[np.arange(len(outcomes)), selected]
        switches = int(np.sum(selected != 1))
        candidate = (float(realized.mean()), -switches, params)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2], {"success_rate": best[0], "switches": -best[1]}


def summarize(selected: np.ndarray, outcomes: np.ndarray) -> dict:
    realized = outcomes[np.arange(len(outcomes)), selected]
    p = outcomes[:, 1]
    deltas = realized - p
    source_switches = {}
    for index, source in enumerate(SOURCE_NAMES):
        mask = selected == index
        source_switches[source] = {
            "selected": int(mask.sum()),
            "outcome_changing": int(np.sum(mask & (deltas != 0))),
            "beneficial": int(np.sum(mask & (deltas > 0))),
            "harmful": int(np.sum(mask & (deltas < 0))),
            "net_successes_vs_P": int(deltas[mask].sum()),
        }
    return {
        "states": len(selected),
        "success_count": int(realized.sum()),
        "success_rate": float(realized.mean()),
        "delta_successes_vs_P": int(deltas.sum()),
        "delta_pp_vs_P": float(deltas.mean() * 100),
        "selection_counts": {
            source: int(np.sum(selected == index))
            for index, source in enumerate(SOURCE_NAMES)
        },
        "beneficial_switches": int(np.sum((selected != 1) & (deltas > 0))),
        "harmful_switches": int(np.sum((selected != 1) & (deltas < 0))),
        "source_decomposition": source_switches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=("linear", "trees"), required=True)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="full")
    parser.add_argument("--local-features", type=Path)
    parser.add_argument("--ui-features", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    local_artifact = (
        torch.load(args.local_features, map_location="cpu", weights_only=False)
        if args.local_features is not None
        else None
    )
    ui_artifact = (
        torch.load(args.ui_features, map_location="cpu", weights_only=False)
        if args.ui_features is not None
        else None
    )
    features = build_state_features(artifact, args.feature_set, local_artifact, ui_artifact)
    outcomes = artifact["outcomes"][:, :3, 0].numpy().astype(np.int64)
    folds = artifact["folds"].numpy()
    num_folds = int(folds.max()) + 1
    oof = {"argmax": [], "cascade": [], "pairwise": [], "dual_head": []}
    fold_reports = []
    base_model = estimator(args.model, args.seed)

    for test_fold in range(num_folds):
        calibration_fold = (test_fold + 1) % num_folds
        train = np.flatnonzero((folds != test_fold) & (folds != calibration_fold))
        calibration = np.flatnonzero(folds == calibration_fold)
        test = np.flatnonzero(folds == test_fold)
        train_features, calibration_features, test_features, transform_report = fold_features(
            features,
            train,
            calibration,
            test,
            kind=args.model,
            seed=args.seed + test_fold,
        )

        success_models = [
            fit_binary(base_model, train_features, outcomes[train, source])
            for source in range(3)
        ]
        calibration_probabilities = np.stack(
            [probability(model, calibration_features) for model in success_models], axis=1
        )
        test_probabilities = np.stack(
            [probability(model, test_features) for model in success_models], axis=1
        )
        cascade_params, cascade_calibration = tune_cascade(
            calibration_probabilities, outcomes[calibration]
        )

        pair_models = []
        for source in (0, 2):
            differential = train[outcomes[train, source] != outcomes[train, 1]]
            target = (outcomes[differential, source] > outcomes[differential, 1]).astype(np.int64)
            train_positions = np.searchsorted(train, differential)
            pair_models.append(fit_binary(base_model, train_features[train_positions], target))
        pair_calibration = np.stack(
            [probability(model, calibration_features) for model in pair_models], axis=1
        )
        pair_test = np.stack(
            [probability(model, test_features) for model in pair_models], axis=1
        )
        pair_thresholds, pair_calibration_report = tune_pairwise(
            pair_calibration, outcomes[calibration]
        )

        benefit_models = []
        harm_models = []
        for source in (0, 2):
            benefit_target = (outcomes[train, source] > outcomes[train, 1]).astype(np.int64)
            harm_target = (outcomes[train, source] < outcomes[train, 1]).astype(np.int64)
            benefit_models.append(fit_binary(base_model, train_features, benefit_target))
            harm_models.append(fit_binary(base_model, train_features, harm_target))
        benefit_calibration = np.stack(
            [probability(model, calibration_features) for model in benefit_models], axis=1
        )
        harm_calibration = np.stack(
            [probability(model, calibration_features) for model in harm_models], axis=1
        )
        benefit_test = np.stack(
            [probability(model, test_features) for model in benefit_models], axis=1
        )
        harm_test = np.stack(
            [probability(model, test_features) for model in harm_models], axis=1
        )
        dual_params, dual_calibration_report = tune_dual_head(
            benefit_calibration, harm_calibration, outcomes[calibration]
        )

        fold_selected = {
            "argmax": test_probabilities.argmax(axis=1),
            "cascade": select_cascade(test_probabilities, cascade_params),
            "pairwise": select_pairwise(pair_test, pair_thresholds),
            "dual_head": select_dual_head(benefit_test, harm_test, dual_params),
        }
        for variant, selected in fold_selected.items():
            oof[variant].extend(zip(test.tolist(), selected.tolist()))
        fold_reports.append(
            {
                "test_fold": test_fold,
                "calibration_fold": calibration_fold,
                "train_states": len(train),
                "calibration_states": len(calibration),
                "test_states": len(test),
                "feature_transform": transform_report,
                "cascade_params": list(cascade_params),
                "cascade_calibration": cascade_calibration,
                "pairwise_thresholds": list(pair_thresholds),
                "pairwise_calibration": pair_calibration_report,
                "dual_head_params": list(dual_params),
                "dual_head_calibration": dual_calibration_report,
                "test": {
                    variant: summarize(selected, outcomes[test])
                    for variant, selected in fold_selected.items()
                },
            }
        )

    summaries = {}
    selections = {}
    for variant, pairs in oof.items():
        pairs.sort()
        indices = np.asarray([index for index, _ in pairs])
        if not np.array_equal(indices, np.arange(len(outcomes))):
            raise ValueError(f"{variant} OOF coverage is incomplete")
        selected = np.asarray([source for _, source in pairs])
        summaries[variant] = summarize(selected, outcomes)
        selections[variant] = selected.tolist()
    fixed_p = summarize(np.ones(len(outcomes), dtype=np.int64), outcomes)
    atomic_oracle = {
        "success_count": int(outcomes.max(axis=1).sum()),
        "success_rate": float(outcomes.max(axis=1).mean()),
    }
    report = {
        "schema_version": "selective-candidate-reranker-pilot-v1",
        "model": args.model,
        "feature_set": args.feature_set,
        "seed": args.seed,
        "feature_dimension": features.shape[1],
        "states": len(outcomes),
        "fold_policy": "episode-disjoint nested OOF; next fold is calibration",
        "fixed_P": fixed_p,
        "atomic_oracle": atomic_oracle,
        "variants": summaries,
        "folds": fold_reports,
        "selections": selections,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"folds", "selections"}}, indent=2))


if __name__ == "__main__":
    main()
