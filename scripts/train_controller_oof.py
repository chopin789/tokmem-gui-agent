#!/usr/bin/env python3
"""Train and evaluate CUMA with episode-disjoint out-of-fold prediction."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cuma.calibration import fit_default_relative_calibration, fit_selective_calibration
from cuma.losses import cuma_loss
from cuma.router import CUMARouter
from cuma.utility import (
    lexicographic_preferences,
    lexicographic_priority_weights,
    ordinal_labels_from_null,
    ordinal_labels_from_reference,
    realized_joint_sign_targets,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batch_indices(indices: torch.Tensor, batch_size: int, generator: torch.Generator):
    order = indices[torch.randperm(len(indices), generator=generator)]
    for start in range(0, len(order), batch_size):
        yield order[start : start + batch_size]


def relevance_targets(artifact: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Semantic-relevance-only supervision for the matched baseline."""

    descriptors = artifact["descriptors"].float()
    layout = artifact["feature_layout"]
    p_start, p_stop = layout["procedural_tokens"]
    e_start, _ = layout["episodic_retrieval"]
    p_relevance = descriptors[:, 1, p_start:p_stop].amax(dim=-1)
    e_relevance = descriptors[:, 2, e_start + 512]
    null = torch.zeros_like(p_relevance)
    joint = 0.5 * (p_relevance + e_relevance)
    scores = torch.stack([null, p_relevance, e_relevance, joint], dim=-1)
    preferences = torch.sign(scores[:, :, None] - scores[:, None, :]).to(torch.int8)
    signs = ordinal_labels_from_null(preferences)
    return preferences, signs


def training_loss(
    *,
    variant: str,
    output,
    indices: torch.Tensor,
    artifact: dict,
    relevance_preferences: torch.Tensor,
    relevance_signs: torch.Tensor,
    preference_weights: torch.Tensor | None = None,
    sign_example_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    gain_targets = artifact["teacher_gains"][indices]
    gain_indices = artifact["teacher_gain_indices"][indices]
    gain_mask = artifact["gain_mask"][indices]
    synergy = artifact["synergy_targets"][indices]
    realized_preferences, realized_signs = realized_joint_training_targets(
        predicted_gains=output.composition_gains,
        indices=indices,
        artifact=artifact,
    )
    if variant == "cuma_reference":
        realized_signs = ordinal_labels_from_reference(
            realized_preferences, reference_source=1
        )
    if variant in {
        "cuma", "cuma_balanced", "cuma_priority", "cuma_categorical",
        "cuma_p_anchor", "cuma_reference",
    }:
        return cuma_loss(
            output,
            preferences=realized_preferences,
            sign_targets=realized_signs,
            composition_gain_targets=gain_targets,
            composition_gain_indices=(
                gain_indices if variant == "cuma_categorical" else None
            ),
            synergy_targets=synergy,
            conflict_mask=gain_mask,
            synergy_weight=0.25,
            preference_weights=(
                None if preference_weights is None else preference_weights[indices]
            ),
            sign_example_weights=(
                None if sign_example_weights is None else sign_example_weights[indices]
            ),
        ).total
    gain_loss = (
        F.smooth_l1_loss(output.composition_gains[gain_mask], gain_targets[gain_mask])
        if gain_mask.any()
        else output.utility.sum() * 0.0
    )
    synergy_loss = (
        F.binary_cross_entropy_with_logits(output.synergy_logits, synergy)
        if len(synergy)
        else output.utility.sum() * 0.0
    )
    if variant == "ce":
        best = realized_preferences.gt(0).sum(dim=-1).argmax(dim=-1)
        # Keep null-relative sign supervision identical to CUMA because the
        # held-out selector calibrates this head.  Leaving it random would turn
        # CE into an artificially abstaining baseline and would not isolate the
        # utility objective.  The controlled difference is winner-class CE
        # versus paired ordinal ranking; sign/gain/synergy targets stay matched.
        sign_loss = F.cross_entropy(
            output.sign_logits.reshape(-1, 3),
            realized_signs.reshape(-1),
        )
        return (
            F.cross_entropy(output.utility, best)
            + sign_loss
            + gain_loss
            + 0.25 * synergy_loss
        )
    if variant == "relevance":
        return cuma_loss(
            output,
            preferences=relevance_preferences[indices],
            sign_targets=relevance_signs[indices],
            composition_gain_targets=gain_targets,
            synergy_targets=synergy,
            conflict_mask=gain_mask,
            synergy_weight=0.25,
        ).total
    raise ValueError(variant)


def source_balancing_weights(
    preferences: torch.Tensor,
    signs: torch.Tensor,
    train_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Build train-fold-only weights that equalize counterfactual winners.

    Square-root inverse frequency is intentionally milder than exact inverse
    frequency.  Weights are computed only from the outer training folds and
    then frozen for validation/test evaluation.
    """

    train_preferences = preferences[train_indices]
    sources = train_preferences.shape[1]
    upper = torch.triu(
        torch.ones(sources, sources, dtype=torch.bool, device=preferences.device),
        diagonal=1,
    )[None]
    valid = upper & train_preferences.ne(0)
    source_ids = torch.arange(sources, device=preferences.device)
    winner = torch.where(
        train_preferences.gt(0),
        source_ids[None, :, None],
        source_ids[None, None, :],
    )
    winner_counts = torch.stack([(valid & winner.eq(source)).sum() for source in range(sources)]).float()
    nonzero = winner_counts.gt(0)
    winner_scale = torch.ones_like(winner_counts)
    winner_scale[nonzero] = torch.sqrt(winner_counts[nonzero].mean() / winner_counts[nonzero])
    full_winner = torch.where(
        preferences.gt(0),
        source_ids[None, :, None],
        source_ids[None, None, :],
    )
    pair_weights = winner_scale[full_winner]

    sign_scale = torch.ones(sources, 3, device=preferences.device)
    sign_counts = torch.zeros(sources, 3, device=preferences.device)
    for source in range(sources):
        counts = torch.bincount(signs[train_indices, source], minlength=3).float()
        sign_counts[source] = counts
        present = counts.gt(0)
        sign_scale[source, present] = torch.sqrt(counts[present].mean() / counts[present])
    sign_weights = torch.stack(
        [sign_scale[source, signs[:, source]] for source in range(sources)], dim=1
    )
    report = {
        "winner_counts": winner_counts.int().tolist(),
        "winner_scale": winner_scale.tolist(),
        "sign_counts": sign_counts.int().tolist(),
        "sign_scale": sign_scale.tolist(),
    }
    return pair_weights, sign_weights, report


def procedural_anchor_weights(preferences: torch.Tensor) -> torch.Tensor:
    """Restrict utility ranking to candidate-vs-procedural comparisons.

    P is the strongest fixed policy and the operational default.  Training all
    six source pairs gives equal budget to comparisons that cannot improve on
    that default.  The anchor objective instead learns the three intervention
    deltas required to decide whether 0, E, or J should replace P; null-relative
    sign supervision remains unchanged for safety calibration.
    """

    if preferences.ndim != 3 or preferences.shape[1:] != (4, 4):
        raise ValueError("preferences must have shape [batch, 4, 4]")
    weights = torch.zeros_like(preferences, dtype=torch.float32)
    weights[:, 0, 1] = 1.0
    weights[:, 1, 2] = 1.0
    weights[:, 1, 3] = 1.0
    return weights


def nearest_joint_indices(predicted_gains: torch.Tensor, lattice_gains: torch.Tensor) -> torch.Tensor:
    distance = (predicted_gains[:, None, :] - lattice_gains[None, :, :]).square().sum(dim=-1)
    return distance.argmin(dim=-1)


def realized_joint_training_targets(
    *,
    predicted_gains: torch.Tensor,
    indices: torch.Tensor,
    artifact: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build utility targets for the same joint point the model instantiates.

    The best lattice point remains the composition teacher.  Until the gain
    head reaches it, however, calling that teacher outcome the current J outcome
    would train the utility/sign heads on a different semantic object than the
    one executed.  We therefore replace only the J outcome with the nearest
    currently predicted lattice point before forming ordinal targets.
    """

    nearest = nearest_joint_indices(predicted_gains.detach(), artifact["lattice_gains"])
    outcomes = artifact["outcomes"][indices].clone()
    local = torch.arange(len(indices), device=indices.device)
    outcomes[:, 3] = artifact["lattice_outcomes"][indices, nearest]
    preferences = lexicographic_preferences(outcomes)
    return preferences, ordinal_labels_from_null(preferences)


def realized_calibration_sign_targets(
    *,
    predicted_gains: torch.Tensor,
    indices: torch.Tensor,
    artifact: dict,
) -> torch.Tensor:
    """Return null-relative labels for the joint point actually instantiated.

    The router predicts continuous joint gains, while cached evaluation realizes
    their nearest lattice point.  Calibrating J against the oracle-teacher label
    would understate deployment risk whenever gain prediction misses the
    teacher.  Atomic labels remain unchanged; only J is relabeled against null
    using the same realized point used by OOF evaluation.
    """

    return realized_joint_sign_targets(
        sign_targets=artifact["sign_targets"][indices],
        predicted_gains=predicted_gains,
        lattice_gains=artifact["lattice_gains"],
        lattice_outcomes=artifact["lattice_outcomes"][indices],
        null_outcomes=artifact["outcomes"][indices, 0],
    )


def evaluate_selection(
    selected: torch.Tensor,
    indices: torch.Tensor,
    predicted_gains: torch.Tensor,
    artifact: dict,
) -> dict[str, torch.Tensor | float | int]:
    outcomes = artifact["outcomes"][indices]
    actual = outcomes[torch.arange(len(indices)), selected].clone()
    joint_selected = selected.eq(3)
    nearest = nearest_joint_indices(predicted_gains, artifact["lattice_gains"])
    if joint_selected.any():
        actual[joint_selected] = artifact["lattice_outcomes"][indices[joint_selected], nearest[joint_selected]]
    success = actual[:, 0]
    null_success = outcomes[:, 0, 0]
    oracle_success = outcomes[:, :, 0].amax(dim=-1)
    selected_vs_null = lexicographic_preferences(
        torch.stack([outcomes[:, 0], actual], dim=1)
    )[:, 1, 0]
    selected_vs_procedural = lexicographic_preferences(
        torch.stack([outcomes[:, 1], actual], dim=1)
    )[:, 1, 0]
    return {
        "success": success,
        "negative_transfer": selected_vs_null.eq(-1),
        "exact_negative_transfer": null_success.gt(0) & success.eq(0),
        "negative_transfer_vs_procedural": selected_vs_procedural.eq(-1),
        "exact_negative_transfer_vs_procedural": outcomes[:, 1, 0].gt(0)
        & success.eq(0),
        "oracle_regret": oracle_success - success,
        "beneficial_recovery": null_success.eq(0) & success.gt(0),
        "joint_gain_index": nearest,
    }


def summarize_rows(rows: list[dict], num_states: int) -> dict:
    selected = torch.tensor([row["selected"] for row in rows])
    success = torch.tensor([row["success"] for row in rows], dtype=torch.float32)
    negative = torch.tensor([row["negative_transfer"] for row in rows], dtype=torch.float32)
    exact_negative = torch.tensor(
        [row["exact_negative_transfer"] for row in rows], dtype=torch.float32
    )
    negative_vs_p = torch.tensor(
        [row["negative_transfer_vs_procedural"] for row in rows], dtype=torch.float32
    )
    exact_negative_vs_p = torch.tensor(
        [row["exact_negative_transfer_vs_procedural"] for row in rows],
        dtype=torch.float32,
    )
    regret = torch.tensor([row["oracle_regret"] for row in rows], dtype=torch.float32)
    recovery = torch.tensor([row["beneficial_recovery"] for row in rows], dtype=torch.float32)
    if len(rows) != num_states:
        raise ValueError(f"expected {num_states} OOF rows, got {len(rows)}")
    return {
        "states": len(rows),
        "success_rate": float(success.mean()),
        "success_count": int(success.sum()),
        "negative_transfer_rate": float(negative.mean()),
        "negative_transfer_count": int(negative.sum()),
        "exact_negative_transfer_rate": float(exact_negative.mean()),
        "exact_negative_transfer_count": int(exact_negative.sum()),
        "negative_transfer_vs_procedural_rate": float(negative_vs_p.mean()),
        "negative_transfer_vs_procedural_count": int(negative_vs_p.sum()),
        "exact_negative_transfer_vs_procedural_rate": float(
            exact_negative_vs_p.mean()
        ),
        "exact_negative_transfer_vs_procedural_count": int(
            exact_negative_vs_p.sum()
        ),
        "oracle_regret": float(regret.mean()),
        "beneficial_recovery_rate": float(recovery.mean()),
        "coverage": float(selected.ne(0).float().mean()),
        "selection_counts": torch.bincount(selected, minlength=4).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        choices=(
            "cuma", "cuma_balanced", "cuma_priority", "cuma_categorical",
            "cuma_p_anchor", "cuma_reference", "ce", "relevance",
        ),
        default="cuma_balanced",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--target-risk", type=float, default=0.05)
    parser.add_argument(
        "--calibration-reference",
        choices=("null", "procedural"),
        default="null",
        help="control harmful memory use relative to null, or unsafe switches relative to P",
    )
    args = parser.parse_args()

    artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    required = {
        "descriptors", "outcomes", "preferences", "sign_targets", "teacher_gains",
        "teacher_gain_indices", "gain_mask", "synergy_targets", "folds",
        "lattice_gains", "lattice_outcomes",
    }
    missing = required - set(artifact)
    if missing:
        raise ValueError(f"descriptor artifact is missing {sorted(missing)}")
    descriptors = artifact["descriptors"].float().to(args.device)
    for key in (
        "outcomes", "preferences", "sign_targets", "teacher_gains",
        "teacher_gain_indices", "gain_mask", "synergy_targets", "folds",
        "lattice_gains", "lattice_outcomes",
    ):
        artifact[key] = artifact[key].to(args.device)
    folds = artifact["folds"]
    num_folds = int(folds.max()) + 1
    relevance_preferences, relevance_signs = relevance_targets(artifact)
    relevance_preferences = relevance_preferences.to(args.device)
    relevance_signs = relevance_signs.to(args.device)
    priority_pair_weights, priority_sign_weights = lexicographic_priority_weights(
        artifact["outcomes"]
    )
    p_anchor_pair_weights = procedural_anchor_weights(artifact["preferences"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_seed_reports = []

    for seed in args.seeds:
        set_seed(seed)
        seed_rows: list[dict] = []
        calibrations = []
        for test_fold in range(num_folds):
            calibration_fold = (test_fold + 1) % num_folds
            train_indices = torch.where((folds != test_fold) & (folds != calibration_fold))[0]
            calibration_indices = torch.where(folds == calibration_fold)[0]
            test_indices = torch.where(folds == test_fold)[0]
            if args.variant == "cuma_balanced":
                preference_weights, sign_example_weights, balance_report = source_balancing_weights(
                    artifact["preferences"], artifact["sign_targets"], train_indices
                )
            elif args.variant == "cuma_priority":
                preference_weights = priority_pair_weights
                sign_example_weights = priority_sign_weights
                balance_report = {
                    "policy": "fixed geometric first-decisive-criterion priority",
                    "base": 2.0,
                    "criterion_weights": [16.0, 8.0, 4.0, 2.0, 1.0],
                }
            elif args.variant == "cuma_p_anchor":
                preference_weights = p_anchor_pair_weights
                sign_example_weights = None
                balance_report = {
                    "policy": "procedural-default anchored ordinal comparisons",
                    "pairs": ["0:P", "P:E", "P:J"],
                }
            else:
                preference_weights = sign_example_weights = None
                balance_report = None
            model = CUMARouter(
                source_dim=descriptors.shape[-1],
                hidden_dim=args.hidden_dim,
                num_heads=args.num_heads,
                dropout=args.dropout,
                composition_mode=(
                    "categorical" if args.variant == "cuma_categorical" else "continuous"
                ),
            ).to(args.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
            )
            generator = torch.Generator().manual_seed(seed * 1000 + test_fold)
            best_loss = math.inf
            best_state = None
            stale = 0
            for epoch in range(args.epochs):
                model.train()
                for batch in batch_indices(train_indices, args.batch_size, generator):
                    optimizer.zero_grad(set_to_none=True)
                    output = model(descriptors[batch])
                    loss = training_loss(
                        variant=args.variant,
                        output=output,
                        indices=batch,
                        artifact=artifact,
                        relevance_preferences=relevance_preferences,
                        relevance_signs=relevance_signs,
                        preference_weights=preference_weights,
                        sign_example_weights=sign_example_weights,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    validation_output = model(descriptors[calibration_indices])
                    validation_loss = float(
                        training_loss(
                            variant=args.variant,
                            output=validation_output,
                            indices=calibration_indices,
                            artifact=artifact,
                            relevance_preferences=relevance_preferences,
                            relevance_signs=relevance_signs,
                            preference_weights=preference_weights,
                            sign_example_weights=sign_example_weights,
                        )
                    )
                if validation_loss < best_loss - 1e-5:
                    best_loss = validation_loss
                    best_state = copy.deepcopy(model.state_dict())
                    stale = 0
                else:
                    stale += 1
                    if stale >= args.patience:
                        break
            if best_state is None:
                raise RuntimeError("training did not produce a finite checkpoint")
            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                calibration_output = model(descriptors[calibration_indices])
                calibration_hash = hashlib.sha256(
                    ",".join(str(int(i)) for i in calibration_indices.cpu()).encode()
                ).hexdigest()
                if args.calibration_reference == "procedural":
                    calibration_preferences, _ = realized_joint_training_targets(
                        predicted_gains=calibration_output.composition_gains,
                        indices=calibration_indices,
                        artifact=artifact,
                    )
                    calibration = fit_default_relative_calibration(
                        utility=calibration_output.utility,
                        preferences=calibration_preferences,
                        sign_logits=calibration_output.sign_logits,
                        intervention_version=artifact["intervention_version"],
                        calibration_split_hash=calibration_hash,
                        default_source=1,
                        target_risk=args.target_risk,
                        min_coverage=0.01,
                    )
                else:
                    calibration_sign_targets = realized_calibration_sign_targets(
                        predicted_gains=calibration_output.composition_gains,
                        indices=calibration_indices,
                        artifact=artifact,
                    )
                    calibration = fit_selective_calibration(
                        utility=calibration_output.utility,
                        sign_logits=calibration_output.sign_logits,
                        sign_targets=calibration_sign_targets,
                        intervention_version=artifact["intervention_version"],
                        calibration_split_hash=calibration_hash,
                        target_risk=args.target_risk,
                        min_coverage=0.05,
                    )
                test_output = model(descriptors[test_indices])
                if args.calibration_reference == "procedural":
                    selected = model.select_from_default(
                        test_output,
                        default_source=1,
                        helpful_threshold=calibration.helpful_threshold,
                        utility_margin=calibration.utility_margin,
                    )
                else:
                    selected = model.select(
                        test_output,
                        helpful_threshold=calibration.helpful_threshold,
                        utility_margin=calibration.utility_margin,
                    )
                evaluation = evaluate_selection(
                    selected, test_indices, test_output.composition_gains, artifact
                )
            calibrations.append({"test_fold": test_fold, **asdict(calibration), "epochs": epoch + 1, "best_loss": best_loss, "balance": balance_report})
            for local, global_index in enumerate(test_indices.tolist()):
                seed_rows.append(
                    {
                        "seed": seed,
                        "fold": test_fold,
                        "source_index": int(artifact["source_indices"][global_index]),
                        "state_id": artifact["state_ids"][global_index],
                        "episode_id": artifact["episode_ids"][global_index],
                        "selected": int(selected[local]),
                        "success": float(evaluation["success"][local]),
                        "negative_transfer": bool(evaluation["negative_transfer"][local]),
                        "exact_negative_transfer": bool(
                            evaluation["exact_negative_transfer"][local]
                        ),
                        "negative_transfer_vs_procedural": bool(
                            evaluation["negative_transfer_vs_procedural"][local]
                        ),
                        "exact_negative_transfer_vs_procedural": bool(
                            evaluation["exact_negative_transfer_vs_procedural"][local]
                        ),
                        "oracle_regret": float(evaluation["oracle_regret"][local]),
                        "beneficial_recovery": bool(evaluation["beneficial_recovery"][local]),
                        "predicted_gains": test_output.composition_gains[local].cpu().tolist(),
                        "predicted_gain_probabilities": (
                            None
                            if test_output.composition_logits is None
                            else test_output.composition_logits[local]
                            .softmax(dim=-1)
                            .cpu()
                            .tolist()
                        ),
                        "nearest_joint_gain_index": int(evaluation["joint_gain_index"][local]),
                        "utility": test_output.utility[local].cpu().tolist(),
                        "helpful_probability": test_output.sign_logits[local].softmax(dim=-1)[:, 2].cpu().tolist(),
                    }
                )
            print(json.dumps({"seed": seed, "test_fold": test_fold, "epochs": epoch + 1, "best_loss": best_loss}), flush=True)
        seed_rows.sort(key=lambda row: row["source_index"])
        seed_report = {
            "seed": seed,
            "metrics": summarize_rows(seed_rows, len(descriptors)),
            "calibrations": calibrations,
        }
        all_seed_reports.append(seed_report)
        rows_path = args.output_dir / f"{args.variant}_seed{seed}_oof.jsonl"
        with rows_path.open("w") as handle:
            for row in seed_rows:
                handle.write(json.dumps(row) + "\n")

    metric_names = (
        "success_rate", "negative_transfer_rate", "exact_negative_transfer_rate", "oracle_regret",
        "negative_transfer_vs_procedural_rate",
        "exact_negative_transfer_vs_procedural_rate",
        "beneficial_recovery_rate", "coverage",
    )
    aggregate = {}
    for name in metric_names:
        values = torch.tensor([report["metrics"][name] for report in all_seed_reports])
        aggregate[name] = {"mean": float(values.mean()), "std": float(values.std(unbiased=len(values) > 1))}
    report = {
        "schema_version": "cuma-controller-oof-v4-reference-relative-calibration",
        "variant": args.variant,
        "descriptor_artifact": str(args.descriptors.resolve()),
        "descriptor_sha256": sha256(args.descriptors),
        "split_protocol": "5-fold episode-disjoint OOF; next fold calibration; remaining 3 folds train",
        "joint_evaluation": (
            "categorical argmax over cached 3x3 points"
            if args.variant == "cuma_categorical"
            else "predicted continuous gains quantized to nearest cached 3x3 point"
        ),
        "joint_calibration": "J risk uses the same nearest cached gain point realized at evaluation",
        "selection_calibration": (
            "safe switches relative to procedural default"
            if args.calibration_reference == "procedural"
            else "non-null interventions relative to null"
        ),
        "configuration": vars(args) | {"descriptors": str(args.descriptors), "output_dir": str(args.output_dir)},
        "seeds": all_seed_reports,
        "aggregate": aggregate,
    }
    report_path = args.output_dir / f"{args.variant}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
