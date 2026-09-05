#!/usr/bin/env python3
"""Append zero-decoding typed factor recombinations to a VERA web bank.

For every ordered pair of distinct atomic sources, the candidate takes the
operation and value from the first source and the grounded target from the
second.  The six pair definitions are fixed before labels are read; outcomes
are materialized only for verifier supervision and evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:
    from build_controller_descriptors import proposal_text, scalar_action_features
    from build_vera_candidate_bank import encode_proposals
    from build_vera_ui_graph_features import read_jsonl
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.build_controller_descriptors import (
        proposal_text,
        scalar_action_features,
    )
    from scripts.build_vera_candidate_bank import encode_proposals
    from scripts.build_vera_ui_graph_features import read_jsonl


ATOMIC_SOURCES = ("0", "P", "E")
FACTOR_PAIRS = tuple(
    (operator_source, target_source)
    for operator_source in ATOMIC_SOURCES
    for target_source in ATOMIC_SOURCES
    if operator_source != target_source
)


def predicted_action(candidate: dict[str, Any]) -> dict[str, Any]:
    value = candidate.get("details", {}).get("predicted_action")
    return dict(value) if isinstance(value, dict) else {}


def canonical_web_action(action: dict[str, Any]) -> dict[str, Any] | None:
    """Canonicalize web actions before deterministic deduplication."""

    operation = str(action.get("operation") or "").upper()
    if operation not in {"CLICK", "TYPE", "SELECT"}:
        return None
    if isinstance(action.get("x"), (int, float)) and isinstance(
        action.get("y"), (int, float)
    ):
        location: dict[str, Any] = {"x": action["x"], "y": action["y"]}
    else:
        node_id = action.get("backend_node_id") or action.get("element_id")
        if node_id is None:
            return None
        location = {"backend_node_id": str(node_id)}
    canonical: dict[str, Any] = {
        "action_type": operation.casefold(),
        "operation": operation,
        **location,
    }
    if operation in {"TYPE", "SELECT"}:
        value = str(action.get("value") or action.get("text") or "")
        canonical["value"] = value
        canonical["text" if operation == "TYPE" else "option"] = value
    else:
        # Preserve malformed CLICK values while deduplicating generated
        # candidates because the official operation-F1 metric observes them.
        # Legal factor bindings omit this field and therefore canonicalize to
        # the empty value as intended.
        canonical["value"] = str(action.get("value") or action.get("text") or "")
    return canonical


def compose_web_action(
    operator_candidate: dict[str, Any], target_candidate: dict[str, Any]
) -> dict[str, Any] | None:
    """Legally bind web operation/value slots to another proposal's target."""

    operator = predicted_action(operator_candidate)
    target = predicted_action(target_candidate)
    operation = str(operator.get("operation") or "").upper()
    location: dict[str, Any] = {}
    if isinstance(target.get("x"), (int, float)) and isinstance(
        target.get("y"), (int, float)
    ):
        location = {"x": target["x"], "y": target["y"]}
    else:
        node_id = target.get("backend_node_id") or target.get("element_id")
        if node_id is not None:
            location = {"backend_node_id": str(node_id)}
    if not location:
        return None

    action: dict[str, Any] = {
        "operation": operation,
        **location,
    }
    if operation in {"TYPE", "SELECT"}:
        action["value"] = str(operator.get("value") or operator.get("text") or "")
    return canonical_web_action(action)


def factor_success(
    operator_candidate: dict[str, Any], target_candidate: dict[str, Any]
) -> bool:
    """Strict step success factorizes into exact operation and correct target."""

    return bool(
        float(operator_candidate.get("details", {}).get("operation_f1", 0.0))
        == 1.0
        and target_candidate.get("details", {}).get("element_correct", False)
    )


def candidate_record(action: dict[str, Any] | None) -> dict[str, Any]:
    prediction = (
        "action: " + json.dumps(action, ensure_ascii=False, sort_keys=True)
        if action is not None
        else "UNPARSED"
    )
    return {
        "details": {"predicted_action": action},
        "prediction": prediction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-model")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=384)
    args = parser.parse_args()

    bank = torch.load(args.bank, map_location="cpu", weights_only=False)
    names = list(bank["candidate_names"])
    if names[:3] != list(ATOMIC_SOURCES) or len(names) != 12:
        raise ValueError("factor closure expects the registered 12-candidate bank")
    rows = read_jsonl(args.cache)
    rows_by_id = {str(row["state_id"]): row for row in rows}
    state_ids = list(map(str, bank["state_ids"]))
    if len(rows_by_id) != len(rows) or set(rows_by_id) != set(state_ids):
        raise ValueError("cache IDs must match the candidate bank exactly")
    rows = [rows_by_id[state_id] for state_id in state_ids]

    factor_names = [
        f"F_{operator}_TO_{target}" for operator, target in FACTOR_PAIRS
    ]
    factor_actions: list[list[dict[str, Any] | None]] = []
    factor_outcomes: list[list[float]] = []
    factor_valid: list[list[bool]] = []
    factor_records: list[list[dict[str, Any]]] = []
    for row in rows:
        atomic = row["atomic"]
        generated = [atomic[source] for source in ATOMIC_SOURCES] + list(
            row["joint_lattice"]
        )
        generated_signatures = {
            json.dumps(canonical, ensure_ascii=False, sort_keys=True)
            for candidate in generated
            if (canonical := canonical_web_action(predicted_action(candidate)))
            is not None
        }
        seen_factor_signatures: set[str] = set()
        actions = []
        outcomes = []
        valid = []
        records = []
        for operator_source, target_source in FACTOR_PAIRS:
            action = compose_web_action(
                atomic[operator_source], atomic[target_source]
            )
            signature = (
                json.dumps(action, ensure_ascii=False, sort_keys=True)
                if action is not None
                else ""
            )
            is_valid = bool(
                action is not None
                and signature not in generated_signatures
                and signature not in seen_factor_signatures
            )
            if is_valid:
                seen_factor_signatures.add(signature)
            actions.append(action)
            valid.append(is_valid)
            outcomes.append(
                float(
                    is_valid
                    and factor_success(
                        atomic[operator_source], atomic[target_source]
                    )
                )
            )
            records.append(candidate_record(action))
        factor_actions.append(actions)
        factor_outcomes.append(outcomes)
        factor_valid.append(valid)
        factor_records.append(records)

    clip_model = args.clip_model or str(bank["provenance"]["clip_model"])
    flat_texts = [
        proposal_text(candidate)
        for state_candidates in factor_records
        for candidate in state_candidates
    ]
    proposal = encode_proposals(
        flat_texts,
        model_name=clip_model,
        device=args.device,
        batch_size=args.batch_size,
    ).reshape(len(state_ids), len(FACTOR_PAIRS), -1)

    existing = bank["candidate_features"].float()
    layout = {key: list(map(int, value)) for key, value in bank["feature_layout"].items()}
    instruction = bank["state_context"].float()[:, :512]
    image = bank["state_context"].float()[:, 512:1024]
    action_features = torch.stack(
        [
            torch.stack(
                [
                    scalar_action_features(
                        action,
                        list(bank["action_type_vocabulary"]),
                        coordinate_width=1000.0,
                        coordinate_height=1000.0,
                    )
                    for action in state_actions
                ]
            )
            for state_actions in factor_actions
        ]
    )
    ui_start, ui_stop = layout["ui_geometry"]
    target_indices = [ATOMIC_SOURCES.index(target) for _, target in FACTOR_PAIRS]
    geometry = existing[:, target_indices, ui_start:ui_stop]
    disagreement_width = layout["disagreement"][1] - layout["disagreement"][0]
    disagreement = torch.zeros(
        len(state_ids), len(FACTOR_PAIRS), disagreement_width
    )
    old_source_width = layout["source_identity"][1] - layout["source_identity"][0]
    factor_identity = torch.zeros(len(state_ids), len(FACTOR_PAIRS), 6)
    for index, (operator_source, target_source) in enumerate(FACTOR_PAIRS):
        factor_identity[:, index, ATOMIC_SOURCES.index(operator_source)] = 1.0
        factor_identity[:, index, 3 + ATOMIC_SOURCES.index(target_source)] = 1.0
    proposal_start, proposal_stop = layout["proposal"]
    operator_indices = [
        ATOMIC_SOURCES.index(operator) for operator, _ in FACTOR_PAIRS
    ]
    operator_donor_embeddings = existing[
        :, operator_indices, proposal_start:proposal_stop
    ]
    target_donor_embeddings = existing[
        :, target_indices, proposal_start:proposal_stop
    ]
    factor_valid_tensor = torch.tensor(factor_valid, dtype=torch.bool)
    source_identity = torch.cat(
        [
            torch.zeros(
                len(state_ids), len(FACTOR_PAIRS), old_source_width
            ),
            factor_identity,
            operator_donor_embeddings,
            target_donor_embeddings,
            factor_valid_tensor.float().unsqueeze(-1),
        ],
        dim=-1,
    )
    factor_features = torch.cat(
        [
            proposal,
            proposal * instruction[:, None, :],
            proposal * image[:, None, :],
            action_features,
            geometry,
            disagreement,
            source_identity,
        ],
        dim=-1,
    )
    appended_width = 6 + 2 * (proposal_stop - proposal_start) + 1
    existing_padded = F.pad(existing, (0, appended_width))
    candidate_features = torch.cat([existing_padded, factor_features], dim=1)
    factor_outcomes_tensor = torch.tensor(factor_outcomes, dtype=torch.float32)
    outcomes = torch.cat([bank["outcomes"].float(), factor_outcomes_tensor], dim=1)
    base_valid = bank.get(
        "candidate_valid_mask", torch.ones_like(bank["outcomes"], dtype=torch.bool)
    ).bool()
    valid_mask = torch.cat(
        [base_valid, factor_valid_tensor], dim=1
    )

    source_start = layout["source_identity"][0]
    output_layout = dict(layout)
    output_layout["source_identity"] = [source_start, candidate_features.shape[-1]]
    factor_start = existing.shape[-1]
    output_layout["factor_identity"] = [factor_start, factor_start + 6]
    output_layout["operator_donor_embedding"] = [
        factor_start + 6,
        factor_start + 6 + (proposal_stop - proposal_start),
    ]
    output_layout["target_donor_embedding"] = [
        output_layout["operator_donor_embedding"][1],
        output_layout["operator_donor_embedding"][1]
        + (proposal_stop - proposal_start),
    ]
    output_layout["closure_legality"] = [
        output_layout["target_donor_embedding"][1],
        candidate_features.shape[-1],
    ]
    artifact = dict(bank)
    artifact.update(
        {
            "schema_version": "vera-factor-closure-bank-v1",
            "candidate_names": names + factor_names,
            "candidate_features": candidate_features.half(),
            "outcomes": outcomes,
            "candidate_valid_mask": valid_mask,
            "feature_layout": output_layout,
            "grammar_candidates": [
                {
                    "name": name,
                    "kind": "typed_factor_binding",
                    "operator_source": operator,
                    "target_source": target,
                    "requires_model_decoding": False,
                }
                for name, (operator, target) in zip(factor_names, FACTOR_PAIRS)
            ],
            "provenance": {
                **bank["provenance"],
                "base_bank": str(args.bank.resolve()),
                "factor_cache": str(args.cache.resolve()),
                "closure_policy": "six ordered atomic operation/value-to-target bindings; label independent",
                "clip_model": clip_model,
            },
        }
    )
    base_oracle = bank["outcomes"].max(dim=1).values
    closed_oracle = outcomes.max(dim=1).values
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "states": len(state_ids),
        "base_candidates": len(names),
        "factor_candidates": len(factor_names),
        "total_candidates": len(names) + len(factor_names),
        "factor_candidate_names": factor_names,
        "factor_valid_counts": valid_mask[:, len(names) :].sum(dim=0).tolist(),
        "factor_success_counts": factor_outcomes_tensor.sum(dim=0).int().tolist(),
        "base_oracle_success_count": int(base_oracle.sum()),
        "closed_oracle_success_count": int(closed_oracle.sum()),
        "unique_factor_rescues": int((closed_oracle > base_oracle).sum()),
        "candidate_feature_shape": list(candidate_features.shape),
        "output": str(args.output.resolve()),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
