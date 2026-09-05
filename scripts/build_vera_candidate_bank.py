#!/usr/bin/env python3
"""Build a scalable 0/P/E/J candidate bank for the VERA verifier.

The bank exposes every one of the nine joint-intervention drafts separately;
it never uses outcome information to collapse them into an oracle J candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    from build_controller_descriptors import proposal_text, scalar_action_features
    from build_vera_ui_graph_features import parse_accessibility_tree, read_jsonl
except ModuleNotFoundError:  # Supports import as a scripts module.
    from scripts.build_controller_descriptors import (
        proposal_text,
        scalar_action_features,
    )
    from scripts.build_vera_ui_graph_features import (
        parse_accessibility_tree,
        read_jsonl,
    )
from cuma.vera import build_candidate_features


ATOMIC_NAMES = ("0", "P", "E")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_proposals(
    texts: list[str], *, model_name: str, device: str, batch_size: int
) -> torch.Tensor:
    from transformers import AutoProcessor, CLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval().requires_grad_(False)
    rows = []
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        inputs = processor(
            text=texts[start:stop], padding=True, truncation=True, return_tensors="pt"
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = model.text_model(**inputs)
            features = model.text_projection(output.pooler_output)
        rows.append(F.normalize(features.float(), dim=-1).cpu())
        if stop % (batch_size * 10) == 0 or stop == len(texts):
            print(json.dumps({"encoded_proposals": stop, "total": len(texts)}), flush=True)
    return torch.cat(rows)


def action(candidate: dict) -> dict:
    value = candidate.get("details", {}).get("predicted_action")
    return value if isinstance(value, dict) else {}


def normalized_coordinate(value: dict, width: float, height: float) -> torch.Tensor | None:
    x, y = value.get("x"), value.get("y")
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    return torch.tensor([float(x) / width, float(y) / height])


def ui_geometry(
    value: dict,
    nodes: list[tuple[str, float, float]],
    *,
    width: float,
    height: float,
) -> torch.Tensor:
    coordinate = normalized_coordinate(value, width, height)
    node_coordinates = torch.tensor(
        [[x / width, y / height] for _, x, y in nodes], dtype=torch.float32
    ).reshape(-1, 2)
    default = math.sqrt(2.0)
    if coordinate is not None and len(nodes):
        deltas = node_coordinates - coordinate
        distances = deltas.square().sum(dim=-1).sqrt()
        order = distances.argsort()
        nearest_delta = deltas[order[0]]
        sorted_distances = distances[order]
    else:
        distances = torch.full((len(nodes),), default)
        sorted_distances = distances
        nearest_delta = torch.zeros(2)

    def kth(index: int) -> float:
        if not len(sorted_distances):
            return default
        return float(sorted_distances[min(index, len(sorted_distances) - 1)])

    return torch.tensor(
        [
            float(bool(nodes)),
            float(coordinate is not None),
            min(math.log1p(len(nodes)) / 6.0, 1.5),
            kth(0),
            kth(1),
            kth(2),
            kth(4),
            float(nearest_delta[0]),
            float(nearest_delta[1]),
            *[
                float((distances <= radius).float().mean())
                if len(nodes) and coordinate is not None
                else 0.0
                for radius in (0.005, 0.015, 0.03, 0.06, 0.12, 0.24)
            ],
            float(kth(0) <= 0.005) if coordinate is not None and len(nodes) else 0.0,
        ]
    )


def disagreement_features(
    candidate_index: int,
    actions: list[dict],
    *,
    width: float,
    height: float,
) -> torch.Tensor:
    own = actions[candidate_index]
    own_type = str(own.get("action_type", "UNPARSED")) if own else "UNPARSED"
    own_coordinate = normalized_coordinate(own, width, height)
    same_type = [
        str(other.get("action_type", "UNPARSED")) == own_type if other else own_type == "UNPARSED"
        for index, other in enumerate(actions)
        if index != candidate_index
    ]
    own_signature = json.dumps(own, ensure_ascii=False, sort_keys=True) if own else "UNPARSED"
    duplicate_fraction = sum(
        (json.dumps(other, ensure_ascii=False, sort_keys=True) if other else "UNPARSED")
        == own_signature
        for index, other in enumerate(actions)
        if index != candidate_index
    ) / max(1, len(actions) - 1)
    distances = []
    if own_coordinate is not None:
        for index, other in enumerate(actions):
            if index == candidate_index:
                continue
            other_coordinate = normalized_coordinate(other, width, height)
            if other_coordinate is not None:
                distances.append(float((own_coordinate - other_coordinate).square().sum().sqrt()))
    return torch.tensor(
        [
            float(bool(own)),
            sum(same_type) / max(1, len(same_type)),
            duplicate_fraction,
            min(distances) if distances else math.sqrt(2.0),
            sum(distances) / len(distances) if distances else math.sqrt(2.0),
            max(distances) if distances else math.sqrt(2.0),
            sum(distance <= 0.015 for distance in distances) / max(1, len(distances)),
            sum(distance <= 0.06 for distance in distances) / max(1, len(distances)),
        ],
        dtype=torch.float32,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--coordinate-width", type=float, default=1080.0)
    parser.add_argument("--coordinate-height", type=float, default=2400.0)
    parser.add_argument(
        "--reference-bank",
        type=Path,
        help="freeze action vocabulary and candidate layout from an existing VERA bank",
    )
    args = parser.parse_args()

    descriptors_artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    provenance = descriptors_artifact["provenance"]
    cache_path = Path(provenance["cache"])
    dataset_path = Path(provenance["dataset"])
    cache_by_id = {str(row["state_id"]): row for row in read_jsonl(cache_path)}
    dataset_by_id = {str(row["id"]): row for row in read_jsonl(dataset_path)}
    state_ids = [str(value) for value in descriptors_artifact["state_ids"]]
    first_row = cache_by_id[state_ids[0]]
    j_gains = [tuple(map(float, item["gains"])) for item in first_row["joint_lattice"]]
    candidate_names = list(ATOMIC_NAMES) + [
        f"J_{procedural:g}_{episodic:g}" for procedural, episodic in j_gains
    ]

    candidate_rows = []
    outcome_rows = []
    for state_id in state_ids:
        row = cache_by_id[state_id]
        candidates = [row["atomic"][source] for source in ATOMIC_NAMES] + row["joint_lattice"]
        if [tuple(map(float, item["gains"])) for item in row["joint_lattice"]] != j_gains:
            raise ValueError("J gain ordering changed across states")
        candidate_rows.append(candidates)
        outcome_rows.append([float(candidate["outcome"][0]) for candidate in candidates])

    flat_texts = [proposal_text(candidate) for row in candidate_rows for candidate in row]
    proposal_embeddings = encode_proposals(
        flat_texts,
        model_name=provenance["clip_model"],
        device=args.device,
        batch_size=args.batch_size,
    ).reshape(len(state_ids), len(candidate_names), -1)

    all_actions = [action(candidate) for row in candidate_rows for candidate in row]
    reference_bank = (
        torch.load(args.reference_bank, map_location="cpu", weights_only=False)
        if args.reference_bank is not None
        else None
    )
    if reference_bank is not None:
        if list(reference_bank["candidate_names"]) != candidate_names:
            raise ValueError("candidate names differ from the reference bank")
        action_vocabulary = list(reference_bank["action_type_vocabulary"])
    else:
        action_vocabulary = sorted(
            {str(value.get("action_type", "unknown")) for value in all_actions if value}
        )
    action_scalars = torch.stack(
        [
            torch.stack(
                [
                    scalar_action_features(
                        action(candidate),
                        action_vocabulary,
                        coordinate_width=args.coordinate_width,
                        coordinate_height=args.coordinate_height,
                    )
                    for candidate in row
                ]
            )
            for row in candidate_rows
        ]
    )

    descriptors = descriptors_artifact["descriptors"].float()
    layout = descriptors_artifact["feature_layout"]
    shared_stop = layout["shared_interaction"][1]
    memory_start = layout["procedural_tokens"][0]
    memory_stop = layout["episodic_retrieval"][1]
    proposal_start, proposal_stop = layout["policy_proposal"]
    state_context = torch.cat(
        [
            descriptors[:, 0, :shared_stop],
            descriptors[:, 1, memory_start:memory_stop],
            descriptors[:, 2, memory_start:memory_stop],
            *[descriptors[:, source, proposal_start:proposal_stop] for source in range(3)],
        ],
        dim=-1,
    )
    instruction_embeddings = descriptors[:, 0, layout["shared_text"][0] : layout["shared_text"][1]]
    image_embeddings = descriptors[:, 0, layout["shared_image"][0] : layout["shared_image"][1]]

    geometry_rows = []
    disagreement_rows = []
    source_rows = []
    for state_index, state_id in enumerate(state_ids):
        nodes = parse_accessibility_tree(dataset_by_id[state_id])
        actions = [action(candidate) for candidate in candidate_rows[state_index]]
        geometry_rows.append(
            torch.stack(
                [
                    ui_geometry(
                        value,
                        nodes,
                        width=args.coordinate_width,
                        height=args.coordinate_height,
                    )
                    for value in actions
                ]
            )
        )
        disagreement_rows.append(
            torch.stack(
                [
                    disagreement_features(
                        index,
                        actions,
                        width=args.coordinate_width,
                        height=args.coordinate_height,
                    )
                    for index in range(len(actions))
                ]
            )
        )
        identities = []
        for candidate_index in range(len(candidate_names)):
            identity = torch.zeros(8)
            identity[min(candidate_index, 3)] = 1.0
            if candidate_index >= 3:
                identity[4] = j_gains[candidate_index - 3][0]
                identity[5] = j_gains[candidate_index - 3][1]
                identity[6] = identity[4] * identity[5]
            identity[7] = candidate_index / (len(candidate_names) - 1)
            identities.append(identity)
        source_rows.append(torch.stack(identities))
        if (state_index + 1) % 400 == 0:
            print(json.dumps({"states": state_index + 1, "total": len(state_ids)}), flush=True)

    geometry = torch.stack(geometry_rows)
    disagreement = torch.stack(disagreement_rows)
    source_features = torch.stack(source_rows)
    candidate_features = build_candidate_features(
        proposal_embeddings=proposal_embeddings,
        instruction_embeddings=instruction_embeddings,
        image_embeddings=image_embeddings,
        action_features=action_scalars,
        ui_graph_features=geometry,
        disagreement_features=disagreement,
        source_features=source_features,
    )
    outcomes = torch.tensor(outcome_rows, dtype=torch.float32)
    artifact = {
        "schema_version": "vera-candidate-bank-v1",
        "state_ids": state_ids,
        "episode_ids": descriptors_artifact["episode_ids"],
        "folds": descriptors_artifact["folds"],
        "candidate_names": candidate_names,
        "j_gains": j_gains,
        "state_context": state_context.half(),
        "candidate_features": candidate_features.half(),
        "outcomes": outcomes,
        "action_type_vocabulary": action_vocabulary,
        "feature_layout": {
            "proposal": [0, 512],
            "proposal_instruction": [512, 1024],
            "proposal_image": [1024, 1536],
            "action": [1536, 1536 + action_scalars.shape[-1]],
            "ui_geometry": [
                1536 + action_scalars.shape[-1],
                1536 + action_scalars.shape[-1] + geometry.shape[-1],
            ],
            "disagreement": [
                1536 + action_scalars.shape[-1] + geometry.shape[-1],
                1536 + action_scalars.shape[-1] + geometry.shape[-1] + disagreement.shape[-1],
            ],
            "source_identity": [
                1536 + action_scalars.shape[-1] + geometry.shape[-1] + disagreement.shape[-1],
                candidate_features.shape[-1],
            ],
        },
        "provenance": {
            "descriptors": str(args.descriptors.resolve()),
            "descriptors_sha256": sha256(args.descriptors),
            "cache": str(cache_path.resolve()),
            "cache_sha256": sha256(cache_path),
            "dataset": str(dataset_path.resolve()),
            "dataset_sha256": sha256(dataset_path),
            "clip_model": provenance["clip_model"],
            "teacher_selection": "none; all nine J drafts remain separate",
            "reference_bank": (
                str(args.reference_bank.resolve()) if args.reference_bank is not None else None
            ),
        },
    }
    if reference_bank is not None:
        if state_context.shape[1] != reference_bank["state_context"].shape[1]:
            raise ValueError("state-context width differs from the reference bank")
        if candidate_features.shape[2] != reference_bank["candidate_features"].shape[2]:
            raise ValueError("candidate-feature width differs from the reference bank")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "states": len(state_ids),
        "candidates": len(candidate_names),
        "candidate_names": candidate_names,
        "state_context_shape": list(state_context.shape),
        "candidate_feature_shape": list(candidate_features.shape),
        "candidate_success_counts": outcomes.sum(dim=0).int().tolist(),
        "oracle_success_count": int(outcomes.max(dim=1).values.sum()),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
