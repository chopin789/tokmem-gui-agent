#!/usr/bin/env python3
"""Build candidate-to-accessibility-graph alignment features for VERA.

All graph nodes come from the accessibility tree exposed in the model input.
Candidate actions come from policy drafts.  The builder never reads gold
actions or benchmark outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F


SOURCE_NAMES = ("0", "P", "E")
COORDINATE_PATTERN = re.compile(r"^\((-?[0-9.]+),\s*(-?[0-9.]+)\)$")
TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_accessibility_tree(record: dict) -> list[tuple[str, float, float]]:
    prompt = str(record["conversations"][0]["value"])
    marker = "Accessibility tree: "
    if marker not in prompt:
        return []
    raw = prompt.split(marker, 1)[1].lstrip()
    tree, _ = json.JSONDecoder().raw_decode(raw)
    nodes = []
    for label, coordinate in tree.items():
        match = COORDINATE_PATTERN.match(str(coordinate))
        if match is not None:
            nodes.append((str(label), float(match.group(1)), float(match.group(2))))
    return nodes


def action_and_target(candidate: dict) -> tuple[dict, str]:
    action = candidate.get("details", {}).get("predicted_action")
    if not isinstance(action, dict):
        return {}, ""
    for key in ("target", "app_name", "element", "text"):
        value = action.get(key)
        if isinstance(value, str) and value.strip():
            return action, value.strip()
    return action, ""


def lexical_scores(target: str, labels: list[str]) -> torch.Tensor:
    if not target or not labels:
        return torch.zeros(len(labels))
    target_tokens = set(TOKEN_PATTERN.findall(target.casefold()))
    if not target_tokens:
        return torch.zeros(len(labels))
    values = []
    for label in labels:
        label_tokens = set(TOKEN_PATTERN.findall(label.casefold()))
        union = target_tokens | label_tokens
        jaccard = len(target_tokens & label_tokens) / len(union) if union else 0.0
        containment = len(target_tokens & label_tokens) / len(target_tokens)
        values.append(max(jaccard, containment))
    return torch.tensor(values, dtype=torch.float32)


def encode_labels(
    labels: list[str],
    *,
    model_name: str,
    device: str,
    batch_size: int,
) -> torch.Tensor:
    from transformers import AutoProcessor, CLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval().requires_grad_(False)
    rows = []
    for start in range(0, len(labels), batch_size):
        stop = min(start + batch_size, len(labels))
        inputs = processor(
            text=labels[start:stop],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = model.text_model(**inputs)
            features = model.text_projection(output.pooler_output)
        rows.append(F.normalize(features.float(), dim=-1).cpu())
        if stop % (batch_size * 10) == 0 or stop == len(labels):
            print(json.dumps({"encoded_labels": stop, "total_labels": len(labels)}), flush=True)
    return torch.cat(rows)


def padded_kth(sorted_values: torch.Tensor, index: int, default: float) -> float:
    if len(sorted_values) == 0:
        return default
    return float(sorted_values[min(index, len(sorted_values) - 1)])


def candidate_features(
    *,
    action: dict,
    target: str,
    labels: list[str],
    coordinates: torch.Tensor,
    label_embeddings: torch.Tensor,
    proposal_embedding: torch.Tensor,
    instruction_embedding: torch.Tensor,
    coordinate_width: float,
    coordinate_height: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    node_count = len(labels)
    tree_valid = float(node_count > 0)
    x, y = action.get("x"), action.get("y")
    coordinate_valid = isinstance(x, (int, float)) and isinstance(y, (int, float))
    default_distance = math.sqrt(2.0)
    if coordinate_valid and node_count:
        candidate = torch.tensor(
            [float(x) / coordinate_width, float(y) / coordinate_height], dtype=torch.float32
        )
        deltas = coordinates - candidate
        distances = deltas.square().sum(dim=-1).sqrt()
        order = distances.argsort()
        sorted_distances = distances[order]
        nearest_delta = deltas[order[0]]
    else:
        distances = torch.full((node_count,), default_distance)
        order = torch.arange(node_count)
        sorted_distances = distances
        nearest_delta = torch.zeros(2)

    geometry = torch.tensor(
        [
            tree_valid,
            float(coordinate_valid),
            min(math.log1p(node_count) / 6.0, 1.5),
            padded_kth(sorted_distances, 0, default_distance),
            padded_kth(sorted_distances, 1, default_distance),
            padded_kth(sorted_distances, 2, default_distance),
            padded_kth(sorted_distances, 4, default_distance),
            float(nearest_delta[0]),
            float(nearest_delta[1]),
            *[
                float((distances <= radius).float().mean()) if node_count and coordinate_valid else 0.0
                for radius in (0.005, 0.015, 0.03, 0.06, 0.12, 0.24)
            ],
            float(sorted_distances[0] <= 0.005) if node_count and coordinate_valid else 0.0,
            float(bool(target)),
        ],
        dtype=torch.float32,
    )

    if node_count == 0:
        return geometry, torch.zeros(32)
    proposal_similarity = label_embeddings @ proposal_embedding
    instruction_similarity = label_embeddings @ instruction_embedding
    lexical = lexical_scores(target, labels)
    nearest_indices = order[: min(5, node_count)]
    nearest_three = order[: min(3, node_count)]
    nearest_proposal = proposal_similarity[nearest_indices]
    nearest_instruction = instruction_similarity[nearest_indices]
    best_proposal = int(proposal_similarity.argmax())
    best_instruction = int(instruction_similarity.argmax())
    best_lexical = int(lexical.argmax()) if target and len(lexical) else None

    joint_values = []
    for penalty in (0.25, 0.5, 1.0, 2.0, 4.0):
        joint = proposal_similarity - penalty * distances
        best = int(joint.argmax())
        joint_values.extend([float(joint[best]), float(proposal_similarity[best]), float(distances[best])])

    semantic = torch.tensor(
        [
            float(proposal_similarity.max()),
            float(proposal_similarity.mean()),
            float(proposal_similarity.std(unbiased=False)),
            float(proposal_similarity.topk(min(3, node_count)).values.mean()),
            float(nearest_proposal[0]),
            float(nearest_proposal.mean()),
            float(proposal_similarity[nearest_three].max()),
            float(distances[best_proposal]),
            float(instruction_similarity.max()),
            float(instruction_similarity.mean()),
            float(instruction_similarity.std(unbiased=False)),
            float(nearest_instruction[0]),
            float(nearest_instruction.mean()),
            float(distances[best_instruction]),
            float(lexical.max()) if target else 0.0,
            float(distances[best_lexical]) if best_lexical is not None else default_distance,
            *joint_values,
        ],
        dtype=torch.float32,
    )
    if semantic.numel() != 31:
        raise AssertionError(semantic.shape)
    semantic = torch.cat([semantic, torch.tensor([float(coordinate_valid and node_count > 0)])])
    return geometry, semantic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--descriptors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=384)
    parser.add_argument("--coordinate-width", type=float, default=1080.0)
    parser.add_argument("--coordinate-height", type=float, default=2400.0)
    args = parser.parse_args()

    descriptor_artifact = torch.load(args.descriptors, map_location="cpu", weights_only=False)
    provenance = descriptor_artifact["provenance"]
    cache_path = Path(provenance["cache"])
    dataset_path = Path(provenance["dataset"])
    cache_by_id = {str(row["state_id"]): row for row in read_jsonl(cache_path)}
    dataset_by_id = {str(row["id"]): row for row in read_jsonl(dataset_path)}
    state_ids = [str(item) for item in descriptor_artifact["state_ids"]]
    nodes_by_state = [parse_accessibility_tree(dataset_by_id[state_id]) for state_id in state_ids]
    unique_labels = sorted({label for nodes in nodes_by_state for label, _, _ in nodes})
    label_rows = encode_labels(
        unique_labels,
        model_name=provenance["clip_model"],
        device=args.device,
        batch_size=args.batch_size,
    )
    label_to_index = {label: index for index, label in enumerate(unique_labels)}

    descriptors = descriptor_artifact["descriptors"].float()
    layout = descriptor_artifact["feature_layout"]
    text_start, text_stop = layout["shared_text"]
    proposal_start, _ = layout["policy_proposal"]
    instructions = descriptors[:, 0, text_start:text_stop]
    proposals = descriptors[:, :, proposal_start : proposal_start + 512]
    geometry_rows = []
    semantic_rows = []
    for state_index, (state_id, nodes) in enumerate(zip(state_ids, nodes_by_state)):
        labels = [node[0] for node in nodes]
        coordinates = torch.tensor(
            [[node[1] / args.coordinate_width, node[2] / args.coordinate_height] for node in nodes],
            dtype=torch.float32,
        ).reshape(-1, 2)
        node_embeddings = (
            label_rows[torch.tensor([label_to_index[label] for label in labels])]
            if labels
            else torch.empty(0, 512)
        )
        geometry_candidates = []
        semantic_candidates = []
        for source_index, source in enumerate(SOURCE_NAMES):
            action, target = action_and_target(cache_by_id[state_id]["atomic"][source])
            geometry, semantic = candidate_features(
                action=action,
                target=target,
                labels=labels,
                coordinates=coordinates,
                label_embeddings=node_embeddings,
                proposal_embedding=proposals[state_index, source_index],
                instruction_embedding=instructions[state_index],
                coordinate_width=args.coordinate_width,
                coordinate_height=args.coordinate_height,
            )
            geometry_candidates.append(geometry)
            semantic_candidates.append(semantic)
        geometry_rows.append(torch.stack(geometry_candidates))
        semantic_rows.append(torch.stack(semantic_candidates))
        if (state_index + 1) % 200 == 0:
            print(json.dumps({"states": state_index + 1, "total": len(state_ids)}), flush=True)

    geometry_features = torch.stack(geometry_rows)
    semantic_features = torch.stack(semantic_rows)
    artifact = {
        "schema_version": "vera-ui-graph-features-v1",
        "state_ids": state_ids,
        "source_names": SOURCE_NAMES,
        "geometry_features": geometry_features.half(),
        "semantic_features": semantic_features.half(),
        "provenance": {
            "descriptors": str(args.descriptors.resolve()),
            "descriptors_sha256": sha256(args.descriptors),
            "cache": str(cache_path.resolve()),
            "cache_sha256": sha256(cache_path),
            "dataset": str(dataset_path.resolve()),
            "dataset_sha256": sha256(dataset_path),
            "clip_model": provenance["clip_model"],
            "coordinate_frame": [args.coordinate_width, args.coordinate_height],
            "unique_node_labels": len(unique_labels),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "states": len(state_ids),
        "nonempty_trees": sum(bool(nodes) for nodes in nodes_by_state),
        "unique_node_labels": len(unique_labels),
        "geometry_shape": list(geometry_features.shape),
        "semantic_shape": list(semantic_features.shape),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
