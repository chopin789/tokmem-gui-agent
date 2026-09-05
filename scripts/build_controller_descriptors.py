#!/usr/bin/env python3
"""Build leakage-safe, inference-time CUMA descriptors and supervision.

Descriptors include the three atomic policy drafts because CUMA is evaluated
as policy-conditional candidate arbitration.  They deliberately exclude gold
actions and every outcome-derived feature.  Outcomes are stored beside the
descriptors only as training targets.  Episode-disjoint folds are assigned
without inspecting any target label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cuma.utility import (
    lexicographic_preferences,
    ordinal_labels_from_null,
    select_joint_lattice_teacher,
)


EPISODE_PATTERN = re.compile(r"episode_([^_/]+)")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def episode_id(row: dict) -> str:
    explicit = row.get("metadata", {}).get("episode_id")
    if explicit is not None:
        return str(explicit)
    image_id = str(row.get("metadata", {}).get("image_id", ""))
    match = EPISODE_PATTERN.search(image_id)
    if match is None:
        raise ValueError(f"cannot recover episode from {image_id!r}")
    return match.group(1)


def balanced_episode_folds(episodes: list[str], num_folds: int) -> torch.Tensor:
    """Greedily balance state counts; target labels are never consulted."""

    counts = Counter(episodes)
    ordered = sorted(
        counts,
        key=lambda item: (
            -counts[item],
            hashlib.sha256(item.encode("utf-8")).hexdigest(),
        ),
    )
    loads = [0] * num_folds
    assignment: dict[str, int] = {}
    for episode in ordered:
        fold = min(range(num_folds), key=lambda value: (loads[value], value))
        assignment[episode] = fold
        loads[fold] += counts[episode]
    return torch.tensor([assignment[item] for item in episodes], dtype=torch.long)


def encode_clip(
    *,
    texts: list[str],
    image_paths: list[Path],
    model_name: str,
    device: str,
    batch_size: int,
    proposal_texts: list[list[str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from transformers import AutoProcessor, CLIPModel

    processor = AutoProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(device)
    model.eval().requires_grad_(False)
    text_rows: list[torch.Tensor] = []
    image_rows: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        images = [Image.open(path).convert("RGB") for path in image_paths[start:stop]]
        inputs = processor(
            text=texts[start:stop],
            images=images,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = model(**inputs)
        text_rows.append(F.normalize(output.text_embeds.float(), dim=-1).cpu())
        image_rows.append(F.normalize(output.image_embeds.float(), dim=-1).cpu())
        print(json.dumps({"encoded": stop, "total": len(texts)}), flush=True)
    flat_proposals = [text for state in proposal_texts for text in state]
    proposal_rows: list[torch.Tensor] = []
    for start in range(0, len(flat_proposals), batch_size * 3):
        stop = min(start + batch_size * 3, len(flat_proposals))
        inputs = processor(
            text=flat_proposals[start:stop],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            text_output = model.text_model(**inputs)
            features = model.text_projection(text_output.pooler_output)
        proposal_rows.append(F.normalize(features.float(), dim=-1).cpu())
    proposal_features = torch.cat(proposal_rows).reshape(len(texts), 3, -1)
    return torch.cat(text_rows), torch.cat(image_rows), proposal_features


def proposal_text(candidate: dict) -> str:
    action = candidate.get("details", {}).get("predicted_action")
    action_text = json.dumps(action, ensure_ascii=False, sort_keys=True) if action else "UNPARSED"
    tail = str(candidate.get("prediction", ""))[-512:]
    return f"{action_text}\n{tail}"


def scalar_action_features(
    action: dict | None,
    vocabulary: list[str],
    *,
    coordinate_width: float = 1080.0,
    coordinate_height: float = 2400.0,
) -> torch.Tensor:
    features = torch.zeros(len(vocabulary) + 8)
    if not isinstance(action, dict):
        return features
    action_type = str(action.get("action_type", "unknown"))
    if action_type in vocabulary:
        features[vocabulary.index(action_type)] = 1.0
    offset = len(vocabulary)
    features[offset] = 1.0
    for position, key in enumerate(("x", "y"), start=1):
        value = action.get(key)
        if isinstance(value, (int, float)):
            # Clipping keeps malformed coordinate proposals bounded without
            # consulting gold data. Web adapters use normalized 1000x1000.
            scale = coordinate_width if key == "x" else coordinate_height
            features[offset + position] = float(np.clip(value / scale, -1.0, 2.0))
    percentage = action.get("percentage")
    if isinstance(percentage, (int, float)):
        features[offset + 3] = float(np.clip(percentage, 0.0, 1.0))
    direction = str(action.get("direction", "")).casefold()
    for position, name in enumerate(("up", "down", "left", "right"), start=4):
        features[offset + position] = float(direction == name)
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--retrieval-manifest", type=Path, required=True)
    parser.add_argument("--trajectory-prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--coordinate-width", type=float, default=1080.0)
    parser.add_argument("--coordinate-height", type=float, default=2400.0)
    parser.add_argument(
        "--reference-descriptors",
        type=Path,
        help="freeze procedural/action vocabularies from an existing descriptor artifact",
    )
    args = parser.parse_args()

    cache = read_jsonl(args.cache)
    records = read_jsonl(args.dataset)
    retrieval_rows = read_jsonl(args.retrieval_manifest)
    retrieval_by_id = {str(row["id"]): row for row in retrieval_rows}
    records_by_id = {str(row["id"]): row for row in records}
    if len(cache) == 0 or len(records_by_id) != len(records):
        raise ValueError("cache must be nonempty and dataset IDs must be unique")
    intervention_versions = {row["intervention_version"] for row in cache}
    if len(intervention_versions) != 1:
        raise ValueError("descriptor cache requires one intervention version")

    state_ids = [str(row["state_id"]) for row in cache]
    if any(item not in records_by_id or item not in retrieval_by_id for item in state_ids):
        raise ValueError("cache state IDs are not covered by dataset/retrieval manifest")
    selected_records = [records_by_id[item] for item in state_ids]
    selected_retrieval = [retrieval_by_id[item] for item in state_ids]
    instructions = [str(row["instruction"]) for row in selected_retrieval]
    image_paths = []
    for record in selected_records:
        recorded_path = Path(str(record["image"]))
        image_paths.append(
            recorded_path
            if recorded_path.is_file()
            else args.image_dir / recorded_path.name
        )
    missing_images = [str(path) for path in image_paths if not path.is_file()]
    if missing_images:
        raise FileNotFoundError(missing_images[:5])

    proposal_candidates = [
        [row["atomic"][source] for source in ("0", "P", "E")] for row in cache
    ]
    proposal_text_rows = [
        [proposal_text(candidate) for candidate in state] for state in proposal_candidates
    ]
    text_features, image_features, proposal_embeddings = encode_clip(
        texts=instructions,
        image_paths=image_paths,
        model_name=args.clip_model,
        device=args.device,
        batch_size=args.batch_size,
        proposal_texts=proposal_text_rows,
    )
    shared = torch.cat([text_features, image_features, text_features * image_features], dim=-1)

    trajectory_embeddings = np.load(
        args.trajectory_prefix.with_suffix(".embeddings.npy"), mmap_mode="r"
    )
    trajectory_embeddings = torch.from_numpy(np.asarray(trajectory_embeddings).copy()).float()
    trajectory_embeddings = F.normalize(trajectory_embeddings, dim=-1)
    if trajectory_embeddings.shape[1] != text_features.shape[1]:
        raise ValueError("trajectory and query CLIP dimensions disagree")

    procedural_tokens = [
        tuple(row["joint_lattice"][0].get("metadata", {}).get("procedural_tokens", []))
        for row in cache
    ]
    reference = (
        torch.load(args.reference_descriptors, map_location="cpu", weights_only=False)
        if args.reference_descriptors is not None
        else None
    )
    token_vocabulary = (
        list(reference["procedural_token_vocabulary"])
        if reference is not None
        else sorted({token for values in procedural_tokens for token in values})
    )
    token_to_index = {token: index for index, token in enumerate(token_vocabulary)}
    p_features = torch.zeros(len(cache), len(token_vocabulary))
    for index, tokens in enumerate(procedural_tokens):
        for token in tokens:
            p_features[index, token_to_index[token]] = 1.0

    e_latents = []
    e_scalars = []
    for row in selected_retrieval:
        retrieval = row["retrieval"][:3]
        if not retrieval:
            raise ValueError(f"empty retrieval for state {row['id']}")
        indices = torch.tensor([int(item["trajectory_index"]) for item in retrieval])
        scores = torch.tensor([float(item["score"]) for item in retrieval])
        weights = scores.softmax(dim=0)
        pooled = (trajectory_embeddings[indices] * weights[:, None]).sum(dim=0)
        e_latents.append(F.normalize(pooled, dim=0))
        padded = F.pad(scores, (0, 3 - len(scores)))
        e_scalars.append(
            torch.cat(
                [
                    padded,
                    torch.stack(
                        [scores.mean(), scores.std(unbiased=False), scores.min(), scores.max(), scores.max() - scores.min()]
                    ),
                ]
            )
        )
    e_features = torch.cat([torch.stack(e_latents), torch.stack(e_scalars)], dim=-1)

    action_types = set()
    for state in proposal_candidates:
        for candidate in state:
            action = candidate.get("details", {}).get("predicted_action")
            if isinstance(action, dict):
                action_types.add(str(action.get("action_type", "unknown")))
    action_vocabulary = (
        list(reference["action_type_vocabulary"])
        if reference is not None
        else sorted(action_types)
    )
    proposal_scalars = torch.stack(
        [
            torch.stack(
                [
                    scalar_action_features(
                        candidate.get("details", {}).get("predicted_action"),
                        action_vocabulary,
                        coordinate_width=args.coordinate_width,
                        coordinate_height=args.coordinate_height,
                    )
                    for candidate in state
                ]
            )
            for state in proposal_candidates
        ]
    )
    disagreement = torch.zeros(len(cache), 3, 5)
    for state_index, state in enumerate(proposal_candidates):
        actions = [candidate.get("details", {}).get("predicted_action") for candidate in state]
        for source in range(3):
            own = actions[source] if isinstance(actions[source], dict) else {}
            others = [actions[index] if isinstance(actions[index], dict) else {} for index in range(3) if index != source]
            own_type = own.get("action_type")
            disagreement[state_index, source, 0] = sum(own_type == item.get("action_type") for item in others) / 2.0
            own_x, own_y = own.get("x"), own.get("y")
            distances = []
            for item in others:
                if all(isinstance(value, (int, float)) for value in (own_x, own_y, item.get("x"), item.get("y"))):
                    dx = (float(own_x) - float(item["x"])) / args.coordinate_width
                    dy = (float(own_y) - float(item["y"])) / args.coordinate_height
                    distances.append(math.sqrt(dx * dx + dy * dy))
            if distances:
                disagreement[state_index, source, 1] = min(distances)
                disagreement[state_index, source, 2] = max(distances)
            prediction = str(state[source].get("prediction", ""))
            disagreement[state_index, source, 3] = min(len(prediction) / 1024.0, 2.0)
            disagreement[state_index, source, 4] = float(bool(own))
    proposal_features = torch.cat([proposal_embeddings, proposal_scalars, disagreement], dim=-1)

    source_identity = torch.eye(3)
    descriptors = []
    for source in range(3):
        p_part = p_features if source == 1 else torch.zeros_like(p_features)
        e_part = e_features if source == 2 else torch.zeros_like(e_features)
        identity = source_identity[source].expand(len(cache), -1)
        descriptors.append(
            torch.cat([shared, p_part, e_part, proposal_features[:, source], identity], dim=-1)
        )
    descriptors_tensor = torch.stack(descriptors, dim=1)

    atomic_outcomes = torch.tensor(
        [[row["atomic"][source]["outcome"] for source in ("0", "P", "E")] for row in cache],
        dtype=torch.float32,
    )
    lattice_outcomes = torch.tensor(
        [[item["outcome"] for item in row["joint_lattice"]] for row in cache],
        dtype=torch.float32,
    )
    lattice_gains = torch.tensor(
        [item["gains"] for item in cache[0]["joint_lattice"]], dtype=torch.float32
    )
    for row in cache:
        if [item["gains"] for item in row["joint_lattice"]] != lattice_gains.tolist():
            raise ValueError("joint lattice ordering differs across states")
    teacher_indices, teacher_gains, teacher_outcomes = select_joint_lattice_teacher(
        lattice_outcomes, lattice_gains
    )
    outcomes = torch.cat([atomic_outcomes, teacher_outcomes[:, None, :]], dim=1)
    preferences = lexicographic_preferences(outcomes)
    sign_targets = ordinal_labels_from_null(preferences)
    gain_mask = lattice_outcomes.ne(lattice_outcomes[:, :1]).any(dim=(1, 2))
    synergy_targets = preferences[:, 3, :3].gt(0).all(dim=-1).float()

    episodes = [episode_id(row) for row in cache]
    folds = balanced_episode_folds(episodes, args.num_folds)
    source_indices = torch.tensor(
        [int(row.get("metadata", {}).get("index", index)) for index, row in enumerate(cache)]
    )
    artifact = {
        "schema_version": "cuma-controller-descriptors-v1",
        "intervention_version": next(iter(intervention_versions)),
        "descriptors": descriptors_tensor.half(),
        "outcomes": outcomes,
        "preferences": preferences,
        "sign_targets": sign_targets,
        "teacher_gains": teacher_gains,
        "teacher_gain_indices": teacher_indices,
        "gain_mask": gain_mask,
        "synergy_targets": synergy_targets,
        "lattice_outcomes": lattice_outcomes,
        "state_ids": state_ids,
        "source_indices": source_indices,
        "episode_ids": episodes,
        "folds": folds,
        "lattice_gains": lattice_gains,
        "feature_layout": {
            "shared_text": [0, 512],
            "shared_image": [512, 1024],
            "shared_interaction": [1024, 1536],
            "procedural_tokens": [1536, 1536 + len(token_vocabulary)],
            "episodic_retrieval": [1536 + len(token_vocabulary), 1536 + len(token_vocabulary) + 520],
            "policy_proposal": [1536 + len(token_vocabulary) + 520, descriptors_tensor.shape[-1] - 3],
            "source_identity": [descriptors_tensor.shape[-1] - 3, descriptors_tensor.shape[-1]],
        },
        "procedural_token_vocabulary": token_vocabulary,
        "action_type_vocabulary": action_vocabulary,
        "provenance": {
            "cache": str(args.cache.resolve()),
            "cache_sha256": sha256(args.cache),
            "dataset": str(args.dataset.resolve()),
            "dataset_sha256": sha256(args.dataset),
            "retrieval_manifest": str(args.retrieval_manifest.resolve()),
            "retrieval_manifest_sha256": sha256(args.retrieval_manifest),
            "trajectory_embeddings": str(args.trajectory_prefix.with_suffix('.embeddings.npy').resolve()),
            "trajectory_embeddings_sha256": sha256(args.trajectory_prefix.with_suffix('.embeddings.npy')),
            "clip_model": args.clip_model,
            "reference_descriptors": (
                str(args.reference_descriptors.resolve())
                if args.reference_descriptors is not None
                else None
            ),
            "fold_policy": "target-blind greedy episode balancing v1",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    report = {
        "schema_version": artifact["schema_version"],
        "states": len(cache),
        "episodes": len(set(episodes)),
        "descriptor_shape": list(descriptors_tensor.shape),
        "fold_state_counts": torch.bincount(folds, minlength=args.num_folds).tolist(),
        "fold_episode_counts": [len({episodes[i] for i in range(len(episodes)) if folds[i] == fold}) for fold in range(args.num_folds)],
        "gain_supervision_states": int(gain_mask.sum()),
        "synergy_states": int(synergy_targets.sum()),
        "source_success": outcomes[..., 0].sum(dim=0).int().tolist(),
        "output": str(args.output.resolve()),
        "output_sha256": sha256(args.output),
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
