"""Strict, leakage-auditable retrieval over preserved trajectory indices."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class RetrievalResult:
    index: int
    score: float
    trajectory: dict[str, Any]
    metadata: dict[str, Any]


def normalize_task(text: str) -> str:
    return " ".join(str(text).casefold().split())


class CLIPTextEncoder:
    """Frozen CLIP text encoder matching the preserved 512-D indices."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = "cpu"):
        import torch
        from transformers import AutoTokenizer, CLIPTextModelWithProjection

        self.torch = torch
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = CLIPTextModelWithProjection.from_pretrained(
            model_name, use_safetensors=True
        ).to(self.device)
        self.model.eval().requires_grad_(False)

    def encode(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            batch = {key: value.to(self.device) for key, value in batch.items()}
            with self.torch.no_grad():
                features = self.model(**batch).text_embeds
                features = self.torch.nn.functional.normalize(features.float(), dim=-1)
            rows.append(features.cpu().numpy())
        if not rows:
            return np.empty((0, 512), dtype=np.float32)
        return np.concatenate(rows, axis=0).astype(np.float32, copy=False)


class TrajectoryIndex:
    """Load normalized embeddings and retrieve with explicit self-match filters."""

    def __init__(
        self,
        embeddings: np.ndarray,
        trajectories: list[dict[str, Any]],
        metadata: list[dict[str, Any]],
    ) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("embeddings must have shape [trajectories, dimension]")
        if len(embeddings) != len(trajectories) or len(embeddings) != len(metadata):
            raise ValueError("embedding, trajectory, and metadata counts must match")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms <= 0):
            raise ValueError("zero-norm trajectory embedding")
        self.embeddings = embeddings / norms
        self.trajectories = trajectories
        self.metadata = metadata

    @classmethod
    def load(cls, prefix: str | Path) -> "TrajectoryIndex":
        prefix = Path(prefix)
        embeddings = np.load(prefix.with_suffix(".embeddings.npy"), mmap_mode="r")
        trajectories = json.loads(prefix.with_suffix(".trajectories.json").read_text())
        metadata = json.loads(prefix.with_suffix(".metas.json").read_text())
        return cls(embeddings, trajectories, metadata)

    def search(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 3,
        exclude_episode_ids: Iterable[Any] = (),
        exclude_trajectory_indices: Iterable[int] = (),
        exclude_task_descriptions: Iterable[str] = (),
        require_nonempty_steps: bool = False,
        oversample: int = 8,
    ) -> list[RetrievalResult]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query.shape != (self.embeddings.shape[1],):
            raise ValueError(
                f"query dimension {query.shape} does not match {self.embeddings.shape[1]}"
            )
        norm = np.linalg.norm(query)
        if norm <= 0:
            raise ValueError("query embedding has zero norm")
        scores = np.asarray(self.embeddings @ (query / norm), dtype=np.float32)
        candidate_count = min(len(scores), max(top_k * oversample, top_k))
        candidate_indices = np.argpartition(-scores, candidate_count - 1)[:candidate_count]
        candidate_indices = candidate_indices[np.argsort(-scores[candidate_indices])]
        excluded_episodes = {str(value) for value in exclude_episode_ids}
        excluded_indices = {int(value) for value in exclude_trajectory_indices}
        excluded_tasks = {normalize_task(value) for value in exclude_task_descriptions}
        results: list[RetrievalResult] = []
        for index in candidate_indices:
            index = int(index)
            metadata = self.metadata[index]
            trajectory = self.trajectories[index]
            episode = metadata.get("episode_id", trajectory.get("episode_id"))
            task = metadata.get("task_description", trajectory.get("task_description", ""))
            if index in excluded_indices or (episode is not None and str(episode) in excluded_episodes):
                continue
            if normalize_task(task) in excluded_tasks:
                continue
            if require_nonempty_steps and not trajectory.get("steps"):
                continue
            results.append(
                RetrievalResult(
                    index=index,
                    score=float(scores[index]),
                    trajectory=trajectory,
                    metadata=metadata,
                )
            )
            if len(results) == top_k:
                break
        return results
