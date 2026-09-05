import json
from pathlib import Path

import numpy as np
import torch

from cuma.episodic import QFormer, TrajectoryIndex, trajectory_messages


def test_qformer_compresses_masked_variable_length_sequence() -> None:
    model = QFormer(
        dim=32,
        embedding_dim=24,
        depth=2,
        dim_head=8,
        heads=4,
        num_queries=3,
        share_layers=True,
    )
    hidden = torch.randn(2, 7, 24, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    output = model(hidden, mask)
    output.square().mean().backward()
    assert output.shape == (2, 3, 32)
    assert torch.isfinite(output).all()
    assert hidden.grad is not None


def test_trajectory_index_loads_and_blocks_self_match(tmp_path) -> None:
    prefix = tmp_path / "toy"
    embeddings = np.asarray([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    np.save(prefix.with_suffix(".embeddings.npy"), embeddings)
    prefix.with_suffix(".trajectories.json").write_text(
        json.dumps([{"episode_id": 1}, {"episode_id": 2}, {"episode_id": 3}])
    )
    prefix.with_suffix(".metas.json").write_text(
        json.dumps([{"episode_id": 1}, {"episode_id": 2}, {"episode_id": 3}])
    )
    index = TrajectoryIndex.load(prefix)
    results = index.search(np.asarray([1, 0]), top_k=2, exclude_episode_ids=[1])
    assert [result.metadata["episode_id"] for result in results] == [2, 3]

    task_filtered = index.search(
        np.asarray([1, 0]), top_k=2, exclude_task_descriptions=["missing task"]
    )
    assert [result.index for result in task_filtered] == [0, 1]

    step_filtered = index.search(
        np.asarray([1, 0]), top_k=1, require_nonempty_steps=True
    )
    assert step_filtered == []


def test_preserved_mobile_index_is_aligned() -> None:
    prefix = "legacy/episodic/data/trajectory_db/ac_traj"
    index = TrajectoryIndex.load(prefix)
    assert index.embeddings.shape == (818, 512)
    assert len(index.trajectories) == 818
    assert len(index.metadata) == 818


def test_trajectory_message_requires_image_closure(tmp_path: Path) -> None:
    trajectory = {
        "task_description": "Open Tasks",
        "steps": [{"image": "screen.png", "action": "open_app Tasks"}],
    }
    (tmp_path / "screen.png").write_bytes(b"not-decoded-in-this-test")
    messages = trajectory_messages(trajectory, tmp_path)
    content = messages[0]["content"]
    assert content[0]["text"].startswith("Task: Open Tasks")
    assert content[1]["image"].endswith("screen.png")
    assert content[2]["text"].startswith("Step 1:")

    text_only = trajectory_messages(trajectory, None)[0]["content"]
    assert len(text_only) == 2
    assert text_only[1]["text"].startswith("Step 1:")
