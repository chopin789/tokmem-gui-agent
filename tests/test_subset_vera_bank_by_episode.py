import torch

from scripts.subset_vera_bank_by_episode import subset_bank


def test_subset_bank_preserves_state_alignment_and_static_schema():
    bank = {
        "state_ids": ["a0", "a1", "b0"],
        "episode_ids": ["a", "a", "b"],
        "folds": torch.tensor([0, 0, 1]),
        "state_context": torch.arange(6).reshape(3, 2),
        "candidate_features": torch.arange(18).reshape(3, 2, 3),
        "outcomes": torch.tensor([[1, 0], [0, 1], [1, 1]]),
        "candidate_names": ["0", "P"],
    }
    output = subset_bank(bank, torch.tensor([True, True, False]))
    assert output["state_ids"] == ["a0", "a1"]
    assert output["episode_ids"] == ["a", "a"]
    assert output["state_context"].tolist() == [[0, 1], [2, 3]]
    assert output["outcomes"].tolist() == [[1, 0], [0, 1]]
    assert output["candidate_names"] == ["0", "P"]
