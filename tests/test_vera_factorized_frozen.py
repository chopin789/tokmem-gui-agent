import numpy as np
import torch

from scripts.build_vera_inference_view import make_inference_view
from scripts.eval_vera_factorized_frozen import select_without_target_labels


def test_target_selection_depends_only_on_scores_and_legality():
    semantic = np.asarray([[0.8, 0.3, 0.5], [0.4, 0.7, 0.2]])
    target = np.asarray([[0.2, 0.9, 0.4], [0.8, 0.2, 0.6]])
    generated, closed = select_without_target_labels(
        semantic,
        target,
        donor_pairs=[(0, 1), (1, 2)],
        factor_valid=np.asarray([[True, True], [False, True]]),
    )
    np.testing.assert_array_equal(generated, np.asarray([1, 0]))
    np.testing.assert_array_equal(closed, np.asarray([3, 4]))


def test_inference_view_excludes_all_target_outcomes():
    base = {
        "schema_version": "base",
        "state_ids": ["a", "b"],
        "candidate_names": [str(index) for index in range(12)],
        "state_context": torch.zeros(2, 4),
        "candidate_features": torch.zeros(2, 12, 5),
        "feature_layout": {"disagreement": [1, 2]},
        "outcomes": torch.ones(2, 12),
    }
    closed = {
        "schema_version": "closed",
        "state_ids": ["a", "b"],
        "episode_ids": ["e1", "e2"],
        "candidate_names": base["candidate_names"]
        + [f"factor{index}" for index in range(6)],
        "grammar_candidates": [{"name": f"factor{index}"} for index in range(6)],
        "candidate_valid_mask": torch.ones(2, 18, dtype=torch.bool),
        "outcomes": torch.ones(2, 18),
    }
    view = make_inference_view(closed, base)
    assert "outcomes" not in view
    assert "folds" not in view
    assert view["candidate_features"].shape == (2, 12, 5)
