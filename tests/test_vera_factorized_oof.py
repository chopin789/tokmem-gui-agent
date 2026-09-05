import numpy as np

from scripts.eval_vera_factorized_oof import (
    compose_fav_scores,
    factor_donor_indices,
    mechanism_summary,
)


def test_factor_donor_indices_are_explicit_and_ordered():
    specs = [
        {
            "kind": "typed_factor_binding",
            "operator_source": "0",
            "target_source": "P",
        },
        {
            "kind": "typed_factor_binding",
            "operator_source": "E",
            "target_source": "0",
        },
    ]
    assert factor_donor_indices(specs, ["0", "P", "E", "J"]) == [(0, 1), (2, 0)]


def test_compose_fav_scores_uses_raw_donor_products_and_masks_invalid():
    semantic = np.asarray([[0.9, 0.4, 0.2], [0.6, 0.8, 0.1]])
    target = np.asarray([[0.1, 0.7, 0.5], [0.9, 0.2, 0.3]])
    valid = np.asarray([[True, False], [True, True]])
    generated, closed = compose_fav_scores(
        semantic,
        target,
        donor_pairs=[(0, 1), (2, 0)],
        factor_valid=valid,
    )
    np.testing.assert_allclose(generated, semantic * target)
    np.testing.assert_allclose(closed[:, 3], semantic[:, 0] * target[:, 1])
    assert np.isneginf(closed[0, 4])
    assert closed[1, 4] == semantic[1, 2] * target[1, 0]


def test_mechanism_summary_counts_rescue_and_harm():
    # Two generated and one factor candidate. The factor rescues row 0 and
    # harms row 1; row 2 is unchanged.
    outcomes = np.asarray(
        [
            [0, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
        ]
    )
    generated = np.asarray([0, 0, 1])
    closed = np.asarray([2, 2, 1])
    report = mechanism_summary(outcomes, generated, closed, generated_count=2)
    assert report["beneficial_switches"] == 1
    assert report["harmful_switches"] == 1
    assert report["net_successes"] == 0
    assert report["unique_factor_holes"] == 1
    assert report["unique_holes_recovered"] == 1
    assert report["factor_selections"] == 2
    assert report["factor_selected_successes"] == 1
    assert report["factor_selection_precision"] == 0.5
