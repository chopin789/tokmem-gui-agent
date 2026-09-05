import numpy as np

from scripts.summarize_vera_multiseed import clustered_interval


def test_clustered_interval_is_deterministic_and_contains_observed_delta():
    delta = np.asarray([1, 0, -1, 1, 0, 1], dtype=np.int64)
    episodes = np.asarray(["a", "a", "b", "b", "c", "c"])

    first = clustered_interval(delta, episodes, seed=17, samples=2000)
    second = clustered_interval(delta, episodes, seed=17, samples=2000)

    assert first == second
    assert first[0] <= 100.0 * delta.mean() <= first[1]


def test_clustered_interval_resamples_whole_episodes():
    delta = np.asarray([1, 1, -1, -1], dtype=np.int64)
    episodes = np.asarray(["positive", "positive", "negative", "negative"])

    lower, upper = clustered_interval(delta, episodes, seed=29, samples=4000)

    assert lower == -100.0
    assert upper == 100.0
