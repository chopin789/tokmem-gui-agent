import numpy as np

from eval_vera_frozen import cluster_bootstrap


def _slow_cluster_bootstrap(delta, episodes, seed, samples):
    unique = list(dict.fromkeys(episodes))
    episode_array = np.asarray(episodes)
    grouped = {episode: delta[episode_array == episode] for episode in unique}
    rng = np.random.default_rng(seed)
    values = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        values[index] = np.concatenate([grouped[item] for item in sampled]).mean() * 100.0
    return np.quantile(values, [0.025, 0.975])


def test_cluster_bootstrap_matches_state_weighted_reference():
    episodes = ["a", "a", "b", "c", "c", "c"]
    delta = np.asarray([1, 0, -1, 1, 1, 0], dtype=np.float64)
    expected = _slow_cluster_bootstrap(delta, episodes, seed=17, samples=1000)
    actual = cluster_bootstrap(
        delta,
        episodes,
        seed=17,
        samples=1000,
        chunk_size=73,
    )
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_cluster_bootstrap_rejects_unaligned_inputs():
    try:
        cluster_bootstrap(np.asarray([1.0]), ["a", "b"], seed=17)
    except ValueError as error:
        assert "aligned" in str(error)
    else:
        raise AssertionError("expected an alignment error")
