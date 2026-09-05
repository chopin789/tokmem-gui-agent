import json

import pytest
import torch

from cuma.cache import CacheValidationError, read_cache, write_cache
from cuma.oracle import analyze_oracle_headroom, materialize_outcome_matrix


def outcome(success: float, tie_breaker: float = 0.0) -> list[float]:
    return [success, success, success, tie_breaker, 0.0]


def full_row(state_id: str, source_outcomes: dict[str, list[float]], joint: list[tuple[list[float], list[float]]]):
    return {
        "schema_version": 1,
        "state_id": state_id,
        "benchmark": "toy",
        "split": "dev",
        "intervention_version": "version-one",
        "atomic": {
            source: {"outcome": value} for source, value in source_outcomes.items()
        },
        "joint_lattice": [
            {"gains": gains, "outcome": value} for gains, value in joint
        ],
    }


def test_full_cache_materializes_calibrated_joint_and_headroom(tmp_path) -> None:
    rows = [
        full_row(
            "s1",
            {"0": outcome(0), "P": outcome(1), "E": outcome(0)},
            [([0.25, 0.25], outcome(0)), ([0.5, 1.0], outcome(1, 1))],
        ),
        full_row(
            "s2",
            {"0": outcome(1), "P": outcome(0), "E": outcome(0)},
            [([0.25, 0.25], outcome(0)), ([0.5, 1.0], outcome(0))],
        ),
        full_row(
            "s3",
            {"0": outcome(0), "P": outcome(0), "E": outcome(1)},
            [([0.25, 0.25], outcome(0)), ([0.5, 1.0], outcome(0))],
        ),
        full_row(
            "s4",
            {"0": outcome(0), "P": outcome(0), "E": outcome(0)},
            [([0.25, 0.25], outcome(1)), ([0.5, 1.0], outcome(0))],
        ),
    ]
    path = tmp_path / "cache.jsonl"
    summary = write_cache(path, rows)
    loaded = list(read_cache(path))
    _, matrix, sources, gains = materialize_outcome_matrix(loaded)
    report = analyze_oracle_headroom(matrix, sources, bootstrap_samples=100)
    assert summary.rows == 4
    assert sources == ["0", "P", "E", "J"]
    assert gains is not None and gains.shape == (4, 2)
    assert report["oracle_success"] == 1.0
    assert report["best_fixed_success"] == 0.5
    assert report["oracle_headroom"] == 0.5
    assert report["unique_wins"]["E"] == 1
    assert report["unique_wins"]["J"] == 2
    assert report["incremental_oracle_contribution"]["E"]["count"] == 1
    assert report["incremental_oracle_contribution"]["E"]["rate"] == 0.25
    assert report["incremental_oracle_contribution"]["J"]["count"] == 1
    assert report["incremental_oracle_contribution"]["J"]["oracle_without_source"] == 0.75


def test_cache_rejects_duplicate_states(tmp_path) -> None:
    row = full_row(
        "duplicate",
        {"0": outcome(0), "P": outcome(1), "E": outcome(0)},
        [([0.25, 0.25], outcome(1))],
    )
    with pytest.raises(CacheValidationError, match="duplicate state_id"):
        write_cache(tmp_path / "bad.jsonl", [row, row])


def test_partial_cache_requires_explicit_opt_in(tmp_path) -> None:
    row = full_row(
        "partial",
        {"0": outcome(0), "P": outcome(1)},
        [],
    )
    path = tmp_path / "partial.jsonl"
    write_cache(path, [row], require_full=False)
    with pytest.raises(CacheValidationError, match="missing atomic source E"):
        list(read_cache(path))
    loaded = list(read_cache(path, require_full=False))
    _, matrix, sources, gains = materialize_outcome_matrix(loaded, allow_partial=True)
    assert sources == ["0", "P"]
    assert gains is None
    assert matrix.shape == (1, 2, 5)
