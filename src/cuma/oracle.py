"""Oracle-headroom and source-complementarity analysis."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

import torch
from torch import Tensor

from .cache import SOURCE_ORDER
from .utility import lexicographic_preferences, select_joint_lattice_teacher


def materialize_outcome_matrix(
    rows: Iterable[Mapping[str, Any]],
    *,
    allow_partial: bool = False,
) -> tuple[list[str], Tensor, list[str], Tensor | None]:
    """Materialize aligned outcome tuples and optional J teacher gains."""

    rows = list(rows)
    if not rows:
        raise ValueError("no cache rows")
    atomic_sets = [set(row["atomic"]) for row in rows]
    common_atomic = set.intersection(*atomic_sets)
    sources = [source for source in ("0", "P", "E") if source in common_atomic]
    full_joint = all(bool(row.get("joint_lattice")) for row in rows)
    if not allow_partial and (sources != ["0", "P", "E"] or not full_joint):
        raise ValueError("full oracle analysis requires aligned 0/P/E and joint lattice")
    if sources == ["0"]:
        raise ValueError("oracle analysis requires at least one non-null source")

    state_ids: list[str] = []
    outcome_rows: list[list[list[float]]] = []
    teacher_gains: list[list[float]] = []
    if full_joint:
        sources.append("J")
    for row in rows:
        state_ids.append(row["state_id"])
        outcomes = [row["atomic"][source]["outcome"] for source in sources if source != "J"]
        if full_joint:
            lattice_outcomes = torch.tensor(
                [point["outcome"] for point in row["joint_lattice"]], dtype=torch.float32
            ).unsqueeze(0)
            lattice_gains = torch.tensor(
                [point["gains"] for point in row["joint_lattice"]], dtype=torch.float32
            )
            _, gains, teacher_outcome = select_joint_lattice_teacher(
                lattice_outcomes, lattice_gains
            )
            outcomes.append(teacher_outcome[0].tolist())
            teacher_gains.append(gains[0].tolist())
        outcome_rows.append(outcomes)
    gains_tensor = torch.tensor(teacher_gains) if full_joint else None
    return state_ids, torch.tensor(outcome_rows, dtype=torch.float32), sources, gains_tensor


def _bootstrap_rate_interval(values: Tensor, seed: int, samples: int = 2000) -> list[float]:
    values = values.to(torch.float32).cpu()
    if values.numel() == 0:
        return [float("nan"), float("nan")]
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(
        values.numel(), (samples, values.numel()), generator=generator
    )
    estimates = values[indices].mean(dim=1)
    quantiles = torch.quantile(estimates, torch.tensor([0.025, 0.975]))
    return [float(quantiles[0]), float(quantiles[1])]


def analyze_oracle_headroom(
    outcomes: Tensor,
    sources: list[str],
    *,
    tolerances: Tensor | None = None,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute the pre-training gate for source complementarity and headroom."""

    if outcomes.ndim != 3 or outcomes.shape[1] != len(sources):
        raise ValueError("outcomes must be [states, sources, criteria]")
    if sources[0] != "0" or len(set(sources)) != len(sources):
        raise ValueError("sources must be unique and begin with explicit null source 0")
    preferences = lexicographic_preferences(outcomes, tolerances=tolerances)
    success = outcomes[:, :, 0]
    fixed_success = success.mean(dim=0)
    best_fixed_index = int(fixed_success.argmax())
    oracle_success_per_state = success.max(dim=1).values
    oracle_success = float(oracle_success_per_state.mean())
    best_fixed_success = float(fixed_success[best_fixed_index])

    no_other_beats = preferences.lt(0).sum(dim=-1).eq(0)
    strict_wins = preferences.gt(0).sum(dim=-1).eq(len(sources) - 1)
    unique_counts = strict_wins.sum(dim=0)
    top_counts = no_other_beats.sum(dim=0)
    unique_winner_per_state = strict_wins.any(dim=1)
    winner_counts = Counter()
    for source_index, source in enumerate(sources):
        winner_counts[source] = int(unique_counts[source_index])
    winner_counts["tie_or_shared_top"] = int((~unique_winner_per_state).sum())

    negative_transfer: dict[str, dict[str, float | int | list[float]]] = {}
    for source_index, source in enumerate(sources[1:], start=1):
        harmful = preferences[:, source_index, 0].eq(-1)
        negative_transfer[source] = {
            "count": int(harmful.sum()),
            "rate": float(harmful.float().mean()),
            "ci95": _bootstrap_rate_interval(harmful, seed + source_index, bootstrap_samples),
        }

    joint_synergy = None
    if "J" in sources:
        joint_index = sources.index("J")
        atomic_indices = [sources.index(source) for source in ("0", "P", "E")]
        synergy = torch.stack(
            [preferences[:, joint_index, atomic].eq(1) for atomic in atomic_indices], dim=1
        ).all(dim=1)
        joint_synergy = {
            "count": int(synergy.sum()),
            "rate": float(synergy.float().mean()),
            "ci95": _bootstrap_rate_interval(synergy, seed + 100, bootstrap_samples),
        }

    # Leave-one-source-out oracle contribution.  Unlike lexicographic unique
    # wins, this measures the exact number of additional successful states a
    # source contributes to the success oracle, which is the quantity used by
    # the staged source-utility gate.
    incremental_oracle: dict[str, dict[str, float | int | list[float]]] = {}
    for source_index, source in enumerate(sources):
        other_indices = [index for index in range(len(sources)) if index != source_index]
        oracle_without_source = success[:, other_indices].max(dim=1).values
        increment = oracle_success_per_state - oracle_without_source
        incremental_oracle[source] = {
            "count": int(increment.gt(0).sum()),
            "rate": float(increment.mean()),
            "ci95": _bootstrap_rate_interval(
                increment, seed + 200 + source_index, bootstrap_samples
            ),
            "oracle_without_source": float(oracle_without_source.mean()),
        }

    headroom_per_state = oracle_success_per_state - success[:, best_fixed_index]
    return {
        "num_states": int(outcomes.shape[0]),
        "sources": sources,
        "fixed_success": {
            source: float(fixed_success[index]) for index, source in enumerate(sources)
        },
        "best_fixed_source": sources[best_fixed_index],
        "best_fixed_success": best_fixed_success,
        "oracle_success": oracle_success,
        "oracle_success_ci95": _bootstrap_rate_interval(
            oracle_success_per_state, seed, bootstrap_samples
        ),
        "oracle_headroom": oracle_success - best_fixed_success,
        "oracle_headroom_ci95": _bootstrap_rate_interval(
            headroom_per_state, seed + 1, bootstrap_samples
        ),
        "unique_wins": dict(winner_counts),
        "unique_win_rate": {
            source: float(strict_wins[:, index].float().mean())
            for index, source in enumerate(sources)
        },
        "top_or_tied_rate": {
            source: float(top_counts[index] / outcomes.shape[0])
            for index, source in enumerate(sources)
        },
        "negative_transfer_vs_null": negative_transfer,
        "incremental_oracle_contribution": incremental_oracle,
        "joint_synergy": joint_synergy,
        "pairwise_tie_rate": float(
            preferences[
                :, ~torch.eye(len(sources), dtype=torch.bool, device=preferences.device)
            ].eq(0).float().mean()
        ),
    }
