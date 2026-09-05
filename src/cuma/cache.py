"""Versioned JSONL schema for aligned memory-intervention outcomes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

SOURCE_ORDER = ("0", "P", "E", "J")
ATOMIC_SOURCES = ("0", "P", "E")
OUTCOME_FIELDS = (
    "task_or_step_success",
    "action_type_correct",
    "grounding_correct",
    "standardized_gold_action_log_margin",
    "negative_normalized_cost",
)
SCHEMA_VERSION = 1


class CacheValidationError(ValueError):
    """Raised when an intervention-cache row violates the frozen schema."""


@dataclass(frozen=True)
class CacheSummary:
    rows: int
    intervention_version: str
    source_coverage: dict[str, int]
    joint_complete: int


def _validate_outcome(value: Any, location: str) -> list[float]:
    if not isinstance(value, list) or len(value) != len(OUTCOME_FIELDS):
        raise CacheValidationError(
            f"{location}.outcome must contain {len(OUTCOME_FIELDS)} numeric values"
        )
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
        raise CacheValidationError(f"{location}.outcome must be numeric")
    return [float(item) for item in value]


def validate_cache_row(row: Mapping[str, Any], *, require_full: bool = True) -> None:
    if row.get("schema_version") != SCHEMA_VERSION:
        raise CacheValidationError(f"unsupported schema_version: {row.get('schema_version')}")
    for key in ("state_id", "benchmark", "split", "intervention_version"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise CacheValidationError(f"{key} must be a non-empty string")
    atomic = row.get("atomic")
    if not isinstance(atomic, Mapping):
        raise CacheValidationError("atomic must be an object")
    required = ATOMIC_SOURCES if require_full else ("0",)
    for source in required:
        if source not in atomic:
            raise CacheValidationError(f"missing atomic source {source}")
    for source, intervention in atomic.items():
        if source not in ATOMIC_SOURCES:
            raise CacheValidationError(f"unknown atomic source {source}")
        if not isinstance(intervention, Mapping):
            raise CacheValidationError(f"atomic.{source} must be an object")
        _validate_outcome(intervention.get("outcome"), f"atomic.{source}")

    lattice = row.get("joint_lattice", [])
    if not isinstance(lattice, list):
        raise CacheValidationError("joint_lattice must be a list")
    seen_gains: set[tuple[float, float]] = set()
    for index, intervention in enumerate(lattice):
        if not isinstance(intervention, Mapping):
            raise CacheValidationError(f"joint_lattice[{index}] must be an object")
        gains = intervention.get("gains")
        if (
            not isinstance(gains, list)
            or len(gains) != 2
            or any(isinstance(gain, bool) or not isinstance(gain, (int, float)) for gain in gains)
        ):
            raise CacheValidationError(f"joint_lattice[{index}].gains must be two numbers")
        gains_tuple = (float(gains[0]), float(gains[1]))
        if not all(0.0 < gain <= 1.0 for gain in gains_tuple):
            raise CacheValidationError("joint gains must lie in (0, 1]")
        if gains_tuple in seen_gains:
            raise CacheValidationError(f"duplicate joint gains {gains_tuple}")
        seen_gains.add(gains_tuple)
        _validate_outcome(intervention.get("outcome"), f"joint_lattice[{index}]")
    if require_full and len(lattice) == 0:
        raise CacheValidationError("full CUMA rows require a non-empty joint_lattice")


def read_cache(path: str | Path, *, require_full: bool = True) -> Iterator[dict[str, Any]]:
    path = Path(path)
    seen_ids: set[str] = set()
    version: str | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise CacheValidationError(f"{path}:{line_number}: {error}") from error
            try:
                validate_cache_row(row, require_full=require_full)
            except CacheValidationError as error:
                raise CacheValidationError(f"{path}:{line_number}: {error}") from error
            state_id = row["state_id"]
            if state_id in seen_ids:
                raise CacheValidationError(f"{path}:{line_number}: duplicate state_id {state_id}")
            seen_ids.add(state_id)
            if version is None:
                version = row["intervention_version"]
            elif row["intervention_version"] != version:
                raise CacheValidationError(
                    f"{path}:{line_number}: intervention_version mismatch"
                )
            yield row


def write_cache(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    require_full: bool = True,
) -> CacheSummary:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    version: str | None = None
    coverage = {source: 0 for source in SOURCE_ORDER}
    joint_complete = 0
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for raw_row in rows:
            row = dict(raw_row)
            validate_cache_row(row, require_full=require_full)
            state_id = row["state_id"]
            if state_id in seen_ids:
                raise CacheValidationError(f"duplicate state_id {state_id}")
            seen_ids.add(state_id)
            if version is None:
                version = row["intervention_version"]
            elif row["intervention_version"] != version:
                raise CacheValidationError("all rows must share intervention_version")
            for source in row["atomic"]:
                coverage[source] += 1
            if row.get("joint_lattice"):
                coverage["J"] += 1
                joint_complete += 1
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    if count == 0 or version is None:
        raise CacheValidationError("refusing to write an empty intervention cache")
    return CacheSummary(
        rows=count,
        intervention_version=version,
        source_coverage=coverage,
        joint_complete=joint_complete,
    )

