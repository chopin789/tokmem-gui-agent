"""Artifact hashing for the frozen intervention environment."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FrozenArtifact:
    role: str
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class InterventionVersion:
    schema_version: int
    artifacts: tuple[FrozenArtifact, ...]

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def assert_matches(self, other: "InterventionVersion") -> None:
        if self.digest != other.digest:
            raise RuntimeError(
                "intervention artifact version mismatch; regenerate all cached outcomes"
            )


def build_intervention_version(
    role_paths: Iterable[tuple[str, str | Path]],
    *,
    schema_version: int = 1,
) -> InterventionVersion:
    artifacts = []
    for role, raw_path in sorted(role_paths, key=lambda item: item[0]):
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        artifacts.append(
            FrozenArtifact(
                role=role,
                path=str(path),
                sha256=sha256_file(path),
                size=path.stat().st_size,
            )
        )
    return InterventionVersion(schema_version=schema_version, artifacts=tuple(artifacts))

