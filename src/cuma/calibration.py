"""Versionable held-out calibration for explicit no-memory abstention."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SelectiveCalibration:
    helpful_threshold: float
    utility_margin: float
    target_risk: float
    achieved_risk: float
    achieved_coverage: float
    intervention_version: str
    calibration_split_hash: str
    reference_source: int = 0

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fit_selective_calibration(
    *,
    utility: Tensor,
    sign_logits: Tensor,
    sign_targets: Tensor,
    intervention_version: str,
    calibration_split_hash: str,
    target_risk: float = 0.05,
    min_coverage: float = 0.05,
    grid_size: int = 41,
) -> SelectiveCalibration:
    """Fit abstention thresholds on held-out examples.

    Risk is the fraction of selected non-null interventions labeled harmful;
    coverage is the fraction of examples selecting a non-null intervention.
    The highest-coverage feasible threshold pair is selected. If none reaches
    the requested risk/coverage point, the safest observed pair is returned
    explicitly rather than silently relaxing the risk budget.
    """

    if utility.ndim != 2 or utility.shape[1] != 4:
        raise ValueError("utility must have shape [examples, 4] for [none, P, E, J]")
    if sign_logits.shape != (*utility.shape, 3):
        raise ValueError("sign_logits must have shape [examples, 4, 3]")
    if sign_targets.shape != utility.shape:
        raise ValueError("sign_targets must have shape [examples, 4]")
    if not 0 <= target_risk <= 1 or not 0 <= min_coverage <= 1:
        raise ValueError("target_risk and min_coverage must lie in [0, 1]")

    helpful = sign_logits.softmax(dim=-1)[..., 2]
    margins = utility - utility[:, :1]
    probability_grid = torch.linspace(0.0, 1.0, grid_size, device=utility.device)
    observed = margins[:, 1:].detach().flatten()
    margin_grid = torch.quantile(
        observed,
        torch.linspace(0.0, 1.0, grid_size, device=utility.device),
    ).unique()

    candidates: list[tuple[bool, float, float, float, float]] = []
    for probability_threshold in probability_grid:
        for margin_threshold in margin_grid:
            eligible = (helpful >= probability_threshold) & (margins > margin_threshold)
            eligible[:, 0] = False
            scores = utility.masked_fill(~eligible, torch.finfo(utility.dtype).min)
            _, selected = scores.max(dim=-1)
            covered = eligible.any(dim=-1)
            coverage = float(covered.float().mean())
            if covered.any():
                chosen_labels = sign_targets[covered, selected[covered]]
                risk = float(chosen_labels.eq(0).float().mean())
            else:
                risk = 0.0
            feasible = risk <= target_risk and coverage >= min_coverage
            candidates.append(
                (
                    feasible,
                    coverage,
                    -risk,
                    float(probability_threshold),
                    float(margin_threshold),
                )
            )

    feasible_candidates = [candidate for candidate in candidates if candidate[0]]
    if feasible_candidates:
        chosen = max(feasible_candidates, key=lambda item: (item[1], item[2]))
    else:
        chosen = max(candidates, key=lambda item: (item[2], item[1]))
    _, coverage, negative_risk, probability_threshold, margin_threshold = chosen
    return SelectiveCalibration(
        helpful_threshold=probability_threshold,
        utility_margin=margin_threshold,
        target_risk=target_risk,
        achieved_risk=-negative_risk,
        achieved_coverage=coverage,
        intervention_version=intervention_version,
        calibration_split_hash=calibration_split_hash,
        reference_source=0,
    )


def fit_default_relative_calibration(
    *,
    utility: Tensor,
    preferences: Tensor,
    sign_logits: Tensor | None = None,
    intervention_version: str,
    calibration_split_hash: str,
    default_source: int = 1,
    target_risk: float = 0.05,
    min_coverage: float = 0.01,
    grid_size: int = 81,
) -> SelectiveCalibration:
    """Calibrate safe switches away from a strong deployment default.

    Coverage is the fraction of states switched to another source. Risk is the
    fraction of those switches whose realized source is lexicographically worse
    than the default. This directly controls the decision CUMA makes in a setup
    where procedural memory is already a strong production policy; source zero
    remains an ordinary alternative and can therefore implement abstention.
    """

    if utility.ndim != 2 or utility.shape[1] != 4:
        raise ValueError("utility must have shape [examples, 4]")
    if preferences.shape != (len(utility), 4, 4):
        raise ValueError("preferences must have shape [examples, 4, 4]")
    if sign_logits is not None and sign_logits.shape != (*utility.shape, 3):
        raise ValueError("sign_logits must have shape [examples, 4, 3]")
    if not 0 <= default_source < utility.shape[1]:
        raise ValueError("default_source is out of range")
    if not 0 <= target_risk <= 1 or not 0 <= min_coverage <= 1:
        raise ValueError("target_risk and min_coverage must lie in [0, 1]")

    margins = utility - utility[:, default_source : default_source + 1]
    alternatives = torch.ones_like(utility, dtype=torch.bool)
    alternatives[:, default_source] = False
    observed = margins[alternatives].detach()
    margin_grid = torch.quantile(
        observed,
        torch.linspace(0.0, 1.0, grid_size, device=utility.device),
    ).unique()
    candidates: list[tuple[bool, float, float, float, float]] = []
    probability_grid = (
        torch.linspace(0.0, 1.0, 41, device=utility.device)
        if sign_logits is not None
        else torch.zeros(1, device=utility.device)
    )
    helpful = None if sign_logits is None else sign_logits.softmax(dim=-1)[..., 2]
    for probability_threshold in probability_grid:
        for margin_threshold in margin_grid:
            eligible = alternatives & (margins > margin_threshold)
            if helpful is not None:
                eligible &= helpful >= probability_threshold
            scores = utility.masked_fill(~eligible, torch.finfo(utility.dtype).min)
            _, selected = scores.max(dim=-1)
            switched = eligible.any(dim=-1)
            coverage = float(switched.float().mean())
            if switched.any():
                chosen = preferences[switched, selected[switched], default_source]
                risk = float(chosen.eq(-1).float().mean())
            else:
                risk = 0.0
            candidates.append(
                (
                    risk <= target_risk and coverage >= min_coverage,
                    coverage,
                    -risk,
                    float(probability_threshold),
                    float(margin_threshold),
                )
            )

    feasible = [candidate for candidate in candidates if candidate[0]]
    chosen = (
        max(feasible, key=lambda item: (item[1], item[2]))
        if feasible
        else max(candidates, key=lambda item: (item[2], item[1]))
    )
    _, coverage, negative_risk, probability_threshold, margin_threshold = chosen
    return SelectiveCalibration(
        helpful_threshold=probability_threshold,
        utility_margin=margin_threshold,
        target_risk=target_risk,
        achieved_risk=-negative_risk,
        achieved_coverage=coverage,
        intervention_version=intervention_version,
        calibration_split_hash=calibration_split_hash,
        reference_source=default_source,
    )
