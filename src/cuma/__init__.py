"""Core components for Counterfactual Utility-Guided Memory Arbitration."""

from .calibration import (
    SelectiveCalibration,
    fit_default_relative_calibration,
    fit_selective_calibration,
)
from .composition import compose_memory_blocks
from .losses import CUMALoss, cuma_loss
from .router import CUMARouter, RouterOutput
from .utility import (
    lexicographic_preferences,
    lexicographic_priority_weights,
    ordinal_labels_from_null,
    ordinal_labels_from_reference,
    realized_joint_sign_targets,
    select_joint_lattice_teacher,
)
from .versioning import FrozenArtifact, InterventionVersion, build_intervention_version

__all__ = [
    "CUMALoss",
    "CUMARouter",
    "FrozenArtifact",
    "InterventionVersion",
    "RouterOutput",
    "SelectiveCalibration",
    "build_intervention_version",
    "compose_memory_blocks",
    "cuma_loss",
    "fit_selective_calibration",
    "fit_default_relative_calibration",
    "lexicographic_preferences",
    "lexicographic_priority_weights",
    "ordinal_labels_from_null",
    "ordinal_labels_from_reference",
    "realized_joint_sign_targets",
    "select_joint_lattice_teacher",
]
