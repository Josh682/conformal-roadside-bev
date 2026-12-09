"""AURA-BEV: Adaptive Uncertainty-Aware Roadside Analytics in Bird's-Eye View."""

from __future__ import annotations

from src.config import (
    CameraConfig,
    ExperimentsConfig,
    load_camera_config,
    load_experiments_config,
)
from src.contracts import (
    BEVObjectState,
    ConflictPairResult,
    CPCalibrationParams,
    Detection2D,
)
from src.exceptions import (
    AURABEVError,
    DataLeakageError,
    HomographyCalibrationError,
    InsufficientCalibrationSamplesError,
    InsufficientDiskSpaceError,
    InsufficientSequenceLengthError,
    NonMonotonicTimestampError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.infra import (
    atomic_temp_path,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    atomic_write_text,
    check_free_disk_space,
    compute_file_sha256,
    lock_random_seed,
    verify_artifact_sha256,
)

__all__ = [
    "AURABEVError",
    "BEVObjectState",
    "CPCalibrationParams",
    "CameraConfig",
    "ConflictPairResult",
    "DataLeakageError",
    "Detection2D",
    "ExperimentsConfig",
    "HomographyCalibrationError",
    "InsufficientCalibrationSamplesError",
    "InsufficientDiskSpaceError",
    "InsufficientSequenceLengthError",
    "NonMonotonicTimestampError",
    "SchemaValidationError",
    "StaleCalibrationError",
    "atomic_temp_path",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_npy",
    "atomic_write_text",
    "check_free_disk_space",
    "compute_file_sha256",
    "load_camera_config",
    "load_experiments_config",
    "lock_random_seed",
    "verify_artifact_sha256",
]
