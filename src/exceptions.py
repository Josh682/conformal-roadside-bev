"""Standard domain exception taxonomy for AURA-BEV.

All custom exceptions inherit from :class:`AURABEVError` to enable clean
boundary handling across CLI scripts and pipeline adapters.
"""

from __future__ import annotations


class AURABEVError(Exception):
    """Base exception for all AURA-BEV domain and infrastructure errors."""


class HomographyCalibrationError(AURABEVError):
    """Raised when homography points are collinear, conditioned poorly, or exceed error bounds."""


class StaleCalibrationError(AURABEVError):
    """Raised when SHA-256 hashes in cp_params.json mismatch on-disk calibration artifacts."""


class DataLeakageError(AURABEVError):
    """Raised when buffer/test frames leak into training/calibration or splits overlap."""


class InsufficientCalibrationSamplesError(AURABEVError):
    """Raised when calibration sample size n_cal < 50 or sequence length is too short."""


class InsufficientSequenceLengthError(InsufficientCalibrationSamplesError):
    """Raised when a sequence cannot accommodate chronological splits plus 30-frame buffer gaps."""


class NonMonotonicTimestampError(AURABEVError):
    """Raised when consecutive frame timestamps satisfy dt <= 0 within a sequence."""


class InsufficientDiskSpaceError(AURABEVError):
    """Raised when free SSD capacity drops below the 30.0 GiB Unified Memory Swap safety cushion."""


class SchemaValidationError(AURABEVError):
    """Raised when dataclass fields, Parquet Arrow schemas, or YAML configs violate contracts."""


__all__ = [
    "AURABEVError",
    "DataLeakageError",
    "HomographyCalibrationError",
    "InsufficientCalibrationSamplesError",
    "InsufficientDiskSpaceError",
    "InsufficientSequenceLengthError",
    "NonMonotonicTimestampError",
    "SchemaValidationError",
    "StaleCalibrationError",
]
