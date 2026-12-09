"""Single Source of Truth (Code-as-Docs) data contracts and domain constants for AURA-BEV.

Every inter-module payload uses frozen, slotted dataclasses with strict invariant
validation enforcing the System Invariants defined in AGENTS.md.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, cast

from src.exceptions import (
    DataLeakageError,
    InsufficientCalibrationSamplesError,
    SchemaValidationError,
)

RiskStatus = Literal["SAFE", "WARNING", "CRITICAL", "HIGH_UNCERTAINTY"]
SplitName = Literal["dev", "cal", "test"]
AblationVariant = Literal["M0", "M1", "M2", "M3", "M4"]
WeatherScenario = Literal["clean", "rain", "fog", "night"]
DetectorModelName = Literal["yolo11n", "yolo11s"]
CanonicalClassName = Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]

# System Invariant Constants
DEFAULT_SEED: Final[int] = 42
MIN_FREE_DISK_GB: Final[float] = 30.0
MIN_SIGMA_FLOOR_M: Final[float] = 0.05
BEV_Y_MAX_M: Final[float] = 45.0
BEV_X_ABS_MAX_M: Final[float] = 25.0
HOMOGENEOUS_W_EPS: Final[float] = 1e-6
MIN_REL_SPEED_MS: Final[float] = 0.1
MIN_BUFFER_GAP_FRAMES: Final[int] = 30
MIN_CAL_SAMPLES: Final[int] = 50

VALID_RISK_STATUSES: Final[frozenset[str]] = frozenset(
    {"SAFE", "WARNING", "CRITICAL", "HIGH_UNCERTAINTY"}
)
VALID_SPLITS: Final[frozenset[str]] = frozenset({"dev", "cal", "test"})
VALID_ABLATION_VARIANTS: Final[frozenset[str]] = frozenset({"M0", "M1", "M2", "M3", "M4"})
VALID_WEATHERS: Final[frozenset[str]] = frozenset({"clean", "rain", "fog", "night"})
VALID_DETECTOR_MODELS: Final[frozenset[str]] = frozenset({"yolo11n", "yolo11s"})

COCO_TRAFFIC_CLASSES: Final[Mapping[int, CanonicalClassName]] = MappingProxyType(
    {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }
)

CANONICAL_CLASS_TO_COCO_ID: Final[Mapping[CanonicalClassName, int]] = MappingProxyType(
    {name: cls_id for cls_id, name in COCO_TRAFFIC_CLASSES.items()}
)

TRUCKV2X_TO_COCO_CLASS: Final[Mapping[str, CanonicalClassName]] = MappingProxyType(
    {
        "pedestrian": "person",
        "bicycle": "bicycle",
        "car": "car",
        "van": "car",
        "motorcycle": "motorcycle",
        "bus": "bus",
        "truck": "truck",
        "ego_tractor": "truck",
        "ego_trailer": "truck",
    }
)


def normalize_truckv2x_class(raw_type: object) -> CanonicalClassName | None:
    """Map a raw TruckV2X YAML ``object[*].type`` string to canonical COCO class or None."""
    if not isinstance(raw_type, str):
        return None
    return TRUCKV2X_TO_COCO_CLASS.get(raw_type.strip().lower())

CLASS_PHYSICAL_RADIUS_M: Final[Mapping[CanonicalClassName, float]] = MappingProxyType(
    {
        "person": 0.35,
        "bicycle": 0.60,
        "car": 1.10,
        "motorcycle": 0.60,
        "bus": 1.40,
        "truck": 1.40,
    }
)

_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{64}$")


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    """Return True if value is an int or float and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_non_empty_str(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"'{field_name}' must be a non-empty string.")


def _require_finite_float(value: object, field_name: str) -> float:
    if not _is_real_number(value):
        raise SchemaValidationError(f"'{field_name}' must be a real number, got {type(value)}.")
    as_float = float(cast(float, value))
    if not math.isfinite(as_float):
        raise SchemaValidationError(f"'{field_name}' must be finite, got {value}.")
    return as_float


def _require_non_nan_float(value: object, field_name: str) -> float:
    if not _is_real_number(value):
        raise SchemaValidationError(f"'{field_name}' must be a real number, got {type(value)}.")
    as_float = float(cast(float, value))
    if math.isnan(as_float):
        raise SchemaValidationError(f"'{field_name}' must not be NaN.")
    return as_float


def validate_split_label(split: str) -> SplitName:
    """Validate chronological dataset split label and block buffer leakage."""
    if split == "buffer":
        raise DataLeakageError(
            "Buffer gap frames ('buffer') must be dropped and never enter dataset pipelines."
        )
    if split not in VALID_SPLITS:
        raise SchemaValidationError(
            f"Invalid split label '{split}'. Expected one of {sorted(VALID_SPLITS)}."
        )
    return cast(SplitName, split)


def assert_calibration_split_allowed(split: str) -> Literal["dev", "cal"]:
    """Ensure test and buffer rows never enter fitting or CP quantile calibration."""
    validated = validate_split_label(split)
    if validated == "test":
        raise DataLeakageError(
            "Test split rows ('test') are strictly forbidden in fitting or CP calibration."
        )
    return validated


@dataclass(frozen=True, slots=True)
class Detection2D:
    """Validated 2D bounding-box detection and ByteTrack identity for a single object."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    track_id: int
    cls_id: int
    class_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    is_truncated: bool

    def __post_init__(self) -> None:
        _require_non_empty_str(self.sequence_id, "sequence_id")
        if not _is_strict_int(self.frame_id) or self.frame_id < 0:
            raise SchemaValidationError(
                f"'frame_id' must be an integer >= 0, got {self.frame_id!r}."
            )
        _require_finite_float(self.timestamp_s, "timestamp_s")
        if not _is_strict_int(self.track_id) or self.track_id < -1:
            raise SchemaValidationError(
                f"'track_id' must be an integer >= -1, got {self.track_id!r}."
            )
        if not _is_strict_int(self.cls_id) or self.cls_id not in COCO_TRAFFIC_CLASSES:
            raise SchemaValidationError(
                f"'cls_id' must be in {sorted(COCO_TRAFFIC_CLASSES)}, got {self.cls_id!r}."
            )
        expected_name = COCO_TRAFFIC_CLASSES[self.cls_id]
        if self.class_name != expected_name:
            raise SchemaValidationError(
                f"'class_name' mismatch for cls_id={self.cls_id}: "
                f"expected '{expected_name}', got '{self.class_name}'."
            )
        conf = _require_finite_float(self.conf, "conf")
        if not (0.0 < conf <= 1.0):
            raise SchemaValidationError(f"'conf' must be in (0.0, 1.0], got {self.conf}.")

        x1 = _require_finite_float(self.x1, "x1")
        y1 = _require_finite_float(self.y1, "y1")
        x2 = _require_finite_float(self.x2, "x2")
        y2 = _require_finite_float(self.y2, "y2")
        if x1 < 0.0 or y1 < 0.0 or x1 >= x2 or y1 >= y2:
            raise SchemaValidationError(
                f"Invalid bounding box xyxy=({x1}, {y1}, {x2}, {y2}); "
                "require 0 <= x1 < x2 and 0 <= y1 < y2."
            )
        if not isinstance(self.is_truncated, bool):
            raise SchemaValidationError("'is_truncated' must be a bool.")

    @property
    def bottom_center_uv(self) -> tuple[float, float]:
        """Ground-plane contact point (u, v) = ((x1 + x2) / 2, y2) per System Invariant #1."""
        return ((float(self.x1) + float(self.x2)) / 2.0, float(self.y2))


@dataclass(frozen=True, slots=True)
class BEVObjectState:
    """Filtered metric BEV state and uncertainty ellipse semi-axes for a tracked object."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    track_id: int
    class_name: str
    u_px: float
    v_px: float
    x_m: float
    y_m: float
    vx_ms: float
    vy_ms: float
    r_x_m: float
    r_y_m: float
    is_truncated: bool
    is_out_of_range: bool
    missed_frames: int

    def __post_init__(self) -> None:
        _require_non_empty_str(self.sequence_id, "sequence_id")
        if not _is_strict_int(self.frame_id) or self.frame_id < 0:
            raise SchemaValidationError(
                f"'frame_id' must be an integer >= 0, got {self.frame_id!r}."
            )
        _require_finite_float(self.timestamp_s, "timestamp_s")
        if not _is_strict_int(self.track_id) or self.track_id < -1:
            raise SchemaValidationError(
                f"'track_id' must be an integer >= -1, got {self.track_id!r}."
            )
        if self.class_name not in CLASS_PHYSICAL_RADIUS_M:
            raise SchemaValidationError(
                f"'class_name' must be one of {sorted(CLASS_PHYSICAL_RADIUS_M)}, "
                f"got '{self.class_name}'."
            )
        _require_finite_float(self.u_px, "u_px")
        _require_finite_float(self.v_px, "v_px")

        r_x = _require_finite_float(self.r_x_m, "r_x_m")
        r_y = _require_finite_float(self.r_y_m, "r_y_m")
        if r_x < 0.0 or r_y < 0.0:
            raise SchemaValidationError(
                f"Uncertainty radii must be non-negative, got r_x_m={r_x}, r_y_m={r_y}."
            )
        if not isinstance(self.is_truncated, bool):
            raise SchemaValidationError("'is_truncated' must be a bool.")
        if not isinstance(self.is_out_of_range, bool):
            raise SchemaValidationError("'is_out_of_range' must be a bool.")
        if not _is_strict_int(self.missed_frames) or self.missed_frames < 0:
            raise SchemaValidationError(
                f"'missed_frames' must be an integer >= 0, got {self.missed_frames!r}."
            )

        if not self.is_out_of_range:
            x_m = _require_finite_float(self.x_m, "x_m")
            y_m = _require_finite_float(self.y_m, "y_m")
            _require_finite_float(self.vx_ms, "vx_ms")
            _require_finite_float(self.vy_ms, "vy_ms")
            if not (0.0 <= y_m <= BEV_Y_MAX_M) or abs(x_m) > BEV_X_ABS_MAX_M:
                raise SchemaValidationError(
                    f"In-range BEV coordinates (x_m={x_m}, y_m={y_m}) exceed horizon/lateral "
                    f"bounds (|X| <= {BEV_X_ABS_MAX_M} m, 0 <= Y <= {BEV_Y_MAX_M} m); "
                    "must set is_out_of_range=True."
                )
        else:
            if not (
                _is_real_number(self.x_m)
                and _is_real_number(self.y_m)
                and _is_real_number(self.vx_ms)
                and _is_real_number(self.vy_ms)
            ):
                raise SchemaValidationError("BEV coordinates and velocities must be real floats.")


@dataclass(frozen=True, slots=True)
class ConflictPairResult:
    """Pairwise CPA, Minkowski TTC interval, and risk classification result."""

    track_id_a: int
    track_id_b: int
    distance_now_m: float
    t_cpa_s: float
    d_cpa_m: float
    ttc_min_s: float
    ttc_max_s: float
    intersects: bool
    status: RiskStatus

    def __post_init__(self) -> None:
        if not _is_strict_int(self.track_id_a) or not _is_strict_int(self.track_id_b):
            raise SchemaValidationError("'track_id_a' and 'track_id_b' must be integers.")
        if self.track_id_a == self.track_id_b:
            raise SchemaValidationError(
                f"Conflict pair cannot compare a track with itself (id={self.track_id_a})."
            )
        dist_now = _require_finite_float(self.distance_now_m, "distance_now_m")
        if dist_now < 0.0:
            raise SchemaValidationError(
                f"'distance_now_m' must be >= 0.0, got {self.distance_now_m}."
            )
        t_cpa = _require_non_nan_float(self.t_cpa_s, "t_cpa_s")
        d_cpa = _require_non_nan_float(self.d_cpa_m, "d_cpa_m")
        if d_cpa < 0.0:
            raise SchemaValidationError(f"'d_cpa_m' must be >= 0.0, got {self.d_cpa_m}.")

        ttc_min = _require_non_nan_float(self.ttc_min_s, "ttc_min_s")
        ttc_max = _require_non_nan_float(self.ttc_max_s, "ttc_max_s")
        if ttc_min < 0.0 or ttc_max < 0.0 or ttc_min > ttc_max:
            raise SchemaValidationError(
                f"Invalid TTC interval [{ttc_min}, {ttc_max}]; require 0 <= ttc_min <= ttc_max."
            )
        if not isinstance(self.intersects, bool):
            raise SchemaValidationError("'intersects' must be a bool.")
        if self.intersects and (not math.isfinite(ttc_min) or not math.isfinite(ttc_max)):
            raise SchemaValidationError(
                "Intersecting conflict pairs must have finite [ttc_min_s, ttc_max_s]."
            )
        if not self.intersects and (not math.isinf(ttc_min) or not math.isinf(ttc_max)):
            raise SchemaValidationError(
                "Non-intersecting conflict pairs must set ttc_min_s=inf and ttc_max_s=inf."
            )
        if self.status not in VALID_RISK_STATUSES:
            raise SchemaValidationError(
                f"Invalid risk status '{self.status}'. Expected {sorted(VALID_RISK_STATUSES)}."
            )
        # System Invariant #5: Diverging objects (t_CPA <= 0) must never trigger an alarm
        if t_cpa <= 0.0 and self.status in {"WARNING", "CRITICAL"}:
            raise SchemaValidationError(
                f"System Invariant #5 violation: diverging pair (t_cpa_s={t_cpa}) "
                f"cannot trigger alarm status '{self.status}'."
            )
        if not self.intersects and self.status in {"WARNING", "CRITICAL"}:
            raise SchemaValidationError(
                f"Non-intersecting pair cannot trigger alarm status '{self.status}'."
            )


@dataclass(frozen=True, slots=True)
class CPCalibrationParams:
    """Typed contract for artifacts/cp_params.json with SHA-256 integrity coupling."""

    alpha: float
    n_cal: int
    q_hat_x: float
    q_hat_y: float
    q_hat_ellipse: float
    sigma_x_poly_coeffs: tuple[float, float, float]
    sigma_y_poly_coeffs: tuple[float, float, float]
    sigma_floor_m: float
    truncation_inflation: float
    aci_gamma: float
    homography_sha256: str
    cal_scores_sha256: str
    model_name: DetectorModelName
    git_commit: str

    def __post_init__(self) -> None:
        alpha = _require_finite_float(self.alpha, "alpha")
        if not (0.0 < alpha < 1.0):
            raise SchemaValidationError(f"'alpha' must be in (0, 1), got {self.alpha}.")
        if not _is_strict_int(self.n_cal):
            raise SchemaValidationError(f"'n_cal' must be an integer, got {self.n_cal!r}.")
        if self.n_cal < MIN_CAL_SAMPLES:
            raise InsufficientCalibrationSamplesError(
                f"'n_cal' must be >= {MIN_CAL_SAMPLES}, got {self.n_cal}."
            )
        for name, val in (
            ("q_hat_x", self.q_hat_x),
            ("q_hat_y", self.q_hat_y),
            ("q_hat_ellipse", self.q_hat_ellipse),
        ):
            if _require_finite_float(val, name) <= 0.0:
                raise SchemaValidationError(f"'{name}' must be > 0.0, got {val}.")

        for coeff_name, coeffs in (
            ("sigma_x_poly_coeffs", self.sigma_x_poly_coeffs),
            ("sigma_y_poly_coeffs", self.sigma_y_poly_coeffs),
        ):
            if not isinstance(coeffs, tuple) or len(coeffs) != 3:
                raise SchemaValidationError(
                    f"'{coeff_name}' must be a 3-tuple (c2, c1, c0), got {coeffs!r}."
                )
            for idx, coeff in enumerate(coeffs):
                _require_finite_float(coeff, f"{coeff_name}[{idx}]")

        floor_m = _require_finite_float(self.sigma_floor_m, "sigma_floor_m")
        if floor_m < MIN_SIGMA_FLOOR_M:
            raise SchemaValidationError(
                f"System Invariant #4 violation: sigma_floor_m={floor_m} "
                f"must be >= {MIN_SIGMA_FLOOR_M} m."
            )
        trunc_inf = _require_finite_float(self.truncation_inflation, "truncation_inflation")
        if trunc_inf < 1.0:
            raise SchemaValidationError(
                f"'truncation_inflation' must be >= 1.0, got {self.truncation_inflation}."
            )
        gamma = _require_finite_float(self.aci_gamma, "aci_gamma")
        if not (0.0 < gamma < 1.0):
            raise SchemaValidationError(f"'aci_gamma' must be in (0, 1), got {self.aci_gamma}.")

        for sha_name, sha_val in (
            ("homography_sha256", self.homography_sha256),
            ("cal_scores_sha256", self.cal_scores_sha256),
        ):
            if not isinstance(sha_val, str) or not _SHA256_HEX_RE.match(sha_val):
                raise SchemaValidationError(
                    f"'{sha_name}' must be a 64-character hexadecimal SHA-256 digest."
                )
        if self.model_name not in VALID_DETECTOR_MODELS:
            raise SchemaValidationError(
                f"'model_name' must be one of {sorted(VALID_DETECTOR_MODELS)}, "
                f"got '{self.model_name}'."
            )
        _require_non_empty_str(self.git_commit, "git_commit")

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration parameters to a JSON-compatible dictionary."""
        return {
            "alpha": float(self.alpha),
            "n_cal": int(self.n_cal),
            "q_hat_x": float(self.q_hat_x),
            "q_hat_y": float(self.q_hat_y),
            "q_hat_ellipse": float(self.q_hat_ellipse),
            "sigma_x_poly_coeffs": [float(c) for c in self.sigma_x_poly_coeffs],
            "sigma_y_poly_coeffs": [float(c) for c in self.sigma_y_poly_coeffs],
            "sigma_floor_m": float(self.sigma_floor_m),
            "truncation_inflation": float(self.truncation_inflation),
            "aci_gamma": float(self.aci_gamma),
            "homography_sha256": self.homography_sha256.lower(),
            "cal_scores_sha256": self.cal_scores_sha256.lower(),
            "model_name": self.model_name,
            "git_commit": self.git_commit,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CPCalibrationParams:
        """Deserialize and validate a cp_params.json dictionary payload."""
        required_keys = {
            "alpha",
            "n_cal",
            "q_hat_x",
            "q_hat_y",
            "q_hat_ellipse",
            "sigma_x_poly_coeffs",
            "sigma_y_poly_coeffs",
            "sigma_floor_m",
            "truncation_inflation",
            "aci_gamma",
            "homography_sha256",
            "cal_scores_sha256",
            "model_name",
            "git_commit",
        }
        missing = sorted(required_keys - set(payload.keys()))
        if missing:
            raise SchemaValidationError(f"Missing required keys in cp_params.json: {missing}")

        raw_sx = payload["sigma_x_poly_coeffs"]
        raw_sy = payload["sigma_y_poly_coeffs"]
        if (
            not isinstance(raw_sx, (list, tuple))
            or len(raw_sx) != 3
            or not isinstance(raw_sy, (list, tuple))
            or len(raw_sy) != 3
        ):
            raise SchemaValidationError(
                "'sigma_x_poly_coeffs' and 'sigma_y_poly_coeffs' must each contain 3 numbers."
            )

        sx_tuple = (
            _require_finite_float(raw_sx[0], "sigma_x_poly_coeffs[0]"),
            _require_finite_float(raw_sx[1], "sigma_x_poly_coeffs[1]"),
            _require_finite_float(raw_sx[2], "sigma_x_poly_coeffs[2]"),
        )
        sy_tuple = (
            _require_finite_float(raw_sy[0], "sigma_y_poly_coeffs[0]"),
            _require_finite_float(raw_sy[1], "sigma_y_poly_coeffs[1]"),
            _require_finite_float(raw_sy[2], "sigma_y_poly_coeffs[2]"),
        )

        return cls(
            alpha=payload["alpha"],
            n_cal=payload["n_cal"],
            q_hat_x=payload["q_hat_x"],
            q_hat_y=payload["q_hat_y"],
            q_hat_ellipse=payload["q_hat_ellipse"],
            sigma_x_poly_coeffs=sx_tuple,
            sigma_y_poly_coeffs=sy_tuple,
            sigma_floor_m=payload["sigma_floor_m"],
            truncation_inflation=payload["truncation_inflation"],
            aci_gamma=payload["aci_gamma"],
            homography_sha256=payload["homography_sha256"],
            cal_scores_sha256=payload["cal_scores_sha256"],
            model_name=payload["model_name"],
            git_commit=payload["git_commit"],
        )


__all__ = [
    "BEV_X_ABS_MAX_M",
    "BEV_Y_MAX_M",
    "CANONICAL_CLASS_TO_COCO_ID",
    "CLASS_PHYSICAL_RADIUS_M",
    "COCO_TRAFFIC_CLASSES",
    "DEFAULT_SEED",
    "HOMOGENEOUS_W_EPS",
    "MIN_BUFFER_GAP_FRAMES",
    "MIN_CAL_SAMPLES",
    "MIN_FREE_DISK_GB",
    "MIN_REL_SPEED_MS",
    "MIN_SIGMA_FLOOR_M",
    "TRUCKV2X_TO_COCO_CLASS",
    "VALID_ABLATION_VARIANTS",
    "VALID_DETECTOR_MODELS",
    "VALID_RISK_STATUSES",
    "VALID_SPLITS",
    "VALID_WEATHERS",
    "AblationVariant",
    "BEVObjectState",
    "CPCalibrationParams",
    "CanonicalClassName",
    "ConflictPairResult",
    "Detection2D",
    "DetectorModelName",
    "RiskStatus",
    "SplitName",
    "WeatherScenario",
    "assert_calibration_split_allowed",
    "normalize_truckv2x_class",
    "validate_split_label",
]
