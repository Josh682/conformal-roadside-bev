"""Typed YAML configuration contracts and strict loaders for AURA-BEV."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import yaml

from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    MIN_BUFFER_GAP_FRAMES,
    MIN_REL_SPEED_MS,
    MIN_SIGMA_FLOOR_M,
    VALID_DETECTOR_MODELS,
    VALID_WEATHERS,
    DetectorModelName,
    WeatherScenario,
)
from src.exceptions import SchemaValidationError

DeviceType = Literal["mps", "cpu"]

_MAX_UINT32_SEED: Final[int] = 2**32 - 1
_MIN_GCP_SINGULAR_VALUE_M: Final[float] = 0.5
_MAX_ALLOWED_REPROJ_ERR_M: Final[float] = 0.25


def _is_strict_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    """Return True if value is an int or float and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_strict_int(value: object, field_name: str) -> int:
    if not _is_strict_int(value):
        raise SchemaValidationError(f"'{field_name}' must be an integer, got {value!r}.")
    return int(cast(int, value))


def _require_finite_float(value: object, field_name: str) -> float:
    if not _is_real_number(value):
        raise SchemaValidationError(f"'{field_name}' must be a real number, got {value!r}.")
    as_float = float(cast(float, value))
    if not math.isfinite(as_float):
        raise SchemaValidationError(f"'{field_name}' must be finite, got {value!r}.")
    return as_float


def _require_exact_keys(
    payload: object,
    required_keys: frozenset[str],
    section_name: str,
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError(f"'{section_name}' must be a mapping, got {type(payload)}.")
    keys = {str(k) for k in payload}
    if any(not isinstance(k, str) for k in payload):
        raise SchemaValidationError(f"All keys in '{section_name}' must be strings.")
    missing = sorted(required_keys - keys)
    extra = sorted(keys - required_keys)
    if missing:
        raise SchemaValidationError(f"Missing required keys in '{section_name}': {missing}")
    if extra:
        raise SchemaValidationError(f"Unknown extra keys in '{section_name}': {extra}")
    return cast(Mapping[str, Any], payload)


def _parse_point_2d(raw: object, field_name: str) -> tuple[float, float]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 2:
        raise SchemaValidationError(f"'{field_name}' must be a 2-element sequence, got {raw!r}.")
    return (
        _require_finite_float(raw[0], f"{field_name}[0]"),
        _require_finite_float(raw[1], f"{field_name}[1]"),
    )


def _polygon_area_px2(polygon: tuple[tuple[float, float], ...]) -> float:
    """Compute planar polygon area via the Shoelace formula."""
    n = len(polygon)
    twice_area = 0.0
    for idx in range(n):
        x_i, y_i = polygon[idx]
        x_next, y_next = polygon[(idx + 1) % n]
        twice_area += x_i * y_next - x_next * y_i
    return 0.5 * abs(twice_area)


@dataclass(frozen=True, slots=True)
class BevBoundsConfig:
    """Metric BEV spatial boundaries in meters."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        x_min = _require_finite_float(self.x_min, "bev_bounds.x_min")
        x_max = _require_finite_float(self.x_max, "bev_bounds.x_max")
        y_min = _require_finite_float(self.y_min, "bev_bounds.y_min")
        y_max = _require_finite_float(self.y_max, "bev_bounds.y_max")
        if not (x_min < 0.0 < x_max):
            raise SchemaValidationError(
                f"bev_bounds require x_min < 0.0 < x_max, got ({x_min}, {x_max})."
            )
        if abs(x_min) > BEV_X_ABS_MAX_M or abs(x_max) > BEV_X_ABS_MAX_M:
            raise SchemaValidationError(
                f"bev_bounds |x| must be <= {BEV_X_ABS_MAX_M} m, got ({x_min}, {x_max})."
            )
        if not (0.0 <= y_min < y_max <= BEV_Y_MAX_M):
            raise SchemaValidationError(
                f"bev_bounds require 0.0 <= y_min < y_max <= {BEV_Y_MAX_M} m, "
                f"got ({y_min}, {y_max})."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BevBoundsConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset({"x_min", "x_max", "y_min", "y_max"}),
            "bev_bounds",
        )
        return cls(
            x_min=_require_finite_float(mapping["x_min"], "bev_bounds.x_min"),
            x_max=_require_finite_float(mapping["x_max"], "bev_bounds.x_max"),
            y_min=_require_finite_float(mapping["y_min"], "bev_bounds.y_min"),
            y_max=_require_finite_float(mapping["y_max"], "bev_bounds.y_max"),
        )


@dataclass(frozen=True, slots=True)
class GroundControlPoint:
    """Pixel-to-BEV asphalt correspondence point for homography calibration."""

    px: tuple[float, float]
    bev_m: tuple[float, float]

    def __post_init__(self) -> None:
        if len(self.px) != 2 or len(self.bev_m) != 2:
            raise SchemaValidationError("GroundControlPoint requires 2D 'px' and 'bev_m' tuples.")
        u_px = _require_finite_float(self.px[0], "gcp.px[0]")
        v_px = _require_finite_float(self.px[1], "gcp.px[1]")
        x_m = _require_finite_float(self.bev_m[0], "gcp.bev_m[0]")
        y_m = _require_finite_float(self.bev_m[1], "gcp.bev_m[1]")
        if u_px < 0.0 or v_px < 0.0:
            raise SchemaValidationError(
                f"GroundControlPoint 'px' must be non-negative, got ({u_px}, {v_px})."
            )
        if abs(x_m) > BEV_X_ABS_MAX_M or not (0.0 <= y_m <= BEV_Y_MAX_M):
            raise SchemaValidationError(
                f"GroundControlPoint 'bev_m' ({x_m}, {y_m}) exceeds physical BEV bounds "
                f"(|X| <= {BEV_X_ABS_MAX_M} m, 0 <= Y <= {BEV_Y_MAX_M} m)."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any], index: int) -> GroundControlPoint:
        mapping = _require_exact_keys(
            payload,
            frozenset({"px", "bev_m"}),
            f"ground_control_points[{index}]",
        )
        return cls(
            px=_parse_point_2d(mapping["px"], f"ground_control_points[{index}].px"),
            bev_m=_parse_point_2d(mapping["bev_m"], f"ground_control_points[{index}].bev_m"),
        )


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Validated camera geometry and calibration config (configs/camera_truckv2x.yaml)."""

    image_width: int
    image_height: int
    roi_polygon_px: tuple[tuple[float, float], ...]
    ground_control_points: tuple[GroundControlPoint, ...]
    ransac_thresh_m: float
    max_reproj_err_m: float
    bev_bounds: BevBoundsConfig

    def __post_init__(self) -> None:
        img_w = _require_strict_int(self.image_width, "image_width")
        img_h = _require_strict_int(self.image_height, "image_height")
        if img_w <= 10 or img_h <= 10:
            raise SchemaValidationError(
                f"'image_width' and 'image_height' must be > 10, got ({img_w}, {img_h})."
            )

        if len(self.roi_polygon_px) < 3:
            raise SchemaValidationError(
                "'roi_polygon_px' must contain at least 3 vertices, "
                f"got {len(self.roi_polygon_px)}."
            )
        for idx, vertex in enumerate(self.roi_polygon_px):
            if len(vertex) != 2:
                raise SchemaValidationError(f"roi_polygon_px[{idx}] must be a 2-tuple.")
            u_px = _require_finite_float(vertex[0], f"roi_polygon_px[{idx}][0]")
            v_px = _require_finite_float(vertex[1], f"roi_polygon_px[{idx}][1]")
            if not (0.0 <= u_px <= float(img_w)) or not (0.0 <= v_px <= float(img_h)):
                raise SchemaValidationError(
                    f"roi_polygon_px[{idx}]=({u_px}, {v_px}) outside image "
                    f"[0, {img_w}] x [0, {img_h}]."
                )
        if _polygon_area_px2(self.roi_polygon_px) <= 1.0:
            raise SchemaValidationError(
                "'roi_polygon_px' is degenerate/collinear (polygon area must be > 1.0 px^2)."
            )

        if len(self.ground_control_points) < 6:
            raise SchemaValidationError(
                "'ground_control_points' must contain at least 6 correspondences, "
                f"got {len(self.ground_control_points)}."
            )

        seen_px: set[tuple[float, float]] = set()
        seen_bev: set[tuple[float, float]] = set()
        for idx, gcp in enumerate(self.ground_control_points):
            u_px, v_px = gcp.px
            x_m, y_m = gcp.bev_m
            if not (0.0 <= u_px <= float(img_w)) or not (0.0 <= v_px <= float(img_h)):
                raise SchemaValidationError(
                    f"ground_control_points[{idx}].px=({u_px}, {v_px}) outside image "
                    f"[0, {img_w}] x [0, {img_h}]."
                )
            if not (self.bev_bounds.x_min <= x_m <= self.bev_bounds.x_max) or not (
                self.bev_bounds.y_min <= y_m <= self.bev_bounds.y_max
            ):
                raise SchemaValidationError(
                    f"ground_control_points[{idx}].bev_m=({x_m}, {y_m}) outside bev_bounds."
                )
            if gcp.px in seen_px:
                raise SchemaValidationError(f"Duplicate GCP pixel coordinate: {gcp.px}.")
            if gcp.bev_m in seen_bev:
                raise SchemaValidationError(f"Duplicate GCP BEV coordinate: {gcp.bev_m}.")
            seen_px.add(gcp.px)
            seen_bev.add(gcp.bev_m)

        bev_arr = np.asarray([gcp.bev_m for gcp in self.ground_control_points], dtype=np.float64)
        centered = bev_arr - bev_arr.mean(axis=0, keepdims=True)
        singular_vals = np.linalg.svd(centered, compute_uv=False)
        if singular_vals.shape[0] < 2 or float(singular_vals[1]) < _MIN_GCP_SINGULAR_VALUE_M:
            raise SchemaValidationError(
                "Ground control points in BEV space are nearly collinear "
                f"(sigma_2={float(singular_vals[1]):.4f} m < {_MIN_GCP_SINGULAR_VALUE_M} m)."
            )

        ransac_t = _require_finite_float(self.ransac_thresh_m, "ransac_thresh_m")
        max_reproj = _require_finite_float(self.max_reproj_err_m, "max_reproj_err_m")
        if not (0.0 < ransac_t <= max_reproj <= _MAX_ALLOWED_REPROJ_ERR_M):
            raise SchemaValidationError(
                "Require 0.0 < ransac_thresh_m <= max_reproj_err_m <= "
                f"{_MAX_ALLOWED_REPROJ_ERR_M} m, got ({ransac_t}, {max_reproj})."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CameraConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset(
                {
                    "image_width",
                    "image_height",
                    "roi_polygon_px",
                    "ground_control_points",
                    "ransac_thresh_m",
                    "max_reproj_err_m",
                    "bev_bounds",
                }
            ),
            "camera_config",
        )
        raw_roi = mapping["roi_polygon_px"]
        if isinstance(raw_roi, (str, bytes)) or not isinstance(raw_roi, Sequence):
            raise SchemaValidationError("'roi_polygon_px' must be a sequence of [u, v] pairs.")
        roi_poly = tuple(
            _parse_point_2d(pt, f"roi_polygon_px[{idx}]") for idx, pt in enumerate(raw_roi)
        )

        raw_gcps = mapping["ground_control_points"]
        if isinstance(raw_gcps, (str, bytes)) or not isinstance(raw_gcps, Sequence):
            raise SchemaValidationError("'ground_control_points' must be a sequence of mappings.")
        gcps = tuple(
            GroundControlPoint.from_dict(
                _require_exact_keys(
                    item, frozenset({"px", "bev_m"}), f"ground_control_points[{idx}]"
                ),
                idx,
            )
            for idx, item in enumerate(raw_gcps)
        )

        raw_bounds = _require_exact_keys(
            mapping["bev_bounds"],
            frozenset({"x_min", "x_max", "y_min", "y_max"}),
            "bev_bounds",
        )
        return cls(
            image_width=_require_strict_int(mapping["image_width"], "image_width"),
            image_height=_require_strict_int(mapping["image_height"], "image_height"),
            roi_polygon_px=roi_poly,
            ground_control_points=gcps,
            ransac_thresh_m=_require_finite_float(mapping["ransac_thresh_m"], "ransac_thresh_m"),
            max_reproj_err_m=_require_finite_float(
                mapping["max_reproj_err_m"], "max_reproj_err_m"
            ),
            bev_bounds=BevBoundsConfig.from_dict(raw_bounds),
        )


@dataclass(frozen=True, slots=True)
class SplitRatiosConfig:
    """Chronological block split ratios (dev / cal / test)."""

    dev: float
    cal: float
    test: float

    def __post_init__(self) -> None:
        dev = _require_finite_float(self.dev, "split_ratios.dev")
        cal = _require_finite_float(self.cal, "split_ratios.cal")
        test = _require_finite_float(self.test, "split_ratios.test")
        if dev <= 0.0 or cal <= 0.0 or test <= 0.0:
            raise SchemaValidationError(
                f"All split_ratios must be > 0.0, got ({dev}, {cal}, {test})."
            )
        if not math.isclose(dev + cal + test, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise SchemaValidationError(
                f"split_ratios must sum to 1.0, got {dev + cal + test:.8f}."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SplitRatiosConfig:
        mapping = _require_exact_keys(
            payload, frozenset({"dev", "cal", "test"}), "split_ratios"
        )
        return cls(
            dev=_require_finite_float(mapping["dev"], "split_ratios.dev"),
            cal=_require_finite_float(mapping["cal"], "split_ratios.cal"),
            test=_require_finite_float(mapping["test"], "split_ratios.test"),
        )


@dataclass(frozen=True, slots=True)
class PerceptionConfig:
    """Detector models, weather scenarios, MPS device, and confidence threshold."""

    models: tuple[DetectorModelName, ...]
    weathers: tuple[WeatherScenario, ...]
    device: DeviceType
    conf_thresh: float

    def __post_init__(self) -> None:
        if not self.models:
            raise SchemaValidationError("'perception.models' must not be empty.")
        if len(set(self.models)) != len(self.models):
            raise SchemaValidationError(f"'perception.models' contains duplicates: {self.models}.")
        for model in self.models:
            if model not in VALID_DETECTOR_MODELS:
                raise SchemaValidationError(
                    f"Invalid model '{model}'. Expected {sorted(VALID_DETECTOR_MODELS)}."
                )

        if not self.weathers:
            raise SchemaValidationError("'perception.weathers' must not be empty.")
        if len(set(self.weathers)) != len(self.weathers):
            raise SchemaValidationError(
                f"'perception.weathers' contains duplicates: {self.weathers}."
            )
        for weather in self.weathers:
            if weather not in VALID_WEATHERS:
                raise SchemaValidationError(
                    f"Invalid weather '{weather}'. Expected {sorted(VALID_WEATHERS)}."
                )
        if "clean" not in self.weathers:
            raise SchemaValidationError("'perception.weathers' must include 'clean'.")

        if self.device not in {"mps", "cpu"}:
            raise SchemaValidationError(
                f"'perception.device' must be 'mps' or 'cpu', got {self.device!r}."
            )
        conf = _require_finite_float(self.conf_thresh, "perception.conf_thresh")
        if not (0.0 < conf < 1.0):
            raise SchemaValidationError(
                f"'perception.conf_thresh' must be in (0.0, 1.0), got {conf}."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PerceptionConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset({"models", "weathers", "device", "conf_thresh"}),
            "perception",
        )
        raw_models = mapping["models"]
        raw_weathers = mapping["weathers"]
        if isinstance(raw_models, (str, bytes)) or not isinstance(raw_models, Sequence):
            raise SchemaValidationError("'perception.models' must be a sequence of strings.")
        if isinstance(raw_weathers, (str, bytes)) or not isinstance(raw_weathers, Sequence):
            raise SchemaValidationError("'perception.weathers' must be a sequence of strings.")
        for item in raw_models:
            if not isinstance(item, str):
                raise SchemaValidationError(f"Model name must be str, got {item!r}.")
        for item in raw_weathers:
            if not isinstance(item, str):
                raise SchemaValidationError(f"Weather scenario must be str, got {item!r}.")
        device_val = mapping["device"]
        if not isinstance(device_val, str):
            raise SchemaValidationError(f"'perception.device' must be str, got {device_val!r}.")

        return cls(
            models=cast(tuple[DetectorModelName, ...], tuple(raw_models)),
            weathers=cast(tuple[WeatherScenario, ...], tuple(raw_weathers)),
            device=cast(DeviceType, device_val),
            conf_thresh=_require_finite_float(mapping["conf_thresh"], "perception.conf_thresh"),
        )


@dataclass(frozen=True, slots=True)
class KinematicsConfig:
    """BEV Kalman, sliding window, and CPA gating parameters."""

    window_size_k: int
    v_max_ms: float
    a_max_ms2: float
    max_coast_frames: int
    spatial_gate_m: float
    min_rel_speed_ms: float
    match_gate_m: float

    def __post_init__(self) -> None:
        win_k = _require_strict_int(self.window_size_k, "kinematics.window_size_k")
        if not (5 <= win_k <= 10):
            raise SchemaValidationError(
                f"System Invariant #5 requires 5 <= window_size_k <= 10, got {win_k}."
            )
        if _require_finite_float(self.v_max_ms, "kinematics.v_max_ms") <= 0.0:
            raise SchemaValidationError("'kinematics.v_max_ms' must be > 0.0.")
        if _require_finite_float(self.a_max_ms2, "kinematics.a_max_ms2") <= 0.0:
            raise SchemaValidationError("'kinematics.a_max_ms2' must be > 0.0.")
        coast = _require_strict_int(self.max_coast_frames, "kinematics.max_coast_frames")
        if coast < 1:
            raise SchemaValidationError("'kinematics.max_coast_frames' must be >= 1.")
        if _require_finite_float(self.spatial_gate_m, "kinematics.spatial_gate_m") <= 0.0:
            raise SchemaValidationError("'kinematics.spatial_gate_m' must be > 0.0.")
        min_rel = _require_finite_float(self.min_rel_speed_ms, "kinematics.min_rel_speed_ms")
        if min_rel < MIN_REL_SPEED_MS:
            raise SchemaValidationError(
                f"System Invariant #4 requires min_rel_speed_ms >= {MIN_REL_SPEED_MS} m/s, "
                f"got {min_rel}."
            )
        if _require_finite_float(self.match_gate_m, "kinematics.match_gate_m") <= 0.0:
            raise SchemaValidationError("'kinematics.match_gate_m' must be > 0.0.")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> KinematicsConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset(
                {
                    "window_size_k",
                    "v_max_ms",
                    "a_max_ms2",
                    "max_coast_frames",
                    "spatial_gate_m",
                    "min_rel_speed_ms",
                    "match_gate_m",
                }
            ),
            "kinematics",
        )
        return cls(
            window_size_k=_require_strict_int(mapping["window_size_k"], "kinematics.window_size_k"),
            v_max_ms=_require_finite_float(mapping["v_max_ms"], "kinematics.v_max_ms"),
            a_max_ms2=_require_finite_float(mapping["a_max_ms2"], "kinematics.a_max_ms2"),
            max_coast_frames=_require_strict_int(
                mapping["max_coast_frames"], "kinematics.max_coast_frames"
            ),
            spatial_gate_m=_require_finite_float(
                mapping["spatial_gate_m"], "kinematics.spatial_gate_m"
            ),
            min_rel_speed_ms=_require_finite_float(
                mapping["min_rel_speed_ms"], "kinematics.min_rel_speed_ms"
            ),
            match_gate_m=_require_finite_float(mapping["match_gate_m"], "kinematics.match_gate_m"),
        )


@dataclass(frozen=True, slots=True)
class UncertaintyConfig:
    """Conformal prediction and Online ACI hyperparameters."""

    alpha: float
    sigma_floor_m: float
    truncation_inflation: float
    aci_gamma: float
    alpha_min: float
    alpha_max: float
    r_y_high_unc_m: float

    def __post_init__(self) -> None:
        alpha = _require_finite_float(self.alpha, "uncertainty.alpha")
        sigma_floor = _require_finite_float(self.sigma_floor_m, "uncertainty.sigma_floor_m")
        trunc_inf = _require_finite_float(
            self.truncation_inflation, "uncertainty.truncation_inflation"
        )
        gamma = _require_finite_float(self.aci_gamma, "uncertainty.aci_gamma")
        alpha_min = _require_finite_float(self.alpha_min, "uncertainty.alpha_min")
        alpha_max = _require_finite_float(self.alpha_max, "uncertainty.alpha_max")
        r_y_high = _require_finite_float(self.r_y_high_unc_m, "uncertainty.r_y_high_unc_m")

        if not (0.0 < alpha < 1.0):
            raise SchemaValidationError(f"'uncertainty.alpha' must be in (0, 1), got {alpha}.")
        if sigma_floor < MIN_SIGMA_FLOOR_M:
            raise SchemaValidationError(
                f"System Invariant #4 requires sigma_floor_m >= {MIN_SIGMA_FLOOR_M} m, "
                f"got {sigma_floor}."
            )
        if trunc_inf < 1.0:
            raise SchemaValidationError(
                f"'uncertainty.truncation_inflation' must be >= 1.0, got {trunc_inf}."
            )
        if not (0.0 < gamma < 1.0):
            raise SchemaValidationError(f"'uncertainty.aci_gamma' must be in (0, 1), got {gamma}.")
        if not (0.0 < alpha_min < alpha < alpha_max < 1.0):
            raise SchemaValidationError(
                "Require 0.0 < alpha_min < alpha < alpha_max < 1.0, "
                f"got ({alpha_min}, {alpha}, {alpha_max})."
            )
        if r_y_high <= 0.0:
            raise SchemaValidationError(
                f"'uncertainty.r_y_high_unc_m' must be > 0.0, got {r_y_high}."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UncertaintyConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset(
                {
                    "alpha",
                    "sigma_floor_m",
                    "truncation_inflation",
                    "aci_gamma",
                    "alpha_min",
                    "alpha_max",
                    "r_y_high_unc_m",
                }
            ),
            "uncertainty",
        )
        return cls(
            alpha=_require_finite_float(mapping["alpha"], "uncertainty.alpha"),
            sigma_floor_m=_require_finite_float(
                mapping["sigma_floor_m"], "uncertainty.sigma_floor_m"
            ),
            truncation_inflation=_require_finite_float(
                mapping["truncation_inflation"], "uncertainty.truncation_inflation"
            ),
            aci_gamma=_require_finite_float(mapping["aci_gamma"], "uncertainty.aci_gamma"),
            alpha_min=_require_finite_float(mapping["alpha_min"], "uncertainty.alpha_min"),
            alpha_max=_require_finite_float(mapping["alpha_max"], "uncertainty.alpha_max"),
            r_y_high_unc_m=_require_finite_float(
                mapping["r_y_high_unc_m"], "uncertainty.r_y_high_unc_m"
            ),
        )


@dataclass(frozen=True, slots=True)
class RiskThresholdsConfig:
    """Near-miss TTC risk trigger thresholds in seconds."""

    ttc_critical_s: float
    ttc_warning_s: float
    max_ttc_width_s: float

    def __post_init__(self) -> None:
        crit = _require_finite_float(self.ttc_critical_s, "risk_thresholds.ttc_critical_s")
        warn = _require_finite_float(self.ttc_warning_s, "risk_thresholds.ttc_warning_s")
        width = _require_finite_float(self.max_ttc_width_s, "risk_thresholds.max_ttc_width_s")
        if not (0.0 < crit < warn):
            raise SchemaValidationError(
                f"Require 0.0 < ttc_critical_s < ttc_warning_s, got ({crit}, {warn})."
            )
        if width <= 0.0:
            raise SchemaValidationError(
                f"'risk_thresholds.max_ttc_width_s' must be > 0.0, got {width}."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RiskThresholdsConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset({"ttc_critical_s", "ttc_warning_s", "max_ttc_width_s"}),
            "risk_thresholds",
        )
        return cls(
            ttc_critical_s=_require_finite_float(
                mapping["ttc_critical_s"], "risk_thresholds.ttc_critical_s"
            ),
            ttc_warning_s=_require_finite_float(
                mapping["ttc_warning_s"], "risk_thresholds.ttc_warning_s"
            ),
            max_ttc_width_s=_require_finite_float(
                mapping["max_ttc_width_s"], "risk_thresholds.max_ttc_width_s"
            ),
        )


@dataclass(frozen=True, slots=True)
class ExperimentsConfig:
    """Validated experiment runner configuration (configs/experiments.yaml)."""

    seed: int
    split_ratios: SplitRatiosConfig
    buffer_gap_frames: int
    perception: PerceptionConfig
    kinematics: KinematicsConfig
    uncertainty: UncertaintyConfig
    risk_thresholds: RiskThresholdsConfig

    def __post_init__(self) -> None:
        seed = _require_strict_int(self.seed, "seed")
        if not (0 <= seed <= _MAX_UINT32_SEED):
            raise SchemaValidationError(
                f"'seed' must be in [0, {_MAX_UINT32_SEED}], got {seed}."
            )
        gap = _require_strict_int(self.buffer_gap_frames, "buffer_gap_frames")
        if gap < MIN_BUFFER_GAP_FRAMES:
            raise SchemaValidationError(
                f"System Invariant #2 requires buffer_gap_frames >= {MIN_BUFFER_GAP_FRAMES}, "
                f"got {gap}."
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExperimentsConfig:
        mapping = _require_exact_keys(
            payload,
            frozenset(
                {
                    "seed",
                    "split_ratios",
                    "buffer_gap_frames",
                    "perception",
                    "kinematics",
                    "uncertainty",
                    "risk_thresholds",
                }
            ),
            "experiments_config",
        )
        return cls(
            seed=_require_strict_int(mapping["seed"], "seed"),
            split_ratios=SplitRatiosConfig.from_dict(
                _require_exact_keys(
                    mapping["split_ratios"], frozenset({"dev", "cal", "test"}), "split_ratios"
                )
            ),
            buffer_gap_frames=_require_strict_int(
                mapping["buffer_gap_frames"], "buffer_gap_frames"
            ),
            perception=PerceptionConfig.from_dict(
                _require_exact_keys(
                    mapping["perception"],
                    frozenset({"models", "weathers", "device", "conf_thresh"}),
                    "perception",
                )
            ),
            kinematics=KinematicsConfig.from_dict(
                _require_exact_keys(
                    mapping["kinematics"],
                    frozenset(
                        {
                            "window_size_k",
                            "v_max_ms",
                            "a_max_ms2",
                            "max_coast_frames",
                            "spatial_gate_m",
                            "min_rel_speed_ms",
                            "match_gate_m",
                        }
                    ),
                    "kinematics",
                )
            ),
            uncertainty=UncertaintyConfig.from_dict(
                _require_exact_keys(
                    mapping["uncertainty"],
                    frozenset(
                        {
                            "alpha",
                            "sigma_floor_m",
                            "truncation_inflation",
                            "aci_gamma",
                            "alpha_min",
                            "alpha_max",
                            "r_y_high_unc_m",
                        }
                    ),
                    "uncertainty",
                )
            ),
            risk_thresholds=RiskThresholdsConfig.from_dict(
                _require_exact_keys(
                    mapping["risk_thresholds"],
                    frozenset({"ttc_critical_s", "ttc_warning_s", "max_ttc_width_s"}),
                    "risk_thresholds",
                )
            ),
        )


def _read_yaml_mapping(path: Path | str, config_label: str) -> Mapping[str, Any]:
    cfg_path = Path(path)
    raw_text = cfg_path.read_text(encoding="utf-8")
    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise SchemaValidationError(f"Failed to parse YAML '{cfg_path}': {exc}") from exc
    if not isinstance(loaded, Mapping):
        raise SchemaValidationError(
            f"{config_label} YAML root at '{cfg_path}' must be a mapping, got {type(loaded)}."
        )
    return cast(Mapping[str, Any], loaded)


def load_camera_config(
    path: Path | str = Path("configs/camera_truckv2x.yaml"),
) -> CameraConfig:
    """Load and validate camera geometry configuration from YAML."""
    return CameraConfig.from_dict(_read_yaml_mapping(path, "CameraConfig"))


def load_experiments_config(
    path: Path | str = Path("configs/experiments.yaml"),
) -> ExperimentsConfig:
    """Load and validate experiment hyperparameters and split rules from YAML."""
    return ExperimentsConfig.from_dict(_read_yaml_mapping(path, "ExperimentsConfig"))


__all__ = [
    "BevBoundsConfig",
    "CameraConfig",
    "DeviceType",
    "ExperimentsConfig",
    "GroundControlPoint",
    "KinematicsConfig",
    "PerceptionConfig",
    "RiskThresholdsConfig",
    "SplitRatiosConfig",
    "UncertaintyConfig",
    "load_camera_config",
    "load_experiments_config",
]
