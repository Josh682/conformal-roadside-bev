"""Stratified BEV evaluation metrics, near-miss safety rates, and M1 profiler.

Implements all Stage 2 (M2.4) evaluation contracts from
``docs/specs/04-contracts-config-and-evaluation.md`` and
``docs/ARCHITECTURE.md`` using pure NumPy:
- Test-split leakage guard (System Invariant #2).
- Aggregate and depth-stratified (Near/Mid/Far) position/velocity MAE & RMSE.
- Empirical coverage (2D elliptical & 1D axis), Mean Interval Width (MIW),
  and Winkler Score at level ``alpha``.
- Near-miss safety metrics: GT Conflict Event extraction, Missed Near-Miss Rate
  (FNR), False Alarm Rate (FAR, excluding HIGH_UNCERTAINTY), and Lead Time.
- Apple Silicon M1 latency (median/P95 ms/frame) and OS-aware Peak RSS profiler.
"""

from __future__ import annotations

import math
import resource
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from src.contracts import (
    BEV_Y_MAX_M,
    MIN_REL_SPEED_MS,
    BEVObjectState,
    ConflictPairResult,
    validate_split_label,
)
from src.exceptions import (
    DataLeakageError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)
from src.geometry.matching import FrameMatchingResult, GroundTruthBEVObject
from src.kinematics.ttc_cpa import (
    DEFAULT_SPATIAL_GATE_M,
    DEFAULT_TTC_CRITICAL_S,
    compute_minkowski_ttc_interval,
    get_physical_radius_m,
)

NEAR_ZONE_MAX_M: Final[float] = 15.0
MID_ZONE_MAX_M: Final[float] = 30.0
FAR_ZONE_MAX_M: Final[float] = BEV_Y_MAX_M
DEPTH_ZONE_NAMES: Final[tuple[DepthZone, ...]] = ("Near", "Mid", "Far")
DEFAULT_GT_CONFLICT_CLEARANCE_M: Final[float] = 0.5
DEFAULT_GT_CONFLICT_TTC_S: Final[float] = DEFAULT_TTC_CRITICAL_S

DepthZone = Literal["Near", "Mid", "Far"]
StratumName = Literal["Aggregate", "Near", "Mid", "Far"]

_BYTES_PER_MIB: Final[float] = float(1024 * 1024)
_KIB_PER_MIB: Final[float] = 1024.0


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_finite_1d(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"'{name}' cannot be converted to float64 array.") from exc
    if arr.ndim != 1:
        raise SchemaValidationError(f"'{name}' must be 1D, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise SchemaValidationError(f"'{name}' must contain only finite numbers.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _require_equal_lengths(arrays: Sequence[npt.NDArray[np.float64]], names: Sequence[str]) -> int:
    if not arrays:
        return 0
    expected = int(arrays[0].shape[0])
    for arr, name in zip(arrays[1:], names[1:], strict=True):
        if int(arr.shape[0]) != expected:
            raise SchemaValidationError(
                f"Array '{name}' length ({arr.shape[0]}) mismatches '{names[0]}' ({expected})."
            )
    return expected


def assert_test_split_only(splits: Sequence[str]) -> None:
    """Enforce System Invariant #2: evaluation metrics may run only on ``test`` split rows."""
    for idx, split in enumerate(splits):
        validated = validate_split_label(split)
        if validated != "test":
            raise DataLeakageError(
                f"System Invariant #2 violation at index {idx}: "
                f"evaluation requires 'test' split only, got '{validated}'."
            )


def classify_depth_zone(y_gt_m: float) -> DepthZone | None:
    """Classify ground-truth optical depth into Near, Mid, Far, or ``None`` if out of [0, 45]."""
    if not _is_real_number(y_gt_m) or not math.isfinite(float(y_gt_m)):
        raise SchemaValidationError(f"'y_gt_m' must be finite, got {y_gt_m!r}.")
    y = float(y_gt_m)
    if y < 0.0 or y > FAR_ZONE_MAX_M:
        return None
    if y <= NEAR_ZONE_MAX_M:
        return "Near"
    if y <= MID_ZONE_MAX_M:
        return "Mid"
    return "Far"


@dataclass(frozen=True, slots=True)
class StratifiedZoneMetrics:
    """Position, velocity, coverage, MIW, and Winkler metrics for one depth stratum."""

    zone_name: StratumName
    count: int
    mae_pos_m: float
    rmse_pos_m: float
    mae_vel_ms: float | None
    rmse_vel_ms: float | None
    cov_2d: float
    cov_x_1d: float
    cov_y_1d: float
    miw_x_m: float
    miw_y_m: float
    miw_x_marginal_m: float
    miw_y_marginal_m: float
    winkler_x: float
    winkler_y: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize stratum metrics to a flat dictionary for tabular CSV export."""
        return {
            "zone": self.zone_name,
            "count": self.count,
            "mae_pos_m": self.mae_pos_m,
            "rmse_pos_m": self.rmse_pos_m,
            "mae_vel_ms": self.mae_vel_ms,
            "rmse_vel_ms": self.rmse_vel_ms,
            "cov_2d": self.cov_2d,
            "cov_x_1d": self.cov_x_1d,
            "cov_y_1d": self.cov_y_1d,
            "miw_x_m": self.miw_x_m,
            "miw_y_m": self.miw_y_m,
            "miw_x_marginal_m": self.miw_x_marginal_m,
            "miw_y_marginal_m": self.miw_y_marginal_m,
            "winkler_x": self.winkler_x,
            "winkler_y": self.winkler_y,
        }


@dataclass(frozen=True, slots=True)
class PositionAndUncertaintyEvaluation:
    """Aggregate and Near/Mid/Far stratified evaluation metrics."""

    alpha: float
    total_count: int
    out_of_zone_count: int
    aggregate: StratifiedZoneMetrics
    near: StratifiedZoneMetrics
    mid: StratifiedZoneMetrics
    far: StratifiedZoneMetrics

    def by_zone(self, zone: DepthZone) -> StratifiedZoneMetrics:
        """Return metrics for one canonical depth zone (Near, Mid, or Far)."""
        if zone == "Near":
            return self.near
        if zone == "Mid":
            return self.mid
        return self.far

    def to_flat_rows(self) -> list[dict[str, Any]]:
        """Return flat per-stratum dictionaries for CSV/DataFrame table serialization."""
        return [
            self.aggregate.to_dict(),
            self.near.to_dict(),
            self.mid.to_dict(),
            self.far.to_dict(),
        ]


@dataclass(frozen=True, slots=True)
class MatchedEvaluationSample:
    """Single matched BEV prediction-to-GT tuple for evaluation aggregation."""

    pred: BEVObjectState
    gt: GroundTruthBEVObject
    r_x_marginal_m: float | None = None
    r_y_marginal_m: float | None = None


@dataclass(frozen=True, slots=True)
class GTConflictEvent:
    """Ground-truth near-miss or collision episode between two GT tracks."""

    sequence_id: str
    gt_track_id_a: int
    gt_track_id_b: int
    t_crit_gt_s: float
    d_cpa_gt_m: float
    ttc_gt_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if (
            not _is_strict_int(self.gt_track_id_a)
            or not _is_strict_int(self.gt_track_id_b)
            or self.gt_track_id_a < 0
            or self.gt_track_id_b < 0
        ):
            raise SchemaValidationError("GT track IDs must be integers >= 0.")
        if self.gt_track_id_a == self.gt_track_id_b:
            raise SchemaValidationError("GT conflict event requires two distinct tracks.")
        if self.gt_track_id_a > self.gt_track_id_b:
            low, high = self.gt_track_id_b, self.gt_track_id_a
            object.__setattr__(self, "gt_track_id_a", low)
            object.__setattr__(self, "gt_track_id_b", high)
        for name, val in (
            ("t_crit_gt_s", self.t_crit_gt_s),
            ("d_cpa_gt_m", self.d_cpa_gt_m),
            ("ttc_gt_s", self.ttc_gt_s),
        ):
            if not _is_real_number(val) or not math.isfinite(float(val)):
                raise SchemaValidationError(f"'{name}' must be finite, got {val!r}.")
        if float(self.d_cpa_gt_m) < 0.0:
            raise SchemaValidationError(f"'d_cpa_gt_m' must be >= 0.0, got {self.d_cpa_gt_m}.")
        if float(self.ttc_gt_s) < 0.0:
            raise SchemaValidationError(f"'ttc_gt_s' must be >= 0.0, got {self.ttc_gt_s}.")

    @property
    def pair_key(self) -> tuple[str, int, int]:
        """Canonical unordered episode key ``(sequence_id, min_gt_id, max_gt_id)``."""
        return (self.sequence_id, self.gt_track_id_a, self.gt_track_id_b)


@dataclass(frozen=True, slots=True)
class FrameConflictPredictions:
    """Predicted conflict results for one ``(sequence_id, frame_id, timestamp_s)``."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    conflicts: tuple[ConflictPairResult, ...]
    pred_to_gt_track_map: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if not _is_strict_int(self.frame_id) or self.frame_id < 0:
            raise SchemaValidationError(f"'frame_id' must be an int >= 0, got {self.frame_id!r}.")
        if not _is_real_number(self.timestamp_s) or not math.isfinite(float(self.timestamp_s)):
            raise SchemaValidationError(f"'timestamp_s' must be finite, got {self.timestamp_s!r}.")


@dataclass(frozen=True, slots=True)
class SafetyMetricsResult:
    """Near-miss safety summary: FNR, FAR, unique-pair FAR, and Lead Time."""

    num_gt_events: int
    num_detected_gt_events: int
    num_missed_gt_events: int
    fnr: float
    num_critical_alarms: int
    num_false_critical_alarms: int
    far: float
    num_critical_pairs: int
    num_false_critical_pairs: int
    pair_level_far: float
    mean_lead_time_s: float | None
    lead_times_s: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PerformanceProfileResult:
    """Apple Silicon M1 runtime latency (ms/frame) and Peak RSS memory summary."""

    num_frames: int
    median_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    max_latency_ms: float
    peak_rss_mb: float


def compute_position_mae_rmse(
    x_pred_m: npt.ArrayLike,
    y_pred_m: npt.ArrayLike,
    x_gt_m: npt.ArrayLike,
    y_gt_m: npt.ArrayLike,
) -> tuple[float, float]:
    """Compute Euclidean 2D BEV position MAE and RMSE in meters."""
    xp = _as_finite_1d(x_pred_m, "x_pred_m")
    yp = _as_finite_1d(y_pred_m, "y_pred_m")
    xg = _as_finite_1d(x_gt_m, "x_gt_m")
    yg = _as_finite_1d(y_gt_m, "y_gt_m")
    n = _require_equal_lengths((xp, yp, xg, yg), ("x_pred_m", "y_pred_m", "x_gt_m", "y_gt_m"))
    if n == 0:
        return (math.nan, math.nan)
    norms = np.hypot(xp - xg, yp - yg)
    return (float(np.mean(norms)), float(np.sqrt(np.mean(norms * norms))))


def compute_velocity_mae_rmse(
    vx_pred_ms: npt.ArrayLike,
    vy_pred_ms: npt.ArrayLike,
    vx_gt_ms: npt.ArrayLike,
    vy_gt_ms: npt.ArrayLike,
) -> tuple[float, float]:
    """Compute Euclidean 2D BEV velocity MAE and RMSE in m/s."""
    vxp = _as_finite_1d(vx_pred_ms, "vx_pred_ms")
    vyp = _as_finite_1d(vy_pred_ms, "vy_pred_ms")
    vxg = _as_finite_1d(vx_gt_ms, "vx_gt_ms")
    vyg = _as_finite_1d(vy_gt_ms, "vy_gt_ms")
    n = _require_equal_lengths(
        (vxp, vyp, vxg, vyg),
        ("vx_pred_ms", "vy_pred_ms", "vx_gt_ms", "vy_gt_ms"),
    )
    if n == 0:
        return (math.nan, math.nan)
    norms = np.hypot(vxp - vxg, vyp - vyg)
    return (float(np.mean(norms)), float(np.sqrt(np.mean(norms * norms))))


def compute_2d_elliptical_coverage(
    x_pred_m: npt.ArrayLike,
    y_pred_m: npt.ArrayLike,
    x_gt_m: npt.ArrayLike,
    y_gt_m: npt.ArrayLike,
    r_x_m: npt.ArrayLike,
    r_y_m: npt.ArrayLike,
) -> float:
    """Compute empirical 2D elliptical coverage fraction safely even if radii are 0."""
    xp = _as_finite_1d(x_pred_m, "x_pred_m")
    yp = _as_finite_1d(y_pred_m, "y_pred_m")
    xg = _as_finite_1d(x_gt_m, "x_gt_m")
    yg = _as_finite_1d(y_gt_m, "y_gt_m")
    rx = _as_finite_1d(r_x_m, "r_x_m")
    ry = _as_finite_1d(r_y_m, "r_y_m")
    n = _require_equal_lengths(
        (xp, yp, xg, yg, rx, ry),
        ("x_pred_m", "y_pred_m", "x_gt_m", "y_gt_m", "r_x_m", "r_y_m"),
    )
    if np.any(rx < 0.0) or np.any(ry < 0.0):
        raise SchemaValidationError("Uncertainty radii r_x_m and r_y_m must be >= 0.0.")
    if n == 0:
        return math.nan

    dx = xg - xp
    dy = yg - yp
    safe_rx = np.where(rx > 0.0, rx, 1.0)
    safe_ry = np.where(ry > 0.0, ry, 1.0)
    term_x = np.where(rx > 0.0, (dx / safe_rx) ** 2, np.where(dx == 0.0, 0.0, math.inf))
    term_y = np.where(ry > 0.0, (dy / safe_ry) ** 2, np.where(dy == 0.0, 0.0, math.inf))
    covered = (term_x + term_y) <= 1.0
    return float(np.mean(covered))


def compute_1d_axis_coverage_and_miw(
    pred_vals: npt.ArrayLike,
    gt_vals: npt.ArrayLike,
    radii_vals: npt.ArrayLike,
) -> tuple[float, float]:
    """Compute 1D empirical coverage and Mean Interval Width ``mean(2 * radius)``."""
    pred = _as_finite_1d(pred_vals, "pred_vals")
    gt = _as_finite_1d(gt_vals, "gt_vals")
    rad = _as_finite_1d(radii_vals, "radii_vals")
    n = _require_equal_lengths((pred, gt, rad), ("pred_vals", "gt_vals", "radii_vals"))
    if np.any(rad < 0.0):
        raise SchemaValidationError("Interval radii must be >= 0.0.")
    if n == 0:
        return (math.nan, math.nan)
    cov = float(np.mean(np.abs(gt - pred) <= rad))
    miw = float(np.mean(2.0 * rad))
    return (cov, miw)


def compute_winkler_score(
    pred_vals: npt.ArrayLike,
    gt_vals: npt.ArrayLike,
    radii_vals: npt.ArrayLike,
    *,
    alpha: float = 0.10,
) -> float:
    """Compute mean 1D Winkler Score at significance level ``alpha``.

    ``W_alpha(L, U; y) = (U - L) + (2 / alpha)*(L - y)*1(y < L) + (2 / alpha)*(y - U)*1(y > U)``.
    """
    if (
        not _is_real_number(alpha)
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise SchemaValidationError(f"'alpha' must be in (0, 1), got {alpha!r}.")
    pred = _as_finite_1d(pred_vals, "pred_vals")
    gt = _as_finite_1d(gt_vals, "gt_vals")
    rad = _as_finite_1d(radii_vals, "radii_vals")
    n = _require_equal_lengths((pred, gt, rad), ("pred_vals", "gt_vals", "radii_vals"))
    if np.any(rad < 0.0):
        raise SchemaValidationError("Interval radii must be >= 0.0.")
    if n == 0:
        return math.nan

    lower = pred - rad
    upper = pred + rad
    width = upper - lower
    penalty_factor = 2.0 / float(alpha)
    under_pen = np.where(gt < lower, penalty_factor * (lower - gt), 0.0)
    over_pen = np.where(gt > upper, penalty_factor * (gt - upper), 0.0)
    return float(np.mean(width + under_pen + over_pen))


def _compute_stratum_metrics(
    zone_name: StratumName,
    mask: npt.NDArray[np.bool_],
    *,
    xp: npt.NDArray[np.float64],
    yp: npt.NDArray[np.float64],
    xg: npt.NDArray[np.float64],
    yg: npt.NDArray[np.float64],
    rx: npt.NDArray[np.float64],
    ry: npt.NDArray[np.float64],
    rx_marg: npt.NDArray[np.float64],
    ry_marg: npt.NDArray[np.float64],
    vxp: npt.NDArray[np.float64] | None,
    vyp: npt.NDArray[np.float64] | None,
    vxg: npt.NDArray[np.float64] | None,
    vyg: npt.NDArray[np.float64] | None,
    alpha: float,
) -> StratifiedZoneMetrics:
    count = int(np.count_nonzero(mask))
    has_vel = vxp is not None and vyp is not None and vxg is not None and vyg is not None
    if count == 0:
        return StratifiedZoneMetrics(
            zone_name=zone_name,
            count=0,
            mae_pos_m=math.nan,
            rmse_pos_m=math.nan,
            mae_vel_ms=math.nan if has_vel else None,
            rmse_vel_ms=math.nan if has_vel else None,
            cov_2d=math.nan,
            cov_x_1d=math.nan,
            cov_y_1d=math.nan,
            miw_x_m=math.nan,
            miw_y_m=math.nan,
            miw_x_marginal_m=math.nan,
            miw_y_marginal_m=math.nan,
            winkler_x=math.nan,
            winkler_y=math.nan,
        )

    mae_pos, rmse_pos = compute_position_mae_rmse(xp[mask], yp[mask], xg[mask], yg[mask])
    if (
        vxp is not None
        and vyp is not None
        and vxg is not None
        and vyg is not None
    ):
        mae_vel, rmse_vel = compute_velocity_mae_rmse(
            vxp[mask], vyp[mask], vxg[mask], vyg[mask]
        )
    else:
        mae_vel, rmse_vel = None, None

    cov_2d = compute_2d_elliptical_coverage(
        xp[mask], yp[mask], xg[mask], yg[mask], rx[mask], ry[mask]
    )
    cov_x, miw_x_marg = compute_1d_axis_coverage_and_miw(xp[mask], xg[mask], rx_marg[mask])
    cov_y, miw_y_marg = compute_1d_axis_coverage_and_miw(yp[mask], yg[mask], ry_marg[mask])
    miw_x_ell = float(np.mean(2.0 * rx[mask]))
    miw_y_ell = float(np.mean(2.0 * ry[mask]))
    wink_x = compute_winkler_score(xp[mask], xg[mask], rx_marg[mask], alpha=alpha)
    wink_y = compute_winkler_score(yp[mask], yg[mask], ry_marg[mask], alpha=alpha)

    return StratifiedZoneMetrics(
        zone_name=zone_name,
        count=count,
        mae_pos_m=mae_pos,
        rmse_pos_m=rmse_pos,
        mae_vel_ms=mae_vel,
        rmse_vel_ms=rmse_vel,
        cov_2d=cov_2d,
        cov_x_1d=cov_x,
        cov_y_1d=cov_y,
        miw_x_m=miw_x_ell,
        miw_y_m=miw_y_ell,
        miw_x_marginal_m=miw_x_marg,
        miw_y_marginal_m=miw_y_marg,
        winkler_x=wink_x,
        winkler_y=wink_y,
    )


def evaluate_position_and_uncertainty(
    x_pred_m: npt.ArrayLike,
    y_pred_m: npt.ArrayLike,
    x_gt_m: npt.ArrayLike,
    y_gt_m: npt.ArrayLike,
    r_x_m: npt.ArrayLike,
    r_y_m: npt.ArrayLike,
    *,
    r_x_marginal_m: npt.ArrayLike | None = None,
    r_y_marginal_m: npt.ArrayLike | None = None,
    vx_pred_ms: npt.ArrayLike | None = None,
    vy_pred_ms: npt.ArrayLike | None = None,
    vx_gt_ms: npt.ArrayLike | None = None,
    vy_gt_ms: npt.ArrayLike | None = None,
    alpha: float = 0.10,
    splits: Sequence[str] | None = None,
) -> PositionAndUncertaintyEvaluation:
    """Compute Aggregate and Near/Mid/Far stratified BEV evaluation metrics."""
    if (
        not _is_real_number(alpha)
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise SchemaValidationError(f"'alpha' must be in (0, 1), got {alpha!r}.")

    xp = _as_finite_1d(x_pred_m, "x_pred_m")
    yp = _as_finite_1d(y_pred_m, "y_pred_m")
    xg = _as_finite_1d(x_gt_m, "x_gt_m")
    yg = _as_finite_1d(y_gt_m, "y_gt_m")
    rx = _as_finite_1d(r_x_m, "r_x_m")
    ry = _as_finite_1d(r_y_m, "r_y_m")
    n = _require_equal_lengths(
        (xp, yp, xg, yg, rx, ry),
        ("x_pred_m", "y_pred_m", "x_gt_m", "y_gt_m", "r_x_m", "r_y_m"),
    )
    if np.any(rx < 0.0) or np.any(ry < 0.0):
        raise SchemaValidationError("Radii r_x_m and r_y_m must be >= 0.0.")

    rx_marg = _as_finite_1d(r_x_marginal_m, "r_x_marginal_m") if r_x_marginal_m is not None else rx
    ry_marg = _as_finite_1d(r_y_marginal_m, "r_y_marginal_m") if r_y_marginal_m is not None else ry
    _require_equal_lengths((xp, rx_marg, ry_marg), ("x_pred_m", "r_x_marginal_m", "r_y_marginal_m"))
    if np.any(rx_marg < 0.0) or np.any(ry_marg < 0.0):
        raise SchemaValidationError("Marginal radii must be >= 0.0.")

    vel_inputs = (vx_pred_ms, vy_pred_ms, vx_gt_ms, vy_gt_ms)
    if any(v is not None for v in vel_inputs) and not all(v is not None for v in vel_inputs):
        raise SchemaValidationError(
            "Either provide all four velocity arrays (vx_pred, vy_pred, vx_gt, vy_gt) or none."
        )
    vxp = _as_finite_1d(vx_pred_ms, "vx_pred_ms") if vx_pred_ms is not None else None
    vyp = _as_finite_1d(vy_pred_ms, "vy_pred_ms") if vy_pred_ms is not None else None
    vxg = _as_finite_1d(vx_gt_ms, "vx_gt_ms") if vx_gt_ms is not None else None
    vyg = _as_finite_1d(vy_gt_ms, "vy_gt_ms") if vy_gt_ms is not None else None
    if vxp is not None and vyp is not None and vxg is not None and vyg is not None:
        _require_equal_lengths(
            (xp, vxp, vyp, vxg, vyg),
            ("x_pred_m", "vx_pred_ms", "vy_pred_ms", "vx_gt_ms", "vy_gt_ms"),
        )

    if splits is not None:
        if len(splits) != n:
            raise SchemaValidationError(
                f"'splits' length ({len(splits)}) must match sample count ({n})."
            )
        assert_test_split_only(splits)

    all_mask = np.ones(n, dtype=bool)
    near_mask = (yg >= 0.0) & (yg <= NEAR_ZONE_MAX_M)
    mid_mask = (yg > NEAR_ZONE_MAX_M) & (yg <= MID_ZONE_MAX_M)
    far_mask = (yg > MID_ZONE_MAX_M) & (yg <= FAR_ZONE_MAX_M)
    in_zone_count = int(
        np.count_nonzero(near_mask) + np.count_nonzero(mid_mask) + np.count_nonzero(far_mask)
    )
    out_of_zone_count = n - in_zone_count

    alpha_f = float(alpha)

    def _eval_zone(zone_name: StratumName, mask: npt.NDArray[np.bool_]) -> StratifiedZoneMetrics:
        return _compute_stratum_metrics(
            zone_name,
            mask,
            xp=xp,
            yp=yp,
            xg=xg,
            yg=yg,
            rx=rx,
            ry=ry,
            rx_marg=rx_marg,
            ry_marg=ry_marg,
            vxp=vxp,
            vyp=vyp,
            vxg=vxg,
            vyg=vyg,
            alpha=alpha_f,
        )

    return PositionAndUncertaintyEvaluation(
        alpha=alpha_f,
        total_count=n,
        out_of_zone_count=out_of_zone_count,
        aggregate=_eval_zone("Aggregate", all_mask),
        near=_eval_zone("Near", near_mask),
        mid=_eval_zone("Mid", mid_mask),
        far=_eval_zone("Far", far_mask),
    )


def evaluate_matched_samples(
    samples: Sequence[MatchedEvaluationSample],
    *,
    alpha: float = 0.10,
    splits: Sequence[str] | None = None,
) -> PositionAndUncertaintyEvaluation:
    """Evaluate a sequence of matched :class:`MatchedEvaluationSample` records."""
    if not samples:
        empty = np.empty(0, dtype=np.float64)
        return evaluate_position_and_uncertainty(
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            vx_pred_ms=empty,
            vy_pred_ms=empty,
            vx_gt_ms=empty,
            vy_gt_ms=empty,
            alpha=alpha,
            splits=splits,
        )

    xp = np.array([s.pred.x_m for s in samples], dtype=np.float64)
    yp = np.array([s.pred.y_m for s in samples], dtype=np.float64)
    xg = np.array([s.gt.x_m for s in samples], dtype=np.float64)
    yg = np.array([s.gt.y_m for s in samples], dtype=np.float64)
    rx = np.array([s.pred.r_x_m for s in samples], dtype=np.float64)
    ry = np.array([s.pred.r_y_m for s in samples], dtype=np.float64)
    rx_marg = np.array(
        [s.r_x_marginal_m if s.r_x_marginal_m is not None else s.pred.r_x_m for s in samples],
        dtype=np.float64,
    )
    ry_marg = np.array(
        [s.r_y_marginal_m if s.r_y_marginal_m is not None else s.pred.r_y_m for s in samples],
        dtype=np.float64,
    )
    vxp = np.array([s.pred.vx_ms for s in samples], dtype=np.float64)
    vyp = np.array([s.pred.vy_ms for s in samples], dtype=np.float64)
    vxg = np.array([s.gt.vx_ms for s in samples], dtype=np.float64)
    vyg = np.array([s.gt.vy_ms for s in samples], dtype=np.float64)

    return evaluate_position_and_uncertainty(
        xp,
        yp,
        xg,
        yg,
        rx,
        ry,
        r_x_marginal_m=rx_marg,
        r_y_marginal_m=ry_marg,
        vx_pred_ms=vxp,
        vy_pred_ms=vyp,
        vx_gt_ms=vxg,
        vy_gt_ms=vyg,
        alpha=alpha,
        splits=splits,
    )


def build_track_map_from_matching(matching_result: FrameMatchingResult) -> dict[int, int]:
    """Extract ``{pred_track_id: gt_track_id}`` mapping from a Hungarian matching result."""
    return {pair.pred_track_id: pair.gt_track_id for pair in matching_result.matches}


def extract_gt_conflict_events(
    gt_frames: Sequence[tuple[str, int, float, Sequence[GroundTruthBEVObject]]],
    *,
    max_clearance_m: float = DEFAULT_GT_CONFLICT_CLEARANCE_M,
    ttc_critical_s: float = DEFAULT_GT_CONFLICT_TTC_S,
    spatial_gate_m: float = DEFAULT_SPATIAL_GATE_M,
    min_rel_speed_ms: float = MIN_REL_SPEED_MS,
    use_physical_clearance: bool = True,
) -> list[GTConflictEvent]:
    """Extract ground-truth conflict episodes from chronological GT BEV frames.

    A pair ``(a, b)`` forms a :class:`GTConflictEvent` if during its episode it
    converges toward a CPA clearance ``<= max_clearance_m`` (default 0.5 m) with
    ``TTC_gt < ttc_critical_s`` (default 1.5 s).
    """
    if not math.isfinite(max_clearance_m) or max_clearance_m < 0.0:
        raise SchemaValidationError(f"'max_clearance_m' must be >= 0.0, got {max_clearance_m}.")
    if not math.isfinite(ttc_critical_s) or ttc_critical_s <= 0.0:
        raise SchemaValidationError(f"'ttc_critical_s' must be > 0.0, got {ttc_critical_s}.")
    if not math.isfinite(spatial_gate_m) or spatial_gate_m <= 0.0:
        raise SchemaValidationError(f"'spatial_gate_m' must be > 0.0, got {spatial_gate_m}.")
    if not math.isfinite(min_rel_speed_ms) or min_rel_speed_ms < MIN_REL_SPEED_MS:
        raise SchemaValidationError(
            f"'min_rel_speed_ms' must be >= {MIN_REL_SPEED_MS}, got {min_rel_speed_ms}."
        )

    last_ts_by_seq: dict[str, float] = {}
    # key -> (min_clearance_m, min_ttc_gt_s, t_crit_gt_s)
    best_by_pair: dict[tuple[str, int, int], tuple[float, float, float]] = {}

    for seq_id, frame_id, timestamp_s, objects in gt_frames:
        if not isinstance(seq_id, str) or not seq_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if not _is_strict_int(frame_id) or frame_id < 0:
            raise SchemaValidationError(f"'frame_id' must be >= 0, got {frame_id!r}.")
        t_now = float(timestamp_s)
        if not math.isfinite(t_now):
            raise SchemaValidationError(f"'timestamp_s' must be finite, got {timestamp_s!r}.")

        prev_t = last_ts_by_seq.get(seq_id)
        if prev_t is not None and t_now <= prev_t:
            raise NonMonotonicTimestampError(
                f"Non-monotonic GT timestamp in '{seq_id}' at frame_id={frame_id}: "
                f"prev={prev_t}, curr={t_now}."
            )
        last_ts_by_seq[seq_id] = t_now

        for obj in objects:
            if obj.sequence_id != seq_id or obj.frame_id != frame_id:
                raise SchemaValidationError(
                    f"GT object key mismatch: expected ({seq_id!r}, {frame_id}), "
                    f"got ({obj.sequence_id!r}, {obj.frame_id})."
                )

        n_obj = len(objects)
        for i in range(n_obj):
            obj_a = objects[i]
            for j in range(i + 1, n_obj):
                obj_b = objects[j]
                if obj_a.gt_track_id == obj_b.gt_track_id:
                    continue

                dx = obj_a.x_m - obj_b.x_m
                dy = obj_a.y_m - obj_b.y_m
                if math.hypot(dx, dy) >= spatial_gate_m:
                    continue

                dvx = obj_a.vx_ms - obj_b.vx_ms
                dvy = obj_a.vy_ms - obj_b.vy_ms
                rel_speed_sq = (dvx * dvx) + (dvy * dvy)
                if math.sqrt(rel_speed_sq) < min_rel_speed_ms:
                    continue

                t_cpa = -((dx * dvx) + (dy * dvy)) / rel_speed_sq
                if t_cpa <= 0.0:
                    continue

                d_cpa = math.hypot(dx + t_cpa * dvx, dy + t_cpa * dvy)
                if use_physical_clearance:
                    r_phys_sum = get_physical_radius_m(obj_a.class_name) + get_physical_radius_m(
                        obj_b.class_name
                    )
                    clearance_cpa = max(0.0, d_cpa - r_phys_sum)
                    intersects_phys, ttc_phys, _ = compute_minkowski_ttc_interval(
                        dx, dy, dvx, dvy, r_phys_sum, r_phys_sum
                    )
                    ttc_gt = ttc_phys if intersects_phys else t_cpa
                else:
                    clearance_cpa = d_cpa
                    ttc_gt = t_cpa

                if clearance_cpa > max_clearance_m or ttc_gt >= ttc_critical_s:
                    continue

                t_crit_cand = t_now + ttc_gt
                low_id, high_id = sorted((obj_a.gt_track_id, obj_b.gt_track_id))
                pair_key = (seq_id, low_id, high_id)
                existing = best_by_pair.get(pair_key)
                if existing is None or ttc_gt < existing[1]:
                    best_by_pair[pair_key] = (clearance_cpa, ttc_gt, t_crit_cand)

    events = [
        GTConflictEvent(
            sequence_id=seq_id,
            gt_track_id_a=low_id,
            gt_track_id_b=high_id,
            t_crit_gt_s=best[2],
            d_cpa_gt_m=best[0],
            ttc_gt_s=best[1],
        )
        for (seq_id, low_id, high_id), best in sorted(best_by_pair.items())
    ]
    return events


def evaluate_safety_metrics(
    gt_events: Sequence[GTConflictEvent],
    frame_predictions: Sequence[FrameConflictPredictions],
    *,
    strict_before_t_crit: bool = True,
) -> SafetyMetricsResult:
    """Evaluate near-miss FNR, FAR (excluding HIGH_UNCERTAINTY), and Lead Time.

    - ``FNR``: fraction of ``GTConflictEvent`` episodes that never triggered
      ``status == "CRITICAL"`` before ``t_crit_gt_s``.
    - ``FAR``: fraction of ``CRITICAL`` alarms triggered on object pairs that
      never form a ``GTConflictEvent`` (``HIGH_UNCERTAINTY`` is NOT counted).
    - ``Lead Time``: mean ``t_crit_gt_s - t_first_critical_pred_s`` over True
      Positive near-miss detections.
    """
    gt_event_map: dict[tuple[str, int, int], GTConflictEvent] = {}
    for event in gt_events:
        if event.pair_key in gt_event_map:
            raise SchemaValidationError(
                f"Duplicate GTConflictEvent for pair_key={event.pair_key}."
            )
        gt_event_map[event.pair_key] = event

    first_critical_pred_by_gt_pair: dict[tuple[str, int, int], float] = {}
    critical_pairs: set[tuple[str, int, int]] = set()
    false_critical_pairs: set[tuple[str, int, int]] = set()
    num_critical_alarms = 0
    num_false_critical_alarms = 0

    for frame in frame_predictions:
        track_map = frame.pred_to_gt_track_map
        for conflict in frame.conflicts:
            if conflict.status != "CRITICAL":
                # Explicitly ignores HIGH_UNCERTAINTY, WARNING, and SAFE
                continue

            num_critical_alarms += 1
            if track_map is None:
                gt_a = conflict.track_id_a
                gt_b = conflict.track_id_b
                mapped_valid = gt_a >= 0 and gt_b >= 0 and gt_a != gt_b
            else:
                mapped_a = track_map.get(conflict.track_id_a)
                mapped_b = track_map.get(conflict.track_id_b)
                if mapped_a is None or mapped_b is None or mapped_a == mapped_b:
                    mapped_valid = False
                    gt_a, gt_b = -1, -1
                else:
                    gt_a, gt_b = mapped_a, mapped_b
                    mapped_valid = True

            if not mapped_valid:
                num_false_critical_alarms += 1
                raw_low, raw_high = sorted((conflict.track_id_a, conflict.track_id_b))
                unmapped_key = (frame.sequence_id, raw_low, raw_high)
                critical_pairs.add(unmapped_key)
                false_critical_pairs.add(unmapped_key)
                continue

            low_id, high_id = sorted((gt_a, gt_b))
            pair_key = (frame.sequence_id, low_id, high_id)
            critical_pairs.add(pair_key)

            if pair_key not in gt_event_map:
                num_false_critical_alarms += 1
                false_critical_pairs.add(pair_key)
            else:
                prev_first = first_critical_pred_by_gt_pair.get(pair_key)
                if prev_first is None or frame.timestamp_s < prev_first:
                    first_critical_pred_by_gt_pair[pair_key] = float(frame.timestamp_s)

    detected_count = 0
    missed_count = 0
    lead_times: list[float] = []

    for pair_key, gt_event in gt_event_map.items():
        t_first = first_critical_pred_by_gt_pair.get(pair_key)
        is_detected = (
            t_first is not None
            and (
                t_first < gt_event.t_crit_gt_s
                if strict_before_t_crit
                else t_first <= gt_event.t_crit_gt_s
            )
        )
        if is_detected and t_first is not None:
            detected_count += 1
            lead_times.append(gt_event.t_crit_gt_s - t_first)
        else:
            missed_count += 1

    num_gt_events = len(gt_event_map)
    fnr = (float(missed_count) / float(num_gt_events)) if num_gt_events > 0 else 0.0
    far = (
        float(num_false_critical_alarms) / float(num_critical_alarms)
        if num_critical_alarms > 0
        else 0.0
    )
    pair_level_far = (
        float(len(false_critical_pairs)) / float(len(critical_pairs))
        if critical_pairs
        else 0.0
    )
    mean_lead_time = float(np.mean(lead_times)) if lead_times else None

    return SafetyMetricsResult(
        num_gt_events=num_gt_events,
        num_detected_gt_events=detected_count,
        num_missed_gt_events=missed_count,
        fnr=fnr,
        num_critical_alarms=num_critical_alarms,
        num_false_critical_alarms=num_false_critical_alarms,
        far=far,
        num_critical_pairs=len(critical_pairs),
        num_false_critical_pairs=len(false_critical_pairs),
        pair_level_far=pair_level_far,
        mean_lead_time_s=mean_lead_time,
        lead_times_s=tuple(lead_times),
    )


def get_peak_rss_mb() -> float:
    """Return Peak Resident Set Size (MiB) via ``resource.getrusage``."""
    raw_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports ru_maxrss in bytes, while Linux reports KiB
    platform_name: str = sys.platform
    if platform_name == "darwin":
        return raw_rss / _BYTES_PER_MIB
    return raw_rss / _KIB_PER_MIB


def summarize_frame_latencies(
    latencies_ms: Sequence[float] | npt.ArrayLike,
    *,
    peak_rss_mb: float | None = None,
) -> PerformanceProfileResult:
    """Compute median, P95, mean, and max per-frame latency alongside Peak RSS MiB."""
    arr = _as_finite_1d(latencies_ms, "latencies_ms")
    if arr.shape[0] == 0:
        raise SchemaValidationError("Cannot summarize empty frame latency array.")
    if np.any(arr < 0.0):
        raise SchemaValidationError("Frame latencies must be non-negative.")

    rss_mb = get_peak_rss_mb() if peak_rss_mb is None else float(peak_rss_mb)
    if not math.isfinite(rss_mb) or rss_mb < 0.0:
        raise SchemaValidationError(f"'peak_rss_mb' must be finite and >= 0, got {rss_mb!r}.")

    return PerformanceProfileResult(
        num_frames=int(arr.shape[0]),
        median_latency_ms=float(np.median(arr)),
        p95_latency_ms=float(np.percentile(arr, 95.0)),
        mean_latency_ms=float(np.mean(arr)),
        max_latency_ms=float(np.max(arr)),
        peak_rss_mb=rss_mb,
    )


class FrameLatencyProfiler:
    """Low-overhead monotonic frame latency and Peak RSS profiler for M1 benchmarks."""

    def __init__(self) -> None:
        self._latencies_ms: list[float] = []
        self._active_start_ns: int | None = None

    @property
    def latencies_ms(self) -> tuple[float, ...]:
        """Recorded per-frame durations in milliseconds."""
        return tuple(self._latencies_ms)

    def reset(self) -> None:
        """Clear recorded latencies and any unclosed frame timer."""
        self._latencies_ms.clear()
        self._active_start_ns = None

    def record_latency_ms(self, latency_ms: float) -> None:
        """Manually record a pre-measured finite non-negative frame duration in ms."""
        if (
            not _is_real_number(latency_ms)
            or not math.isfinite(float(latency_ms))
            or float(latency_ms) < 0.0
        ):
            raise SchemaValidationError(
                f"'latency_ms' must be finite and >= 0, got {latency_ms!r}."
            )
        self._latencies_ms.append(float(latency_ms))

    def start_frame(self) -> None:
        """Start timing a frame via ``time.perf_counter_ns()``."""
        if self._active_start_ns is not None:
            raise RuntimeError(
                "FrameLatencyProfiler.start_frame() called twice without stop_frame()."
            )
        self._active_start_ns = time.perf_counter_ns()

    def stop_frame(self) -> float:
        """Stop timing the active frame, record its ms duration, and return it."""
        if self._active_start_ns is None:
            raise RuntimeError("FrameLatencyProfiler.stop_frame() called without start_frame().")
        elapsed_ms = float(time.perf_counter_ns() - self._active_start_ns) / 1e6
        self._active_start_ns = None
        self._latencies_ms.append(elapsed_ms)
        return elapsed_ms

    @contextmanager
    def measure_frame(self) -> Iterator[None]:
        """Context manager recording elapsed wall-clock latency for a single frame."""
        self.start_frame()
        try:
            yield
        finally:
            if self._active_start_ns is not None:
                self.stop_frame()

    def __enter__(self) -> FrameLatencyProfiler:
        self.start_frame()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._active_start_ns is not None:
            self.stop_frame()

    def summary(self) -> PerformanceProfileResult:
        """Return median/P95/mean/max latency and current Peak RSS MiB."""
        return summarize_frame_latencies(self._latencies_ms)


__all__ = [
    "DEFAULT_GT_CONFLICT_CLEARANCE_M",
    "DEFAULT_GT_CONFLICT_TTC_S",
    "DEPTH_ZONE_NAMES",
    "FAR_ZONE_MAX_M",
    "MID_ZONE_MAX_M",
    "NEAR_ZONE_MAX_M",
    "DepthZone",
    "FrameConflictPredictions",
    "FrameLatencyProfiler",
    "GTConflictEvent",
    "MatchedEvaluationSample",
    "PerformanceProfileResult",
    "PositionAndUncertaintyEvaluation",
    "SafetyMetricsResult",
    "StratifiedZoneMetrics",
    "StratumName",
    "assert_test_split_only",
    "build_track_map_from_matching",
    "classify_depth_zone",
    "compute_1d_axis_coverage_and_miw",
    "compute_2d_elliptical_coverage",
    "compute_position_mae_rmse",
    "compute_velocity_mae_rmse",
    "compute_winkler_score",
    "evaluate_matched_samples",
    "evaluate_position_and_uncertainty",
    "evaluate_safety_metrics",
    "extract_gt_conflict_events",
    "get_peak_rss_mb",
    "summarize_frame_latencies",
]
