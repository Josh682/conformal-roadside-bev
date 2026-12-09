"""Pairwise Closest Point of Approach (CPA) and Minkowski TTC near-miss engine.

Implements F5 (spatial and motion gating, parallel-velocity guard, diverging
trajectory guard, closed-form Minkowski ellipse intersection [TTC_min, TTC_max],
and strict 4-tier risk priority classification per docs/DESIGN_SYSTEM.md).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final, cast

from src.config import ExperimentsConfig
from src.contracts import (
    CLASS_PHYSICAL_RADIUS_M,
    MIN_REL_SPEED_MS,
    BEVObjectState,
    CanonicalClassName,
    ConflictPairResult,
    RiskStatus,
)
from src.exceptions import SchemaValidationError

DEFAULT_SPATIAL_GATE_M: Final[float] = 30.0
DEFAULT_MIN_OBJECT_SPEED_MS: Final[float] = 0.5
DEFAULT_MIN_REL_SPEED_MS: Final[float] = MIN_REL_SPEED_MS
DEFAULT_R_Y_HIGH_UNC_M: Final[float] = 4.0
DEFAULT_TTC_CRITICAL_S: Final[float] = 1.5
DEFAULT_TTC_WARNING_S: Final[float] = 3.0
DEFAULT_MAX_TTC_WIDTH_S: Final[float] = 4.0


def get_physical_radius_m(class_name: str) -> float:
    """Return the physical half-extent radius (meters) for a canonical traffic class."""
    if class_name not in CLASS_PHYSICAL_RADIUS_M:
        raise SchemaValidationError(
            f"Unknown class_name '{class_name}'; expected one of {sorted(CLASS_PHYSICAL_RADIUS_M)}."
        )
    return float(CLASS_PHYSICAL_RADIUS_M[cast(CanonicalClassName, class_name)])


def classify_conflict_risk(
    *,
    is_out_of_range: bool,
    max_r_y_m: float,
    t_cpa_s: float,
    intersects: bool,
    ttc_min_s: float,
    ttc_max_s: float,
    r_y_high_unc_m: float = DEFAULT_R_Y_HIGH_UNC_M,
    ttc_critical_s: float = DEFAULT_TTC_CRITICAL_S,
    ttc_warning_s: float = DEFAULT_TTC_WARNING_S,
    max_ttc_width_s: float = DEFAULT_MAX_TTC_WIDTH_S,
) -> RiskStatus:
    """Assign risk status using strict 1 -> 2 -> 3 -> 4 precedence.

    1. ``HIGH_UNCERTAINTY``: ``is_out_of_range``, ``max_r_y_m > r_y_high_unc_m``,
       or ``(ttc_max_s - ttc_min_s) > max_ttc_width_s`` when intersecting within
       the warning horizon (``ttc_min_s <= ttc_warning_s``).
    2. ``SAFE``: non-intersecting, diverging (``t_cpa_s <= 0``), or ``ttc_min_s > ttc_warning_s``.
    3. ``CRITICAL``: ``ttc_min_s < ttc_critical_s``.
    4. ``WARNING``: ``ttc_critical_s <= ttc_min_s <= ttc_warning_s``.
    """
    has_wide_ttc = (
        intersects
        and math.isfinite(ttc_min_s)
        and math.isfinite(ttc_max_s)
        and ttc_min_s <= ttc_warning_s
        and (ttc_max_s - ttc_min_s) > max_ttc_width_s
    )
    if is_out_of_range or max_r_y_m > r_y_high_unc_m or has_wide_ttc:
        return "HIGH_UNCERTAINTY"

    if not intersects or t_cpa_s <= 0.0 or ttc_min_s > ttc_warning_s:
        return "SAFE"

    if ttc_min_s < ttc_critical_s:
        return "CRITICAL"

    return "WARNING"


def compute_minkowski_ttc_interval(
    dx_m: float,
    dy_m: float,
    dvx_ms: float,
    dvy_ms: float,
    semi_axis_a_m: float,
    semi_axis_b_m: float,
) -> tuple[bool, float, float]:
    """Compute exact analytical ``[TTC_min, TTC_max]`` from Minkowski ellipse intersection.

    Solves ``((dx + t*dvx)/a)^2 + ((dy + t*dvy)/b)^2 = 1`` written as
    ``A*t^2 + 2*B*t + C = 0``. Returns ``(intersects, ttc_min_s, ttc_max_s)``;
    non-intersecting or past-only solutions return ``(False, inf, inf)``.
    """
    if (
        not math.isfinite(semi_axis_a_m)
        or not math.isfinite(semi_axis_b_m)
        or semi_axis_a_m <= 0.0
        or semi_axis_b_m <= 0.0
    ):
        raise SchemaValidationError(
            "Minkowski semi-axes (a, b) must be finite and > 0.0, "
            f"got ({semi_axis_a_m}, {semi_axis_b_m})."
        )

    inv_a2 = 1.0 / (semi_axis_a_m * semi_axis_a_m)
    inv_b2 = 1.0 / (semi_axis_b_m * semi_axis_b_m)

    a_coef = (dvx_ms * dvx_ms) * inv_a2 + (dvy_ms * dvy_ms) * inv_b2
    if a_coef <= 0.0:
        return (False, math.inf, math.inf)

    b_coef = (dx_m * dvx_ms) * inv_a2 + (dy_m * dvy_ms) * inv_b2
    c_coef = (dx_m * dx_m) * inv_a2 + (dy_m * dy_m) * inv_b2 - 1.0

    discriminant = (b_coef * b_coef) - (a_coef * c_coef)
    if discriminant < 0.0:
        return (False, math.inf, math.inf)

    sqrt_disc = math.sqrt(discriminant)
    t_1 = (-b_coef - sqrt_disc) / a_coef
    t_2 = (-b_coef + sqrt_disc) / a_coef

    if t_2 <= 0.0:
        return (False, math.inf, math.inf)

    ttc_min = max(0.0, t_1)
    ttc_max = max(0.0, t_2)
    return (True, ttc_min, ttc_max)


def _validate_risk_params(
    *,
    min_rel_speed_ms: float,
    r_y_high_unc_m: float,
    ttc_critical_s: float,
    ttc_warning_s: float,
    max_ttc_width_s: float,
) -> None:
    if not math.isfinite(min_rel_speed_ms) or min_rel_speed_ms < MIN_REL_SPEED_MS:
        raise SchemaValidationError(
            f"System Invariant #4 requires min_rel_speed_ms >= {MIN_REL_SPEED_MS} m/s, "
            f"got {min_rel_speed_ms}."
        )
    if not math.isfinite(r_y_high_unc_m) or r_y_high_unc_m <= 0.0:
        raise SchemaValidationError(f"'r_y_high_unc_m' must be > 0, got {r_y_high_unc_m}.")
    if (
        not math.isfinite(ttc_critical_s)
        or not math.isfinite(ttc_warning_s)
        or not (0.0 < ttc_critical_s < ttc_warning_s)
    ):
        raise SchemaValidationError(
            "Require 0 < ttc_critical_s < ttc_warning_s, "
            f"got ({ttc_critical_s}, {ttc_warning_s})."
        )
    if not math.isfinite(max_ttc_width_s) or max_ttc_width_s <= 0.0:
        raise SchemaValidationError(f"'max_ttc_width_s' must be > 0, got {max_ttc_width_s}.")


def evaluate_pair_conflict(
    obj_a: BEVObjectState,
    obj_b: BEVObjectState,
    *,
    min_rel_speed_ms: float = DEFAULT_MIN_REL_SPEED_MS,
    r_y_high_unc_m: float = DEFAULT_R_Y_HIGH_UNC_M,
    ttc_critical_s: float = DEFAULT_TTC_CRITICAL_S,
    ttc_warning_s: float = DEFAULT_TTC_WARNING_S,
    max_ttc_width_s: float = DEFAULT_MAX_TTC_WIDTH_S,
) -> ConflictPairResult:
    """Compute CPA, Minkowski TTC interval, and risk status for a pair of objects."""
    _validate_risk_params(
        min_rel_speed_ms=min_rel_speed_ms,
        r_y_high_unc_m=r_y_high_unc_m,
        ttc_critical_s=ttc_critical_s,
        ttc_warning_s=ttc_warning_s,
        max_ttc_width_s=max_ttc_width_s,
    )
    if obj_a.track_id == obj_b.track_id:
        raise SchemaValidationError(
            f"Conflict pair cannot compare a track with itself (id={obj_a.track_id})."
        )

    any_oor = obj_a.is_out_of_range or obj_b.is_out_of_range
    max_r_y = max(obj_a.r_y_m, obj_b.r_y_m)

    coords_finite = all(
        math.isfinite(val)
        for val in (
            obj_a.x_m,
            obj_a.y_m,
            obj_a.vx_ms,
            obj_a.vy_ms,
            obj_b.x_m,
            obj_b.y_m,
            obj_b.vx_ms,
            obj_b.vy_ms,
        )
    )
    if not coords_finite:
        return ConflictPairResult(
            track_id_a=obj_a.track_id,
            track_id_b=obj_b.track_id,
            distance_now_m=0.0,
            t_cpa_s=math.inf,
            d_cpa_m=math.inf,
            ttc_min_s=math.inf,
            ttc_max_s=math.inf,
            intersects=False,
            status="HIGH_UNCERTAINTY",
        )

    dx = obj_a.x_m - obj_b.x_m
    dy = obj_a.y_m - obj_b.y_m
    distance_now = math.hypot(dx, dy)

    dvx = obj_a.vx_ms - obj_b.vx_ms
    dvy = obj_a.vy_ms - obj_b.vy_ms
    rel_speed = math.hypot(dvx, dvy)

    # Parallel velocity guard (System Invariant #4)
    if rel_speed < min_rel_speed_ms:
        status = classify_conflict_risk(
            is_out_of_range=any_oor,
            max_r_y_m=max_r_y,
            t_cpa_s=math.inf,
            intersects=False,
            ttc_min_s=math.inf,
            ttc_max_s=math.inf,
            r_y_high_unc_m=r_y_high_unc_m,
            ttc_critical_s=ttc_critical_s,
            ttc_warning_s=ttc_warning_s,
            max_ttc_width_s=max_ttc_width_s,
        )
        return ConflictPairResult(
            track_id_a=obj_a.track_id,
            track_id_b=obj_b.track_id,
            distance_now_m=distance_now,
            t_cpa_s=math.inf,
            d_cpa_m=distance_now,
            ttc_min_s=math.inf,
            ttc_max_s=math.inf,
            intersects=False,
            status=status,
        )

    rel_speed_sq = (dvx * dvx) + (dvy * dvy)
    t_cpa = -((dx * dvx) + (dy * dvy)) / rel_speed_sq
    d_cpa = math.hypot(dx + t_cpa * dvx, dy + t_cpa * dvy)

    # Diverging guard (System Invariant #5): t_CPA <= 0 -> never trigger alarm
    if t_cpa <= 0.0:
        status = classify_conflict_risk(
            is_out_of_range=any_oor,
            max_r_y_m=max_r_y,
            t_cpa_s=t_cpa,
            intersects=False,
            ttc_min_s=math.inf,
            ttc_max_s=math.inf,
            r_y_high_unc_m=r_y_high_unc_m,
            ttc_critical_s=ttc_critical_s,
            ttc_warning_s=ttc_warning_s,
            max_ttc_width_s=max_ttc_width_s,
        )
        return ConflictPairResult(
            track_id_a=obj_a.track_id,
            track_id_b=obj_b.track_id,
            distance_now_m=distance_now,
            t_cpa_s=t_cpa,
            d_cpa_m=d_cpa,
            ttc_min_s=math.inf,
            ttc_max_s=math.inf,
            intersects=False,
            status=status,
        )

    r_phys_a = get_physical_radius_m(obj_a.class_name)
    r_phys_b = get_physical_radius_m(obj_b.class_name)
    semi_a = obj_a.r_x_m + obj_b.r_x_m + r_phys_a + r_phys_b
    semi_b = obj_a.r_y_m + obj_b.r_y_m + r_phys_a + r_phys_b

    intersects, ttc_min, ttc_max = compute_minkowski_ttc_interval(
        dx, dy, dvx, dvy, semi_a, semi_b
    )
    status = classify_conflict_risk(
        is_out_of_range=any_oor,
        max_r_y_m=max_r_y,
        t_cpa_s=t_cpa,
        intersects=intersects,
        ttc_min_s=ttc_min,
        ttc_max_s=ttc_max,
        r_y_high_unc_m=r_y_high_unc_m,
        ttc_critical_s=ttc_critical_s,
        ttc_warning_s=ttc_warning_s,
        max_ttc_width_s=max_ttc_width_s,
    )
    return ConflictPairResult(
        track_id_a=obj_a.track_id,
        track_id_b=obj_b.track_id,
        distance_now_m=distance_now,
        t_cpa_s=t_cpa,
        d_cpa_m=d_cpa,
        ttc_min_s=ttc_min,
        ttc_max_s=ttc_max,
        intersects=intersects,
        status=status,
    )


def evaluate_frame_conflicts(
    objects: Sequence[BEVObjectState],
    *,
    spatial_gate_m: float = DEFAULT_SPATIAL_GATE_M,
    min_object_speed_ms: float = DEFAULT_MIN_OBJECT_SPEED_MS,
    min_rel_speed_ms: float = DEFAULT_MIN_REL_SPEED_MS,
    r_y_high_unc_m: float = DEFAULT_R_Y_HIGH_UNC_M,
    ttc_critical_s: float = DEFAULT_TTC_CRITICAL_S,
    ttc_warning_s: float = DEFAULT_TTC_WARNING_S,
    max_ttc_width_s: float = DEFAULT_MAX_TTC_WIDTH_S,
) -> list[ConflictPairResult]:
    """Evaluate all eligible object pairs ``(i, j)`` in one ``(sequence_id, frame_id)``."""
    if not math.isfinite(spatial_gate_m) or spatial_gate_m <= 0.0:
        raise SchemaValidationError(f"'spatial_gate_m' must be > 0, got {spatial_gate_m}.")
    if not math.isfinite(min_object_speed_ms) or min_object_speed_ms < 0.0:
        raise SchemaValidationError(
            f"'min_object_speed_ms' must be >= 0, got {min_object_speed_ms}."
        )
    _validate_risk_params(
        min_rel_speed_ms=min_rel_speed_ms,
        r_y_high_unc_m=r_y_high_unc_m,
        ttc_critical_s=ttc_critical_s,
        ttc_warning_s=ttc_warning_s,
        max_ttc_width_s=max_ttc_width_s,
    )
    if len(objects) < 2:
        return []

    first_key = (objects[0].sequence_id, objects[0].frame_id)
    for obj in objects[1:]:
        if (obj.sequence_id, obj.frame_id) != first_key:
            raise SchemaValidationError(
                "evaluate_frame_conflicts requires all objects to share the same "
                f"(sequence_id, frame_id), got {first_key} and {(obj.sequence_id, obj.frame_id)}."
            )

    results: list[ConflictPairResult] = []
    n_obj = len(objects)
    for i in range(n_obj):
        obj_a = objects[i]
        if not (
            math.isfinite(obj_a.x_m)
            and math.isfinite(obj_a.y_m)
            and math.isfinite(obj_a.vx_ms)
            and math.isfinite(obj_a.vy_ms)
        ):
            continue
        speed_a = math.hypot(obj_a.vx_ms, obj_a.vy_ms)
        for j in range(i + 1, n_obj):
            obj_b = objects[j]
            if obj_a.track_id == obj_b.track_id:
                continue
            if not (
                math.isfinite(obj_b.x_m)
                and math.isfinite(obj_b.y_m)
                and math.isfinite(obj_b.vx_ms)
                and math.isfinite(obj_b.vy_ms)
            ):
                continue
            dist_now = math.hypot(obj_a.x_m - obj_b.x_m, obj_a.y_m - obj_b.y_m)
            if dist_now >= spatial_gate_m:
                continue
            speed_b = math.hypot(obj_b.vx_ms, obj_b.vy_ms)
            if max(speed_a, speed_b) < min_object_speed_ms:
                continue
            results.append(
                evaluate_pair_conflict(
                    obj_a,
                    obj_b,
                    min_rel_speed_ms=min_rel_speed_ms,
                    r_y_high_unc_m=r_y_high_unc_m,
                    ttc_critical_s=ttc_critical_s,
                    ttc_warning_s=ttc_warning_s,
                    max_ttc_width_s=max_ttc_width_s,
                )
            )
    return results


def evaluate_frame_conflicts_from_config(
    objects: Sequence[BEVObjectState],
    experiments_config: ExperimentsConfig,
    *,
    min_object_speed_ms: float = DEFAULT_MIN_OBJECT_SPEED_MS,
) -> list[ConflictPairResult]:
    """Run :func:`evaluate_frame_conflicts` with thresholds from :class:`ExperimentsConfig`."""
    return evaluate_frame_conflicts(
        objects,
        spatial_gate_m=experiments_config.kinematics.spatial_gate_m,
        min_object_speed_ms=min_object_speed_ms,
        min_rel_speed_ms=experiments_config.kinematics.min_rel_speed_ms,
        r_y_high_unc_m=experiments_config.uncertainty.r_y_high_unc_m,
        ttc_critical_s=experiments_config.risk_thresholds.ttc_critical_s,
        ttc_warning_s=experiments_config.risk_thresholds.ttc_warning_s,
        max_ttc_width_s=experiments_config.risk_thresholds.max_ttc_width_s,
    )


__all__ = [
    "DEFAULT_MAX_TTC_WIDTH_S",
    "DEFAULT_MIN_OBJECT_SPEED_MS",
    "DEFAULT_MIN_REL_SPEED_MS",
    "DEFAULT_R_Y_HIGH_UNC_M",
    "DEFAULT_SPATIAL_GATE_M",
    "DEFAULT_TTC_CRITICAL_S",
    "DEFAULT_TTC_WARNING_S",
    "classify_conflict_risk",
    "compute_minkowski_ttc_interval",
    "evaluate_frame_conflicts",
    "evaluate_frame_conflicts_from_config",
    "evaluate_pair_conflict",
    "get_physical_radius_m",
]
