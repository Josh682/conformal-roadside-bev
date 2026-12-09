"""Planar homography calibration, bottom-center BEV projection, and range gating.

Implements F1 (homography RANSAC calibration with non-collinearity and 3-tier
reprojection acceptance) and F2.1 (bottom-center ground-plane contact projection
without full-frame cv2.warpPerspective, plus horizon and truncation guards).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import cv2
import numpy as np
import numpy.typing as npt

from src.config import CameraConfig
from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    HOMOGENEOUS_W_EPS,
    Detection2D,
)
from src.exceptions import HomographyCalibrationError, SchemaValidationError
from src.infra import atomic_write_npy

MIN_CALIBRATION_POINTS: Final[int] = 6
MIN_INLIER_COUNT: Final[int] = 4
MIN_NON_COLLINEAR_SINGULAR_VALUE_M: Final[float] = 0.5
DEFAULT_RANSAC_REPROJ_THRESH_M: Final[float] = 0.15
OPTIMAL_REPROJ_ERR_M: Final[float] = 0.15
MAX_REPROJ_ERR_M: Final[float] = 0.25
MAX_HOMOGRAPHY_COND: Final[float] = 1e8
BEV_Y_MIN_M: Final[float] = 0.0
TRUNCATION_BOTTOM_MARGIN_PX: Final[float] = 5.0
HEAVY_OCCLUSION_IOU_THRESH: Final[float] = 0.65

CalibrationTier = Literal["PASS", "WARN", "REJECT"]


def _as_finite_points_2d(points: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Validate and coerce an array-like object into a finite (N, 2) float64 array."""
    try:
        arr = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise HomographyCalibrationError(f"'{name}' cannot be converted to float64 array.") from exc
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise HomographyCalibrationError(
            f"'{name}' must have shape (N, 2) in (u, v) or (X, Y) order, got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise HomographyCalibrationError(f"'{name}' must contain only finite coordinates.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _freeze_array(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return a contiguous read-only view/copy of a NumPy array."""
    out = np.ascontiguousarray(arr)
    out.flags.writeable = False
    return out


@dataclass(frozen=True, slots=True)
class HomographyCalibrationResult:
    """Validated result of RANSAC planar homography calibration."""

    homography_matrix: npt.NDArray[np.float64]
    inlier_mask: npt.NDArray[np.bool_]
    num_points: int
    num_inliers: int
    mean_reproj_error_m: float
    all_points_mean_reproj_error_m: float
    per_point_reproj_errors_m: npt.NDArray[np.float64]
    condition_number: float
    min_singular_value_m: float
    tier: CalibrationTier
    warning_message: str | None = None


@dataclass(frozen=True, slots=True)
class ProjectedBEVPoint:
    """Single bottom-center pixel point projected to metric BEV coordinates."""

    u_px: float
    v_px: float
    x_m: float
    y_m: float
    w_homog: float
    is_out_of_range: bool
    in_roi: bool | None = None


@dataclass(frozen=True, slots=True)
class ProjectedDetection:
    """2D detection paired with its ground-plane BEV projection and quality flags."""

    detection: Detection2D
    u_px: float
    v_px: float
    x_m: float
    y_m: float
    w_homog: float
    is_truncated: bool
    is_out_of_range: bool
    in_roi: bool | None = None

    @property
    def sequence_id(self) -> str:
        """Sequence identifier of the underlying detection."""
        return self.detection.sequence_id

    @property
    def frame_id(self) -> int:
        """Frame index of the underlying detection."""
        return self.detection.frame_id

    @property
    def track_id(self) -> int:
        """Track identifier of the underlying detection."""
        return self.detection.track_id

    @property
    def class_name(self) -> str:
        """Canonical traffic class name of the underlying detection."""
        return self.detection.class_name


def validate_homography_matrix(homography_matrix: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Validate that a homography matrix is a finite (3, 3) float64 array."""
    try:
        mat = np.asarray(homography_matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise HomographyCalibrationError(
            "Homography matrix cannot be converted to float64."
        ) from exc
    if mat.shape != (3, 3):
        raise HomographyCalibrationError(
            f"Homography matrix must have shape (3, 3), got {mat.shape}."
        )
    if not np.all(np.isfinite(mat)):
        raise HomographyCalibrationError("Homography matrix must contain only finite entries.")
    return np.ascontiguousarray(mat, dtype=np.float64)


def check_non_collinearity(
    pts_bev: npt.ArrayLike,
    *,
    min_singular_value_m: float = MIN_NON_COLLINEAR_SINGULAR_VALUE_M,
) -> float:
    """Verify reference BEV points are non-collinear via centered SVD.

    Raises :class:`HomographyCalibrationError` when the smaller singular value
    ``sigma_2 < min_singular_value_m``.
    """
    if (
        isinstance(min_singular_value_m, bool)
        or not isinstance(min_singular_value_m, (int, float))
        or not math.isfinite(float(min_singular_value_m))
        or float(min_singular_value_m) <= 0.0
    ):
        raise HomographyCalibrationError(
            f"'min_singular_value_m' must be finite and > 0, got {min_singular_value_m!r}."
        )
    pts_arr = _as_finite_points_2d(pts_bev, "pts_bev")
    if pts_arr.shape[0] < 3:
        raise HomographyCalibrationError(
            f"At least 3 BEV points are required to check non-collinearity, got {pts_arr.shape[0]}."
        )
    centered = pts_arr - pts_arr.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    sigma_2 = float(singular_values[1]) if singular_values.shape[0] >= 2 else 0.0
    if sigma_2 < float(min_singular_value_m):
        raise HomographyCalibrationError(
            "Reference points are nearly collinear "
            f"(sigma_2={sigma_2:.4f} m < {float(min_singular_value_m):.4f} m)."
        )
    return sigma_2


def evaluate_homography_reprojection(
    homography_matrix: npt.ArrayLike,
    pts_px: npt.ArrayLike,
    pts_bev: npt.ArrayLike,
    *,
    inlier_mask: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray[np.float64], float, float]:
    """Compute per-point Euclidean BEV reprojection errors and inlier/all means.

    Uses OpenCV ``(u, v)`` pixel order and guards against ``w <= 1e-6``.
    """
    mat = validate_homography_matrix(homography_matrix)
    px_arr = _as_finite_points_2d(pts_px, "pts_px")
    bev_arr = _as_finite_points_2d(pts_bev, "pts_bev")
    if px_arr.shape[0] != bev_arr.shape[0] or px_arr.shape[0] == 0:
        raise HomographyCalibrationError(
            f"Point arrays must have equal non-zero length, got {px_arr.shape[0]} and "
            f"{bev_arr.shape[0]}."
        )

    num_pts = px_arr.shape[0]
    ones = np.ones((num_pts, 1), dtype=np.float64)
    homog_in = np.hstack((px_arr, ones))
    proj = homog_in @ mat.T
    w = proj[:, 2]

    per_point_errors = np.full(num_pts, math.inf, dtype=np.float64)
    valid_w = np.isfinite(w) & (w > HOMOGENEOUS_W_EPS)
    if np.any(valid_w):
        x_hat = proj[valid_w, 0] / w[valid_w]
        y_hat = proj[valid_w, 1] / w[valid_w]
        dx = x_hat - bev_arr[valid_w, 0]
        dy = y_hat - bev_arr[valid_w, 1]
        per_point_errors[valid_w] = np.hypot(dx, dy)

    if inlier_mask is None:
        mask_bool = np.ones(num_pts, dtype=bool)
    else:
        mask_arr = np.asarray(inlier_mask, dtype=bool).ravel()
        if mask_arr.shape != (num_pts,):
            raise HomographyCalibrationError(
                f"'inlier_mask' must have length {num_pts}, got {mask_arr.shape}."
            )
        mask_bool = mask_arr

    mean_inlier_err = (
        float(np.mean(per_point_errors[mask_bool])) if np.any(mask_bool) else math.inf
    )
    mean_all_err = float(np.mean(per_point_errors))
    return per_point_errors, mean_inlier_err, mean_all_err


def classify_homography_quality(
    mean_reproj_error_m: float,
    num_inliers: int,
    condition_number: float,
    *,
    optimal_reproj_err_m: float = OPTIMAL_REPROJ_ERR_M,
    max_reproj_err_m: float = MAX_REPROJ_ERR_M,
    min_inliers: int = MIN_INLIER_COUNT,
    max_cond: float = MAX_HOMOGRAPHY_COND,
) -> CalibrationTier:
    """Classify homography calibration quality into PASS, WARN, or REJECT."""
    if (
        num_inliers < min_inliers
        or not math.isfinite(condition_number)
        or condition_number > max_cond
        or not math.isfinite(mean_reproj_error_m)
        or mean_reproj_error_m > max_reproj_err_m
    ):
        return "REJECT"
    if mean_reproj_error_m < optimal_reproj_err_m:
        return "PASS"
    return "WARN"


def calibrate_homography(
    pts_px: npt.ArrayLike,
    pts_bev: npt.ArrayLike,
    *,
    ransac_reproj_thresh_m: float = DEFAULT_RANSAC_REPROJ_THRESH_M,
    optimal_reproj_err_m: float = OPTIMAL_REPROJ_ERR_M,
    max_reproj_err_m: float = MAX_REPROJ_ERR_M,
    min_inliers: int = MIN_INLIER_COUNT,
    max_cond: float = MAX_HOMOGRAPHY_COND,
    min_singular_value_m: float = MIN_NON_COLLINEAR_SINGULAR_VALUE_M,
    allow_suboptimal: bool = False,
    method: int = cv2.RANSAC,
) -> HomographyCalibrationResult:
    """Estimate and validate a metric ground-plane homography using RANSAC.

    Expects pixel coordinates in OpenCV ``(u, v) = (col, row)`` order and metric
    road-plane coordinates in ``(X, Y)`` meters. Enforces non-collinearity,
    ``H[2, 2] == 1.0`` normalization, and the 3-tier reprojection error policy.
    """
    if (
        not math.isfinite(ransac_reproj_thresh_m)
        or ransac_reproj_thresh_m <= 0.0
        or not math.isfinite(optimal_reproj_err_m)
        or not math.isfinite(max_reproj_err_m)
        or not (0.0 < optimal_reproj_err_m <= max_reproj_err_m)
        or min_inliers < MIN_INLIER_COUNT
        or not math.isfinite(max_cond)
        or max_cond <= 0.0
    ):
        raise HomographyCalibrationError("Invalid homography calibration threshold parameters.")

    px_arr = _as_finite_points_2d(pts_px, "pts_px")
    bev_arr = _as_finite_points_2d(pts_bev, "pts_bev")
    if px_arr.shape[0] != bev_arr.shape[0]:
        raise HomographyCalibrationError(
            f"Mismatched point counts: pts_px={px_arr.shape[0]}, pts_bev={bev_arr.shape[0]}."
        )
    num_points = int(px_arr.shape[0])
    if num_points < MIN_CALIBRATION_POINTS:
        raise HomographyCalibrationError(
            f"At least {MIN_CALIBRATION_POINTS} point correspondences are required, "
            f"got {num_points}."
        )

    sigma_2 = check_non_collinearity(bev_arr, min_singular_value_m=min_singular_value_m)

    cv2_result: tuple[Any, Any] = cv2.findHomography(
        px_arr,
        bev_arr,
        method=method,
        ransacReprojThreshold=float(ransac_reproj_thresh_m),
    )
    h_raw, mask_raw = cv2_result
    if h_raw is None or mask_raw is None:
        raise HomographyCalibrationError("cv2.findHomography failed to find a planar solution.")

    h_mat = np.asarray(h_raw, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise HomographyCalibrationError(
            "Estimated homography contains invalid or non-finite values."
        )
    h22 = float(h_mat[2, 2])
    if abs(h22) <= 1e-12:
        raise HomographyCalibrationError(
            f"Estimated homography is singular at H[2, 2]={h22:.3e}; cannot normalize."
        )
    h_norm = np.ascontiguousarray(h_mat / h22, dtype=np.float64)

    inlier_mask = np.asarray(mask_raw, dtype=np.uint8).ravel().astype(bool)
    if inlier_mask.shape != (num_points,):
        raise HomographyCalibrationError(
            f"Unexpected RANSAC mask shape {inlier_mask.shape} for {num_points} points."
        )
    num_inliers = int(np.count_nonzero(inlier_mask))

    # Ensure projective sign orientation yields positive homogeneous depth w > 0
    # on the calibrated road plane (so w <= 1e-6 corresponds to horizon/sky).
    if num_inliers > 0:
        inlier_px = px_arr[inlier_mask]
        inlier_homog = np.hstack((inlier_px, np.ones((num_inliers, 1), dtype=np.float64)))
        w_inliers = (inlier_homog @ h_norm.T)[:, 2]
        if float(np.median(w_inliers)) < 0.0:
            h_norm = np.ascontiguousarray(-h_norm, dtype=np.float64)

    cond = float(np.linalg.cond(h_norm))

    per_point_errors, mean_inlier_err, mean_all_err = evaluate_homography_reprojection(
        h_norm, px_arr, bev_arr, inlier_mask=inlier_mask
    )

    tier = classify_homography_quality(
        mean_inlier_err,
        num_inliers,
        cond,
        optimal_reproj_err_m=optimal_reproj_err_m,
        max_reproj_err_m=max_reproj_err_m,
        min_inliers=min_inliers,
        max_cond=max_cond,
    )

    if tier == "REJECT":
        raise HomographyCalibrationError(
            "Homography calibration rejected (REJECT tier): "
            f"e_reproj={mean_inlier_err:.4f} m (max={max_reproj_err_m:.4f} m), "
            f"inliers={num_inliers}/{num_points} (min={min_inliers}), "
            f"cond={cond:.3e} (max={max_cond:.3e}). "
            "Check for extreme lens distortion or non-planar road slope."
        )

    warning_msg: str | None = None
    if tier == "WARN":
        warning_msg = (
            f"Suboptimal homography reprojection error e_reproj={mean_inlier_err:.4f} m "
            f"in [{optimal_reproj_err_m:.2f}, {max_reproj_err_m:.2f}] m. "
            "Consider applying cv2.undistort or narrowing the flat-road ROI polygon."
        )
        if not allow_suboptimal:
            raise HomographyCalibrationError(
                f"{warning_msg} Pass allow_suboptimal=True (--allow-suboptimal) to accept."
            )
        warnings.warn(warning_msg, UserWarning, stacklevel=2)

    return HomographyCalibrationResult(
        homography_matrix=_freeze_array(h_norm),
        inlier_mask=_freeze_array(inlier_mask),
        num_points=num_points,
        num_inliers=num_inliers,
        mean_reproj_error_m=mean_inlier_err,
        all_points_mean_reproj_error_m=mean_all_err,
        per_point_reproj_errors_m=_freeze_array(per_point_errors),
        condition_number=cond,
        min_singular_value_m=sigma_2,
        tier=tier,
        warning_message=warning_msg,
    )


def calibrate_homography_from_config(
    camera_config: CameraConfig,
    *,
    allow_suboptimal: bool = False,
) -> HomographyCalibrationResult:
    """Calibrate planar homography directly from a validated :class:`CameraConfig`."""
    pts_px = np.asarray([gcp.px for gcp in camera_config.ground_control_points], dtype=np.float64)
    pts_bev = np.asarray(
        [gcp.bev_m for gcp in camera_config.ground_control_points], dtype=np.float64
    )
    return calibrate_homography(
        pts_px,
        pts_bev,
        ransac_reproj_thresh_m=camera_config.ransac_thresh_m,
        optimal_reproj_err_m=OPTIMAL_REPROJ_ERR_M,
        max_reproj_err_m=camera_config.max_reproj_err_m,
        allow_suboptimal=allow_suboptimal,
    )


def save_homography(
    result: HomographyCalibrationResult,
    output_path: Path | str,
    *,
    allow_suboptimal: bool = False,
    check_disk: bool = False,
) -> Path:
    """Atomically save a validated homography matrix to ``.npy``.

    Refuses to write ``REJECT`` results or ``WARN`` results unless
    ``allow_suboptimal=True``.
    """
    if result.tier == "REJECT":
        raise HomographyCalibrationError(
            "Refusing to write homography_H.npy for a REJECT calibration result."
        )
    if result.tier == "WARN" and not allow_suboptimal:
        raise HomographyCalibrationError(
            "Refusing to write suboptimal (WARN) homography_H.npy without allow_suboptimal=True."
        )
    mat = validate_homography_matrix(result.homography_matrix)
    return atomic_write_npy(output_path, mat, check_disk=check_disk)


def load_homography(
    path: Path | str,
    *,
    max_cond: float = MAX_HOMOGRAPHY_COND,
) -> npt.NDArray[np.float64]:
    """Load and validate a calibrated 3x3 homography matrix from ``.npy``."""
    file_path = Path(path)
    if not file_path.is_file():
        raise HomographyCalibrationError(f"Homography artifact not found at '{file_path}'.")
    try:
        loaded = np.load(file_path, allow_pickle=False)
    except Exception as exc:
        raise HomographyCalibrationError(
            f"Failed to load homography matrix from '{file_path}': {exc}"
        ) from exc
    mat = validate_homography_matrix(loaded)
    if abs(float(mat[2, 2])) <= 1e-12:
        raise HomographyCalibrationError("Loaded homography matrix has near-zero H[2, 2].")
    cond = float(np.linalg.cond(mat))
    if not math.isfinite(cond) or cond > max_cond:
        raise HomographyCalibrationError(
            f"Loaded homography condition number {cond:.3e} exceeds {max_cond:.3e}."
        )
    return mat


def is_point_in_roi(
    u_px: float,
    v_px: float,
    roi_polygon_px: Sequence[tuple[float, float]],
) -> bool:
    """Return True if pixel point ``(u_px, v_px)`` lies inside or on ``roi_polygon_px``."""
    if len(roi_polygon_px) < 3:
        raise SchemaValidationError(
            f"ROI polygon requires at least 3 vertices, got {len(roi_polygon_px)}."
        )
    if not (math.isfinite(u_px) and math.isfinite(v_px)):
        return False
    contour = np.asarray(roi_polygon_px, dtype=np.float32).reshape((-1, 1, 2))
    dist = float(cv2.pointPolygonTest(contour, (float(u_px), float(v_px)), False))
    return dist >= 0.0


def project_point_to_bev(
    u_px: float,
    v_px: float,
    homography_matrix: npt.ArrayLike,
    *,
    y_min_m: float = BEV_Y_MIN_M,
    y_max_m: float = BEV_Y_MAX_M,
    x_abs_max_m: float = BEV_X_ABS_MAX_M,
    roi_polygon_px: Sequence[tuple[float, float]] | None = None,
) -> ProjectedBEVPoint:
    """Project a single ground-plane pixel point ``(u_px, v_px)`` to metric BEV meters.

    Never performs full-frame warping. Enforces the horizon guard (``w <= 1e-6`` ->
    ``(NaN, NaN)`` and ``is_out_of_range=True``) and BEV calibration bounds.
    """
    if not (math.isfinite(u_px) and math.isfinite(v_px)):
        raise SchemaValidationError(
            f"Pixel coordinates (u_px, v_px) must be finite, got ({u_px}, {v_px})."
        )
    mat = validate_homography_matrix(homography_matrix)
    u = float(u_px)
    v = float(v_px)

    x_prime = float(mat[0, 0] * u + mat[0, 1] * v + mat[0, 2])
    y_prime = float(mat[1, 0] * u + mat[1, 1] * v + mat[1, 2])
    w_homog = float(mat[2, 0] * u + mat[2, 1] * v + mat[2, 2])

    in_roi = is_point_in_roi(u, v, roi_polygon_px) if roi_polygon_px is not None else None

    if not math.isfinite(w_homog) or w_homog <= HOMOGENEOUS_W_EPS:
        return ProjectedBEVPoint(
            u_px=u,
            v_px=v,
            x_m=math.nan,
            y_m=math.nan,
            w_homog=w_homog,
            is_out_of_range=True,
            in_roi=in_roi,
        )

    x_m = x_prime / w_homog
    y_m = y_prime / w_homog
    out_of_range = (
        not math.isfinite(x_m)
        or not math.isfinite(y_m)
        or y_m < y_min_m
        or y_m > y_max_m
        or abs(x_m) > x_abs_max_m
    )
    return ProjectedBEVPoint(
        u_px=u,
        v_px=v,
        x_m=x_m,
        y_m=y_m,
        w_homog=w_homog,
        is_out_of_range=out_of_range,
        in_roi=in_roi,
    )


def project_points_to_bev(
    pts_uv: npt.ArrayLike,
    homography_matrix: npt.ArrayLike,
    *,
    y_min_m: float = BEV_Y_MIN_M,
    y_max_m: float = BEV_Y_MAX_M,
    x_abs_max_m: float = BEV_X_ABS_MAX_M,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Vectorized ground-plane projection of ``(N, 2)`` ``(u, v)`` pixel points."""
    mat = validate_homography_matrix(homography_matrix)
    try:
        uv_arr = np.asarray(pts_uv, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError("'pts_uv' cannot be converted to float64 array.") from exc
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2:
        raise SchemaValidationError(f"'pts_uv' must have shape (N, 2), got {uv_arr.shape}.")
    if uv_arr.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=bool)
    if not np.all(np.isfinite(uv_arr)):
        raise SchemaValidationError("'pts_uv' must contain only finite pixel coordinates.")

    num_pts = uv_arr.shape[0]
    homog_in = np.hstack((uv_arr, np.ones((num_pts, 1), dtype=np.float64)))
    proj = homog_in @ mat.T
    w = proj[:, 2]

    xy_m = np.full((num_pts, 2), math.nan, dtype=np.float64)
    is_out_of_range = np.ones(num_pts, dtype=bool)

    valid_w = np.isfinite(w) & (w > HOMOGENEOUS_W_EPS)
    if np.any(valid_w):
        x_vals = proj[valid_w, 0] / w[valid_w]
        y_vals = proj[valid_w, 1] / w[valid_w]
        xy_m[valid_w, 0] = x_vals
        xy_m[valid_w, 1] = y_vals

        finite_xy = np.isfinite(x_vals) & np.isfinite(y_vals)
        in_bounds = (
            finite_xy
            & (y_vals >= y_min_m)
            & (y_vals <= y_max_m)
            & (np.abs(x_vals) <= x_abs_max_m)
        )
        valid_indices = np.flatnonzero(valid_w)
        is_out_of_range[valid_indices[in_bounds]] = False

    return xy_m, is_out_of_range


def compute_bbox_iou_2d(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute 2D Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def compute_truncation_flags(
    detections: Sequence[Detection2D],
    image_height: int,
    *,
    bottom_margin_px: float = TRUNCATION_BOTTOM_MARGIN_PX,
    occlusion_iou_thresh: float = HEAVY_OCCLUSION_IOU_THRESH,
) -> tuple[bool, ...]:
    """Compute truncation/heavy-occlusion flags for detections in a single frame.

    Sets ``is_truncated=True`` when the incoming detection is already flagged,
    when ``y2 >= image_height - bottom_margin_px``, or when 2D IoU with another
    detection in the same ``(sequence_id, frame_id)`` exceeds ``occlusion_iou_thresh``.
    """
    if isinstance(image_height, bool) or not isinstance(image_height, int) or image_height <= 0:
        raise SchemaValidationError(f"'image_height' must be an int > 0, got {image_height!r}.")
    if not math.isfinite(bottom_margin_px) or bottom_margin_px < 0.0:
        raise SchemaValidationError(
            f"'bottom_margin_px' must be finite and >= 0, got {bottom_margin_px!r}."
        )
    if not math.isfinite(occlusion_iou_thresh) or not (0.0 < occlusion_iou_thresh <= 1.0):
        raise SchemaValidationError(
            f"'occlusion_iou_thresh' must be in (0, 1], got {occlusion_iou_thresh!r}."
        )
    if not detections:
        return ()

    first_key = (detections[0].sequence_id, detections[0].frame_id)
    for det in detections[1:]:
        if (det.sequence_id, det.frame_id) != first_key:
            raise SchemaValidationError(
                "compute_truncation_flags requires all detections to share the same "
                f"(sequence_id, frame_id), got {first_key} and {(det.sequence_id, det.frame_id)}."
            )

    bottom_thresh = float(image_height) - float(bottom_margin_px)
    n_det = len(detections)
    flags = [det.is_truncated or (det.y2 >= bottom_thresh) for det in detections]
    boxes = [(det.x1, det.y1, det.x2, det.y2) for det in detections]

    for i in range(n_det):
        for j in range(i + 1, n_det):
            if compute_bbox_iou_2d(boxes[i], boxes[j]) > occlusion_iou_thresh:
                flags[i] = True
                flags[j] = True

    return tuple(flags)


def project_detections_to_bev(
    detections: Sequence[Detection2D],
    homography_matrix: npt.ArrayLike,
    image_height: int,
    *,
    y_min_m: float = BEV_Y_MIN_M,
    y_max_m: float = BEV_Y_MAX_M,
    x_abs_max_m: float = BEV_X_ABS_MAX_M,
    bottom_margin_px: float = TRUNCATION_BOTTOM_MARGIN_PX,
    occlusion_iou_thresh: float = HEAVY_OCCLUSION_IOU_THRESH,
    roi_polygon_px: Sequence[tuple[float, float]] | None = None,
) -> list[ProjectedDetection]:
    """Project all detections in a frame to BEV using bottom-center ground contact."""
    mat = validate_homography_matrix(homography_matrix)
    trunc_flags = compute_truncation_flags(
        detections,
        image_height=image_height,
        bottom_margin_px=bottom_margin_px,
        occlusion_iou_thresh=occlusion_iou_thresh,
    )
    results: list[ProjectedDetection] = []
    for det, is_trunc in zip(detections, trunc_flags, strict=True):
        u_px, v_px = det.bottom_center_uv
        pt = project_point_to_bev(
            u_px,
            v_px,
            mat,
            y_min_m=y_min_m,
            y_max_m=y_max_m,
            x_abs_max_m=x_abs_max_m,
            roi_polygon_px=roi_polygon_px,
        )
        results.append(
            ProjectedDetection(
                detection=det,
                u_px=pt.u_px,
                v_px=pt.v_px,
                x_m=pt.x_m,
                y_m=pt.y_m,
                w_homog=pt.w_homog,
                is_truncated=is_trunc,
                is_out_of_range=pt.is_out_of_range,
                in_roi=pt.in_roi,
            )
        )
    return results


__all__ = [
    "BEV_Y_MIN_M",
    "DEFAULT_RANSAC_REPROJ_THRESH_M",
    "HEAVY_OCCLUSION_IOU_THRESH",
    "MAX_HOMOGRAPHY_COND",
    "MAX_REPROJ_ERR_M",
    "MIN_CALIBRATION_POINTS",
    "MIN_INLIER_COUNT",
    "MIN_NON_COLLINEAR_SINGULAR_VALUE_M",
    "OPTIMAL_REPROJ_ERR_M",
    "TRUNCATION_BOTTOM_MARGIN_PX",
    "CalibrationTier",
    "HomographyCalibrationResult",
    "ProjectedBEVPoint",
    "ProjectedDetection",
    "calibrate_homography",
    "calibrate_homography_from_config",
    "check_non_collinearity",
    "classify_homography_quality",
    "compute_bbox_iou_2d",
    "compute_truncation_flags",
    "evaluate_homography_reprojection",
    "is_point_in_roi",
    "load_homography",
    "project_detections_to_bev",
    "project_point_to_bev",
    "project_points_to_bev",
    "save_homography",
    "validate_homography_matrix",
]
