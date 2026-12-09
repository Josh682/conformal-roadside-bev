"""Split Conformal Prediction and Distance-Adaptive CP uncertainty engine.

Implements F4.1-F4.3 using pure NumPy (< 1 ms/frame):
- Leakage-locked fitting of degree-2 local scale models on ``dev`` residuals
  with numerical stability floor (>= 0.05 m) and asymmetric truncation inflation.
- Finite-sample quantile correction (ceil((n + 1) * (1 - alpha)) / n,
  method="higher") on frozen ``cal`` nonconformity scores.
- Joint 2D anisotropic elliptical calibration (q_hat_ellipse) reconciled with 1D
  axis-marginal intervals (q_hat_x, q_hat_y).
- Atomic persistence and SHA-256 verification of ``cp_params.json`` and
  ``cal_scores.npz`` coupled to ``homography_H.npy`` (System Invariant #6).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from src.contracts import (
    BEV_Y_MAX_M,
    MIN_CAL_SAMPLES,
    MIN_SIGMA_FLOOR_M,
    BEVObjectState,
    CPCalibrationParams,
    DetectorModelName,
    validate_split_label,
)
from src.exceptions import (
    DataLeakageError,
    InsufficientCalibrationSamplesError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.infra import (
    atomic_temp_path,
    atomic_write_json,
    compute_file_sha256,
    verify_artifact_sha256,
)

DEFAULT_ALPHA: Final[float] = 0.10
DEFAULT_POLY_RIDGE_LAMBDA: Final[float] = 1e-3
DEFAULT_TRUNCATION_INFLATION: Final[float] = 1.50
DEFAULT_ACI_GAMMA: Final[float] = 0.01
DEFAULT_Y_SCALE_NORM_M: Final[float] = BEV_Y_MAX_M
MIN_DEV_SAMPLES: Final[int] = 3
_HUBER_MAX_ITERS: Final[int] = 30
_HUBER_TOL: Final[float] = 1e-9
_HUBER_K: Final[float] = 1.345

PolyLossType = Literal["ridge", "huber"]


def _as_finite_1d_float_array(values: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """Validate and coerce an array-like input into a 1D finite float64 array."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"'{name}' cannot be converted to float64 array.") from exc
    if arr.ndim != 1:
        raise SchemaValidationError(f"'{name}' must be a 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise SchemaValidationError(f"'{name}' must contain only finite numbers.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_1d_bool_array(values: npt.ArrayLike, name: str, expected_len: int) -> npt.NDArray[np.bool_]:
    """Validate and coerce a 1D boolean mask array of length ``expected_len``."""
    try:
        arr = np.asarray(values, dtype=bool)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"'{name}' cannot be converted to boolean array.") from exc
    if arr.ndim != 1 or arr.shape[0] != expected_len:
        raise SchemaValidationError(
            f"'{name}' must have shape ({expected_len},), got {arr.shape}."
        )
    return np.ascontiguousarray(arr, dtype=bool)


def assert_dev_split_only(splits: Sequence[str]) -> None:
    """Enforce System Invariant #2: only ``dev`` split rows may fit local scale models."""
    for idx, split in enumerate(splits):
        validated = validate_split_label(split)
        if validated != "dev":
            raise DataLeakageError(
                f"System Invariant #2 violation at index {idx}: "
                f"scale fitting requires 'dev' split only, got '{validated}'."
            )


def assert_cal_split_only(splits: Sequence[str]) -> None:
    """Enforce System Invariant #2: only ``cal`` split rows may compute CP quantiles."""
    for idx, split in enumerate(splits):
        validated = validate_split_label(split)
        if validated != "cal":
            raise DataLeakageError(
                f"System Invariant #2 violation at index {idx}: "
                f"CP quantile calibration requires 'cal' split only, got '{validated}'."
            )


def compute_finite_sample_level(alpha: float, n_cal: int) -> float:
    """Compute finite-sample corrected quantile level per System Invariant #3.

    Returns ``min(1.0, ceil((n + 1) * (1 - alpha)) / n)``.
    """
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(float(alpha))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise SchemaValidationError(f"'alpha' must be finite and in (0, 1), got {alpha!r}.")
    if isinstance(n_cal, bool) or not isinstance(n_cal, int) or n_cal < 1:
        raise InsufficientCalibrationSamplesError(
            f"'n_cal' must be a positive integer, got {n_cal!r}."
        )
    level = math.ceil((n_cal + 1) * (1.0 - float(alpha))) / float(n_cal)
    return min(1.0, level)


def compute_conformal_quantile(
    scores: npt.ArrayLike,
    alpha: float,
    *,
    enforce_min_samples: bool = True,
) -> float:
    """Compute finite-sample conformal quantile using ``np.quantile(..., method='higher')``."""
    arr = _as_finite_1d_float_array(scores, "scores")
    n_samples = int(arr.shape[0])
    if n_samples == 0:
        raise InsufficientCalibrationSamplesError(
            "Cannot compute conformal quantile on empty array."
        )
    if enforce_min_samples and n_samples < MIN_CAL_SAMPLES:
        raise InsufficientCalibrationSamplesError(
            f"Calibration requires at least {MIN_CAL_SAMPLES} samples, got {n_samples}."
        )
    if np.any(arr < 0.0):
        raise SchemaValidationError("Nonconformity scores must be non-negative.")

    p_level = compute_finite_sample_level(alpha, n_samples)
    return float(np.quantile(arr, p_level, method="higher"))


@dataclass(frozen=True, slots=True)
class LocalScaleModel:
    """Distance-adaptive degree-2 polynomial scale estimator with floor and truncation penalty."""

    sigma_x_poly_coeffs: tuple[float, float, float]
    sigma_y_poly_coeffs: tuple[float, float, float]
    sigma_floor_m: float = MIN_SIGMA_FLOOR_M
    truncation_inflation: float = DEFAULT_TRUNCATION_INFLATION

    def __post_init__(self) -> None:
        for name, coeffs in (
            ("sigma_x_poly_coeffs", self.sigma_x_poly_coeffs),
            ("sigma_y_poly_coeffs", self.sigma_y_poly_coeffs),
        ):
            if not isinstance(coeffs, tuple) or len(coeffs) != 3:
                raise SchemaValidationError(
                    f"'{name}' must be a 3-tuple (c2, c1, c0), got {coeffs!r}."
                )
            for idx, val in enumerate(coeffs):
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise SchemaValidationError(f"'{name}[{idx}]' must be finite, got {val!r}.")

        if (
            isinstance(self.sigma_floor_m, bool)
            or not isinstance(self.sigma_floor_m, (int, float))
            or not math.isfinite(float(self.sigma_floor_m))
            or float(self.sigma_floor_m) < MIN_SIGMA_FLOOR_M
        ):
            raise SchemaValidationError(
                f"System Invariant #4 violation: sigma_floor_m={self.sigma_floor_m} "
                f"must be >= {MIN_SIGMA_FLOOR_M} m."
            )
        if (
            isinstance(self.truncation_inflation, bool)
            or not isinstance(self.truncation_inflation, (int, float))
            or not math.isfinite(float(self.truncation_inflation))
            or float(self.truncation_inflation) < 1.0
        ):
            raise SchemaValidationError(
                "'truncation_inflation' must be finite and >= 1.0, "
                f"got {self.truncation_inflation}."
            )

    @classmethod
    def homoscedastic(
        cls,
        sigma_x_m: float = 1.0,
        sigma_y_m: float = 1.0,
        *,
        sigma_floor_m: float = MIN_SIGMA_FLOOR_M,
    ) -> LocalScaleModel:
        """Create a uniform constant scale model (used for ablation ``M2`` Split CP)."""
        if (
            not math.isfinite(sigma_x_m)
            or not math.isfinite(sigma_y_m)
            or sigma_x_m < sigma_floor_m
            or sigma_y_m < sigma_floor_m
        ):
            raise SchemaValidationError(
                f"Homoscedastic scales must be >= sigma_floor_m ({sigma_floor_m}), "
                f"got ({sigma_x_m}, {sigma_y_m})."
            )
        return cls(
            sigma_x_poly_coeffs=(0.0, 0.0, float(sigma_x_m)),
            sigma_y_poly_coeffs=(0.0, 0.0, float(sigma_y_m)),
            sigma_floor_m=float(sigma_floor_m),
            truncation_inflation=1.0,
        )

    @classmethod
    def from_cp_params(cls, params: CPCalibrationParams) -> LocalScaleModel:
        """Construct a :class:`LocalScaleModel` from persisted :class:`CPCalibrationParams`."""
        return cls(
            sigma_x_poly_coeffs=params.sigma_x_poly_coeffs,
            sigma_y_poly_coeffs=params.sigma_y_poly_coeffs,
            sigma_floor_m=params.sigma_floor_m,
            truncation_inflation=params.truncation_inflation,
        )

    def evaluate_scalar(self, y_hat_m: float, is_truncated: bool = False) -> tuple[float, float]:
        """Evaluate ``(sigma_x, sigma_y)`` in meters for one object depth ``y_hat_m``."""
        if (
            isinstance(y_hat_m, bool)
            or not isinstance(y_hat_m, (int, float))
            or not math.isfinite(float(y_hat_m))
        ):
            raise SchemaValidationError(f"'y_hat_m' must be finite, got {y_hat_m!r}.")
        if not isinstance(is_truncated, bool):
            raise SchemaValidationError(f"'is_truncated' must be bool, got {type(is_truncated)}.")

        y = float(y_hat_m)
        a2, a1, a0 = self.sigma_x_poly_coeffs
        b2, b1, b0 = self.sigma_y_poly_coeffs
        base_x = max(self.sigma_floor_m, (a2 * y * y) + (a1 * y) + a0)
        base_y = max(self.sigma_floor_m, (b2 * y * y) + (b1 * y) + b0)

        if is_truncated:
            return (
                math.sqrt(self.truncation_inflation) * base_x,
                self.truncation_inflation * base_y,
            )
        return (base_x, base_y)

    def evaluate_batch(
        self,
        y_hat_m: npt.ArrayLike,
        is_truncated: npt.ArrayLike | None = None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Vectorized evaluation of ``(sigma_x, sigma_y)`` across an array of depths."""
        y_arr = _as_finite_1d_float_array(y_hat_m, "y_hat_m")
        n_items = int(y_arr.shape[0])
        a2, a1, a0 = self.sigma_x_poly_coeffs
        b2, b1, b0 = self.sigma_y_poly_coeffs

        y_sq = y_arr * y_arr
        sig_x = np.maximum(self.sigma_floor_m, (a2 * y_sq) + (a1 * y_arr) + a0)
        sig_y = np.maximum(self.sigma_floor_m, (b2 * y_sq) + (b1 * y_arr) + b0)

        if is_truncated is not None:
            trunc_mask = _as_1d_bool_array(is_truncated, "is_truncated", n_items)
            if np.any(trunc_mask):
                sig_x = np.where(trunc_mask, math.sqrt(self.truncation_inflation) * sig_x, sig_x)
                sig_y = np.where(trunc_mask, self.truncation_inflation * sig_y, sig_y)

        return sig_x, sig_y


@dataclass(frozen=True, slots=True)
class CalibrationScoreBank:
    """Sorted ascending calibration nonconformity score arrays for O(1) ACI lookup."""

    scores_x: npt.NDArray[np.float64]
    scores_y: npt.NDArray[np.float64]
    scores_ellipse: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        sx = _as_finite_1d_float_array(self.scores_x, "scores_x")
        sy = _as_finite_1d_float_array(self.scores_y, "scores_y")
        se = _as_finite_1d_float_array(self.scores_ellipse, "scores_ellipse")

        if not (sx.shape[0] == sy.shape[0] == se.shape[0]):
            raise SchemaValidationError(
                "CalibrationScoreBank arrays must have equal length, got "
                f"({sx.shape[0]}, {sy.shape[0]}, {se.shape[0]})."
            )
        if sx.shape[0] < MIN_CAL_SAMPLES:
            raise InsufficientCalibrationSamplesError(
                f"CalibrationScoreBank requires n_cal >= {MIN_CAL_SAMPLES}, got {sx.shape[0]}."
            )
        for name, arr in (("scores_x", sx), ("scores_y", sy), ("scores_ellipse", se)):
            if np.any(arr < 0.0):
                raise SchemaValidationError(f"'{name}' must be non-negative.")
            if np.any(np.diff(arr) < 0.0):
                raise SchemaValidationError(f"'{name}' must be sorted in ascending order.")
            arr.flags.writeable = False

        object.__setattr__(self, "scores_x", sx)
        object.__setattr__(self, "scores_y", sy)
        object.__setattr__(self, "scores_ellipse", se)

    @property
    def n_cal(self) -> int:
        """Number of frozen calibration samples stored in the bank."""
        return int(self.scores_ellipse.shape[0])


@dataclass(frozen=True, slots=True)
class UncertaintyRadii:
    """Predicted 2D joint ellipse semi-axes and 1D axis-marginal half-widths (meters)."""

    r_x_m: float
    r_y_m: float
    r_x_marginal_m: float
    r_y_marginal_m: float
    sigma_x_m: float
    sigma_y_m: float


@dataclass(frozen=True, slots=True)
class SplitCPCalibrationOutput:
    """Complete output of Split/Distance-Adaptive CP calibration on ``dev`` + ``cal``."""

    scale_model: LocalScaleModel
    score_bank: CalibrationScoreBank
    alpha: float
    n_cal: int
    q_hat_x: float
    q_hat_y: float
    q_hat_ellipse: float

    def to_cp_params(
        self,
        *,
        homography_sha256: str,
        cal_scores_sha256: str,
        aci_gamma: float = DEFAULT_ACI_GAMMA,
        model_name: DetectorModelName = "yolo11s",
        git_commit: str = "unknown",
    ) -> CPCalibrationParams:
        """Build a validated :class:`CPCalibrationParams` contract for persistence."""
        return CPCalibrationParams(
            alpha=self.alpha,
            n_cal=self.n_cal,
            q_hat_x=self.q_hat_x,
            q_hat_y=self.q_hat_y,
            q_hat_ellipse=self.q_hat_ellipse,
            sigma_x_poly_coeffs=self.scale_model.sigma_x_poly_coeffs,
            sigma_y_poly_coeffs=self.scale_model.sigma_y_poly_coeffs,
            sigma_floor_m=self.scale_model.sigma_floor_m,
            truncation_inflation=self.scale_model.truncation_inflation,
            aci_gamma=aci_gamma,
            homography_sha256=homography_sha256,
            cal_scores_sha256=cal_scores_sha256,
            model_name=model_name,
            git_commit=git_commit,
        )


def fit_local_scale_polynomial(
    y_hat_m: npt.ArrayLike,
    abs_errors_m: npt.ArrayLike,
    *,
    is_truncated: npt.ArrayLike | None = None,
    ridge_lambda: float = DEFAULT_POLY_RIDGE_LAMBDA,
    loss: PolyLossType = "ridge",
    splits: Sequence[str] | None = None,
) -> tuple[float, float, float]:
    """Fit degree-2 polynomial ``c2 * Y^2 + c1 * Y + c0`` to absolute BEV residuals.

    Filters out truncated/occluded samples before fitting so edge artifacts do
    not bias the baseline depth-error curve, and applies column scaling for
    numerical conditioning under ``ridge_lambda``.
    """
    y_arr = _as_finite_1d_float_array(y_hat_m, "y_hat_m")
    err_arr = _as_finite_1d_float_array(abs_errors_m, "abs_errors_m")
    if y_arr.shape[0] != err_arr.shape[0]:
        raise SchemaValidationError(
            f"'y_hat_m' and 'abs_errors_m' must have equal length, got "
            f"{y_arr.shape[0]} and {err_arr.shape[0]}."
        )
    if np.any(err_arr < 0.0):
        raise SchemaValidationError("'abs_errors_m' must be non-negative.")
    if not math.isfinite(ridge_lambda) or ridge_lambda < 0.0:
        raise SchemaValidationError(f"'ridge_lambda' must be >= 0.0, got {ridge_lambda!r}.")
    if loss not in {"ridge", "huber"}:
        raise SchemaValidationError(f"'loss' must be 'ridge' or 'huber', got {loss!r}.")

    n_total = int(y_arr.shape[0])
    if splits is not None:
        if len(splits) != n_total:
            raise SchemaValidationError(
                f"'splits' length ({len(splits)}) must match data length ({n_total})."
            )
        assert_dev_split_only(splits)

    if is_truncated is not None:
        trunc_mask = _as_1d_bool_array(is_truncated, "is_truncated", n_total)
        keep_mask = ~trunc_mask
        y_fit = y_arr[keep_mask]
        e_fit = err_arr[keep_mask]
    else:
        y_fit = y_arr
        e_fit = err_arr

    if y_fit.shape[0] < MIN_DEV_SAMPLES:
        raise InsufficientCalibrationSamplesError(
            f"At least {MIN_DEV_SAMPLES} non-truncated dev samples are required to fit "
            f"degree-2 scale polynomial, got {y_fit.shape[0]}."
        )

    col_scale = np.array(
        [DEFAULT_Y_SCALE_NORM_M**2, DEFAULT_Y_SCALE_NORM_M, 1.0],
        dtype=np.float64,
    )
    phi_scaled = np.column_stack((y_fit * y_fit, y_fit, np.ones_like(y_fit))) / col_scale
    reg_diag = np.diag([float(ridge_lambda), float(ridge_lambda), 0.0])

    # Ridge solution serves both as exact closed-form fit and IRLS initialization
    lhs = (phi_scaled.T @ phi_scaled) + reg_diag
    rhs = phi_scaled.T @ e_fit
    coeffs_scaled = np.linalg.solve(lhs, rhs)

    if loss == "huber":
        for _ in range(_HUBER_MAX_ITERS):
            residuals = e_fit - (phi_scaled @ coeffs_scaled)
            mad = max(float(np.median(np.abs(residuals))), 1e-6)
            delta = _HUBER_K * 1.4826 * mad
            abs_res = np.abs(residuals)
            weights = np.where(abs_res <= delta, 1.0, delta / np.maximum(abs_res, 1e-12))
            phi_weighted = phi_scaled * weights[:, None]
            lhs_w = (phi_weighted.T @ phi_scaled) + reg_diag
            rhs_w = phi_weighted.T @ e_fit
            coeffs_next = np.linalg.solve(lhs_w, rhs_w)
            if float(np.max(np.abs(coeffs_next - coeffs_scaled))) < _HUBER_TOL:
                coeffs_scaled = coeffs_next
                break
            coeffs_scaled = coeffs_next

    coeffs = coeffs_scaled / col_scale
    return (float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))


def fit_local_scale_model(
    y_hat_m: npt.ArrayLike,
    abs_err_x_m: npt.ArrayLike,
    abs_err_y_m: npt.ArrayLike,
    *,
    is_truncated: npt.ArrayLike | None = None,
    sigma_floor_m: float = MIN_SIGMA_FLOOR_M,
    truncation_inflation: float = DEFAULT_TRUNCATION_INFLATION,
    ridge_lambda: float = DEFAULT_POLY_RIDGE_LAMBDA,
    loss: PolyLossType = "ridge",
    splits: Sequence[str] | None = None,
) -> LocalScaleModel:
    """Fit joint ``(sigma_X, sigma_Y)`` degree-2 scale models on ``dev`` split residuals."""
    ex_arr = _as_finite_1d_float_array(abs_err_x_m, "abs_err_x_m")
    ey_arr = _as_finite_1d_float_array(abs_err_y_m, "abs_err_y_m")
    if ex_arr.shape[0] != ey_arr.shape[0]:
        raise SchemaValidationError(
            f"'abs_err_x_m' and 'abs_err_y_m' must have equal length, got "
            f"{ex_arr.shape[0]} and {ey_arr.shape[0]}."
        )

    coeffs_x = fit_local_scale_polynomial(
        y_hat_m,
        ex_arr,
        is_truncated=is_truncated,
        ridge_lambda=ridge_lambda,
        loss=loss,
        splits=splits,
    )
    coeffs_y = fit_local_scale_polynomial(
        y_hat_m,
        ey_arr,
        is_truncated=is_truncated,
        ridge_lambda=ridge_lambda,
        loss=loss,
        splits=None,  # already validated on first axis
    )
    return LocalScaleModel(
        sigma_x_poly_coeffs=coeffs_x,
        sigma_y_poly_coeffs=coeffs_y,
        sigma_floor_m=sigma_floor_m,
        truncation_inflation=truncation_inflation,
    )


def calibrate_split_cp(
    x_pred_m: npt.ArrayLike,
    y_pred_m: npt.ArrayLike,
    x_gt_m: npt.ArrayLike,
    y_gt_m: npt.ArrayLike,
    *,
    is_truncated: npt.ArrayLike | None = None,
    scale_model: LocalScaleModel | None = None,
    alpha: float = DEFAULT_ALPHA,
    splits: Sequence[str] | None = None,
) -> SplitCPCalibrationOutput:
    """Calibrate 1D marginal quantiles and 2D elliptical scale on frozen ``cal`` samples."""
    xp = _as_finite_1d_float_array(x_pred_m, "x_pred_m")
    yp = _as_finite_1d_float_array(y_pred_m, "y_pred_m")
    xg = _as_finite_1d_float_array(x_gt_m, "x_gt_m")
    yg = _as_finite_1d_float_array(y_gt_m, "y_gt_m")

    n_cal = int(xp.shape[0])
    if not (xp.shape[0] == yp.shape[0] == xg.shape[0] == yg.shape[0]):
        raise SchemaValidationError(
            "Prediction and ground-truth arrays must have equal length, got "
            f"({xp.shape[0]}, {yp.shape[0]}, {xg.shape[0]}, {yg.shape[0]})."
        )
    if splits is not None:
        if len(splits) != n_cal:
            raise SchemaValidationError(
                f"'splits' length ({len(splits)}) must match cal length ({n_cal})."
            )
        assert_cal_split_only(splits)
    if n_cal < MIN_CAL_SAMPLES:
        raise InsufficientCalibrationSamplesError(
            f"Split CP calibration requires n_cal >= {MIN_CAL_SAMPLES}, got {n_cal}."
        )

    model = scale_model if scale_model is not None else LocalScaleModel.homoscedastic()
    sigma_x, sigma_y = model.evaluate_batch(yp, is_truncated=is_truncated)

    scores_x = np.abs(xg - xp) / sigma_x
    scores_y = np.abs(yg - yp) / sigma_y

    q_hat_x = compute_conformal_quantile(scores_x, alpha, enforce_min_samples=True)
    q_hat_y = compute_conformal_quantile(scores_y, alpha, enforce_min_samples=True)
    if q_hat_x <= 0.0 or q_hat_y <= 0.0:
        raise SchemaValidationError(
            f"Degenerate calibration quantiles q_hat_x={q_hat_x}, q_hat_y={q_hat_y} must be > 0."
        )

    scores_ellipse = np.hypot(scores_x / q_hat_x, scores_y / q_hat_y)
    q_hat_ellipse = compute_conformal_quantile(scores_ellipse, alpha, enforce_min_samples=True)
    if q_hat_ellipse <= 0.0:
        raise SchemaValidationError(
            f"Degenerate elliptical quantile q_hat_ellipse={q_hat_ellipse} must be > 0."
        )

    bank = CalibrationScoreBank(
        scores_x=np.sort(scores_x),
        scores_y=np.sort(scores_y),
        scores_ellipse=np.sort(scores_ellipse),
    )
    return SplitCPCalibrationOutput(
        scale_model=model,
        score_bank=bank,
        alpha=float(alpha),
        n_cal=n_cal,
        q_hat_x=q_hat_x,
        q_hat_y=q_hat_y,
        q_hat_ellipse=q_hat_ellipse,
    )


def _extract_model_and_quantiles(
    params: CPCalibrationParams | SplitCPCalibrationOutput,
) -> tuple[LocalScaleModel, float, float, float]:
    if isinstance(params, SplitCPCalibrationOutput):
        return (params.scale_model, params.q_hat_x, params.q_hat_y, params.q_hat_ellipse)
    return (
        LocalScaleModel.from_cp_params(params),
        params.q_hat_x,
        params.q_hat_y,
        params.q_hat_ellipse,
    )


def predict_uncertainty_radii(
    y_hat_m: float,
    *,
    params: CPCalibrationParams | SplitCPCalibrationOutput,
    is_truncated: bool = False,
) -> UncertaintyRadii:
    """Compute calibrated 2D ellipse radii and 1D marginal widths for one object."""
    model, q_x, q_y, q_ell = _extract_model_and_quantiles(params)
    sigma_x, sigma_y = model.evaluate_scalar(y_hat_m, is_truncated=is_truncated)
    r_x_marg = q_x * sigma_x
    r_y_marg = q_y * sigma_y
    return UncertaintyRadii(
        r_x_m=q_ell * r_x_marg,
        r_y_m=q_ell * r_y_marg,
        r_x_marginal_m=r_x_marg,
        r_y_marginal_m=r_y_marg,
        sigma_x_m=sigma_x,
        sigma_y_m=sigma_y,
    )


def predict_uncertainty_radii_batch(
    y_hat_m: npt.ArrayLike,
    *,
    params: CPCalibrationParams | SplitCPCalibrationOutput,
    is_truncated: npt.ArrayLike | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Vectorized prediction of ``(r_x_ellipse, r_y_ellipse, r_x_marginal, r_y_marginal)``."""
    model, q_x, q_y, q_ell = _extract_model_and_quantiles(params)
    sigma_x, sigma_y = model.evaluate_batch(y_hat_m, is_truncated=is_truncated)
    r_x_marg = q_x * sigma_x
    r_y_marg = q_y * sigma_y
    return (q_ell * r_x_marg, q_ell * r_y_marg, r_x_marg, r_y_marg)


def apply_radii_to_bev_state(
    state: BEVObjectState,
    radii: UncertaintyRadii,
) -> BEVObjectState:
    """Return a copy of ``BEVObjectState`` populated with calibrated 2D ellipse radii."""
    return replace(state, r_x_m=radii.r_x_m, r_y_m=radii.r_y_m)


def save_cal_scores_npz(
    score_bank: CalibrationScoreBank,
    output_path: Path | str,
    *,
    check_disk: bool = False,
) -> tuple[Path, str]:
    """Atomically persist sorted calibration nonconformity scores to ``cal_scores.npz``."""
    target = Path(output_path)
    with (
        atomic_temp_path(target, check_disk=check_disk) as tmp_path,
        tmp_path.open("wb") as handle,
    ):
        np.savez(
            handle,
            scores_x=score_bank.scores_x,
            scores_y=score_bank.scores_y,
            scores_ellipse=score_bank.scores_ellipse,
        )
        handle.flush()
        os.fsync(handle.fileno())
    return target, compute_file_sha256(target)


def load_cal_scores_npz(
    path: Path | str,
    *,
    expected_sha256: str | None = None,
    expected_n_cal: int | None = None,
) -> CalibrationScoreBank:
    """Load and optionally SHA-256 verify ``cal_scores.npz`` into a score bank."""
    file_path = Path(path)
    if expected_sha256 is not None:
        verify_artifact_sha256(
            file_path,
            expected_sha256,
            artifact_label="cal_scores.npz",
        )
    elif not file_path.is_file():
        raise StaleCalibrationError(
            f"Required calibration artifact 'cal_scores.npz' not found at '{file_path}'."
        )

    try:
        with np.load(file_path, allow_pickle=False) as archive:
            required_keys = {"scores_x", "scores_y", "scores_ellipse"}
            missing = sorted(required_keys - set(archive.files))
            if missing:
                raise SchemaValidationError(
                    f"Missing keys in cal_scores.npz at '{file_path}': {missing}"
                )
            bank = CalibrationScoreBank(
                scores_x=archive["scores_x"],
                scores_y=archive["scores_y"],
                scores_ellipse=archive["scores_ellipse"],
            )
    except (OSError, ValueError) as exc:
        raise SchemaValidationError(
            f"Failed to read calibration archive '{file_path}': {exc}"
        ) from exc

    if expected_n_cal is not None and bank.n_cal != expected_n_cal:
        raise SchemaValidationError(
            f"cal_scores.npz sample count ({bank.n_cal}) mismatches expected n_cal "
            f"({expected_n_cal})."
        )
    return bank


def save_cp_artifacts(
    calibration: SplitCPCalibrationOutput,
    *,
    homography_path: Path | str,
    cp_params_path: Path | str,
    cal_scores_path: Path | str,
    aci_gamma: float = DEFAULT_ACI_GAMMA,
    model_name: DetectorModelName = "yolo11s",
    git_commit: str = "unknown",
    check_disk: bool = False,
) -> CPCalibrationParams:
    """Persist ``cal_scores.npz`` and ``cp_params.json`` locked to ``homography_H.npy``."""
    h_path = Path(homography_path)
    if not h_path.is_file():
        raise StaleCalibrationError(
            f"Cannot lock CP calibration: homography artifact not found at '{h_path}'."
        )
    homography_sha = compute_file_sha256(h_path)
    _, cal_scores_sha = save_cal_scores_npz(
        calibration.score_bank,
        cal_scores_path,
        check_disk=check_disk,
    )
    params = calibration.to_cp_params(
        homography_sha256=homography_sha,
        cal_scores_sha256=cal_scores_sha,
        aci_gamma=aci_gamma,
        model_name=model_name,
        git_commit=git_commit,
    )
    atomic_write_json(cp_params_path, params.to_dict(), check_disk=check_disk)
    return params


def load_cp_artifacts(
    *,
    cp_params_path: Path | str,
    homography_path: Path | str,
    cal_scores_path: Path | str | None = None,
) -> tuple[CPCalibrationParams, CalibrationScoreBank | None]:
    """Load ``cp_params.json`` and enforce SHA-256 locks on homography & score bank.

    Raises :class:`StaleCalibrationError` whenever ``homography_H.npy`` or
    ``cal_scores.npz`` is missing or modified since calibration (Invariant #6).
    """
    params_file = Path(cp_params_path)
    if not params_file.is_file():
        raise StaleCalibrationError(
            f"Required calibration artifact 'cp_params.json' not found at '{params_file}'. "
            "Run scripts/04_calibrate_cp.py first."
        )
    try:
        raw_payload: Any = json.loads(params_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SchemaValidationError(
            f"Failed to parse cp_params.json at '{params_file}': {exc}"
        ) from exc
    if not isinstance(raw_payload, Mapping):
        raise SchemaValidationError("cp_params.json root must be a JSON object.")

    params = CPCalibrationParams.from_dict(raw_payload)
    verify_artifact_sha256(
        homography_path,
        params.homography_sha256,
        artifact_label="homography_H.npy",
    )

    score_bank: CalibrationScoreBank | None = None
    if cal_scores_path is not None:
        score_bank = load_cal_scores_npz(
            cal_scores_path,
            expected_sha256=params.cal_scores_sha256,
            expected_n_cal=params.n_cal,
        )
    return params, score_bank


__all__ = [
    "DEFAULT_ACI_GAMMA",
    "DEFAULT_ALPHA",
    "DEFAULT_POLY_RIDGE_LAMBDA",
    "DEFAULT_TRUNCATION_INFLATION",
    "DEFAULT_Y_SCALE_NORM_M",
    "MIN_DEV_SAMPLES",
    "CalibrationScoreBank",
    "LocalScaleModel",
    "PolyLossType",
    "SplitCPCalibrationOutput",
    "UncertaintyRadii",
    "apply_radii_to_bev_state",
    "assert_cal_split_only",
    "assert_dev_split_only",
    "calibrate_split_cp",
    "compute_conformal_quantile",
    "compute_finite_sample_level",
    "fit_local_scale_model",
    "fit_local_scale_polynomial",
    "load_cal_scores_npz",
    "load_cp_artifacts",
    "predict_uncertainty_radii",
    "predict_uncertainty_radii_batch",
    "save_cal_scores_npz",
    "save_cp_artifacts",
]
