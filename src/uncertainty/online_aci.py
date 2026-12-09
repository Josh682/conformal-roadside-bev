"""Online Adaptive Conformal Inference (ACI) engine for distribution shift recovery.

Implements F4.4 using O(1) quantile lookup on sorted calibration nonconformity
scores (``cal_scores.npz``), bounded frame-level alpha updates with anti-runaway
clamping and empty-frame guard, plus both ``supervised_gt`` and
``kalman_innovation`` feedback modes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from src.config import UncertaintyConfig
from src.contracts import CPCalibrationParams
from src.exceptions import SchemaValidationError
from src.geometry.matching import MatchedPair
from src.kinematics.bev_kalman import KalmanStepResult
from src.uncertainty.split_cp import (
    DEFAULT_ACI_GAMMA,
    DEFAULT_ALPHA,
    CalibrationScoreBank,
    LocalScaleModel,
    UncertaintyRadii,
    load_cp_artifacts,
)

DEFAULT_ALPHA_MIN: Final[float] = 0.005
DEFAULT_ALPHA_MAX: Final[float] = 0.50
DEFAULT_EXTREME_SAFETY_MULTIPLIER: Final[float] = 1.10
DEFAULT_MIN_KALMAN_TRACK_AGE: Final[int] = 3

ACIFeedbackMode = Literal["supervised_gt", "kalman_innovation"]


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class ACIFeedbackSample:
    """Single-object residual sample for Online ACI frame-level coverage evaluation."""

    dx_m: float
    dy_m: float
    r_x_m: float
    r_y_m: float
    track_age: int | None = None
    missed_frames: int = 0
    is_out_of_range: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.is_out_of_range, bool):
            raise SchemaValidationError("'is_out_of_range' must be a bool.")
        if not _is_strict_int(self.missed_frames) or self.missed_frames < 0:
            raise SchemaValidationError(
                f"'missed_frames' must be an int >= 0, got {self.missed_frames!r}."
            )
        if self.track_age is not None and (
            not _is_strict_int(self.track_age) or self.track_age < 1
        ):
            raise SchemaValidationError(
                f"'track_age' must be an int >= 1 when provided, got {self.track_age!r}."
            )
        for name, val in (
            ("dx_m", self.dx_m),
            ("dy_m", self.dy_m),
            ("r_x_m", self.r_x_m),
            ("r_y_m", self.r_y_m),
        ):
            if not _is_real_number(val):
                raise SchemaValidationError(f"'{name}' must be numeric, got {val!r}.")
        if not self.is_out_of_range:
            for name, val in (
                ("dx_m", self.dx_m),
                ("dy_m", self.dy_m),
                ("r_x_m", self.r_x_m),
                ("r_y_m", self.r_y_m),
            ):
                if not math.isfinite(float(val)):
                    raise SchemaValidationError(
                        f"In-range ACIFeedbackSample requires finite '{name}', got {val!r}."
                    )
            if float(self.r_x_m) <= 0.0 or float(self.r_y_m) <= 0.0:
                raise SchemaValidationError(
                    "ACIFeedbackSample radii must be > 0.0, "
                    f"got ({self.r_x_m}, {self.r_y_m})."
                )


@dataclass(frozen=True, slots=True)
class ACIUpdateResult:
    """Diagnostic summary returned after one Online ACI frame update."""

    alpha_before: float
    alpha_after: float
    num_total_samples: int
    num_validated_samples: int
    frame_error_rate: float | None
    updated: bool
    q_x_before: float
    q_y_before: float
    q_ellipse_before: float
    hit_extreme_safety_cap: bool


def lookup_aci_quantile(
    sorted_scores: npt.NDArray[np.float64],
    alpha_t: float,
    *,
    extreme_safety_multiplier: float = DEFAULT_EXTREME_SAFETY_MULTIPLIER,
) -> float:
    """Perform O(1) conformal quantile lookup on sorted calibration scores.

    Follows Spec 03 Section 4.1 #2:
    - If ``alpha_t <= 1 / (n + 1)``, returns ``extreme_safety_multiplier * S_(n)``.
    - Else returns ``S_sorted[min(n - 1, max(0, ceil((n + 1) * (1 - alpha_t)) - 1))]``.
    """
    if sorted_scores.ndim != 1 or sorted_scores.shape[0] < 1:
        raise SchemaValidationError(
            f"'sorted_scores' must be a non-empty 1D array, got shape {sorted_scores.shape}."
        )
    if (
        not _is_real_number(alpha_t)
        or not math.isfinite(float(alpha_t))
        or not (0.0 < float(alpha_t) < 1.0)
    ):
        raise SchemaValidationError(f"'alpha_t' must be in (0, 1), got {alpha_t!r}.")
    if (
        not _is_real_number(extreme_safety_multiplier)
        or not math.isfinite(float(extreme_safety_multiplier))
        or float(extreme_safety_multiplier) < 1.0
    ):
        raise SchemaValidationError(
            f"'extreme_safety_multiplier' must be >= 1.0, got {extreme_safety_multiplier!r}."
        )

    n_cal = int(sorted_scores.shape[0])
    a_t = float(alpha_t)
    if a_t <= 1.0 / float(n_cal + 1):
        return float(extreme_safety_multiplier) * float(sorted_scores[-1])

    idx = min(n_cal - 1, max(0, math.ceil((n_cal + 1) * (1.0 - a_t)) - 1))
    return float(sorted_scores[idx])


class OnlineACIEngine:
    """Stateful Online Adaptive Conformal Inference (``M4``) engine."""

    def __init__(
        self,
        *,
        scale_model: LocalScaleModel,
        score_bank: CalibrationScoreBank,
        alpha_target: float = DEFAULT_ALPHA,
        gamma: float = DEFAULT_ACI_GAMMA,
        alpha_min: float = DEFAULT_ALPHA_MIN,
        alpha_max: float = DEFAULT_ALPHA_MAX,
        feedback_mode: ACIFeedbackMode = "supervised_gt",
        min_kalman_track_age: int = DEFAULT_MIN_KALMAN_TRACK_AGE,
        extreme_safety_multiplier: float = DEFAULT_EXTREME_SAFETY_MULTIPLIER,
    ) -> None:
        if (
            not _is_real_number(alpha_min)
            or not _is_real_number(alpha_target)
            or not _is_real_number(alpha_max)
            or not math.isfinite(float(alpha_min))
            or not math.isfinite(float(alpha_target))
            or not math.isfinite(float(alpha_max))
            or not (0.0 < float(alpha_min) < float(alpha_target) < float(alpha_max) < 1.0)
        ):
            raise SchemaValidationError(
                "Require 0.0 < alpha_min < alpha_target < alpha_max < 1.0, "
                f"got ({alpha_min}, {alpha_target}, {alpha_max})."
            )
        if (
            not _is_real_number(gamma)
            or not math.isfinite(float(gamma))
            or not (0.0 < float(gamma) < 1.0)
        ):
            raise SchemaValidationError(f"'gamma' must be in (0, 1), got {gamma!r}.")
        if feedback_mode not in {"supervised_gt", "kalman_innovation"}:
            raise SchemaValidationError(
                "'feedback_mode' must be 'supervised_gt' or 'kalman_innovation', "
                f"got {feedback_mode!r}."
            )
        if not _is_strict_int(min_kalman_track_age) or min_kalman_track_age < 1:
            raise SchemaValidationError(
                f"'min_kalman_track_age' must be >= 1, got {min_kalman_track_age!r}."
            )
        if (
            not _is_real_number(extreme_safety_multiplier)
            or not math.isfinite(float(extreme_safety_multiplier))
            or float(extreme_safety_multiplier) < 1.0
        ):
            raise SchemaValidationError(
                f"'extreme_safety_multiplier' must be >= 1.0, got {extreme_safety_multiplier!r}."
            )

        self.scale_model = scale_model
        self.score_bank = score_bank
        self.alpha_target = float(alpha_target)
        self.gamma = float(gamma)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.feedback_mode: ACIFeedbackMode = feedback_mode
        self.min_kalman_track_age = int(min_kalman_track_age)
        self.extreme_safety_multiplier = float(extreme_safety_multiplier)

        self._alpha_t: float = self.alpha_target
        self._step_count: int = 0

    @classmethod
    def from_cp_params(
        cls,
        params: CPCalibrationParams,
        score_bank: CalibrationScoreBank,
        *,
        uncertainty_config: UncertaintyConfig | None = None,
        feedback_mode: ACIFeedbackMode = "supervised_gt",
        min_kalman_track_age: int = DEFAULT_MIN_KALMAN_TRACK_AGE,
        extreme_safety_multiplier: float = DEFAULT_EXTREME_SAFETY_MULTIPLIER,
    ) -> OnlineACIEngine:
        """Construct an :class:`OnlineACIEngine` from calibrated parameters & score bank."""
        if score_bank.n_cal != params.n_cal:
            raise SchemaValidationError(
                f"CalibrationScoreBank n_cal={score_bank.n_cal} mismatches "
                f"CPCalibrationParams n_cal={params.n_cal}."
            )
        alpha_min = (
            uncertainty_config.alpha_min if uncertainty_config is not None else DEFAULT_ALPHA_MIN
        )
        alpha_max = (
            uncertainty_config.alpha_max if uncertainty_config is not None else DEFAULT_ALPHA_MAX
        )
        return cls(
            scale_model=LocalScaleModel.from_cp_params(params),
            score_bank=score_bank,
            alpha_target=params.alpha,
            gamma=params.aci_gamma,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            feedback_mode=feedback_mode,
            min_kalman_track_age=min_kalman_track_age,
            extreme_safety_multiplier=extreme_safety_multiplier,
        )

    @classmethod
    def from_artifacts(
        cls,
        *,
        cp_params_path: Path | str,
        homography_path: Path | str,
        cal_scores_path: Path | str,
        uncertainty_config: UncertaintyConfig | None = None,
        feedback_mode: ACIFeedbackMode = "supervised_gt",
        min_kalman_track_age: int = DEFAULT_MIN_KALMAN_TRACK_AGE,
        extreme_safety_multiplier: float = DEFAULT_EXTREME_SAFETY_MULTIPLIER,
    ) -> OnlineACIEngine:
        """Load and SHA-256 verify calibration artifacts into an :class:`OnlineACIEngine`."""
        params, score_bank = load_cp_artifacts(
            cp_params_path=cp_params_path,
            homography_path=homography_path,
            cal_scores_path=cal_scores_path,
        )
        assert score_bank is not None
        return cls.from_cp_params(
            params,
            score_bank,
            uncertainty_config=uncertainty_config,
            feedback_mode=feedback_mode,
            min_kalman_track_age=min_kalman_track_age,
            extreme_safety_multiplier=extreme_safety_multiplier,
        )

    @property
    def alpha_t(self) -> float:
        """Current adaptive significance level ``alpha_t``."""
        return self._alpha_t

    @property
    def step_count(self) -> int:
        """Number of frames with at least one validated feedback sample processed."""
        return self._step_count

    @property
    def n_cal(self) -> int:
        """Calibration sample count in the underlying score bank."""
        return self.score_bank.n_cal

    @property
    def is_extreme_safety_active(self) -> bool:
        """Return True when ``alpha_t <= 1 / (n_cal + 1)`` triggers ``1.10 * S_(n)`` cap."""
        return self._alpha_t <= (1.0 / float(self.n_cal + 1))

    def reset(self) -> None:
        """Reset adaptive state back to ``alpha_target`` and zero step count."""
        self._alpha_t = self.alpha_target
        self._step_count = 0

    def current_quantiles(self) -> tuple[float, float, float]:
        """Return O(1) dynamic quantiles ``(q_x_t, q_y_t, q_ellipse_t)`` for ``alpha_t``."""
        q_x = lookup_aci_quantile(
            self.score_bank.scores_x,
            self._alpha_t,
            extreme_safety_multiplier=self.extreme_safety_multiplier,
        )
        q_y = lookup_aci_quantile(
            self.score_bank.scores_y,
            self._alpha_t,
            extreme_safety_multiplier=self.extreme_safety_multiplier,
        )
        q_ell = lookup_aci_quantile(
            self.score_bank.scores_ellipse,
            self._alpha_t,
            extreme_safety_multiplier=self.extreme_safety_multiplier,
        )
        return (q_x, q_y, q_ell)

    def predict_radii(
        self,
        y_hat_m: float,
        *,
        is_truncated: bool = False,
    ) -> UncertaintyRadii:
        """Predict adaptive 2D ellipse radii and 1D marginal widths at ``alpha_t``."""
        sigma_x, sigma_y = self.scale_model.evaluate_scalar(y_hat_m, is_truncated=is_truncated)
        q_x, q_y, q_ell = self.current_quantiles()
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

    def predict_radii_batch(
        self,
        y_hat_m: npt.ArrayLike,
        *,
        is_truncated: npt.ArrayLike | None = None,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Vectorized prediction of ``(r_x_ellipse, r_y_ellipse, r_x_marg, r_y_marg)``."""
        sigma_x, sigma_y = self.scale_model.evaluate_batch(y_hat_m, is_truncated=is_truncated)
        q_x, q_y, q_ell = self.current_quantiles()
        r_x_marg = q_x * sigma_x
        r_y_marg = q_y * sigma_y
        return (q_ell * r_x_marg, q_ell * r_y_marg, r_x_marg, r_y_marg)

    def _filter_validated_samples(
        self,
        samples: Sequence[ACIFeedbackSample],
    ) -> list[ACIFeedbackSample]:
        """Select eligible samples for ``V_t`` according to active feedback mode."""
        validated: list[ACIFeedbackSample] = []
        for sample in samples:
            if sample.is_out_of_range:
                continue
            if not (
                math.isfinite(sample.dx_m)
                and math.isfinite(sample.dy_m)
                and math.isfinite(sample.r_x_m)
                and math.isfinite(sample.r_y_m)
            ):
                continue
            if sample.r_x_m <= 0.0 or sample.r_y_m <= 0.0:
                continue
            if self.feedback_mode == "kalman_innovation" and (
                sample.track_age is None
                or sample.track_age < self.min_kalman_track_age
                or sample.missed_frames != 0
            ):
                continue
            validated.append(sample)
        return validated

    def update_frame(self, samples: Sequence[ACIFeedbackSample]) -> ACIUpdateResult:
        """Update ``alpha_t`` after evaluating frame-level empirical ellipse misses.

        Enforces the empty-frame guard (``|V_t| == 0`` leaves ``alpha_t`` untouched)
        and clamps ``alpha_{t+1}`` to ``[alpha_min, alpha_max]``.
        """
        alpha_before = self._alpha_t
        q_x_before, q_y_before, q_ell_before = self.current_quantiles()
        hit_cap = self.is_extreme_safety_active

        validated = self._filter_validated_samples(samples)
        if not validated:
            return ACIUpdateResult(
                alpha_before=alpha_before,
                alpha_after=alpha_before,
                num_total_samples=len(samples),
                num_validated_samples=0,
                frame_error_rate=None,
                updated=False,
                q_x_before=q_x_before,
                q_y_before=q_y_before,
                q_ellipse_before=q_ell_before,
                hit_extreme_safety_cap=hit_cap,
            )

        miss_count = 0
        for sample in validated:
            norm_sq = (sample.dx_m / sample.r_x_m) ** 2 + (sample.dy_m / sample.r_y_m) ** 2
            if norm_sq > 1.0:
                miss_count += 1

        err_bar = float(miss_count) / float(len(validated))
        alpha_raw = alpha_before + self.gamma * (self.alpha_target - err_bar)
        alpha_after = min(self.alpha_max, max(self.alpha_min, alpha_raw))

        self._alpha_t = alpha_after
        self._step_count += 1
        return ACIUpdateResult(
            alpha_before=alpha_before,
            alpha_after=alpha_after,
            num_total_samples=len(samples),
            num_validated_samples=len(validated),
            frame_error_rate=err_bar,
            updated=True,
            q_x_before=q_x_before,
            q_y_before=q_y_before,
            q_ellipse_before=q_ell_before,
            hit_extreme_safety_cap=hit_cap,
        )


def build_supervised_feedback_from_matches(
    matches: Sequence[MatchedPair],
    radii_by_pred_index: Mapping[int, UncertaintyRadii],
) -> list[ACIFeedbackSample]:
    """Convert M2.1 Hungarian matches and predicted radii into ``supervised_gt`` samples."""
    samples: list[ACIFeedbackSample] = []
    for match in matches:
        radii = radii_by_pred_index.get(match.pred_index)
        if radii is None:
            raise SchemaValidationError(
                f"Missing UncertaintyRadii for matched pred_index={match.pred_index}."
            )
        samples.append(
            ACIFeedbackSample(
                dx_m=-match.dx_m,  # (X_gt - X_hat) == -(X_hat - X_gt)
                dy_m=-match.dy_m,
                r_x_m=radii.r_x_m,
                r_y_m=radii.r_y_m,
            )
        )
    return samples


def build_innovation_feedback_from_kalman(
    items: Sequence[tuple[KalmanStepResult, int, UncertaintyRadii]],
) -> list[ACIFeedbackSample]:
    """Convert M2.2 ``(KalmanStepResult, track_age, UncertaintyRadii)`` into ACI samples."""
    samples: list[ACIFeedbackSample] = []
    for step, track_age, radii in items:
        if step.innovation_xy_m is None:
            continue
        innov_x, innov_y = step.innovation_xy_m
        samples.append(
            ACIFeedbackSample(
                dx_m=innov_x,
                dy_m=innov_y,
                r_x_m=radii.r_x_m,
                r_y_m=radii.r_y_m,
                track_age=track_age,
                missed_frames=step.missed_frames,
            )
        )
    return samples


__all__ = [
    "DEFAULT_ALPHA_MAX",
    "DEFAULT_ALPHA_MIN",
    "DEFAULT_EXTREME_SAFETY_MULTIPLIER",
    "DEFAULT_MIN_KALMAN_TRACK_AGE",
    "ACIFeedbackMode",
    "ACIFeedbackSample",
    "ACIUpdateResult",
    "OnlineACIEngine",
    "build_innovation_feedback_from_kalman",
    "build_supervised_feedback_from_matches",
    "lookup_aci_quantile",
]
