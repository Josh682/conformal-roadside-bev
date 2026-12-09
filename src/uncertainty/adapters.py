"""Ports and adapters unifying uncertainty estimation across ablation modes M0-M4.

Implements the ``IUncertaintyModel`` port defined in ``docs/ARCHITECTURE.md``:
- ``DeterministicZeroCP`` (``M0``, ``M1``)
- ``SplitConformalCP`` (``M2``, homoscedastic constant scale)
- ``AdaptiveDistanceCP`` (``M3``, heteroscedastic distance-adaptive polynomial scale)
- ``OnlineACIAdapter`` (``M4``, bounded adaptive conformal inference under shift)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from src.config import UncertaintyConfig
from src.contracts import AblationVariant, BEVObjectState, CPCalibrationParams
from src.exceptions import SchemaValidationError
from src.geometry.matching import MatchedPair
from src.kinematics.bev_kalman import KalmanStepResult
from src.uncertainty.online_aci import (
    DEFAULT_EXTREME_SAFETY_MULTIPLIER,
    DEFAULT_MIN_KALMAN_TRACK_AGE,
    ACIFeedbackMode,
    ACIUpdateResult,
    OnlineACIEngine,
    build_innovation_feedback_from_kalman,
    build_supervised_feedback_from_matches,
)
from src.uncertainty.split_cp import (
    CalibrationScoreBank,
    LocalScaleModel,
    SplitCPCalibrationOutput,
    UncertaintyRadii,
    load_cp_artifacts,
)

DeterministicVariant = Literal["M0", "M1"]
_ZERO_RADII = UncertaintyRadii(
    r_x_m=0.0,
    r_y_m=0.0,
    r_x_marginal_m=0.0,
    r_y_marginal_m=0.0,
    sigma_x_m=0.0,
    sigma_y_m=0.0,
)


class IUncertaintyModel(Protocol):
    """Port interface for uncertainty radius estimators (M0-M4)."""

    @property
    def variant(self) -> AblationVariant:
        """Ablation variant served by this uncertainty adapter."""
        ...

    def reset(self) -> None:
        """Reset sequential adaptive state at sequence or split boundaries."""
        ...

    def predict_radii_detail(self, state: BEVObjectState) -> UncertaintyRadii:
        """Return both 2D joint ellipse and 1D axis-marginal radii (meters)."""
        ...

    def predict_radii(self, state: BEVObjectState) -> tuple[float, float]:
        """Return calibrated 2D ellipse half-axes ``(r_x_m, r_y_m)`` in meters."""
        ...

    def apply_to_states(self, states: Sequence[BEVObjectState]) -> list[BEVObjectState]:
        """Attach calibrated ``(r_x_m, r_y_m)`` radii to all states in a frame."""
        ...


@dataclass(frozen=True, slots=True)
class ACITraceEntry:
    """Recorded per-frame Online ACI state before and after frame feedback update."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    alpha_t_before: float
    alpha_t_after: float
    num_validated: int
    mean_err_t: float | None
    q_x_t: float
    q_y_t: float
    q_ellipse_t: float
    hit_extreme_safety_cap: bool


class _BaseUncertaintyAdapter:
    """Shared template methods implementing ``predict_radii`` and ``apply_to_states``."""

    _variant: AblationVariant

    @property
    def variant(self) -> AblationVariant:
        """Ablation variant identifier ('M0'..'M4')."""
        return self._variant

    def reset(self) -> None:
        """Reset stateful parameters (no-op for static conformal adapters)."""

    def _compute_in_range_radii(self, state: BEVObjectState) -> UncertaintyRadii:
        raise NotImplementedError

    def predict_radii_detail(self, state: BEVObjectState) -> UncertaintyRadii:
        """Compute full ``UncertaintyRadii`` while guarding out-of-range states."""
        if state.is_out_of_range:
            return _ZERO_RADII
        return self._compute_in_range_radii(state)

    def predict_radii(self, state: BEVObjectState) -> tuple[float, float]:
        """Return calibrated 2D ellipse half-axes ``(r_x_m, r_y_m)`` in meters."""
        radii = self.predict_radii_detail(state)
        return (radii.r_x_m, radii.r_y_m)

    def apply_to_states(self, states: Sequence[BEVObjectState]) -> list[BEVObjectState]:
        """Return frame states updated with predicted ``(r_x_m, r_y_m)`` radii."""
        updated: list[BEVObjectState] = []
        for state in states:
            r_x, r_y = self.predict_radii(state)
            if state.r_x_m != r_x or state.r_y_m != r_y:
                updated.append(replace(state, r_x_m=r_x, r_y_m=r_y))
            else:
                updated.append(state)
        return updated


class DeterministicZeroCP(_BaseUncertaintyAdapter):
    """Deterministic baseline uncertainty adapter emitting zero radii for M0/M1."""

    def __init__(self, variant: DeterministicVariant = "M1") -> None:
        if variant not in ("M0", "M1"):
            raise SchemaValidationError(
                f"DeterministicZeroCP supports only ('M0', 'M1'), got {variant!r}."
            )
        self._variant = variant

    def _compute_in_range_radii(self, state: BEVObjectState) -> UncertaintyRadii:
        _ = state
        return _ZERO_RADII


class _StaticConformalCPBase(_BaseUncertaintyAdapter):
    """Shared implementation for static Split CP (M2) and Adaptive Distance CP (M3)."""

    def __init__(
        self,
        *,
        variant: Literal["M2", "M3"],
        scale_model: LocalScaleModel,
        q_hat_x: float,
        q_hat_y: float,
        q_hat_ellipse: float,
    ) -> None:
        for name, val in (
            ("q_hat_x", q_hat_x),
            ("q_hat_y", q_hat_y),
            ("q_hat_ellipse", q_hat_ellipse),
        ):
            if val <= 0.0:
                raise SchemaValidationError(f"'{name}' must be > 0.0, got {val}.")
        self._variant = variant
        self.scale_model = scale_model
        self.q_hat_x = float(q_hat_x)
        self.q_hat_y = float(q_hat_y)
        self.q_hat_ellipse = float(q_hat_ellipse)

    def _compute_in_range_radii(self, state: BEVObjectState) -> UncertaintyRadii:
        sigma_x, sigma_y = self.scale_model.evaluate_scalar(
            state.y_m,
            is_truncated=state.is_truncated,
        )
        r_x_marg = self.q_hat_x * sigma_x
        r_y_marg = self.q_hat_y * sigma_y
        return UncertaintyRadii(
            r_x_m=self.q_hat_ellipse * r_x_marg,
            r_y_m=self.q_hat_ellipse * r_y_marg,
            r_x_marginal_m=r_x_marg,
            r_y_marginal_m=r_y_marg,
            sigma_x_m=sigma_x,
            sigma_y_m=sigma_y,
        )


class SplitConformalCP(_StaticConformalCPBase):
    """Homoscedastic Split Conformal Prediction adapter (ablation variant ``M2``)."""

    def __init__(
        self,
        *,
        q_hat_x: float,
        q_hat_y: float,
        q_hat_ellipse: float,
        sigma_x_m: float = 1.0,
        sigma_y_m: float = 1.0,
    ) -> None:
        super().__init__(
            variant="M2",
            scale_model=LocalScaleModel.homoscedastic(sigma_x_m=sigma_x_m, sigma_y_m=sigma_y_m),
            q_hat_x=q_hat_x,
            q_hat_y=q_hat_y,
            q_hat_ellipse=q_hat_ellipse,
        )

    @classmethod
    def from_calibration_output(cls, calibration: SplitCPCalibrationOutput) -> SplitConformalCP:
        """Build ``SplitConformalCP`` from a homoscedastic ``SplitCPCalibrationOutput``."""
        sx, sy = calibration.scale_model.evaluate_scalar(10.0, is_truncated=False)
        return cls(
            q_hat_x=calibration.q_hat_x,
            q_hat_y=calibration.q_hat_y,
            q_hat_ellipse=calibration.q_hat_ellipse,
            sigma_x_m=sx,
            sigma_y_m=sy,
        )


class AdaptiveDistanceCP(_StaticConformalCPBase):
    """Distance-adaptive conformal uncertainty adapter (ablation variant ``M3``)."""

    def __init__(
        self,
        *,
        scale_model: LocalScaleModel,
        q_hat_x: float,
        q_hat_y: float,
        q_hat_ellipse: float,
    ) -> None:
        super().__init__(
            variant="M3",
            scale_model=scale_model,
            q_hat_x=q_hat_x,
            q_hat_y=q_hat_y,
            q_hat_ellipse=q_hat_ellipse,
        )

    @classmethod
    def from_cp_params(cls, params: CPCalibrationParams) -> AdaptiveDistanceCP:
        """Instantiate ``AdaptiveDistanceCP`` from calibrated ``CPCalibrationParams``."""
        return cls(
            scale_model=LocalScaleModel.from_cp_params(params),
            q_hat_x=params.q_hat_x,
            q_hat_y=params.q_hat_y,
            q_hat_ellipse=params.q_hat_ellipse,
        )

    @classmethod
    def from_calibration_output(cls, calibration: SplitCPCalibrationOutput) -> AdaptiveDistanceCP:
        """Instantiate ``AdaptiveDistanceCP`` directly from calibration output."""
        return cls(
            scale_model=calibration.scale_model,
            q_hat_x=calibration.q_hat_x,
            q_hat_y=calibration.q_hat_y,
            q_hat_ellipse=calibration.q_hat_ellipse,
        )

    @classmethod
    def from_artifacts(
        cls,
        *,
        cp_params_path: Path | str,
        homography_path: Path | str,
        cal_scores_path: Path | str | None = None,
    ) -> AdaptiveDistanceCP:
        """Load SHA-256 verified calibration artifacts into ``AdaptiveDistanceCP``."""
        params, _ = load_cp_artifacts(
            cp_params_path=cp_params_path,
            homography_path=homography_path,
            cal_scores_path=cal_scores_path,
        )
        return cls.from_cp_params(params)


class OnlineACIAdapter(_BaseUncertaintyAdapter):
    """Online Adaptive Conformal Inference adapter (ablation variant ``M4``)."""

    def __init__(self, engine: OnlineACIEngine) -> None:
        self._variant = "M4"
        self.engine = engine
        self._trace: list[ACITraceEntry] = []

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
    ) -> OnlineACIAdapter:
        """Create ``OnlineACIAdapter`` from validated parameters and sorted cal scores."""
        engine = OnlineACIEngine.from_cp_params(
            params,
            score_bank,
            uncertainty_config=uncertainty_config,
            feedback_mode=feedback_mode,
            min_kalman_track_age=min_kalman_track_age,
            extreme_safety_multiplier=extreme_safety_multiplier,
        )
        return cls(engine)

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
    ) -> OnlineACIAdapter:
        """Load SHA-256 verified artifacts into ``OnlineACIAdapter``."""
        engine = OnlineACIEngine.from_artifacts(
            cp_params_path=cp_params_path,
            homography_path=homography_path,
            cal_scores_path=cal_scores_path,
            uncertainty_config=uncertainty_config,
            feedback_mode=feedback_mode,
            min_kalman_track_age=min_kalman_track_age,
            extreme_safety_multiplier=extreme_safety_multiplier,
        )
        return cls(engine)

    @property
    def trace(self) -> tuple[ACITraceEntry, ...]:
        """Chronological log of per-frame ACI threshold updates across the run."""
        return tuple(self._trace)

    def clear_trace(self) -> None:
        """Clear accumulated trace entries before a new ablation experiment."""
        self._trace.clear()

    def reset(self) -> None:
        """Reset adaptive ``alpha_t`` back to ``alpha_target`` on sequence/split change."""
        self.engine.reset()

    def _compute_in_range_radii(self, state: BEVObjectState) -> UncertaintyRadii:
        return self.engine.predict_radii(state.y_m, is_truncated=state.is_truncated)

    def _record_update(
        self,
        *,
        sequence_id: str,
        frame_id: int,
        timestamp_s: float,
        result: ACIUpdateResult,
    ) -> ACIUpdateResult:
        self._trace.append(
            ACITraceEntry(
                sequence_id=sequence_id,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                alpha_t_before=result.alpha_before,
                alpha_t_after=result.alpha_after,
                num_validated=result.num_validated_samples,
                mean_err_t=result.frame_error_rate,
                q_x_t=result.q_x_before,
                q_y_t=result.q_y_before,
                q_ellipse_t=result.q_ellipse_before,
                hit_extreme_safety_cap=result.hit_extreme_safety_cap,
            )
        )
        return result

    def update_after_frame_matches(
        self,
        *,
        sequence_id: str,
        frame_id: int,
        timestamp_s: float,
        matches: Sequence[MatchedPair],
        radii_by_pred_index: Mapping[int, UncertaintyRadii],
    ) -> ACIUpdateResult:
        """Causally update ``alpha_t -> alpha_{t+1}`` after evaluating frame ``t``."""
        if self.engine.feedback_mode != "supervised_gt":
            raise SchemaValidationError(
                "update_after_frame_matches requires feedback_mode='supervised_gt', got "
                f"'{self.engine.feedback_mode}'."
            )
        samples = build_supervised_feedback_from_matches(matches, radii_by_pred_index)
        result = self.engine.update_frame(samples)
        return self._record_update(
            sequence_id=sequence_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            result=result,
        )

    def update_after_kalman_steps(
        self,
        *,
        sequence_id: str,
        frame_id: int,
        timestamp_s: float,
        items: Sequence[tuple[KalmanStepResult, int, UncertaintyRadii]],
    ) -> ACIUpdateResult:
        """Causally update ``alpha_t`` from 1-step Kalman innovations (GT-free live mode)."""
        if self.engine.feedback_mode != "kalman_innovation":
            raise SchemaValidationError(
                "update_after_kalman_steps requires feedback_mode='kalman_innovation', got "
                f"'{self.engine.feedback_mode}'."
            )
        samples = build_innovation_feedback_from_kalman(items)
        result = self.engine.update_frame(samples)
        return self._record_update(
            sequence_id=sequence_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            result=result,
        )


def create_uncertainty_adapter(
    variant: AblationVariant,
    *,
    cp_params: CPCalibrationParams | None = None,
    score_bank: CalibrationScoreBank | None = None,
    m2_calibration: SplitCPCalibrationOutput | None = None,
    uncertainty_config: UncertaintyConfig | None = None,
    feedback_mode: ACIFeedbackMode = "supervised_gt",
) -> IUncertaintyModel:
    """Instantiate the matching ``IUncertaintyModel`` adapter for ``M0``..``M4``."""
    if variant in ("M0", "M1"):
        return DeterministicZeroCP(variant)
    if variant == "M2":
        if m2_calibration is None:
            raise SchemaValidationError(
                "Ablation variant 'M2' requires homoscedastic 'm2_calibration' from cal split."
            )
        return SplitConformalCP.from_calibration_output(m2_calibration)
    if variant == "M3":
        if cp_params is None:
            raise SchemaValidationError("Ablation variant 'M3' requires 'cp_params'.")
        return AdaptiveDistanceCP.from_cp_params(cp_params)
    if variant == "M4":
        if cp_params is None or score_bank is None:
            raise SchemaValidationError(
                "Ablation variant 'M4' requires both 'cp_params' and 'score_bank'."
            )
        return OnlineACIAdapter.from_cp_params(
            cp_params,
            score_bank,
            uncertainty_config=uncertainty_config,
            feedback_mode=feedback_mode,
        )
    raise SchemaValidationError(f"Unsupported ablation variant {variant!r}.")


__all__ = [
    "ACITraceEntry",
    "AdaptiveDistanceCP",
    "DeterministicVariant",
    "DeterministicZeroCP",
    "IUncertaintyModel",
    "OnlineACIAdapter",
    "SplitConformalCP",
    "create_uncertainty_adapter",
]
