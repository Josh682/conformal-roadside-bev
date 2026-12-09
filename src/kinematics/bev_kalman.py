"""2D constant-velocity BEV Kalman filter and sliding-window velocity estimator.

Implements F3 (actual-timestamp ``dt`` transitions, depth-dependent measurement
noise, velocity/acceleration spike rejection, sliding-window velocity smoothing,
track coasting timeout, and per-sequence tracker reset).
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
import numpy.typing as npt

from src.config import KinematicsConfig
from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    CLASS_PHYSICAL_RADIUS_M,
    AblationVariant,
    BEVObjectState,
)
from src.exceptions import NonMonotonicTimestampError, SchemaValidationError
from src.geometry.homography import ProjectedDetection

DEFAULT_WINDOW_SIZE_K: Final[int] = 5
DEFAULT_V_MAX_MS: Final[float] = 42.0
DEFAULT_A_MAX_MS2: Final[float] = 15.0
DEFAULT_MAX_COAST_FRAMES: Final[int] = 5
DEFAULT_MAX_COAST_AGE_S: Final[float] = 0.5
DEFAULT_SIGMA_R_X_M: Final[float] = 0.25
DEFAULT_SIGMA_R_Y_M: Final[float] = 0.35
DEPTH_NOISE_SLOPE: Final[float] = 0.04
DEFAULT_PROCESS_ACCEL_STD_MS2: Final[float] = 2.5
MIN_VELOCITY_WINDOW_DT_S: Final[float] = 1e-4
_COAST_AGE_EPS_S: Final[float] = 1e-9

_H_OBS: Final[npt.NDArray[np.float64]] = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    dtype=np.float64,
)
_I_4: Final[npt.NDArray[np.float64]] = np.eye(4, dtype=np.float64)

RejectionReason = Literal["velocity_spike", "accel_spike", "coasting"]


@dataclass(frozen=True, slots=True)
class BEVObservation:
    """Single-frame projected BEV observation fed into :class:`BEVKinematicTracker`."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    track_id: int
    class_name: str
    u_px: float
    v_px: float
    x_m: float
    y_m: float
    is_truncated: bool
    is_out_of_range: bool
    r_x_m: float = 0.0
    r_y_m: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if (
            isinstance(self.frame_id, bool)
            or not isinstance(self.frame_id, int)
            or self.frame_id < 0
        ):
            raise SchemaValidationError(
                f"'frame_id' must be an integer >= 0, got {self.frame_id!r}."
            )
        if (
            isinstance(self.timestamp_s, bool)
            or not isinstance(self.timestamp_s, (int, float))
            or not math.isfinite(float(self.timestamp_s))
        ):
            raise SchemaValidationError(f"'timestamp_s' must be finite, got {self.timestamp_s!r}.")
        if (
            isinstance(self.track_id, bool)
            or not isinstance(self.track_id, int)
            or self.track_id < -1
        ):
            raise SchemaValidationError(
                f"'track_id' must be an integer >= -1, got {self.track_id!r}."
            )
        if self.class_name not in CLASS_PHYSICAL_RADIUS_M:
            raise SchemaValidationError(
                f"Unknown 'class_name' '{self.class_name}'; expected one of "
                f"{sorted(CLASS_PHYSICAL_RADIUS_M)}."
            )
        for name, val in (
            ("u_px", self.u_px),
            ("v_px", self.v_px),
            ("r_x_m", self.r_x_m),
            ("r_y_m", self.r_y_m),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise SchemaValidationError(f"'{name}' must be finite, got {val!r}.")
        if float(self.r_x_m) < 0.0 or float(self.r_y_m) < 0.0:
            raise SchemaValidationError(
                f"Uncertainty radii must be >= 0.0, got ({self.r_x_m}, {self.r_y_m})."
            )
        if not isinstance(self.is_truncated, bool) or not isinstance(self.is_out_of_range, bool):
            raise SchemaValidationError("'is_truncated' and 'is_out_of_range' must be booleans.")
        if not self.is_out_of_range:
            for name, val in (("x_m", self.x_m), ("y_m", self.y_m)):
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise SchemaValidationError(
                        f"In-range observation requires finite '{name}', got {val!r}."
                    )

    @classmethod
    def from_projected_detection(
        cls,
        projected: ProjectedDetection,
        *,
        r_x_m: float = 0.0,
        r_y_m: float = 0.0,
    ) -> BEVObservation:
        """Convert a :class:`ProjectedDetection` from M2.1 into a kinematic observation."""
        det = projected.detection
        return cls(
            sequence_id=det.sequence_id,
            frame_id=det.frame_id,
            timestamp_s=det.timestamp_s,
            track_id=det.track_id,
            class_name=det.class_name,
            u_px=projected.u_px,
            v_px=projected.v_px,
            x_m=projected.x_m,
            y_m=projected.y_m,
            is_truncated=projected.is_truncated,
            is_out_of_range=projected.is_out_of_range,
            r_x_m=r_x_m,
            r_y_m=r_y_m,
        )


@dataclass(frozen=True, slots=True)
class KalmanStepResult:
    """Diagnostic output from a single track update or coasting prediction step."""

    x_m: float
    y_m: float
    vx_ms: float
    vy_ms: float
    missed_frames: int
    measurement_accepted: bool
    rejected_reason: RejectionReason | None
    innovation_xy_m: tuple[float, float] | None
    innovation_cov_diag: tuple[float, float] | None


def build_transition_matrix(dt_s: float) -> npt.NDArray[np.float64]:
    """Construct the constant-velocity transition matrix ``F(dt)``."""
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise NonMonotonicTimestampError(f"Transition dt_s must be > 0, got {dt_s!r}.")
    dt = float(dt_s)
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_process_noise_matrix(
    dt_s: float,
    process_accel_std_ms2: float = DEFAULT_PROCESS_ACCEL_STD_MS2,
) -> npt.NDArray[np.float64]:
    """Construct continuous white-noise acceleration process covariance ``Q(dt)``."""
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise NonMonotonicTimestampError(f"Process noise dt_s must be > 0, got {dt_s!r}.")
    dt = float(dt_s)
    dt2 = dt * dt
    dt3 = 0.5 * dt2 * dt
    dt4 = 0.25 * dt2 * dt2
    q_var = float(process_accel_std_ms2) ** 2
    return q_var * np.array(
        [
            [dt4, 0.0, dt3, 0.0],
            [0.0, dt4, 0.0, dt3],
            [dt3, 0.0, dt2, 0.0],
            [0.0, dt3, 0.0, dt2],
        ],
        dtype=np.float64,
    )


def build_measurement_noise_matrix(
    y_raw_m: float,
    sigma_r_x_m: float = DEFAULT_SIGMA_R_X_M,
    sigma_r_y_m: float = DEFAULT_SIGMA_R_Y_M,
) -> npt.NDArray[np.float64]:
    """Construct depth-scaled measurement covariance ``R_t`` per Spec 02 Section 3.1."""
    depth_scale = 1.0 + DEPTH_NOISE_SLOPE * max(0.0, float(y_raw_m))
    var_x = float(sigma_r_x_m) ** 2
    var_y = (float(sigma_r_y_m) * depth_scale) ** 2
    return np.array([[var_x, 0.0], [0.0, var_y]], dtype=np.float64)


class BEVKalmanTrack:
    """Single-object 2D constant-velocity Kalman filter and sliding-window smoother."""

    def __init__(
        self,
        *,
        track_id: int,
        class_name: str,
        x_m: float,
        y_m: float,
        timestamp_s: float,
        u_px: float,
        v_px: float,
        is_truncated: bool = False,
        r_x_m: float = 0.0,
        r_y_m: float = 0.0,
        use_kalman: bool = True,
        window_size_k: int = DEFAULT_WINDOW_SIZE_K,
        v_max_ms: float = DEFAULT_V_MAX_MS,
        a_max_ms2: float = DEFAULT_A_MAX_MS2,
        max_coast_frames: int = DEFAULT_MAX_COAST_FRAMES,
        max_coast_age_s: float = DEFAULT_MAX_COAST_AGE_S,
        sigma_r_x_m: float = DEFAULT_SIGMA_R_X_M,
        sigma_r_y_m: float = DEFAULT_SIGMA_R_Y_M,
        process_accel_std_ms2: float = DEFAULT_PROCESS_ACCEL_STD_MS2,
    ) -> None:
        if use_kalman and not (5 <= window_size_k <= 10):
            raise SchemaValidationError(
                f"System Invariant #5 requires 5 <= window_size_k <= 10, got {window_size_k}."
            )
        if not use_kalman and window_size_k < 2:
            raise SchemaValidationError(
                f"M0 sliding window requires window_size_k >= 2, got {window_size_k}."
            )
        self.track_id = track_id
        self.class_name = class_name
        self.use_kalman = use_kalman
        self.window_size_k = 2 if not use_kalman else window_size_k
        self.v_max_ms = float(v_max_ms)
        self.a_max_ms2 = float(a_max_ms2)
        self.max_coast_frames = int(max_coast_frames)
        self.max_coast_age_s = float(max_coast_age_s)
        self.sigma_r_x_m = float(sigma_r_x_m)
        self.sigma_r_y_m = float(sigma_r_y_m)
        self.process_accel_std_ms2 = float(process_accel_std_ms2)

        self.state_z: npt.NDArray[np.float64] = np.array(
            [float(x_m), float(y_m), 0.0, 0.0], dtype=np.float64
        )
        r_init = build_measurement_noise_matrix(y_m, self.sigma_r_x_m, self.sigma_r_y_m)
        self.cov_p: npt.NDArray[np.float64] = np.diag(
            [float(r_init[0, 0]), float(r_init[1, 1]), 100.0, 100.0]
        )
        self.history: deque[tuple[float, float, float]] = deque(
            [(float(x_m), float(y_m), float(timestamp_s))],
            maxlen=self.window_size_k,
        )
        self.last_timestamp_s = float(timestamp_s)
        self.last_seen_timestamp_s = float(timestamp_s)
        self.last_seen_xy: tuple[float, float] = (float(x_m), float(y_m))
        self.last_u_px = float(u_px)
        self.last_v_px = float(v_px)
        self.last_is_truncated = bool(is_truncated)
        self.last_r_x_m = float(r_x_m)
        self.last_r_y_m = float(r_y_m)
        self.missed_frames: int = 0
        self.total_updates: int = 1
        self.has_velocity_estimate: bool = False
        self.vx_ms: float = 0.0
        self.vy_ms: float = 0.0

    def _update_sliding_velocity(self) -> tuple[float, float]:
        """Recompute smoothed velocity over the stored ``(x_hat, y_hat, t)`` window."""
        if len(self.history) < 2:
            self.vx_ms = 0.0
            self.vy_ms = 0.0
            return (0.0, 0.0)
        x_old, y_old, t_old = self.history[0]
        x_new, y_new, t_new = self.history[-1]
        dt_win = t_new - t_old
        if dt_win <= MIN_VELOCITY_WINDOW_DT_S:
            self.vx_ms = 0.0
            self.vy_ms = 0.0
            return (0.0, 0.0)
        self.vx_ms = (x_new - x_old) / dt_win
        self.vy_ms = (y_new - y_old) / dt_win
        return (self.vx_ms, self.vy_ms)

    def _predict_state(
        self, dt_s: float
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Run constant-velocity Kalman prediction for actual elapsed ``dt_s``."""
        f_mat = build_transition_matrix(dt_s)
        q_mat = build_process_noise_matrix(dt_s, self.process_accel_std_ms2)
        z_pred = f_mat @ self.state_z
        p_pred = f_mat @ self.cov_p @ f_mat.T + q_mat
        return z_pred, p_pred

    def step_observation(
        self,
        x_raw_m: float,
        y_raw_m: float,
        timestamp_s: float,
        *,
        u_px: float,
        v_px: float,
        class_name: str | None = None,
        is_truncated: bool = False,
        r_x_m: float | None = None,
        r_y_m: float | None = None,
    ) -> KalmanStepResult:
        """Advance track state with a new measurement at actual ``timestamp_s``."""
        t_now = float(timestamp_s)
        dt = t_now - self.last_timestamp_s
        if not math.isfinite(dt) or dt <= 0.0:
            raise NonMonotonicTimestampError(
                f"Track {self.track_id} received non-monotonic timestamp: "
                f"prev={self.last_timestamp_s}, curr={t_now} (dt={dt})."
            )
        if class_name is not None:
            self.class_name = class_name
        if r_x_m is not None:
            self.last_r_x_m = float(r_x_m)
        if r_y_m is not None:
            self.last_r_y_m = float(r_y_m)

        x_meas = float(x_raw_m)
        y_meas = float(y_raw_m)

        if not self.use_kalman:
            # M0 baseline: raw un-filtered position + 1-step differencing (k=2)
            self.state_z = np.array([x_meas, y_meas, 0.0, 0.0], dtype=np.float64)
            self.history.append((x_meas, y_meas, t_now))
            vx, vy = self._update_sliding_velocity()
            self.state_z[2] = vx
            self.state_z[3] = vy
            self.missed_frames = 0
            self.last_timestamp_s = t_now
            self.last_seen_timestamp_s = t_now
            self.last_seen_xy = (x_meas, y_meas)
            self.last_u_px = float(u_px)
            self.last_v_px = float(v_px)
            self.last_is_truncated = bool(is_truncated)
            self.has_velocity_estimate = True
            return KalmanStepResult(
                x_m=x_meas,
                y_m=y_meas,
                vx_ms=vx,
                vy_ms=vy,
                missed_frames=0,
                measurement_accepted=True,
                rejected_reason=None,
                innovation_xy_m=(0.0, 0.0),
                innovation_cov_diag=None,
            )

        # M1-M4: Spike gating against previous filtered position & smoothed velocity
        v_cand_x = (x_meas - float(self.state_z[0])) / dt
        v_cand_y = (y_meas - float(self.state_z[1])) / dt
        speed_cand = math.hypot(v_cand_x, v_cand_y)

        a_cand_x = (v_cand_x - self.vx_ms) / dt
        a_cand_y = (v_cand_y - self.vy_ms) / dt
        accel_cand = math.hypot(a_cand_x, a_cand_y)

        is_vel_spike = speed_cand > self.v_max_ms
        is_acc_spike = self.has_velocity_estimate and (accel_cand > self.a_max_ms2)

        z_pred, p_pred = self._predict_state(dt)

        if is_vel_spike or is_acc_spike:
            self.state_z = z_pred
            self.cov_p = 0.5 * (p_pred + p_pred.T)
            self.missed_frames += 1
            self.last_timestamp_s = t_now
            x_hat = float(self.state_z[0])
            y_hat = float(self.state_z[1])
            self.history.append((x_hat, y_hat, t_now))
            vx, vy = self._update_sliding_velocity()
            reason: RejectionReason = "velocity_spike" if is_vel_spike else "accel_spike"
            return KalmanStepResult(
                x_m=x_hat,
                y_m=y_hat,
                vx_ms=vx,
                vy_ms=vy,
                missed_frames=self.missed_frames,
                measurement_accepted=False,
                rejected_reason=reason,
                innovation_xy_m=None,
                innovation_cov_diag=None,
            )

        r_mat = build_measurement_noise_matrix(y_meas, self.sigma_r_x_m, self.sigma_r_y_m)
        if not self.has_velocity_estimate:
            # Two-point velocity initiation prevents first-step Kalman lag
            dt_seen = t_now - self.last_seen_timestamp_s
            v_init_x = (x_meas - self.last_seen_xy[0]) / dt_seen
            v_init_y = (y_meas - self.last_seen_xy[1]) / dt_seen
            self.state_z = np.array([x_meas, y_meas, v_init_x, v_init_y], dtype=np.float64)
            self.cov_p = np.diag(
                [
                    float(r_mat[0, 0]),
                    float(r_mat[1, 1]),
                    2.0 * float(r_mat[0, 0]) / (dt_seen * dt_seen),
                    2.0 * float(r_mat[1, 1]) / (dt_seen * dt_seen),
                ]
            )
            innov_xy = (0.0, 0.0)
            s_diag = (float(r_mat[0, 0]), float(r_mat[1, 1]))
            self.has_velocity_estimate = True
        else:
            y_obs = np.array([x_meas, y_meas], dtype=np.float64)
            innov = y_obs - (_H_OBS @ z_pred)
            s_mat = _H_OBS @ p_pred @ _H_OBS.T + r_mat
            k_gain = np.linalg.solve(s_mat.T, (_H_OBS @ p_pred.T)).T
            self.state_z = z_pred + (k_gain @ innov)
            i_kh = _I_4 - (k_gain @ _H_OBS)
            cov_joseph = (i_kh @ p_pred @ i_kh.T) + (k_gain @ r_mat @ k_gain.T)
            self.cov_p = 0.5 * (cov_joseph + cov_joseph.T)
            innov_xy = (float(innov[0]), float(innov[1]))
            s_diag = (float(s_mat[0, 0]), float(s_mat[1, 1]))

        self.missed_frames = 0
        self.total_updates += 1
        self.last_timestamp_s = t_now
        self.last_seen_timestamp_s = t_now
        self.last_seen_xy = (x_meas, y_meas)
        self.last_u_px = float(u_px)
        self.last_v_px = float(v_px)
        self.last_is_truncated = bool(is_truncated)

        x_hat = float(self.state_z[0])
        y_hat = float(self.state_z[1])
        self.history.append((x_hat, y_hat, t_now))
        vx, vy = self._update_sliding_velocity()
        return KalmanStepResult(
            x_m=x_hat,
            y_m=y_hat,
            vx_ms=vx,
            vy_ms=vy,
            missed_frames=0,
            measurement_accepted=True,
            rejected_reason=None,
            innovation_xy_m=innov_xy,
            innovation_cov_diag=s_diag,
        )

    def coast(self, timestamp_s: float) -> KalmanStepResult:
        """Advance track without a detection via constant-velocity prediction."""
        t_now = float(timestamp_s)
        dt = t_now - self.last_timestamp_s
        if not math.isfinite(dt) or dt <= 0.0:
            raise NonMonotonicTimestampError(
                f"Track {self.track_id} received non-monotonic coast timestamp: "
                f"prev={self.last_timestamp_s}, curr={t_now} (dt={dt})."
            )
        if self.use_kalman:
            z_pred, p_pred = self._predict_state(dt)
            self.state_z = z_pred
            self.cov_p = 0.5 * (p_pred + p_pred.T)

        self.missed_frames += 1
        self.last_timestamp_s = t_now
        x_hat = float(self.state_z[0])
        y_hat = float(self.state_z[1])
        self.history.append((x_hat, y_hat, t_now))
        vx, vy = self._update_sliding_velocity()
        return KalmanStepResult(
            x_m=x_hat,
            y_m=y_hat,
            vx_ms=vx,
            vy_ms=vy,
            missed_frames=self.missed_frames,
            measurement_accepted=False,
            rejected_reason="coasting",
            innovation_xy_m=None,
            innovation_cov_diag=None,
        )

    def is_expired(self, current_timestamp_s: float) -> bool:
        """Return True if track exceeded ``max_coast_frames`` or ``max_coast_age_s``."""
        age_since_seen = float(current_timestamp_s) - self.last_seen_timestamp_s
        return (self.missed_frames > self.max_coast_frames) or (
            age_since_seen > self.max_coast_age_s + _COAST_AGE_EPS_S
        )


def _is_within_bev_bounds(x_m: float, y_m: float) -> bool:
    """Return True if finite coordinates fall inside calibrated BEV bounds."""
    return (
        math.isfinite(x_m)
        and math.isfinite(y_m)
        and (0.0 <= y_m <= BEV_Y_MAX_M)
        and (abs(x_m) <= BEV_X_ABS_MAX_M)
    )


class BEVKinematicTracker:
    """Per-sequence multi-object BEV Kalman tracker and velocity smoother."""

    def __init__(
        self,
        *,
        use_kalman: bool = True,
        window_size_k: int = DEFAULT_WINDOW_SIZE_K,
        v_max_ms: float = DEFAULT_V_MAX_MS,
        a_max_ms2: float = DEFAULT_A_MAX_MS2,
        max_coast_frames: int = DEFAULT_MAX_COAST_FRAMES,
        max_coast_age_s: float = DEFAULT_MAX_COAST_AGE_S,
        sigma_r_x_m: float = DEFAULT_SIGMA_R_X_M,
        sigma_r_y_m: float = DEFAULT_SIGMA_R_Y_M,
        process_accel_std_ms2: float = DEFAULT_PROCESS_ACCEL_STD_MS2,
    ) -> None:
        if use_kalman and not (5 <= window_size_k <= 10):
            raise SchemaValidationError(
                f"System Invariant #5 requires 5 <= window_size_k <= 10, got {window_size_k}."
            )
        if not use_kalman and window_size_k < 2:
            raise SchemaValidationError(
                f"M0 sliding window requires window_size_k >= 2, got {window_size_k}."
            )
        if v_max_ms <= 0.0 or a_max_ms2 <= 0.0 or max_coast_frames < 1 or max_coast_age_s <= 0.0:
            raise SchemaValidationError("Kinematic thresholds must all be strictly positive.")

        self.use_kalman = use_kalman
        self.window_size_k = 2 if not use_kalman else window_size_k
        self.v_max_ms = float(v_max_ms)
        self.a_max_ms2 = float(a_max_ms2)
        self.max_coast_frames = int(max_coast_frames)
        self.max_coast_age_s = float(max_coast_age_s)
        self.sigma_r_x_m = float(sigma_r_x_m)
        self.sigma_r_y_m = float(sigma_r_y_m)
        self.process_accel_std_ms2 = float(process_accel_std_ms2)

        self._tracks: dict[int, BEVKalmanTrack] = {}
        self._last_steps: dict[int, tuple[KalmanStepResult, int]] = {}
        self._active_sequence_id: str | None = None
        self._last_timestamp_s: float | None = None

    @classmethod
    def from_config(
        cls,
        config: KinematicsConfig,
        *,
        variant: AblationVariant = "M1",
        max_coast_age_s: float = DEFAULT_MAX_COAST_AGE_S,
        sigma_r_x_m: float = DEFAULT_SIGMA_R_X_M,
        sigma_r_y_m: float = DEFAULT_SIGMA_R_Y_M,
        process_accel_std_ms2: float = DEFAULT_PROCESS_ACCEL_STD_MS2,
    ) -> BEVKinematicTracker:
        """Instantiate tracker from validated :class:`KinematicsConfig` and ablation mode."""
        use_kalman = variant != "M0"
        window_k = 2 if not use_kalman else config.window_size_k
        return cls(
            use_kalman=use_kalman,
            window_size_k=window_k,
            v_max_ms=config.v_max_ms,
            a_max_ms2=config.a_max_ms2,
            max_coast_frames=config.max_coast_frames,
            max_coast_age_s=max_coast_age_s,
            sigma_r_x_m=sigma_r_x_m,
            sigma_r_y_m=sigma_r_y_m,
            process_accel_std_ms2=process_accel_std_ms2,
        )

    def reset(self) -> None:
        """Clear all active Kalman tracks and timestamp state."""
        self._tracks.clear()
        self._last_steps.clear()
        self._active_sequence_id = None
        self._last_timestamp_s = None

    @property
    def last_kalman_steps(self) -> dict[int, tuple[KalmanStepResult, int]]:
        """Return mapping ``track_id -> (KalmanStepResult, total_updates)`` for last frame."""
        return dict(self._last_steps)

    @property
    def active_sequence_id(self) -> str | None:
        """Currently tracked ``sequence_id``, or ``None`` if reset."""
        return self._active_sequence_id

    @property
    def active_track_ids(self) -> tuple[int, ...]:
        """Sorted active ``track_id`` values in memory."""
        return tuple(sorted(self._tracks.keys()))

    def get_track(self, track_id: int) -> BEVKalmanTrack | None:
        """Return internal track state for diagnostics/testing, or ``None``."""
        return self._tracks.get(track_id)

    def update_frame(
        self,
        sequence_id: str,
        frame_id: int,
        timestamp_s: float,
        observations: Sequence[BEVObservation],
    ) -> list[BEVObjectState]:
        """Update kinematic tracks for one ``(sequence_id, frame_id)`` frame.

        Automatically resets internal tracks when ``sequence_id`` changes.
        Enforces strict timestamp monotonicity (``dt > 0``) within a sequence.
        """
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise SchemaValidationError(f"'frame_id' must be an int >= 0, got {frame_id!r}.")
        t_now = float(timestamp_s)
        if not math.isfinite(t_now):
            raise SchemaValidationError(f"'timestamp_s' must be finite, got {timestamp_s!r}.")

        if self._active_sequence_id is not None and sequence_id != self._active_sequence_id:
            self.reset()

        if self._last_timestamp_s is not None and t_now <= self._last_timestamp_s:
            raise NonMonotonicTimestampError(
                f"Non-monotonic frame timestamp in '{sequence_id}' at frame_id={frame_id}: "
                f"prev={self._last_timestamp_s}, curr={t_now}."
            )

        self._last_steps.clear()
        seen_track_ids: set[int] = set()
        for obs in observations:
            if obs.sequence_id != sequence_id or obs.frame_id != frame_id:
                raise SchemaValidationError(
                    "Composite key mismatch in BEVObservation: "
                    f"expected ({sequence_id!r}, {frame_id}), "
                    f"got ({obs.sequence_id!r}, {obs.frame_id})."
                )
            if abs(obs.timestamp_s - t_now) > 1e-9:
                raise SchemaValidationError(
                    f"Observation timestamp {obs.timestamp_s} mismatches frame timestamp {t_now}."
                )
            if obs.track_id >= 0:
                if obs.track_id in seen_track_ids:
                    raise SchemaValidationError(
                        f"Duplicate active track_id={obs.track_id} in frame "
                        f"({sequence_id!r}, {frame_id})."
                    )
                seen_track_ids.add(obs.track_id)

        # Prune age-expired tracks before processing reappearing track IDs
        expired_by_age = [
            tid for tid, trk in self._tracks.items() if trk.is_expired(t_now)
        ]
        for tid in expired_by_age:
            del self._tracks[tid]

        emitted: list[BEVObjectState] = []
        observed_in_range_ids: set[int] = set()

        for obs in observations:
            if (
                obs.is_out_of_range
                or obs.track_id == -1
                or not _is_within_bev_bounds(obs.x_m, obs.y_m)
            ):
                emitted.append(
                    BEVObjectState(
                        sequence_id=sequence_id,
                        frame_id=frame_id,
                        timestamp_s=t_now,
                        track_id=obs.track_id,
                        class_name=obs.class_name,
                        u_px=obs.u_px,
                        v_px=obs.v_px,
                        x_m=obs.x_m,
                        y_m=obs.y_m,
                        vx_ms=0.0,
                        vy_ms=0.0,
                        r_x_m=obs.r_x_m,
                        r_y_m=obs.r_y_m,
                        is_truncated=obs.is_truncated,
                        is_out_of_range=True,
                        missed_frames=0,
                    )
                )
                continue

            observed_in_range_ids.add(obs.track_id)
            track = self._tracks.get(obs.track_id)
            if track is None:
                track = BEVKalmanTrack(
                    track_id=obs.track_id,
                    class_name=obs.class_name,
                    x_m=obs.x_m,
                    y_m=obs.y_m,
                    timestamp_s=t_now,
                    u_px=obs.u_px,
                    v_px=obs.v_px,
                    is_truncated=obs.is_truncated,
                    r_x_m=obs.r_x_m,
                    r_y_m=obs.r_y_m,
                    use_kalman=self.use_kalman,
                    window_size_k=self.window_size_k,
                    v_max_ms=self.v_max_ms,
                    a_max_ms2=self.a_max_ms2,
                    max_coast_frames=self.max_coast_frames,
                    max_coast_age_s=self.max_coast_age_s,
                    sigma_r_x_m=self.sigma_r_x_m,
                    sigma_r_y_m=self.sigma_r_y_m,
                    process_accel_std_ms2=self.process_accel_std_ms2,
                )
                self._tracks[obs.track_id] = track
                emitted.append(
                    BEVObjectState(
                        sequence_id=sequence_id,
                        frame_id=frame_id,
                        timestamp_s=t_now,
                        track_id=track.track_id,
                        class_name=track.class_name,
                        u_px=track.last_u_px,
                        v_px=track.last_v_px,
                        x_m=float(track.state_z[0]),
                        y_m=float(track.state_z[1]),
                        vx_ms=0.0,
                        vy_ms=0.0,
                        r_x_m=track.last_r_x_m,
                        r_y_m=track.last_r_y_m,
                        is_truncated=track.last_is_truncated,
                        is_out_of_range=False,
                        missed_frames=0,
                    )
                )
            else:
                step = track.step_observation(
                    obs.x_m,
                    obs.y_m,
                    t_now,
                    u_px=obs.u_px,
                    v_px=obs.v_px,
                    class_name=obs.class_name,
                    is_truncated=obs.is_truncated,
                    r_x_m=obs.r_x_m,
                    r_y_m=obs.r_y_m,
                )
                if track.is_expired(t_now):
                    del self._tracks[obs.track_id]
                    continue
                self._last_steps[track.track_id] = (step, track.total_updates)
                emitted.append(
                    BEVObjectState(
                        sequence_id=sequence_id,
                        frame_id=frame_id,
                        timestamp_s=t_now,
                        track_id=track.track_id,
                        class_name=track.class_name,
                        u_px=track.last_u_px,
                        v_px=track.last_v_px,
                        x_m=step.x_m,
                        y_m=step.y_m,
                        vx_ms=step.vx_ms,
                        vy_ms=step.vy_ms,
                        r_x_m=track.last_r_x_m,
                        r_y_m=track.last_r_y_m,
                        is_truncated=track.last_is_truncated,
                        is_out_of_range=not _is_within_bev_bounds(step.x_m, step.y_m),
                        missed_frames=step.missed_frames,
                    )
                )

        # Coast unseen active tracks
        unseen_ids = [tid for tid in self._tracks if tid not in observed_in_range_ids]
        for tid in unseen_ids:
            track = self._tracks[tid]
            if not self.use_kalman:
                track.missed_frames += 1
                if track.is_expired(t_now):
                    del self._tracks[tid]
                continue

            step = track.coast(t_now)
            if track.is_expired(t_now):
                del self._tracks[tid]
                continue
            emitted.append(
                BEVObjectState(
                    sequence_id=sequence_id,
                    frame_id=frame_id,
                    timestamp_s=t_now,
                    track_id=track.track_id,
                    class_name=track.class_name,
                    u_px=track.last_u_px,
                    v_px=track.last_v_px,
                    x_m=step.x_m,
                    y_m=step.y_m,
                    vx_ms=step.vx_ms,
                    vy_ms=step.vy_ms,
                    r_x_m=track.last_r_x_m,
                    r_y_m=track.last_r_y_m,
                    is_truncated=track.last_is_truncated,
                    is_out_of_range=not _is_within_bev_bounds(step.x_m, step.y_m),
                    missed_frames=step.missed_frames,
                )
            )

        self._active_sequence_id = sequence_id
        self._last_timestamp_s = t_now
        emitted.sort(key=lambda obj: obj.track_id)
        return emitted


__all__ = [
    "DEFAULT_A_MAX_MS2",
    "DEFAULT_MAX_COAST_AGE_S",
    "DEFAULT_MAX_COAST_FRAMES",
    "DEFAULT_PROCESS_ACCEL_STD_MS2",
    "DEFAULT_SIGMA_R_X_M",
    "DEFAULT_SIGMA_R_Y_M",
    "DEFAULT_V_MAX_MS",
    "DEFAULT_WINDOW_SIZE_K",
    "DEPTH_NOISE_SLOPE",
    "MIN_VELOCITY_WINDOW_DT_S",
    "BEVKalmanTrack",
    "BEVKinematicTracker",
    "BEVObservation",
    "KalmanStepResult",
    "RejectionReason",
    "build_measurement_noise_matrix",
    "build_process_noise_matrix",
    "build_transition_matrix",
]
