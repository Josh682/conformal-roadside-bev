"""Synthetic unit and integration tests for M2.2 BEV Kalman and Minkowski CPA/TTC."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import load_experiments_config
from src.contracts import BEVObjectState, Detection2D
from src.exceptions import NonMonotonicTimestampError, SchemaValidationError
from src.geometry.homography import calibrate_homography, project_detections_to_bev
from src.kinematics.bev_kalman import (
    BEVKalmanTrack,
    BEVKinematicTracker,
    BEVObservation,
    build_measurement_noise_matrix,
    build_transition_matrix,
)
from src.kinematics.ttc_cpa import (
    classify_conflict_risk,
    compute_minkowski_ttc_interval,
    evaluate_frame_conflicts,
    evaluate_frame_conflicts_from_config,
    evaluate_pair_conflict,
)


def _make_bev_obj(
    *,
    sequence_id: str = "seq_01",
    frame_id: int = 0,
    timestamp_s: float = 0.0,
    track_id: int = 1,
    class_name: str = "car",
    x_m: float = 0.0,
    y_m: float = 15.0,
    vx_ms: float = 0.0,
    vy_ms: float = 0.0,
    r_x_m: float = 0.0,
    r_y_m: float = 0.0,
    is_truncated: bool = False,
    is_out_of_range: bool = False,
    missed_frames: int = 0,
) -> BEVObjectState:
    return BEVObjectState(
        sequence_id=sequence_id,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        track_id=track_id,
        class_name=class_name,
        u_px=960.0,
        v_px=700.0,
        x_m=x_m,
        y_m=y_m,
        vx_ms=vx_ms,
        vy_ms=vy_ms,
        r_x_m=r_x_m,
        r_y_m=r_y_m,
        is_truncated=is_truncated,
        is_out_of_range=is_out_of_range,
        missed_frames=missed_frames,
    )


def _make_obs(
    *,
    sequence_id: str = "seq_01",
    frame_id: int = 0,
    timestamp_s: float = 0.0,
    track_id: int = 1,
    class_name: str = "car",
    x_m: float = 0.0,
    y_m: float = 15.0,
    is_truncated: bool = False,
    is_out_of_range: bool = False,
    r_x_m: float = 0.0,
    r_y_m: float = 0.0,
) -> BEVObservation:
    return BEVObservation(
        sequence_id=sequence_id,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        track_id=track_id,
        class_name=class_name,
        u_px=960.0,
        v_px=700.0,
        x_m=x_m,
        y_m=y_m,
        is_truncated=is_truncated,
        is_out_of_range=is_out_of_range,
        r_x_m=r_x_m,
        r_y_m=r_y_m,
    )


# ---------------------------------------------------------------------------
# F5: Pairwise CPA & Minkowski TTC Exact Analytical Verification
# ---------------------------------------------------------------------------


def test_head_on_collision_exact_analytical_deterministic_and_conformal() -> None:
    # Deterministic (M0/M1): Car A (R_phys=1.1) at (0, 10) vy=+10, Car B at (0, 30) vy=-10
    # Center-to-center closure: 20 m at 20 m/s -> t_CPA = 1.0 s, d_CPA = 0.0 m
    # Combined radius b = 1.1 + 1.1 = 2.2 m -> TTC_min = 1 - 2.2/20 = 0.89 s, TTC_max = 1.11 s
    car_a = _make_bev_obj(track_id=1, class_name="car", x_m=0.0, y_m=10.0, vy_ms=10.0)
    car_b = _make_bev_obj(track_id=2, class_name="car", x_m=0.0, y_m=30.0, vy_ms=-10.0)

    res_det = evaluate_pair_conflict(car_a, car_b)
    assert math.isclose(res_det.distance_now_m, 20.0, abs_tol=1e-9)
    assert math.isclose(res_det.t_cpa_s, 1.0, abs_tol=1e-9)
    assert math.isclose(res_det.d_cpa_m, 0.0, abs_tol=1e-9)
    assert res_det.intersects
    assert math.isclose(res_det.ttc_min_s, 0.89, abs_tol=1e-9)
    assert math.isclose(res_det.ttc_max_s, 1.11, abs_tol=1e-9)
    assert res_det.status == "CRITICAL"

    # With CP uncertainty: r_y = 0.40 m each -> b = 0.4 + 0.4 + 2.2 = 3.0 m
    # TTC_min = 1 - 3/20 = 0.85 s, TTC_max = 1 + 3/20 = 1.15 s
    car_a_cp = _make_bev_obj(
        track_id=1, class_name="car", x_m=0.0, y_m=10.0, vy_ms=10.0, r_x_m=0.2, r_y_m=0.4
    )
    car_b_cp = _make_bev_obj(
        track_id=2, class_name="car", x_m=0.0, y_m=30.0, vy_ms=-10.0, r_x_m=0.2, r_y_m=0.4
    )
    res_cp = evaluate_pair_conflict(car_a_cp, car_b_cp)
    assert res_cp.intersects
    assert math.isclose(res_cp.ttc_min_s, 0.85, abs_tol=1e-9)
    assert math.isclose(res_cp.ttc_max_s, 1.15, abs_tol=1e-9)
    assert res_cp.status == "CRITICAL"


def test_perpendicular_anisotropic_minkowski_ellipse_and_overlapping_start() -> None:
    # Two objects crossing at 90 degrees with anisotropic semi-axes a=2.0, b=4.0
    # dx=-10, dvx=+10; dy=-10, dvy=+10 -> meet at (0,0) at t=1.0 s
    # A = 100/4 + 100/16 = 31.25; B = -31.25; C = 25 + 6.25 - 1 = 30.25
    # D = 31.25 -> roots = 1 -/+ 1/sqrt(31.25)
    intersects, t_min, t_max = compute_minkowski_ttc_interval(-10.0, -10.0, 10.0, 10.0, 2.0, 4.0)
    assert intersects
    half_width = 1.0 / math.sqrt(31.25)
    assert math.isclose(t_min, 1.0 - half_width, abs_tol=1e-9)
    assert math.isclose(t_max, 1.0 + half_width, abs_tol=1e-9)

    # Anisotropy test: lateral miss of 2.5 m along X vs longitudinal miss of 2.5 m along Y
    # Semi-axes a=1.5 m, b=3.0 m
    # Relative motion along +Y passing at X=2.5 m -> misses because 2.5 > a=1.5
    miss_x, _, _ = compute_minkowski_ttc_interval(2.5, -10.0, 0.0, 10.0, 1.5, 3.0)
    assert not miss_x
    # Relative motion along +X passing at Y=2.5 m -> intersects because 2.5 < b=3.0
    hit_y, t1_y, t2_y = compute_minkowski_ttc_interval(-10.0, 2.5, 10.0, 0.0, 1.5, 3.0)
    assert hit_y and 0.0 < t1_y < t2_y

    # Already overlapping (C < 0) and converging -> ttc_min == 0.0, ttc_max > 0.0, CRITICAL
    overlap_a = _make_bev_obj(track_id=1, class_name="car", x_m=0.0, y_m=15.0, vy_ms=5.0)
    overlap_b = _make_bev_obj(track_id=2, class_name="car", x_m=0.0, y_m=16.0, vy_ms=-5.0)
    res_overlap = evaluate_pair_conflict(overlap_a, overlap_b)
    assert res_overlap.intersects
    assert res_overlap.ttc_min_s == 0.0
    assert res_overlap.ttc_max_s > 0.0
    assert res_overlap.status == "CRITICAL"


def test_parallel_vehicles_guard_avoids_zero_division() -> None:
    # Exact scenario from Spec 04 Section 4 item 2: ||dv|| = 0.02 m/s < 0.1 m/s
    car_a = _make_bev_obj(track_id=1, class_name="car", x_m=-1.5, y_m=12.0, vy_ms=12.00)
    car_b = _make_bev_obj(track_id=2, class_name="car", x_m=1.5, y_m=12.0, vy_ms=11.98)

    res = evaluate_pair_conflict(car_a, car_b)
    assert math.isinf(res.t_cpa_s)
    assert math.isclose(res.d_cpa_m, 3.0, abs_tol=1e-9)
    assert not res.intersects
    assert math.isinf(res.ttc_min_s) and math.isinf(res.ttc_max_s)
    assert res.status == "SAFE"

    # Boundary: 0.0999 m/s guarded, 0.1001 m/s evaluated
    car_c = _make_bev_obj(track_id=3, class_name="car", x_m=0.0, y_m=12.0, vy_ms=10.0)
    car_d_guarded = _make_bev_obj(track_id=4, class_name="car", x_m=0.0, y_m=16.0, vy_ms=9.9001)
    car_d_active = _make_bev_obj(track_id=5, class_name="car", x_m=0.0, y_m=16.0, vy_ms=9.8999)

    assert math.isinf(evaluate_pair_conflict(car_c, car_d_guarded).t_cpa_s)
    res_active = evaluate_pair_conflict(car_c, car_d_active)
    assert math.isfinite(res_active.t_cpa_s) and res_active.t_cpa_s > 0.0


def test_diverging_and_abeam_objects_never_trigger_alarm() -> None:
    # Strictly diverging: t_CPA < 0 -> SAFE (System Invariant #5)
    car_a = _make_bev_obj(track_id=1, class_name="car", x_m=0.0, y_m=10.0, vy_ms=-8.0)
    car_b = _make_bev_obj(track_id=2, class_name="car", x_m=0.0, y_m=14.0, vy_ms=8.0)
    res_div = evaluate_pair_conflict(car_a, car_b)
    assert res_div.t_cpa_s < 0.0
    assert not res_div.intersects
    assert math.isinf(res_div.ttc_min_s) and math.isinf(res_div.ttc_max_s)
    assert res_div.status == "SAFE"

    # Exact abeam passing (t_CPA == 0.0): dx=2.0, dvx=0.0; dy=0.0, dvy=10.0 -> t_CPA == 0.0
    car_c = _make_bev_obj(track_id=3, class_name="car", x_m=-1.0, y_m=20.0, vy_ms=10.0)
    car_d = _make_bev_obj(track_id=4, class_name="car", x_m=1.0, y_m=20.0, vy_ms=0.0)
    res_abeam = evaluate_pair_conflict(car_c, car_d)
    assert res_abeam.t_cpa_s == 0.0
    assert not res_abeam.intersects
    assert res_abeam.status == "SAFE"


def test_strict_four_tier_risk_precedence_and_thresholds() -> None:
    # Spec 04 Section 4 item 2: r_y = 4.5 m > 4.0 m with TTC_min = 0.9 s -> HIGH_UNCERTAINTY
    # R_phys=0.35 each, r_y_a=4.5, r_y_b=0.5 -> b = 0.35 + 0.35 + 4.5 + 0.5 = 5.7 m
    # At y_a=10, y_b=24.7, vy_a=+5, vy_b=-5 -> t_CPA=1.47 s -> TTC_min = 1.47 - 5.7/10 = 0.90 s
    ped_a = _make_bev_obj(
        track_id=1, class_name="person", x_m=0.0, y_m=10.0, vy_ms=5.0, r_x_m=0.2, r_y_m=4.5
    )
    ped_b = _make_bev_obj(
        track_id=2, class_name="person", x_m=0.0, y_m=24.7, vy_ms=-5.0, r_x_m=0.2, r_y_m=0.5
    )
    res_high_unc = evaluate_pair_conflict(ped_a, ped_b)
    assert math.isclose(res_high_unc.ttc_min_s, 0.9, abs_tol=1e-9)
    assert res_high_unc.status == "HIGH_UNCERTAINTY"

    # Boundary r_y == 4.0 m -> controlled uncertainty, so TTC_min = 0.9 s triggers CRITICAL
    ped_a_ctrl = _make_bev_obj(
        track_id=1, class_name="person", x_m=0.0, y_m=10.0, vy_ms=5.0, r_x_m=0.2, r_y_m=4.0
    )
    ped_b_ctrl = _make_bev_obj(
        track_id=2, class_name="person", x_m=0.0, y_m=24.2, vy_ms=-5.0, r_x_m=0.2, r_y_m=0.5
    )
    res_crit_boundary = evaluate_pair_conflict(ped_a_ctrl, ped_b_ctrl)
    assert math.isclose(res_crit_boundary.ttc_min_s, 0.9, abs_tol=1e-9)
    assert res_crit_boundary.status == "CRITICAL"

    # Out-of-range (both finite Y > 45 and NaN horizon case) -> HIGH_UNCERTAINTY
    oor_finite = _make_bev_obj(
        track_id=1, class_name="car", x_m=0.0, y_m=46.0, vy_ms=-10.0, is_out_of_range=True
    )
    in_range = _make_bev_obj(track_id=2, class_name="car", x_m=0.0, y_m=30.0, vy_ms=10.0)
    assert evaluate_pair_conflict(oor_finite, in_range).status == "HIGH_UNCERTAINTY"

    oor_nan = _make_bev_obj(
        track_id=3, class_name="car", x_m=math.nan, y_m=math.nan, is_out_of_range=True
    )
    assert evaluate_pair_conflict(oor_nan, in_range).status == "HIGH_UNCERTAINTY"

    # Wide TTC interval (> 4.0 s) while intersecting within warning window -> HIGH_UNCERTAINTY
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=1.0,
            t_cpa_s=3.0,
            intersects=True,
            ttc_min_s=1.0,
            ttc_max_s=5.5,
        )
        == "HIGH_UNCERTAINTY"
    )
    # Exact boundary width == 4.0 s -> CRITICAL (not > 4.0)
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=1.0,
            t_cpa_s=3.0,
            intersects=True,
            ttc_min_s=1.0,
            ttc_max_s=5.0,
        )
        == "CRITICAL"
    )
    # Wide interval outside warning window (ttc_min > 3.0 s) -> SAFE
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=1.0,
            t_cpa_s=6.0,
            intersects=True,
            ttc_min_s=3.5,
            ttc_max_s=8.5,
        )
        == "SAFE"
    )

    # Exact TTC tier boundaries: < 1.5 CRITICAL, [1.5, 3.0] WARNING, > 3.0 SAFE
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=0.5,
            t_cpa_s=1.6,
            intersects=True,
            ttc_min_s=1.499,
            ttc_max_s=1.7,
        )
        == "CRITICAL"
    )
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=0.5,
            t_cpa_s=1.6,
            intersects=True,
            ttc_min_s=1.50,
            ttc_max_s=1.7,
        )
        == "WARNING"
    )
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=0.5,
            t_cpa_s=3.1,
            intersects=True,
            ttc_min_s=3.00,
            ttc_max_s=3.2,
        )
        == "WARNING"
    )
    assert (
        classify_conflict_risk(
            is_out_of_range=False,
            max_r_y_m=0.5,
            t_cpa_s=3.2,
            intersects=True,
            ttc_min_s=3.001,
            ttc_max_s=3.3,
        )
        == "SAFE"
    )


def test_frame_spatial_motion_gating_and_config_adapter() -> None:
    exp_cfg = load_experiments_config()

    # Distance == 30.0 m skipped vs 29.99 m evaluated
    a = _make_bev_obj(track_id=1, x_m=0.0, y_m=5.0, vy_ms=10.0)
    b_far = _make_bev_obj(track_id=2, x_m=0.0, y_m=35.0, vy_ms=-10.0)
    b_near = _make_bev_obj(track_id=3, x_m=0.0, y_m=34.99, vy_ms=-10.0)
    assert evaluate_frame_conflicts([a, b_far]) == []
    res_near = evaluate_frame_conflicts_from_config([a, b_near], exp_cfg)
    assert len(res_near) == 1
    assert res_near[0].status == "CRITICAL"

    # Both stationary (< 0.5 m/s) skipped vs one moving at >= 0.5 m/s evaluated
    s1 = _make_bev_obj(track_id=10, x_m=0.0, y_m=15.0, vy_ms=0.49)
    s2 = _make_bev_obj(track_id=11, x_m=0.0, y_m=18.0, vy_ms=0.0)
    assert evaluate_frame_conflicts([s1, s2]) == []

    m1 = _make_bev_obj(track_id=12, x_m=0.0, y_m=15.0, vy_ms=0.50)
    assert len(evaluate_frame_conflicts([m1, s2])) == 1

    # Composite key mismatch rejected
    other_frame = _make_bev_obj(frame_id=9, track_id=99, x_m=0.0, y_m=16.0, vy_ms=5.0)
    with pytest.raises(SchemaValidationError, match="sequence_id, frame_id"):
        evaluate_frame_conflicts([a, other_frame])


# ---------------------------------------------------------------------------
# F3: BEV 2D Kalman Filter, Sliding Window, Spike Gating, & Coasting Timeout
# ---------------------------------------------------------------------------


def test_kalman_actual_variable_dt_and_non_monotonic_guard() -> None:
    tracker = BEVKinematicTracker(use_kalman=True, window_size_k=5)
    # Non-uniform variable timestamps (NOT constant 1/30 s)
    timestamps = [0.0, 0.08, 0.20, 0.25, 0.40, 0.52, 0.70]
    v_true_x, v_true_y = -2.0, 14.0

    states: list[BEVObjectState] = []
    for fid, ts in enumerate(timestamps):
        obs = _make_obs(
            sequence_id="seq_var",
            frame_id=fid,
            timestamp_s=ts,
            track_id=7,
            x_m=5.0 + v_true_x * ts,
            y_m=10.0 + v_true_y * ts,
        )
        out = tracker.update_frame("seq_var", fid, ts, [obs])
        assert len(out) == 1
        states.append(out[0])

    assert states[0].vx_ms == 0.0 and states[0].vy_ms == 0.0
    assert math.isclose(states[-1].vx_ms, v_true_x, abs_tol=1e-6)
    assert math.isclose(states[-1].vy_ms, v_true_y, abs_tol=1e-6)

    # Depth-scaled noise matrix increases with Y and clamps Y < 0 safely
    r_near = build_measurement_noise_matrix(5.0)
    r_far = build_measurement_noise_matrix(40.0)
    assert r_far[1, 1] > r_near[1, 1]
    assert np.allclose(build_measurement_noise_matrix(-5.0), build_measurement_noise_matrix(0.0))

    # Non-monotonic timestamps raise NonMonotonicTimestampError
    with pytest.raises(NonMonotonicTimestampError):
        build_transition_matrix(0.0)
    with pytest.raises(NonMonotonicTimestampError):
        tracker.update_frame("seq_var", 7, 0.70, [])
    with pytest.raises(NonMonotonicTimestampError):
        tracker.update_frame("seq_var", 8, 0.65, [])


def test_velocity_and_acceleration_spike_rejection() -> None:
    tracker = BEVKinematicTracker(use_kalman=True, window_size_k=5, v_max_ms=42.0, a_max_ms2=15.0)

    # Steady vehicle at vy = +15.0 m/s across 5 frames (dt = 0.1 s)
    for fid in range(5):
        ts = fid * 0.1
        obs = _make_obs(
            sequence_id="seq_spike",
            frame_id=fid,
            timestamp_s=ts,
            track_id=1,
            x_m=0.0,
            y_m=10.0 + 15.0 * ts,
        )
        out = tracker.update_frame("seq_spike", fid, ts, [obs])
        assert out[0].missed_frames == 0

    # Frame 5 (t=0.5s): Sudden 6.0 m jump -> v_cand = 60 m/s (> 42.0 m/s)
    spike_obs = _make_obs(
        sequence_id="seq_spike", frame_id=5, timestamp_s=0.5, track_id=1, x_m=0.0, y_m=16.0 + 6.0
    )
    out_spike = tracker.update_frame("seq_spike", 5, 0.5, [spike_obs])
    assert len(out_spike) == 1
    assert out_spike[0].missed_frames == 1
    # Predicted smoothly to ~17.5 m instead of jumping to 22.0 m
    assert math.isclose(out_spike[0].y_m, 17.5, abs_tol=0.1)
    assert math.isclose(out_spike[0].vy_ms, 15.0, abs_tol=0.5)

    # Frame 6 (t=0.6s): Detection recovers cleanly on true trajectory (19.0 m)
    rec_obs = _make_obs(
        sequence_id="seq_spike", frame_id=6, timestamp_s=0.6, track_id=1, x_m=0.0, y_m=19.0
    )
    out_rec = tracker.update_frame("seq_spike", 6, 0.6, [rec_obs])
    assert out_rec[0].missed_frames == 0
    assert math.isclose(out_rec[0].y_m, 19.0, abs_tol=0.3)

    # Direct track test for acceleration spike (speed <= 42, accel > 15) vs normal braking (-8)
    track = BEVKalmanTrack(
        track_id=2, class_name="car", x_m=0.0, y_m=10.0, timestamp_s=0.0, u_px=960.0, v_px=700.0
    )
    s1 = track.step_observation(0.0, 11.5, 0.1, u_px=960.0, v_px=690.0)
    assert s1.measurement_accepted  # Frame 2 normal initiation (15 m/s) MUST be accepted!
    s2 = track.step_observation(0.0, 12.92, 0.2, u_px=960.0, v_px=680.0)  # -8 m/s^2 braking
    assert s2.measurement_accepted
    # Sudden jump +3.5 m in 0.1 s -> v_cand = 35 m/s (<= 42), a_cand ~ 200 m/s^2 (> 15)
    s3 = track.step_observation(0.0, 16.42, 0.3, u_px=960.0, v_px=660.0)
    assert not s3.measurement_accepted
    assert s3.rejected_reason == "accel_spike"


def test_coasting_timeout_frame_and_time_bounds_and_sequence_reset() -> None:
    tracker = BEVKinematicTracker(
        use_kalman=True, window_size_k=5, max_coast_frames=5, max_coast_age_s=0.5
    )

    # Initialize and move track 42 for 2 frames (t=0.0, 0.1)
    for fid in (0, 1):
        ts = fid * 0.1
        obs = _make_obs(
            sequence_id="seq_a", frame_id=fid, timestamp_s=ts, track_id=42, y_m=10.0 + 10.0 * ts
        )
        tracker.update_frame("seq_a", fid, ts, [obs])

    # Coast for 5 consecutive frames (t = 0.2 .. 0.6 -> missed = 1..5, age = 0.1..0.5 s)
    for missed in range(1, 6):
        fid = 1 + missed
        ts = 0.1 + missed * 0.1
        out = tracker.update_frame("seq_a", fid, ts, [])
        assert len(out) == 1
        assert out[0].missed_frames == missed
        assert 42 in tracker.active_track_ids

    # 6th missed frame (missed == 6 > 5 and age == 0.6 > 0.5) -> evicted!
    out_evict = tracker.update_frame("seq_a", 7, 0.7, [])
    assert out_evict == []
    assert 42 not in tracker.active_track_ids

    # Time-based timeout even on 1st missed frame if dt > 0.5 s
    tracker.update_frame(
        "seq_a",
        8,
        1.0,
        [_make_obs(sequence_id="seq_a", frame_id=8, timestamp_s=1.0, track_id=99, y_m=20.0)],
    )
    out_time_evict = tracker.update_frame("seq_a", 9, 1.55, [])
    assert out_time_evict == []
    assert 99 not in tracker.active_track_ids

    # Switching sequence_id auto-resets tracker and allows timestamp restart at 0.0
    out_new_seq = tracker.update_frame(
        "seq_b",
        0,
        0.0,
        [_make_obs(sequence_id="seq_b", frame_id=0, timestamp_s=0.0, track_id=42, y_m=12.0)],
    )
    assert tracker.active_sequence_id == "seq_b"
    assert len(out_new_seq) == 1
    assert out_new_seq[0].vx_ms == 0.0 and out_new_seq[0].vy_ms == 0.0
    assert out_new_seq[0].missed_frames == 0


def test_m0_raw_baseline_vs_m1_kalman_smoothing() -> None:
    exp_cfg = load_experiments_config()
    tracker_m0 = BEVKinematicTracker.from_config(exp_cfg.kinematics, variant="M0")
    tracker_m1 = BEVKinematicTracker.from_config(exp_cfg.kinematics, variant="M1")

    rng = np.random.default_rng(42)
    v_true = 12.0
    errs_m0: list[float] = []
    errs_m1: list[float] = []

    for fid in range(20):
        ts = fid * 0.1
        y_noisy = 8.0 + v_true * ts + float(rng.normal(0.0, 0.04))
        obs = _make_obs(
            sequence_id="seq_cmp", frame_id=fid, timestamp_s=ts, track_id=1, x_m=0.0, y_m=y_noisy
        )
        s_m0 = tracker_m0.update_frame("seq_cmp", fid, ts, [obs])[0]
        s_m1 = tracker_m1.update_frame("seq_cmp", fid, ts, [obs])[0]
        assert s_m1.missed_frames == 0
        if fid >= 5:
            errs_m0.append(abs(s_m0.vy_ms - v_true))
            errs_m1.append(abs(s_m1.vy_ms - v_true))

    assert np.mean(errs_m1) < 0.5 * np.mean(errs_m0)


def test_end_to_end_m21_to_m22_near_miss_pipeline_integration() -> None:
    # Calibrate synthetic camera, project approaching Detection2D objects,
    # run BEVKinematicTracker (M1), and trigger CRITICAL near-miss via evaluate_frame_conflicts.
    pts_bev = np.array(
        [[-6.0, 8.0], [6.0, 8.0], [-8.0, 15.0], [8.0, 15.0], [-10.0, 28.0], [10.0, 28.0]],
        dtype=np.float64,
    )
    # Pinhole perspective transform: u = 960 + 1200 * X / (Y + 6), v = 420 + 2600 / (Y + 6)
    h_bev_to_px = np.array(
        [
            [1200.0, 960.0, 5760.0],
            [0.0, 420.0, 5120.0],
            [0.0, 1.0, 6.0],
        ],
        dtype=np.float64,
    )
    homog_bev = np.hstack((pts_bev, np.ones((pts_bev.shape[0], 1), dtype=np.float64)))
    px_proj = homog_bev @ h_bev_to_px.T
    pts_px = px_proj[:, :2] / px_proj[:, 2:3]
    h_mat = calibrate_homography(pts_px, pts_bev).homography_matrix

    tracker = BEVKinematicTracker(use_kalman=True, window_size_k=5)
    exp_cfg = load_experiments_config()

    last_conflicts = []
    for fid in range(7):
        ts = fid * 0.1
        # Car 1 approaching +Y from 10 m at +10 m/s; Car 2 approaching -Y from 30 m at -10 m/s
        y1 = 10.0 + 10.0 * ts
        y2 = 30.0 - 10.0 * ts
        dets: list[Detection2D] = []
        for tid, y_pos in ((1, y1), (2, y2)):
            p = h_bev_to_px @ np.array([0.0, y_pos, 1.0], dtype=np.float64)
            u_bc = float(p[0] / p[2])
            v_bc = float(p[1] / p[2])
            dets.append(
                Detection2D(
                    sequence_id="seq_e2e",
                    frame_id=fid,
                    timestamp_s=ts,
                    track_id=tid,
                    cls_id=2,
                    class_name="car",
                    conf=0.95,
                    x1=u_bc - 35.0,
                    y1=v_bc - 80.0,
                    x2=u_bc + 35.0,
                    y2=v_bc,
                    is_truncated=False,
                )
            )
        projected = project_detections_to_bev(dets, h_mat, image_height=1200)
        observations = [BEVObservation.from_projected_detection(item) for item in projected]
        bev_states = tracker.update_frame("seq_e2e", fid, ts, observations)
        last_conflicts = evaluate_frame_conflicts_from_config(bev_states, exp_cfg)

    # At t = 0.6 s: y1 = 16 m, y2 = 24 m -> distance = 8 m, rel_v = 20 m/s -> TTC_min ~ 0.29 s
    assert len(last_conflicts) == 1
    assert last_conflicts[0].status == "CRITICAL"
    assert last_conflicts[0].intersects
    assert last_conflicts[0].ttc_min_s < 0.5
