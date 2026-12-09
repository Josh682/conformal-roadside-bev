"""Synthetic unit and integration tests for M2.4 metrics and M1 profiler."""

from __future__ import annotations

import math
import time
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.contracts import BEVObjectState, ConflictPairResult
from src.evaluation.metrics import (
    FrameConflictPredictions,
    FrameLatencyProfiler,
    GTConflictEvent,
    MatchedEvaluationSample,
    assert_test_split_only,
    build_track_map_from_matching,
    classify_depth_zone,
    compute_1d_axis_coverage_and_miw,
    compute_2d_elliptical_coverage,
    compute_position_mae_rmse,
    compute_velocity_mae_rmse,
    compute_winkler_score,
    evaluate_matched_samples,
    evaluate_position_and_uncertainty,
    evaluate_safety_metrics,
    extract_gt_conflict_events,
    get_peak_rss_mb,
    summarize_frame_latencies,
)
from src.exceptions import (
    DataLeakageError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)
from src.geometry.matching import (
    FrameMatchingResult,
    GroundTruthBEVObject,
    MatchedPair,
)


def _conflict(
    track_a: int,
    track_b: int,
    status: str,
    *,
    t_cpa_s: float = 1.2,
    ttc_min_s: float = 0.8,
    ttc_max_s: float = 1.4,
    intersects: bool = True,
) -> ConflictPairResult:
    if not intersects:
        ttc_min_s = math.inf
        ttc_max_s = math.inf
    return ConflictPairResult(
        track_id_a=track_a,
        track_id_b=track_b,
        distance_now_m=10.0,
        t_cpa_s=t_cpa_s,
        d_cpa_m=0.5,
        ttc_min_s=ttc_min_s,
        ttc_max_s=ttc_max_s,
        intersects=intersects,
        status=status,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. Zone Stratification & Test-Only Leakage Guard
# ---------------------------------------------------------------------------


def test_depth_zone_boundaries_and_test_split_leakage_guard() -> None:
    assert classify_depth_zone(0.0) == "Near"
    assert classify_depth_zone(15.0) == "Near"
    assert classify_depth_zone(15.0001) == "Mid"
    assert classify_depth_zone(30.0) == "Mid"
    assert classify_depth_zone(30.0001) == "Far"
    assert classify_depth_zone(45.0) == "Far"
    assert classify_depth_zone(-0.01) is None
    assert classify_depth_zone(45.01) is None

    assert_test_split_only(["test", "test"])
    for bad_split in ("dev", "cal", "buffer"):
        with pytest.raises(DataLeakageError):
            evaluate_position_and_uncertainty(
                [0.0, 0.0],
                [10.0, 20.0],
                [0.0, 0.0],
                [10.0, 20.0],
                [1.0, 1.0],
                [1.0, 1.0],
                splits=["test", bad_split],
            )


# ---------------------------------------------------------------------------
# 2. Analytical Position/Velocity MAE & RMSE, Coverage, MIW, & Winkler Score
# ---------------------------------------------------------------------------


def test_exact_analytical_position_velocity_coverage_miw_and_winkler() -> None:
    # 2 points: Near (y_gt=10.0) and Far (y_gt=35.0); Mid is intentionally empty
    # Pt 0 (Near): err = (0.3, 0.4) -> norm=0.5; vel err = (3.0, 4.0) -> norm=5.0
    #   ellipse radii=(1.0, 1.0) -> (0.3)^2 + (0.4)^2 = 0.25 <= 1 (covered)
    #   marginal radii=(0.2, 0.5) -> X outside by 0.1, Y inside
    #   Winkler_X (alpha=0.10): 2*0.2 + 20 * 0.1 = 0.4 + 2.0 = 2.4
    #   Winkler_Y (alpha=0.10): 2*0.5 + 0 = 1.0
    # Pt 1 (Far): err = (-1.5, 2.0) -> norm=2.5; vel err = (0.0, 0.0) -> norm=0.0
    #   ellipse radii=(1.0, 1.0) -> 2.25 + 4.0 = 6.25 > 1 (uncovered)
    #   marginal radii=(1.0, 1.5) -> X outside by 0.5, Y outside by 0.5
    #   Winkler_X (alpha=0.10): 2.0 + 20 * 0.5 = 12.0
    #   Winkler_Y (alpha=0.10): 3.0 + 20 * 0.5 = 13.0
    mae_pos, rmse_pos = compute_position_mae_rmse(
        [0.3, -1.5], [10.4, 37.0], [0.0, 0.0], [10.0, 35.0]
    )
    assert math.isclose(mae_pos, 1.5, abs_tol=1e-12)
    assert math.isclose(rmse_pos, math.sqrt((0.25 + 6.25) / 2.0), abs_tol=1e-12)

    mae_vel, rmse_vel = compute_velocity_mae_rmse([3.0, 0.0], [4.0, 10.0], [0.0, 0.0], [0.0, 10.0])
    assert math.isclose(mae_vel, 2.5, abs_tol=1e-12)
    assert math.isclose(rmse_vel, math.sqrt(25.0 / 2.0), abs_tol=1e-12)

    wink_y = compute_winkler_score([10.4, 37.0], [10.0, 35.0], [0.5, 1.5], alpha=0.10)
    assert math.isclose(wink_y, (1.0 + 13.0) / 2.0, abs_tol=1e-12)

    cov_x, miw_x = compute_1d_axis_coverage_and_miw([0.3, -1.5], [0.0, 0.0], [0.2, 1.0])
    assert cov_x == 0.0
    assert math.isclose(miw_x, (0.4 + 2.0) / 2.0, abs_tol=1e-12)

    ev = evaluate_position_and_uncertainty(
        [0.3, -1.5],
        [10.4, 37.0],
        [0.0, 0.0],
        [10.0, 35.0],
        [1.0, 1.0],
        [1.0, 1.0],
        r_x_marginal_m=[0.2, 1.0],
        r_y_marginal_m=[0.5, 1.5],
        vx_pred_ms=[3.0, 0.0],
        vy_pred_ms=[4.0, 10.0],
        vx_gt_ms=[0.0, 0.0],
        vy_gt_ms=[0.0, 10.0],
        alpha=0.10,
        splits=["test", "test"],
    )
    assert ev.total_count == 2
    assert ev.out_of_zone_count == 0
    assert math.isclose(ev.aggregate.cov_2d, 0.5, abs_tol=1e-12)
    assert math.isclose(ev.aggregate.winkler_x, (2.4 + 12.0) / 2.0, abs_tol=1e-12)
    assert math.isclose(ev.aggregate.winkler_y, 7.0, abs_tol=1e-12)
    assert math.isclose(ev.aggregate.miw_y_m, 2.0, abs_tol=1e-12)
    assert math.isclose(ev.aggregate.miw_y_marginal_m, 2.0, abs_tol=1e-12)

    assert ev.near.count == 1 and ev.near.cov_2d == 1.0
    assert ev.mid.count == 0 and math.isnan(ev.mid.mae_pos_m)
    assert ev.far.count == 1 and ev.far.cov_2d == 0.0
    assert len(ev.to_flat_rows()) == 4
    assert ev.by_zone("Near") == ev.near
    assert ev.by_zone("Mid") == ev.mid
    assert ev.by_zone("Far") == ev.far


def test_zero_radii_deterministic_m0_m1_coverage_and_matched_samples_adapter() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cov = compute_2d_elliptical_coverage(
            [0.0, 0.1],
            [10.0, 20.0],
            [0.0, 0.0],
            [10.0, 20.0],
            [0.0, 0.0],
            [0.0, 0.0],
        )
    assert cov == 0.5

    sample = MatchedEvaluationSample(
        pred=BEVObjectState(
            sequence_id="seq_test",
            frame_id=0,
            timestamp_s=0.0,
            track_id=1,
            class_name="car",
            u_px=960.0,
            v_px=700.0,
            x_m=0.5,
            y_m=20.0,
            vx_ms=0.0,
            vy_ms=10.0,
            r_x_m=1.2,
            r_y_m=1.5,
            is_truncated=False,
            is_out_of_range=False,
            missed_frames=0,
        ),
        gt=GroundTruthBEVObject(
            sequence_id="seq_test",
            frame_id=0,
            gt_track_id=10,
            class_name="car",
            x_m=0.0,
            y_m=20.5,
            vx_ms=0.0,
            vy_ms=10.0,
        ),
        r_x_marginal_m=0.9,
        r_y_marginal_m=1.1,
    )
    ev = evaluate_matched_samples([sample], alpha=0.10, splits=["test"])
    assert ev.mid.count == 1
    assert ev.mid.cov_2d == 1.0
    assert ev.mid.cov_x_1d == 1.0
    assert ev.mid.cov_y_1d == 1.0


# ---------------------------------------------------------------------------
# 3. GT Conflict Event Extraction & Near-Miss Safety Metrics (FNR, FAR, Lead)
# ---------------------------------------------------------------------------


def test_extract_gt_conflict_events_contact_grazing_and_filtering() -> None:
    # Sequence "seq_gt":
    # Pair (1, 2): head-on cars colliding at t = 1.39 s (y1=10+10t, y2=40-10t, R_phys=2.2)
    # Pair (3, 4): grazing cars with d_CPA = 2.4 m -> clearance = 0.2 <= 0.5 m (conflict!)
    # Pair (5, 6): diverging cars (should NOT appear)
    gt_frames: list[tuple[str, int, float, list[GroundTruthBEVObject]]] = []
    for fid in range(12):
        ts = fid * 0.1
        objs = [
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=1,
                class_name="car",
                x_m=0.0,
                y_m=10.0 + 10.0 * ts,
                vx_ms=0.0,
                vy_ms=10.0,
            ),
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=2,
                class_name="car",
                x_m=0.0,
                y_m=40.0 - 10.0 * ts,
                vx_ms=0.0,
                vy_ms=-10.0,
            ),
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=3,
                class_name="car",
                x_m=8.0,
                y_m=12.0 + 10.0 * ts,
                vx_ms=0.0,
                vy_ms=10.0,
            ),
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=4,
                class_name="car",
                x_m=10.4,
                y_m=32.0 - 10.0 * ts,
                vx_ms=0.0,
                vy_ms=-10.0,
            ),
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=5,
                class_name="car",
                x_m=-8.0,
                y_m=10.0 - 8.0 * ts,
                vx_ms=0.0,
                vy_ms=-8.0,
            ),
            GroundTruthBEVObject(
                sequence_id="seq_gt",
                frame_id=fid,
                gt_track_id=6,
                class_name="car",
                x_m=-8.0,
                y_m=20.0 + 8.0 * ts,
                vx_ms=0.0,
                vy_ms=8.0,
            ),
        ]
        gt_frames.append(("seq_gt", fid, ts, objs))

    events = extract_gt_conflict_events(gt_frames)
    assert len(events) == 2
    by_pair = {(e.gt_track_id_a, e.gt_track_id_b): e for e in events}
    assert set(by_pair.keys()) == {(1, 2), (3, 4)}
    assert math.isclose(by_pair[(1, 2)].d_cpa_gt_m, 0.0, abs_tol=1e-9)
    assert math.isclose(by_pair[(1, 2)].t_crit_gt_s, 1.39, abs_tol=1e-9)
    assert math.isclose(by_pair[(3, 4)].d_cpa_gt_m, 0.2, abs_tol=1e-9)
    assert math.isclose(by_pair[(3, 4)].t_crit_gt_s, 1.0, abs_tol=1e-9)

    # Non-monotonic GT timestamp rejected
    with pytest.raises(NonMonotonicTimestampError):
        extract_gt_conflict_events([gt_frames[1], gt_frames[0]])


def test_safety_metrics_fnr_far_lead_time_and_high_uncertainty_exclusion() -> None:
    gt_events = [
        GTConflictEvent("seq_1", 10, 20, t_crit_gt_s=2.0, d_cpa_gt_m=0.0, ttc_gt_s=0.4),
        GTConflictEvent("seq_1", 30, 40, t_crit_gt_s=3.0, d_cpa_gt_m=0.1, ttc_gt_s=0.5),
    ]

    # Track map via M2.1 FrameMatchingResult: pred 1->10, pred 2->20, pred 5->99 (non-conflict)
    matching = FrameMatchingResult(
        sequence_id="seq_1",
        frame_id=0,
        matches=(
            MatchedPair(0, 0, 1, 10, "car", "car", 0.1, 0.0, 0.1),
            MatchedPair(1, 1, 2, 20, "car", "car", 0.1, 0.0, 0.1),
            MatchedPair(2, 2, 5, 99, "car", "car", 0.2, 0.1, 0.1),
        ),
        unmatched_pred_indices=(3,),
        unmatched_gt_indices=(),
        excluded_out_of_range_pred_indices=(),
    )
    track_map = build_track_map_from_matching(matching)

    frame_preds = [
        # t = 0.5 s: HIGH_UNCERTAINTY on non-conflict pair (5, 6) -> MUST NOT count as FAR!
        FrameConflictPredictions(
            sequence_id="seq_1",
            frame_id=0,
            timestamp_s=0.5,
            conflicts=(_conflict(5, 6, "HIGH_UNCERTAINTY"),),
            pred_to_gt_track_map=track_map,
        ),
        # t = 0.8 s: CRITICAL on (1, 2) -> TP for GT event (10, 20), lead time = 2.0 - 0.8 = 1.2 s
        #            WARNING on (5, 999) -> NOT CRITICAL, ignored for FAR
        FrameConflictPredictions(
            sequence_id="seq_1",
            frame_id=1,
            timestamp_s=0.8,
            conflicts=(
                _conflict(1, 2, "CRITICAL"),
                _conflict(5, 999, "WARNING"),
            ),
            pred_to_gt_track_map=track_map,
        ),
        # t = 1.2 s: CRITICAL on (1, 2) again + FALSE CRITICAL on unmatched FP pair (5, 777)
        FrameConflictPredictions(
            sequence_id="seq_1",
            frame_id=2,
            timestamp_s=1.2,
            conflicts=(
                _conflict(1, 2, "CRITICAL"),
                _conflict(5, 777, "CRITICAL"),
            ),
            pred_to_gt_track_map=track_map,
        ),
        # t = 3.1 s: Late CRITICAL on (30, 40) AFTER t_crit_gt=3.0 -> still missed for FNR!
        FrameConflictPredictions(
            sequence_id="seq_1",
            frame_id=3,
            timestamp_s=3.1,
            conflicts=(_conflict(30, 40, "CRITICAL"),),
            pred_to_gt_track_map=None,
        ),
    ]

    safety = evaluate_safety_metrics(gt_events, frame_preds)
    assert safety.num_gt_events == 2
    assert safety.num_detected_gt_events == 1
    assert safety.num_missed_gt_events == 1
    assert math.isclose(safety.fnr, 0.5, abs_tol=1e-12)

    # Total CRITICAL alarms = 4: (1,2) at 0.8, (1,2) at 1.2, (5,777) FP at 1.2, (30,40) at 3.1
    # False alarms = 1: (5,777) unmatched pair -> FAR = 1/4 = 0.25
    # Unique critical pairs = 3: (10,20), (5,777), (30,40) -> pair_level_far = 1/3
    assert safety.num_critical_alarms == 4
    assert safety.num_false_critical_alarms == 1
    assert math.isclose(safety.far, 0.25, abs_tol=1e-12)
    assert safety.num_critical_pairs == 3
    assert safety.num_false_critical_pairs == 1
    assert math.isclose(safety.pair_level_far, 1.0 / 3.0, abs_tol=1e-12)
    assert safety.mean_lead_time_s is not None
    assert math.isclose(safety.mean_lead_time_s, 1.2, abs_tol=1e-12)

    # Verify HIGH_UNCERTAINTY alone produces FAR == 0.0 and FNR == 1.0
    only_high_unc = evaluate_safety_metrics(
        [gt_events[0]],
        [
            FrameConflictPredictions(
                sequence_id="seq_1",
                frame_id=0,
                timestamp_s=0.5,
                conflicts=(
                    _conflict(10, 20, "HIGH_UNCERTAINTY"),
                    _conflict(99, 100, "HIGH_UNCERTAINTY"),
                ),
            )
        ],
    )
    assert only_high_unc.num_critical_alarms == 0
    assert only_high_unc.far == 0.0
    assert only_high_unc.fnr == 1.0
    assert only_high_unc.mean_lead_time_s is None

    # Duplicate GT conflict event raises SchemaValidationError
    with pytest.raises(SchemaValidationError, match="Duplicate GTConflictEvent"):
        evaluate_safety_metrics([gt_events[0], gt_events[0]], [])


# ---------------------------------------------------------------------------
# 4. Apple M1 Latency & Peak RSS Memory Profiler
# ---------------------------------------------------------------------------


def test_m1_latency_and_peak_rss_profiler() -> None:
    latencies = [float(x) for x in range(1, 101)]
    prof = summarize_frame_latencies(latencies, peak_rss_mb=128.5)
    assert prof.num_frames == 100
    assert math.isclose(prof.median_latency_ms, 50.5, abs_tol=1e-12)
    assert math.isclose(prof.p95_latency_ms, float(np.percentile(latencies, 95.0)), abs_tol=1e-12)
    assert math.isclose(prof.mean_latency_ms, 50.5, abs_tol=1e-12)
    assert prof.max_latency_ms == 100.0
    assert prof.peak_rss_mb == 128.5

    # OS-aware ru_maxrss conversion: macOS uses bytes, Linux uses KiB
    fake_rusage = SimpleNamespace(ru_maxrss=100 * 1024 * 1024)
    with patch("src.evaluation.metrics.resource.getrusage", return_value=fake_rusage):
        with patch("src.evaluation.metrics.sys.platform", "darwin"):
            assert math.isclose(get_peak_rss_mb(), 100.0, abs_tol=1e-9)
        with patch("src.evaluation.metrics.sys.platform", "linux"):
            assert math.isclose(get_peak_rss_mb(), 100.0 * 1024.0, abs_tol=1e-9)

    # FrameLatencyProfiler context manager
    profiler = FrameLatencyProfiler()
    for _ in range(5):
        with profiler.measure_frame():
            time.sleep(0.001)
    summary = profiler.summary()
    assert summary.num_frames == 5
    assert summary.median_latency_ms >= 0.5
    assert summary.p95_latency_ms >= summary.median_latency_ms
    assert summary.peak_rss_mb > 0.0

    with pytest.raises(RuntimeError):
        profiler.stop_frame()
    profiler.reset()
    with pytest.raises(SchemaValidationError, match="empty"):
        profiler.summary()
