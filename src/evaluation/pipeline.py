"""End-to-end Phase B deterministic baseline pipeline (M0 vs M1) for AURA-BEV.

Wires together the Stage 2/3 components on CPU without touching raw images or
calling ``cv2.warpPerspective``:
    ``IPerceptionSource`` -> bottom-center homography BEV projection ->
    ``BEVKinematicTracker`` (M0 finite-difference vs M1 2D Kalman + sliding window) ->
    ``DeterministicZeroCP`` (``IUncertaintyModel``) -> pairwise CPA/TTC conflict scoring ->
    Hungarian BEV matching & ``split == "test"`` safety/error/latency evaluation.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, Protocol, cast

import numpy.typing as npt
import pyarrow as pa

from src.config import CameraConfig, ExperimentsConfig
from src.contracts import (
    AblationVariant,
    BEVObjectState,
    ConflictPairResult,
    SplitName,
    validate_split_label,
)
from src.data_io.parquet_schema import validate_gt_bev_table
from src.evaluation.metrics import (
    FrameConflictPredictions,
    FrameLatencyProfiler,
    GTConflictEvent,
    MatchedEvaluationSample,
    PerformanceProfileResult,
    PositionAndUncertaintyEvaluation,
    SafetyMetricsResult,
    assert_test_split_only,
    build_track_map_from_matching,
    evaluate_matched_samples,
    evaluate_safety_metrics,
    extract_gt_conflict_events,
)
from src.exceptions import SchemaValidationError
from src.geometry.homography import project_detections_to_bev, validate_homography_matrix
from src.geometry.matching import GroundTruthBEVObject, match_frame_predictions_to_gt
from src.infra import atomic_write_text
from src.kinematics.bev_kalman import BEVKinematicTracker, BEVObservation
from src.kinematics.ttc_cpa import DEFAULT_MIN_OBJECT_SPEED_MS, evaluate_frame_conflicts_from_config
from src.perception.detector_tracker import IPerceptionSource

DeterministicVariant = Literal["M0", "M1"]
DETERMINISTIC_VARIANTS: Final[tuple[DeterministicVariant, ...]] = ("M0", "M1")


class IUncertaintyModel(Protocol):
    """Port interface for uncertainty radius estimators (M0-M4)."""

    @property
    def variant(self) -> AblationVariant:
        """Ablation variant served by this uncertainty adapter."""
        ...

    def predict_radii(self, state: BEVObjectState) -> tuple[float, float]:
        """Return calibrated ellipse half-axes ``(r_x_m, r_y_m)`` in meters."""
        ...

    def apply_to_states(self, states: Sequence[BEVObjectState]) -> list[BEVObjectState]:
        """Attach uncertainty radii ``(r_x_m, r_y_m)`` to all states in a frame."""
        ...


class DeterministicZeroCP:
    """Deterministic baseline uncertainty adapter emitting zero radii for M0/M1."""

    def __init__(self, variant: DeterministicVariant = "M1") -> None:
        if variant not in DETERMINISTIC_VARIANTS:
            raise SchemaValidationError(
                f"DeterministicZeroCP supports only {DETERMINISTIC_VARIANTS}, got {variant!r}."
            )
        self._variant: DeterministicVariant = variant

    @property
    def variant(self) -> DeterministicVariant:
        """Ablation variant ('M0' or 'M1')."""
        return self._variant

    def predict_radii(self, state: BEVObjectState) -> tuple[float, float]:
        """Return zero uncertainty radii ``(0.0, 0.0)`` for deterministic baselines."""
        _ = state
        return (0.0, 0.0)

    def apply_to_states(self, states: Sequence[BEVObjectState]) -> list[BEVObjectState]:
        """Return frame states guaranteed to carry ``r_x_m == 0.0`` and ``r_y_m == 0.0``."""
        updated: list[BEVObjectState] = []
        for state in states:
            r_x, r_y = self.predict_radii(state)
            if state.r_x_m != r_x or state.r_y_m != r_y:
                updated.append(replace(state, r_x_m=r_x, r_y_m=r_y))
            else:
                updated.append(state)
        return updated


@dataclass(frozen=True, slots=True)
class GTFrameRecord:
    """Ground-truth BEV objects and split metadata for one ``(sequence_id, frame_id)``."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    split: SplitName
    objects: tuple[GroundTruthBEVObject, ...]


@dataclass(frozen=True, slots=True)
class SequenceBaselineMetrics:
    """Per-sequence baseline kinematic, matching, and safety summary."""

    sequence_id: str
    num_frames: int
    num_matched_samples: int
    num_unmatched_preds: int
    num_unmatched_gts: int
    num_out_of_range_preds: int
    mae_pos_m: float
    rmse_pos_m: float
    mae_vel_ms: float | None
    rmse_vel_ms: float | None
    num_gt_events: int
    fnr: float
    far: float


@dataclass(frozen=True, slots=True)
class BaselineRunResult:
    """Complete evaluation output for one deterministic ablation run (M0 or M1)."""

    variant: DeterministicVariant
    sequence_ids: tuple[str, ...]
    num_frames_processed: int
    num_matched_samples: int
    num_unmatched_preds: int
    num_unmatched_gts: int
    num_out_of_range_preds: int
    position_eval: PositionAndUncertaintyEvaluation
    safety_eval: SafetyMetricsResult
    performance_profile: PerformanceProfileResult
    sequence_metrics: tuple[SequenceBaselineMetrics, ...]
    gt_events: tuple[GTConflictEvent, ...]
    frame_predictions: tuple[FrameConflictPredictions, ...]


@dataclass(frozen=True, slots=True)
class BaselineComparisonAudit:
    """Side-by-side audit comparing M0 (raw diff) against M1 (BEV Kalman + window)."""

    m0: BaselineRunResult
    m1: BaselineRunResult
    mae_pos_delta_m: float
    rmse_pos_delta_m: float
    mae_vel_reduction_ms: float
    rmse_vel_reduction_ms: float
    mae_vel_reduction_pct: float
    rmse_vel_reduction_pct: float
    fnr_delta: float
    far_delta: float
    m1_reduces_velocity_error: bool


def _build_gt_track_id_map(
    sequences: Sequence[str],
    raw_track_ids: Sequence[str],
) -> dict[tuple[str, str], int]:
    """Deterministically map per-sequence GT string IDs to unique non-negative ints."""
    by_seq: dict[str, set[str]] = {}
    for seq, raw_id in zip(sequences, raw_track_ids, strict=True):
        by_seq.setdefault(seq, set()).add(raw_id)

    mapping: dict[tuple[str, str], int] = {}
    for seq, id_set in by_seq.items():
        if all(tid.isdigit() for tid in id_set):
            parsed = {tid: int(tid) for tid in id_set}
            if len(set(parsed.values())) == len(id_set):
                for tid, tid_int in parsed.items():
                    mapping[(seq, tid)] = tid_int
                continue
        for idx, tid in enumerate(sorted(id_set)):
            mapping[(seq, tid)] = idx
    return mapping


def load_gt_bev_by_frame(
    gt_table: pa.Table,
    *,
    split_filter: SplitName | None = "test",
    scenarios: set[str] | None = None,
) -> tuple[dict[tuple[str, int], GTFrameRecord], dict[str, list[GTFrameRecord]]]:
    """Validate ``gt_bev.parquet`` and index GT BEV objects per sequence and frame.

    When ``split_filter`` is set (default ``"test"``), non-matching rows are excluded
    and test-split purity is enforced downstream before any metric calculation.
    """
    validated = validate_gt_bev_table(gt_table)
    if split_filter is not None:
        validate_split_label(split_filter)

    seqs = cast(list[str], validated["sequence_id"].to_pylist())
    fids = cast(list[int], validated["frame_id"].to_pylist())
    tss = cast(list[float], validated["timestamp_s"].to_pylist())
    tids = cast(list[str], validated["gt_track_id"].to_pylist())
    cnames = cast(list[str], validated["class_name"].to_pylist())
    xs = cast(list[float], validated["gt_x_m"].to_pylist())
    ys = cast(list[float], validated["gt_y_m"].to_pylist())
    vxs = cast(list[float], validated["gt_vx_ms"].to_pylist())
    vys = cast(list[float], validated["gt_vy_ms"].to_pylist())
    splits = cast(list[str], validated["split"].to_pylist())

    id_map = _build_gt_track_id_map(seqs, tids)

    grouped_objects: dict[tuple[str, int], list[GroundTruthBEVObject]] = {}
    frame_meta: dict[tuple[str, int], tuple[float, SplitName]] = {}

    for seq, fid_raw, ts_raw, tid_raw, cname, x_raw, y_raw, vx_raw, vy_raw, sp_raw in zip(
        seqs, fids, tss, tids, cnames, xs, ys, vxs, vys, splits, strict=True
    ):
        if scenarios is not None and seq not in scenarios:
            continue
        sp = validate_split_label(sp_raw)
        if split_filter is not None and sp != split_filter:
            continue

        fid = int(fid_raw)
        ts = float(ts_raw)
        key = (seq, fid)
        if key not in frame_meta:
            frame_meta[key] = (ts, sp)
            grouped_objects[key] = []
        else:
            prev_ts, prev_sp = frame_meta[key]
            if abs(prev_ts - ts) > 1e-6 or prev_sp != sp:
                raise SchemaValidationError(
                    f"Inconsistent timestamp/split inside GT frame {key}: "
                    f"({prev_ts}, {prev_sp}) vs ({ts}, {sp})."
                )

        grouped_objects[key].append(
            GroundTruthBEVObject(
                sequence_id=seq,
                frame_id=fid,
                gt_track_id=id_map[(seq, tid_raw)],
                class_name=cname,
                x_m=float(x_raw),
                y_m=float(y_raw),
                vx_ms=float(vx_raw),
                vy_ms=float(vy_raw),
            )
        )

    records_by_key: dict[tuple[str, int], GTFrameRecord] = {}
    records_by_seq: dict[str, list[GTFrameRecord]] = {}
    for key in sorted(frame_meta.keys()):
        seq, fid = key
        ts, sp = frame_meta[key]
        objs = tuple(sorted(grouped_objects[key], key=lambda item: item.gt_track_id))
        rec = GTFrameRecord(
            sequence_id=seq,
            frame_id=fid,
            timestamp_s=ts,
            split=sp,
            objects=objs,
        )
        records_by_key[key] = rec
        records_by_seq.setdefault(seq, []).append(rec)

    for seq in records_by_seq:
        records_by_seq[seq].sort(key=lambda item: (item.frame_id, item.timestamp_s))

    return records_by_key, records_by_seq


def _percentage_reduction(baseline: float | None, candidate: float | None) -> float:
    """Return signed percent reduction ``100 * (baseline - candidate) / baseline``."""
    if baseline is None or candidate is None:
        return 0.0
    if not (math.isfinite(baseline) and math.isfinite(candidate)) or baseline <= 0.0:
        return 0.0
    return 100.0 * (baseline - candidate) / baseline


def _vel_reduction(baseline: float | None, candidate: float | None) -> float:
    """Return ``baseline - candidate`` velocity error delta (NaN if missing)."""
    if baseline is None or candidate is None:
        return math.nan
    return baseline - candidate


def _build_sequence_metrics(
    sequence_id: str,
    *,
    num_frames: int,
    seq_samples: Sequence[MatchedEvaluationSample],
    seq_splits: Sequence[str],
    num_unmatched_preds: int,
    num_unmatched_gts: int,
    num_out_of_range_preds: int,
    seq_gt_events: Sequence[GTConflictEvent],
    seq_frame_preds: Sequence[FrameConflictPredictions],
    alpha: float,
) -> SequenceBaselineMetrics:
    """Aggregate matched kinematics and near-miss metrics for a single sequence."""
    pos_eval = evaluate_matched_samples(seq_samples, alpha=alpha, splits=seq_splits)
    safety_eval = evaluate_safety_metrics(seq_gt_events, seq_frame_preds)
    return SequenceBaselineMetrics(
        sequence_id=sequence_id,
        num_frames=num_frames,
        num_matched_samples=len(seq_samples),
        num_unmatched_preds=num_unmatched_preds,
        num_unmatched_gts=num_unmatched_gts,
        num_out_of_range_preds=num_out_of_range_preds,
        mae_pos_m=pos_eval.aggregate.mae_pos_m,
        rmse_pos_m=pos_eval.aggregate.rmse_pos_m,
        mae_vel_ms=pos_eval.aggregate.mae_vel_ms,
        rmse_vel_ms=pos_eval.aggregate.rmse_vel_ms,
        num_gt_events=len(seq_gt_events),
        fnr=safety_eval.fnr,
        far=safety_eval.far,
    )


def run_deterministic_variant(
    variant: DeterministicVariant,
    *,
    perception_source: IPerceptionSource,
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    scenarios: set[str] | None = None,
    match_gate_m: float | None = None,
    min_object_speed_ms: float = DEFAULT_MIN_OBJECT_SPEED_MS,
    uncertainty_model: IUncertaintyModel | None = None,
) -> BaselineRunResult:
    """Execute Phase B baseline pipeline (M0 or M1) on ``split == "test"`` only.

    Enforces:
    - Ground-plane bottom-center projection with calibrated homography (never full-frame warp).
    - Strict ``split == "test"`` filtering and ``assert_test_split_only`` anti-leakage checks.
    - Explicit ``tracker.reset()`` at every ``sequence_id`` and split boundary.
    - Actual timestamp kinematics (e.g. ``10 Hz`` TruckV2X ``dt = 0.1 s``).
    """
    if variant not in DETERMINISTIC_VARIANTS:
        raise SchemaValidationError(
            f"run_deterministic_variant supports only {DETERMINISTIC_VARIANTS}, got {variant!r}."
        )
    h_mat = validate_homography_matrix(homography_matrix)
    gate_m = (
        float(experiments_config.kinematics.match_gate_m)
        if match_gate_m is None
        else float(match_gate_m)
    )
    unc_adapter: IUncertaintyModel = (
        DeterministicZeroCP(variant) if uncertainty_model is None else uncertainty_model
    )
    if unc_adapter.variant != variant:
        raise SchemaValidationError(
            f"Uncertainty adapter variant '{unc_adapter.variant}' does not match '{variant}'."
        )

    gt_by_key, gt_by_seq = load_gt_bev_by_frame(
        gt_table,
        split_filter="test",
        scenarios=scenarios,
    )
    all_gt_by_key, _ = load_gt_bev_by_frame(
        gt_table,
        split_filter=None,
        scenarios=scenarios,
    )
    if not gt_by_seq:
        raise SchemaValidationError(
            "No GT rows with split == 'test' found for the requested scenario filter."
        )

    available_seqs = set(perception_source.sequence_ids)
    target_sequences = tuple(seq for seq in sorted(gt_by_seq) if seq in available_seqs)
    if not target_sequences:
        raise SchemaValidationError(
            "No overlapping sequence_id values between IPerceptionSource and GT 'test' split."
        )

    tracker = BEVKinematicTracker.from_config(experiments_config.kinematics, variant=variant)
    profiler = FrameLatencyProfiler()

    all_samples: list[MatchedEvaluationSample] = []
    all_sample_splits: list[str] = []
    all_frame_preds: list[FrameConflictPredictions] = []
    all_gt_frames: list[tuple[str, int, float, Sequence[GroundTruthBEVObject]]] = []

    total_frames = 0
    total_unmatched_preds = 0
    total_unmatched_gts = 0
    total_oor_preds = 0
    sequence_metrics_list: list[SequenceBaselineMetrics] = []

    for seq_id in target_sequences:
        tracker.reset()
        active_split: SplitName | None = None

        seq_samples: list[MatchedEvaluationSample] = []
        seq_splits: list[str] = []
        seq_frame_preds: list[FrameConflictPredictions] = []
        seq_gt_frames: list[tuple[str, int, float, Sequence[GroundTruthBEVObject]]] = []
        seq_frames = 0
        seq_unmatched_preds = 0
        seq_unmatched_gts = 0
        seq_oor_preds = 0

        for frame_id, timestamp_s, detections in perception_source.iter_sequence_frames(seq_id):
            key = (seq_id, frame_id)
            gt_rec = gt_by_key.get(key)
            if gt_rec is None:
                # Explicitly skip non-test splits (dev/cal) or pruned buffer frames;
                # reset if traversing an earlier split so zero state leaks into test.
                full_rec = all_gt_by_key.get(key)
                if full_rec is not None and full_rec.split != active_split:
                    tracker.reset()
                    active_split = full_rec.split
                continue

            if active_split != gt_rec.split:
                assert_test_split_only([gt_rec.split])
                tracker.reset()
                active_split = gt_rec.split

            total_frames += 1
            seq_frames += 1
            all_gt_frames.append((seq_id, frame_id, timestamp_s, gt_rec.objects))
            seq_gt_frames.append((seq_id, frame_id, timestamp_s, gt_rec.objects))

            raw_states: list[BEVObjectState]
            conflicts: list[ConflictPairResult]
            bounds = camera_config.bev_bounds
            x_abs_max_m = max(abs(bounds.x_min), abs(bounds.x_max))
            with profiler.measure_frame():
                projected = project_detections_to_bev(
                    detections,
                    h_mat,
                    image_height=camera_config.image_height,
                    y_min_m=bounds.y_min,
                    y_max_m=bounds.y_max,
                    x_abs_max_m=x_abs_max_m,
                    roi_polygon_px=camera_config.roi_polygon_px,
                )
                observations = [
                    BEVObservation.from_projected_detection(proj) for proj in projected
                ]
                raw_states = tracker.update_frame(seq_id, frame_id, timestamp_s, observations)
                states = unc_adapter.apply_to_states(raw_states)
                eligible_states = [
                    state
                    for state in states
                    if not state.is_out_of_range and state.track_id >= 0
                ]
                conflicts = evaluate_frame_conflicts_from_config(
                    eligible_states,
                    experiments_config,
                    min_object_speed_ms=min_object_speed_ms,
                )

            matching = match_frame_predictions_to_gt(
                states,
                gt_rec.objects,
                match_gate_m=gate_m,
            )
            track_map = {
                pred_tid: gt_tid
                for pred_tid, gt_tid in build_track_map_from_matching(matching).items()
                if pred_tid >= 0
            }

            frame_pred = FrameConflictPredictions(
                sequence_id=seq_id,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                conflicts=tuple(conflicts),
                pred_to_gt_track_map=track_map,
            )
            all_frame_preds.append(frame_pred)
            seq_frame_preds.append(frame_pred)

            seq_unmatched_preds += len(matching.unmatched_pred_indices)
            seq_unmatched_gts += len(matching.unmatched_gt_indices)
            seq_oor_preds += len(matching.excluded_out_of_range_pred_indices)

            for pair in matching.matches:
                sample = MatchedEvaluationSample(
                    pred=states[pair.pred_index],
                    gt=gt_rec.objects[pair.gt_index],
                )
                seq_samples.append(sample)
                seq_splits.append(gt_rec.split)
                all_samples.append(sample)
                all_sample_splits.append(gt_rec.split)

        total_unmatched_preds += seq_unmatched_preds
        total_unmatched_gts += seq_unmatched_gts
        total_oor_preds += seq_oor_preds

        seq_gt_events = extract_gt_conflict_events(
            seq_gt_frames,
            spatial_gate_m=experiments_config.kinematics.spatial_gate_m,
            min_rel_speed_ms=experiments_config.kinematics.min_rel_speed_ms,
            ttc_critical_s=experiments_config.risk_thresholds.ttc_critical_s,
        )
        sequence_metrics_list.append(
            _build_sequence_metrics(
                seq_id,
                num_frames=seq_frames,
                seq_samples=seq_samples,
                seq_splits=seq_splits,
                num_unmatched_preds=seq_unmatched_preds,
                num_unmatched_gts=seq_unmatched_gts,
                num_out_of_range_preds=seq_oor_preds,
                seq_gt_events=seq_gt_events,
                seq_frame_preds=seq_frame_preds,
                alpha=experiments_config.uncertainty.alpha,
            )
        )

    tracker.reset()

    if total_frames == 0:
        raise SchemaValidationError(
            "Perception source yielded zero frames matching GT split == 'test'."
        )

    assert_test_split_only(all_sample_splits)
    pos_eval = evaluate_matched_samples(
        all_samples,
        alpha=experiments_config.uncertainty.alpha,
        splits=all_sample_splits,
    )
    gt_events = extract_gt_conflict_events(
        all_gt_frames,
        spatial_gate_m=experiments_config.kinematics.spatial_gate_m,
        min_rel_speed_ms=experiments_config.kinematics.min_rel_speed_ms,
        ttc_critical_s=experiments_config.risk_thresholds.ttc_critical_s,
    )
    safety_eval = evaluate_safety_metrics(gt_events, all_frame_preds)
    perf_profile = profiler.summary()

    return BaselineRunResult(
        variant=variant,
        sequence_ids=target_sequences,
        num_frames_processed=total_frames,
        num_matched_samples=len(all_samples),
        num_unmatched_preds=total_unmatched_preds,
        num_unmatched_gts=total_unmatched_gts,
        num_out_of_range_preds=total_oor_preds,
        position_eval=pos_eval,
        safety_eval=safety_eval,
        performance_profile=perf_profile,
        sequence_metrics=tuple(sequence_metrics_list),
        gt_events=tuple(gt_events),
        frame_predictions=tuple(all_frame_preds),
    )


def audit_m0_vs_m1_baseline(
    *,
    perception_source: IPerceptionSource,
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    scenarios: set[str] | None = None,
    match_gate_m: float | None = None,
    min_object_speed_ms: float = DEFAULT_MIN_OBJECT_SPEED_MS,
) -> BaselineComparisonAudit:
    """Run both M0 and M1 end-to-end on clean perception cache and audit velocity gain."""
    m0_res = run_deterministic_variant(
        "M0",
        perception_source=perception_source,
        gt_table=gt_table,
        homography_matrix=homography_matrix,
        camera_config=camera_config,
        experiments_config=experiments_config,
        scenarios=scenarios,
        match_gate_m=match_gate_m,
        min_object_speed_ms=min_object_speed_ms,
    )
    m1_res = run_deterministic_variant(
        "M1",
        perception_source=perception_source,
        gt_table=gt_table,
        homography_matrix=homography_matrix,
        camera_config=camera_config,
        experiments_config=experiments_config,
        scenarios=scenarios,
        match_gate_m=match_gate_m,
        min_object_speed_ms=min_object_speed_ms,
    )

    m0_agg = m0_res.position_eval.aggregate
    m1_agg = m1_res.position_eval.aggregate

    mae_vel_red = _vel_reduction(m0_agg.mae_vel_ms, m1_agg.mae_vel_ms)
    rmse_vel_red = _vel_reduction(m0_agg.rmse_vel_ms, m1_agg.rmse_vel_ms)
    reduces_vel = (
        math.isfinite(mae_vel_red)
        and math.isfinite(rmse_vel_red)
        and mae_vel_red > 0.0
        and rmse_vel_red > 0.0
    )

    return BaselineComparisonAudit(
        m0=m0_res,
        m1=m1_res,
        mae_pos_delta_m=m1_agg.mae_pos_m - m0_agg.mae_pos_m,
        rmse_pos_delta_m=m1_agg.rmse_pos_m - m0_agg.rmse_pos_m,
        mae_vel_reduction_ms=mae_vel_red,
        rmse_vel_reduction_ms=rmse_vel_red,
        mae_vel_reduction_pct=_percentage_reduction(m0_agg.mae_vel_ms, m1_agg.mae_vel_ms),
        rmse_vel_reduction_pct=_percentage_reduction(m0_agg.rmse_vel_ms, m1_agg.rmse_vel_ms),
        fnr_delta=m1_res.safety_eval.fnr - m0_res.safety_eval.fnr,
        far_delta=m1_res.safety_eval.far - m0_res.safety_eval.far,
        m1_reduces_velocity_error=reduces_vel,
    )


def format_baseline_audit_csv(audit: BaselineComparisonAudit) -> str:
    """Serialize M0 vs M1 aggregate + Near/Mid/Far audit rows into CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "variant",
            "stratum",
            "num_frames",
            "num_matched",
            "mae_pos_m",
            "rmse_pos_m",
            "mae_vel_ms",
            "rmse_vel_ms",
            "fnr",
            "far",
            "pair_level_far",
            "mean_lead_time_s",
            "median_latency_ms",
            "p95_latency_ms",
            "peak_rss_mb",
        ]
    )

    for run in (audit.m0, audit.m1):
        safety = run.safety_eval
        perf = run.performance_profile
        for stratum in (
            run.position_eval.aggregate,
            run.position_eval.near,
            run.position_eval.mid,
            run.position_eval.far,
        ):
            is_all = stratum.zone_name == "Aggregate"
            vel_mae_str = f"{stratum.mae_vel_ms:.6f}" if stratum.mae_vel_ms is not None else ""
            vel_rmse_str = f"{stratum.rmse_vel_ms:.6f}" if stratum.rmse_vel_ms is not None else ""
            writer.writerow(
                [
                    run.variant,
                    stratum.zone_name,
                    run.num_frames_processed,
                    stratum.count,
                    f"{stratum.mae_pos_m:.6f}",
                    f"{stratum.rmse_pos_m:.6f}",
                    vel_mae_str,
                    vel_rmse_str,
                    f"{safety.fnr:.6f}" if is_all else "",
                    f"{safety.far:.6f}" if is_all else "",
                    f"{safety.pair_level_far:.6f}" if is_all else "",
                    (
                        f"{safety.mean_lead_time_s:.6f}"
                        if is_all and safety.mean_lead_time_s is not None
                        else ""
                    ),
                    f"{perf.median_latency_ms:.6f}" if is_all else "",
                    f"{perf.p95_latency_ms:.6f}" if is_all else "",
                    f"{perf.peak_rss_mb:.3f}" if is_all else "",
                ]
            )
    return buffer.getvalue()


def write_baseline_audit_csv(audit: BaselineComparisonAudit, output_path: Path | str) -> Path:
    """Atomically write the M0 vs M1 baseline audit CSV to disk."""
    csv_text = format_baseline_audit_csv(audit)
    return atomic_write_text(output_path, csv_text)


__all__ = [
    "DETERMINISTIC_VARIANTS",
    "BaselineComparisonAudit",
    "BaselineRunResult",
    "DeterministicVariant",
    "DeterministicZeroCP",
    "GTFrameRecord",
    "IUncertaintyModel",
    "SequenceBaselineMetrics",
    "audit_m0_vs_m1_baseline",
    "format_baseline_audit_csv",
    "load_gt_bev_by_frame",
    "run_deterministic_variant",
    "write_baseline_audit_csv",
]
