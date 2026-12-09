"""CLI Offscreen Dual-Pane Visualizer for TruckV2X & local static videos (M5.1 / M5.2).

Renders fixed ``1280x720`` BGR frames via ``IVisualSink`` (``HeadlessMP4Writer`` capped
to <= 120 s and/or ``MatplotlibPreviewSink``), enforcing SHA-256 calibration locks,
strict coordinate-only homography (zero ``cv2.warpPerspective``), zero ``cv2.imshow()``,
and sequential reset / MPS cleanup guarantees.
"""

from __future__ import annotations

import argparse
import io
import itertools
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import cv2
import numpy as np
import numpy.typing as npt
import pyarrow as pa

from src.config import CameraConfig, ExperimentsConfig, load_camera_config, load_experiments_config
from src.contracts import (
    MIN_FREE_DISK_GB,
    VALID_ABLATION_VARIANTS,
    VALID_DETECTOR_MODELS,
    VALID_WEATHERS,
    AblationVariant,
    BEVObjectState,
    CPCalibrationParams,
    Detection2D,
    DetectorModelName,
    SplitName,
    WeatherScenario,
)
from src.data_io.degradation import WeatherDegrader
from src.data_io.gt_index import GTFrameRecord, load_gt_bev_by_frame
from src.data_io.parquet_schema import read_gt_bev_parquet
from src.data_io.truckv2x_parser import TRUCKV2X_DT_S, discover_truckv2x_scenarios
from src.evaluation.metrics import FrameLatencyProfiler, PerformanceProfileResult
from src.evaluation.pipeline import _apply_radii_with_details, _step_online_aci_causally
from src.evaluation.visualizer import (
    MAX_DEMO_CLIP_DURATION_S,
    DualPaneVisualizer,
    HeadlessMP4Writer,
    IVisualSink,
    MatplotlibPreviewSink,
)
from src.exceptions import SchemaValidationError
from src.geometry.homography import (
    load_homography,
    project_detections_to_bev,
    validate_homography_matrix,
)
from src.geometry.matching import MatchedPair, match_frame_predictions_to_gt
from src.infra import check_free_disk_space, lock_random_seed
from src.kinematics.bev_kalman import BEVKinematicTracker, BEVObservation
from src.kinematics.ttc_cpa import evaluate_frame_conflicts_from_config
from src.perception.detector_tracker import (
    LiveMPSDetectorTracker,
    ParquetCacheReader,
    resolve_weights_path,
)
from src.perception.video_source import inspect_local_video, iter_local_video_frames
from src.uncertainty.adapters import OnlineACIAdapter, create_uncertainty_adapter
from src.uncertainty.calibration_pipeline import (
    calibrate_homoscedastic_m2_from_samples,
    collect_calibration_samples,
)
from src.uncertainty.online_aci import ACIFeedbackMode
from src.uncertainty.split_cp import (
    CalibrationScoreBank,
    SplitCPCalibrationOutput,
    load_cp_artifacts,
)

DEFAULT_DEMO_MAX_DURATION_S: Final[float] = 20.0


@dataclass(frozen=True, slots=True)
class DemoVisualizerSummary:
    """Execution telemetry and artifact paths produced by ``06_demo_visualizer.py``."""

    variant: AblationVariant
    weather: WeatherScenario
    sequence_id: str
    num_frames_rendered: int
    render_performance: PerformanceProfileResult
    pipeline_performance: PerformanceProfileResult
    output_video_path: Path | None
    preview_paths: tuple[Path, ...]
    final_alpha_t: float | None


def _iter_raw_sequence_frames(
    roadside_dir: Path,
    *,
    allowed_frames: set[int] | None = None,
) -> Iterator[tuple[int, float, npt.NDArray[np.uint8]]]:
    """Yield ``(frame_id, timestamp_s, bgr_img)`` sorted ascending from TruckV2X ``roadside/``."""
    img_paths = sorted(roadside_dir.glob("*_camera0.jpg"))
    if not img_paths:
        raise SchemaValidationError(f"No '*_camera0.jpg' frames found in '{roadside_dir}'.")
    for img_path in img_paths:
        stem_prefix = img_path.name.split("_", 1)[0]
        if not stem_prefix.isdigit():
            continue
        fid = int(stem_prefix)
        if allowed_frames is not None and fid not in allowed_frames:
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise SchemaValidationError(f"Failed to decode raw image '{img_path}'.")
        yield (
            fid,
            float(fid) * TRUCKV2X_DT_S,
            np.ascontiguousarray(bgr, dtype=np.uint8),
        )


def _create_live_detector(
    *,
    detector_model: DetectorModelName,
    weights_path: Path | str | None,
    weather: WeatherScenario,
    device: str,
    conf_thresh: float,
    seed: int,
) -> LiveMPSDetectorTracker:
    resolved_weights = (
        weights_path if weights_path is not None else resolve_weights_path(detector_model)
    )
    return LiveMPSDetectorTracker(
        weights_path=resolved_weights,
        device=device,
        conf_thresh=conf_thresh,
        weather=weather,
        seed=seed,
    )


def _infer_fps_from_timestamps(timestamps: Sequence[float], default_fps: float = 10.0) -> float:
    if len(timestamps) >= 2:
        diffs = np.diff(np.asarray(timestamps, dtype=np.float64))
        pos = diffs[diffs > 1e-6]
        if pos.size > 0:
            return float(1.0 / float(np.median(pos)))
    return float(default_fps)


def _resolve_target_sequences(
    available: Sequence[str],
    *,
    sequence_id: str | None,
    sequence_ids: Sequence[str] | None,
    all_sequences: bool,
    source_desc: str,
) -> tuple[str, ...]:
    if not available:
        raise SchemaValidationError(f"No sequences available in {source_desc}.")
    if all_sequences:
        return tuple(available)
    if sequence_ids is not None:
        if not sequence_ids:
            raise SchemaValidationError("'sequence_ids' cannot be empty.")
        avail_set = set(available)
        missing = [s for s in sequence_ids if s not in avail_set]
        if missing:
            raise SchemaValidationError(
                f"Sequences {missing} not found in {source_desc} (available: {list(available)})."
            )
        return tuple(sequence_ids)
    chosen = sequence_id if sequence_id is not None else available[0]
    if chosen not in set(available):
        raise SchemaValidationError(
            f"Sequence '{chosen}' not found in {source_desc} (available: {list(available)})."
        )
    return (chosen,)


def run_demo_visualizer(
    *,
    variant: AblationVariant = "M4",
    homography_matrix: npt.ArrayLike | None = None,
    homography_path: Path | str = Path("artifacts/homography_H.npy"),
    cp_params_path: Path | str = Path("artifacts/cp_params.json"),
    cal_scores_path: Path | str = Path("artifacts/cal_scores.npz"),
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    det_cache_path: Path | None = None,
    gt_table: pa.Table | None = None,
    raw_root: Path | None = None,
    video_path: Path | None = None,
    sequence_id: str | None = None,
    sequence_ids: Sequence[str] | None = None,
    all_sequences: bool = False,
    split_filter: SplitName | None = "test",
    weather: WeatherScenario = "clean",
    detector_model: DetectorModelName = "yolo11s",
    weights_path: Path | str | None = None,
    device: str | None = None,
    clean_cal_cache: Path | None = None,
    m2_calibration_override: SplitCPCalibrationOutput | None = None,
    aci_feedback_mode: ACIFeedbackMode | None = None,
    live_detector: Any | None = None,
    output_video_path: Path | None = None,
    preview_dir: Path | None = None,
    extra_sinks: Sequence[IVisualSink] = (),
    max_duration_s: float = DEFAULT_DEMO_MAX_DURATION_S,
    max_frames: int | None = None,
    apply_weather_to_display: bool = True,
    check_disk: bool = True,
) -> DemoVisualizerSummary:
    """Execute end-to-end Dual-Pane Visualizer pipeline over Parquet cache, raw RSU, or video."""
    if variant not in VALID_ABLATION_VARIANTS:
        raise SchemaValidationError(f"Unsupported visualizer mode {variant!r}.")
    if weather not in VALID_WEATHERS:
        raise SchemaValidationError(f"Unsupported weather '{weather}'.")
    if max_duration_s <= 0.0 or max_duration_s > MAX_DEMO_CLIP_DURATION_S:
        raise SchemaValidationError(
            f"'max_duration_s' must be in (0, {MAX_DEMO_CLIP_DURATION_S}], got {max_duration_s}."
        )
    if max_frames is not None and max_frames < 1:
        raise SchemaValidationError(f"'max_frames' must be >= 1, got {max_frames}.")
    if det_cache_path is None and video_path is None and raw_root is None:
        raise SchemaValidationError(
            "Provide at least one input source: --det-cache, --video, or --raw-root."
        )
    if video_path is not None and det_cache_path is not None:
        raise SchemaValidationError("Cannot combine --video and --det-cache simultaneously.")
    if sequence_id is not None and sequence_ids is not None:
        raise SchemaValidationError("Specify either 'sequence_id' or 'sequence_ids', not both.")
    if all_sequences and (sequence_id is not None or sequence_ids is not None):
        raise SchemaValidationError(
            "Cannot combine 'all_sequences=True' with 'sequence_id' or 'sequence_ids'."
        )
    if video_path is not None and (sequence_ids is not None or all_sequences):
        raise SchemaValidationError(
            "'sequence_ids' and 'all_sequences' apply to TruckV2X inputs, not '--video'."
        )

    h_mat = (
        validate_homography_matrix(homography_matrix)
        if homography_matrix is not None
        else load_homography(homography_path)
    )

    if output_video_path is not None and check_disk:
        check_free_disk_space(output_video_path, min_free_gb=MIN_FREE_DISK_GB)
    if preview_dir is not None and check_disk:
        check_free_disk_space(preview_dir, min_free_gb=MIN_FREE_DISK_GB)

    # Mandatory SHA-256 lock verification for CP/ACI variants (System Invariant #6)
    cp_params: CPCalibrationParams | None = None
    score_bank: CalibrationScoreBank | None = None
    if variant in ("M2", "M3", "M4"):
        cp_params, score_bank = load_cp_artifacts(
            cp_params_path=cp_params_path,
            homography_path=homography_path,
            cal_scores_path=cal_scores_path if variant == "M4" else None,
        )

    m2_cal: SplitCPCalibrationOutput | None = m2_calibration_override
    if variant == "M2" and m2_cal is None:
        if gt_table is None:
            raise SchemaValidationError(
                "Mode 'M2' requires --gt-parquet + clean 'cal' cache (or explicit override)."
            )
        cal_src = clean_cal_cache or det_cache_path
        if cal_src is None:
            raise SchemaValidationError(
                "Mode 'M2' requires --clean-cal-cache or clean --det-cache."
            )
        cal_reader = ParquetCacheReader(
            cal_src,
            gt_table=gt_table,
            image_width=camera_config.image_width,
            image_height=camera_config.image_height,
        )
        cal_samples = collect_calibration_samples(
            perception_source=cal_reader,
            gt_table=gt_table,
            homography_matrix=h_mat,
            camera_config=camera_config,
            experiments_config=experiments_config,
            calibration_splits=("cal",),
            require_dev=False,
        )
        m2_cal = calibrate_homoscedastic_m2_from_samples(
            cal_samples, alpha=experiments_config.uncertainty.alpha
        )

    # Resolve ACI feedback mode cleanly: kalman_innovation for local video/GT-free streams
    resolved_feedback: ACIFeedbackMode
    if aci_feedback_mode is not None:
        resolved_feedback = aci_feedback_mode
    elif video_path is not None or gt_table is None:
        resolved_feedback = "kalman_innovation"
    else:
        resolved_feedback = "supervised_gt"

    if resolved_feedback == "supervised_gt" and gt_table is None and variant == "M4":
        raise SchemaValidationError(
            "ACI feedback_mode='supervised_gt' requires --gt-parquet; use 'kalman_innovation' "
            "for unlabeled or local video streams."
        )

    unc_adapter = create_uncertainty_adapter(
        variant,
        cp_params=cp_params,
        score_bank=score_bank,
        m2_calibration=m2_cal,
        uncertainty_config=experiments_config.uncertainty,
        feedback_mode=resolved_feedback,
    )
    tracker = BEVKinematicTracker.from_config(experiments_config.kinematics, variant=variant)
    visualizer = DualPaneVisualizer(r_y_high_unc_m=experiments_config.uncertainty.r_y_high_unc_m)

    gt_by_key: dict[tuple[str, int], GTFrameRecord] = {}
    if gt_table is not None:
        gt_by_key, _ = load_gt_bev_by_frame(gt_table, split_filter=split_filter)

    roadside_dirs: dict[str, Path] = {}
    if raw_root is not None:
        for ref in discover_truckv2x_scenarios(raw_root):
            roadside_dirs[ref.sequence_id] = ref.roadside_dir

    # Build lazy frame stream & determine video FPS (O(1) image RAM for <= 120 s videos)
    active_weather = weather
    owns_live_tracker = False
    active_live: Any | None = live_detector
    resolved_seq_label: str
    output_fps: float
    # Tuple: (seq_id, is_seq_start, frame_id, seq_ts_s, clip_ts_s, frame_bgr, detections)
    frame_iter: Iterator[
        tuple[str, bool, int, float, float, npt.NDArray[np.uint8] | None, list[Detection2D]]
    ]

    try:
        if det_cache_path is not None:
            reader = ParquetCacheReader(
                det_cache_path,
                gt_table=gt_table,
                image_width=camera_config.image_width,
                image_height=camera_config.image_height,
            )
            active_weather = reader.weather
            target_seq_ids = _resolve_target_sequences(
                reader.sequence_ids,
                sequence_id=sequence_id,
                sequence_ids=sequence_ids,
                all_sequences=all_sequences,
                source_desc=f"detection cache '{det_cache_path}'",
            )
            resolved_seq_label = "+".join(target_seq_ids)
            degrader = (
                WeatherDegrader(active_weather, seed=experiments_config.seed)
                if (apply_weather_to_display and active_weather != "clean")
                else None
            )
            raw_split = split_filter if gt_table is not None else None
            per_seq_frames: list[tuple[str, list[tuple[int, float, list[Detection2D]]]]] = []
            first_seq_ts: list[float] = []
            for seq_id in target_seq_ids:
                seq_rows = list(reader.iter_sequence_frames(seq_id, split=raw_split))
                if seq_rows:
                    if not first_seq_ts:
                        first_seq_ts = [item[1] for item in seq_rows]
                    per_seq_frames.append((seq_id, seq_rows))

            output_fps = _infer_fps_from_timestamps(first_seq_ts, default_fps=10.0)
            frame_step_s = 1.0 / output_fps
            cached_meta: list[tuple[str, bool, int, float, float, list[Detection2D]]] = []
            t0_clip: float | None = None
            last_clip_ts = 0.0
            stop_collect = False
            for seq_id, seq_rows in per_seq_frames:
                if stop_collect:
                    break
                offset_s = (
                    0.0
                    if t0_clip is None
                    else (last_clip_ts + frame_step_s - seq_rows[0][1])
                )
                for local_idx, (fid, ts, dets) in enumerate(seq_rows):
                    clip_ts = ts + offset_s
                    if t0_clip is None:
                        t0_clip = clip_ts
                    if (clip_ts - t0_clip) > max_duration_s + 1e-6:
                        stop_collect = True
                        break
                    if max_frames is not None and len(cached_meta) >= max_frames:
                        stop_collect = True
                        break
                    cached_meta.append((seq_id, local_idx == 0, fid, ts, clip_ts, dets))
                    last_clip_ts = clip_ts

            def _iter_cached_frames(
                items: list[tuple[str, bool, int, float, float, list[Detection2D]]] = cached_meta,
                r_dirs: dict[str, Path] = roadside_dirs,
                w_deg: WeatherDegrader | None = degrader,
            ) -> Iterator[
                tuple[str, bool, int, float, float, npt.NDArray[np.uint8] | None, list[Detection2D]]
            ]:
                for seq_id, is_seq_start, fid, ts, clip_ts, dets in items:
                    r_dir = r_dirs.get(seq_id)
                    frame_img: npt.NDArray[np.uint8] | None = None
                    if r_dir is not None:
                        img_path = r_dir / f"{fid:06d}_camera0.jpg"
                        if img_path.is_file():
                            bgr = cv2.imread(str(img_path))
                            if bgr is not None:
                                bgr_u8 = np.ascontiguousarray(bgr, dtype=np.uint8)
                                frame_img = w_deg.apply_bgr(bgr_u8) if w_deg is not None else bgr_u8
                    yield (seq_id, is_seq_start, fid, ts, clip_ts, frame_img, dets)

            frame_iter = _iter_cached_frames()
        elif video_path is not None:
            video_meta = inspect_local_video(video_path)
            resolved_seq_label = sequence_id if sequence_id is not None else video_meta.path.stem
            output_fps = video_meta.fps
            if active_live is None:
                active_live = _create_live_detector(
                    detector_model=detector_model,
                    weights_path=weights_path,
                    weather=weather,
                    device=device or experiments_config.perception.device,
                    conf_thresh=experiments_config.perception.conf_thresh,
                    seed=experiments_config.seed,
                )
                owns_live_tracker = True

            def _iter_video_stream(
                v_path: Path = video_path,
                live_det: Any = active_live,
                seq_id: str = resolved_seq_label,
            ) -> Iterator[
                tuple[str, bool, int, float, float, npt.NDArray[np.uint8] | None, list[Detection2D]]
            ]:
                raw_frames = iter_local_video_frames(
                    v_path,
                    max_duration_s=max_duration_s,
                    max_frames=max_frames,
                )
                if hasattr(live_det, "track_stream"):
                    for idx_v, (fid, ts, display_img, dets) in enumerate(
                        live_det.track_stream(
                            seq_id,
                            raw_frames,
                            apply_weather=(weather != "clean"),
                            return_degraded_display=apply_weather_to_display,
                        )
                    ):
                        yield (seq_id, idx_v == 0, fid, ts, ts, display_img, dets)
                    return

                for idx_v, (fid, ts, bgr_img) in enumerate(raw_frames):
                    dets = live_det.track_frame(
                        bgr_img,
                        sequence_id=seq_id,
                        frame_id=fid,
                        timestamp_s=ts,
                        apply_weather=(weather != "clean"),
                    )
                    display_img = (
                        live_det.degrader.apply_bgr(bgr_img)
                        if (apply_weather_to_display and weather != "clean")
                        else bgr_img
                    )
                    yield (seq_id, idx_v == 0, fid, ts, ts, display_img, dets)

            frame_iter = _iter_video_stream()
        else:
            assert raw_root is not None
            if not roadside_dirs:
                raise SchemaValidationError(
                    f"No TruckV2X 'roadside/' scenarios found under '{raw_root}'."
                )
            target_seq_ids = _resolve_target_sequences(
                sorted(roadside_dirs),
                sequence_id=sequence_id,
                sequence_ids=sequence_ids,
                all_sequences=all_sequences,
                source_desc=f"raw TruckV2X root '{raw_root}'",
            )
            resolved_seq_label = "+".join(target_seq_ids)
            if active_live is None:
                active_live = _create_live_detector(
                    detector_model=detector_model,
                    weights_path=weights_path,
                    weather=weather,
                    device=device or experiments_config.perception.device,
                    conf_thresh=experiments_config.perception.conf_thresh,
                    seed=experiments_config.seed,
                )
                owns_live_tracker = True
            output_fps = 10.0

            def _iter_raw_stream(
                seqs: tuple[str, ...] = target_seq_ids,
                r_dirs: dict[str, Path] = roadside_dirs,
                live_det: Any = active_live,
            ) -> Iterator[
                tuple[str, bool, int, float, float, npt.NDArray[np.uint8] | None, list[Detection2D]]
            ]:
                t0_clip: float | None = None
                last_clip_ts = 0.0
                total_yielded = 0
                frame_step_s = 1.0 / output_fps
                use_stream = hasattr(live_det, "track_stream")
                stop_all = False

                for seq_idx, seq_id in enumerate(seqs):
                    if stop_all:
                        break
                    if seq_idx > 0 and not use_stream:
                        live_det.reset_sequence()
                    allowed_fids: set[int] | None = None
                    if gt_table is not None:
                        allowed_fids = {fid for (seq, fid) in gt_by_key if seq == seq_id}
                    offset_s: float | None = None
                    seq_clip_ts: list[float] = []

                    def _bounded_seq_frames(
                        r_dir: Path = r_dirs[seq_id],
                        fids_filter: set[int] | None = allowed_fids,
                        ts_sink: list[float] = seq_clip_ts,
                    ) -> Iterator[tuple[int, float, npt.NDArray[np.uint8]]]:
                        nonlocal t0_clip, last_clip_ts, total_yielded, offset_s, stop_all
                        for fid, ts, bgr_img in _iter_raw_sequence_frames(
                            r_dir,
                            allowed_frames=fids_filter,
                        ):
                            if offset_s is None:
                                offset_s = (
                                    0.0
                                    if t0_clip is None
                                    else (last_clip_ts + frame_step_s - ts)
                                )
                            clip_ts = ts + offset_s
                            if t0_clip is None:
                                t0_clip = clip_ts
                            if (clip_ts - t0_clip) > max_duration_s + 1e-6:
                                stop_all = True
                                return
                            if max_frames is not None and total_yielded >= max_frames:
                                stop_all = True
                                return
                            total_yielded += 1
                            last_clip_ts = clip_ts
                            ts_sink.append(clip_ts)
                            yield (fid, ts, bgr_img)

                    if use_stream:
                        for local_idx, (fid, ts, display_img, dets) in enumerate(
                            live_det.track_stream(
                                seq_id,
                                _bounded_seq_frames(),
                                apply_weather=(weather != "clean"),
                                return_degraded_display=apply_weather_to_display,
                            )
                        ):
                            yield (
                                seq_id,
                                local_idx == 0,
                                fid,
                                ts,
                                seq_clip_ts[local_idx],
                                display_img,
                                dets,
                            )
                    else:
                        for local_idx, (fid, ts, bgr_img) in enumerate(_bounded_seq_frames()):
                            dets = live_det.track_frame(
                                bgr_img,
                                sequence_id=seq_id,
                                frame_id=fid,
                                timestamp_s=ts,
                                apply_weather=(weather != "clean"),
                            )
                            display_img = (
                                live_det.degrader.apply_bgr(bgr_img)
                                if (apply_weather_to_display and weather != "clean")
                                else bgr_img
                            )
                            yield (
                                seq_id,
                                local_idx == 0,
                                fid,
                                ts,
                                seq_clip_ts[local_idx],
                                display_img,
                                dets,
                            )

            frame_iter = _iter_raw_stream()

        first_item = next(frame_iter, None)
        if first_item is None:
            raise SchemaValidationError(
                f"Zero frames available to visualize for sequence '{resolved_seq_label}'."
            )
        chained_iter = itertools.chain([first_item], frame_iter)

        sinks: list[IVisualSink] = list(extra_sinks)
        mp4_writer: HeadlessMP4Writer | None = None
        preview_sink: MatplotlibPreviewSink | None = None
        if output_video_path is not None:
            mp4_writer = HeadlessMP4Writer(
                output_video_path,
                fps=output_fps,
                max_duration_s=max_duration_s,
                check_disk=check_disk,
            )
            sinks.append(mp4_writer)
        if preview_dir is not None:
            preview_sink = MatplotlibPreviewSink(preview_dir, check_disk=check_disk)
            sinks.append(preview_sink)

        bounds = camera_config.bev_bounds
        x_abs_max_m = max(abs(bounds.x_min), abs(bounds.x_max))
        pipeline_profiler = FrameLatencyProfiler()
        render_profiler = FrameLatencyProfiler()
        src_wh = (camera_config.image_width, camera_config.image_height)

        tracker.reset()
        unc_adapter.reset()
        final_alpha_t: float | None = None
        num_frames_rendered = 0

        try:
            for idx, (active_seq_id, is_seq_start, fid, ts, clip_ts, frame_img, dets) in enumerate(
                chained_iter
            ):
                if is_seq_start and idx > 0:
                    tracker.reset()
                    unc_adapter.reset()

                with pipeline_profiler.measure_frame():
                    projected = project_detections_to_bev(
                        dets,
                        h_mat,
                        image_height=camera_config.image_height,
                        y_min_m=bounds.y_min,
                        y_max_m=bounds.y_max,
                        x_abs_max_m=x_abs_max_m,
                        roi_polygon_px=camera_config.roi_polygon_px,
                    )
                    observations = [BEVObservation.from_projected_detection(p) for p in projected]
                    raw_states = tracker.update_frame(active_seq_id, fid, ts, observations)
                    states, radii_details = _apply_radii_with_details(unc_adapter, raw_states)
                    eligible_states: list[BEVObjectState] = [
                        st for st in states if not st.is_out_of_range and st.track_id >= 0
                    ]
                    conflicts = evaluate_frame_conflicts_from_config(
                        eligible_states, experiments_config
                    )

                current_alpha = (
                    unc_adapter.engine.alpha_t
                    if isinstance(unc_adapter, OnlineACIAdapter)
                    else None
                )
                avg_frame_ms = pipeline_profiler.latencies_ms[-1] + (
                    render_profiler.latencies_ms[-1] if render_profiler.latencies_ms else 1.0
                )
                fps_est = min(999.9, 1000.0 / max(avg_frame_ms, 0.1))
                with render_profiler.measure_frame():
                    canvas = visualizer.render_frame(
                        frame_bgr=frame_img,
                        detections=dets,
                        bev_states=states,
                        conflicts=conflicts,
                        variant=variant,
                        weather=active_weather,
                        frame_index=idx,
                        alpha_t=current_alpha,
                        fps=fps_est,
                        roi_polygon_px=camera_config.roi_polygon_px,
                        source_size_wh=src_wh,
                    )
                for sink in sinks:
                    sink.write_frame(canvas, frame_id=idx, timestamp_s=clip_ts)

                if isinstance(unc_adapter, OnlineACIAdapter):
                    matches: tuple[MatchedPair, ...] = ()
                    if unc_adapter.engine.feedback_mode == "supervised_gt":
                        gt_rec = gt_by_key.get((active_seq_id, fid))
                        if gt_rec is not None:
                            match_res = match_frame_predictions_to_gt(
                                states,
                                gt_rec.objects,
                                match_gate_m=experiments_config.kinematics.match_gate_m,
                            )
                            matches = match_res.matches
                    _step_online_aci_causally(
                        unc_adapter,
                        sequence_id=active_seq_id,
                        frame_id=fid,
                        timestamp_s=ts,
                        states=states,
                        radii_details=radii_details,
                        matching_matches=matches,
                        tracker=tracker,
                    )
                    final_alpha_t = unc_adapter.engine.alpha_t
                num_frames_rendered += 1
        finally:
            for sink in sinks:
                sink.close()
    finally:
        tracker.reset()
        unc_adapter.reset()
        if owns_live_tracker and active_live is not None:
            active_live.reset_sequence()

    return DemoVisualizerSummary(
        variant=variant,
        weather=active_weather,
        sequence_id=resolved_seq_label,
        num_frames_rendered=num_frames_rendered,
        render_performance=render_profiler.summary(),
        pipeline_performance=pipeline_profiler.summary(),
        output_video_path=mp4_writer.output_path if mp4_writer is not None else None,
        preview_paths=tuple(preview_sink.saved_paths) if preview_sink is not None else (),
        final_alpha_t=final_alpha_t,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``scripts/06_demo_visualizer.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Render headless 1280x720 Dual-Pane AURA-BEV visualization to MP4 (<=120s) "
            "or Matplotlib preview snapshots."
        )
    )
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_ABLATION_VARIANTS),
        default="M4",
        help="Ablation mode to visualize (M0..M4, default: M4).",
    )
    parser.add_argument(
        "--det-cache",
        type=Path,
        default=None,
        help="Optional precomputed det_cache_{model}_{weather}.parquet path.",
    )
    parser.add_argument(
        "--gt-parquet",
        type=Path,
        default=None,
        help="Optional validated gt_bev.parquet for test split filtering and supervised ACI.",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=None,
        help="Optional TruckV2X raw root holding roadside/*_camera0.jpg frames.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional local static CCTV/JPO video path (< 500 MB) for live case study.",
    )
    parser.add_argument(
        "--sequence-id",
        type=str,
        default=None,
        help="Single scenario/sequence ID to render (defaults to first found).",
    )
    parser.add_argument(
        "--sequence-ids",
        nargs="+",
        default=None,
        help="Ordered list of scenario IDs to stitch into one continuous MP4 clip.",
    )
    parser.add_argument(
        "--all-sequences",
        action="store_true",
        help="Stitch all discovered TruckV2X scenarios sequentially up to --max-duration-s.",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "cal", "test", "all"],
        default="test",
        help="GT split filter when --gt-parquet is provided (default: test).",
    )
    parser.add_argument(
        "--weather",
        choices=sorted(VALID_WEATHERS),
        default="clean",
        help="Weather scenario for live detection/display (default: clean).",
    )
    parser.add_argument(
        "--model",
        choices=sorted(VALID_DETECTOR_MODELS),
        default="yolo11s",
        help="Detector model for live detection mode (default: yolo11s).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional explicit .pt model weights path for live detection.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device override (default from experiments.yaml: mps).",
    )
    parser.add_argument(
        "--homography",
        type=Path,
        default=Path("artifacts/homography_H.npy"),
        help="Path to calibrated homography_H.npy.",
    )
    parser.add_argument(
        "--cp-params",
        type=Path,
        default=Path("artifacts/cp_params.json"),
        help="Path to SHA-256 locked cp_params.json (required for M2..M4).",
    )
    parser.add_argument(
        "--cal-scores",
        type=Path,
        default=Path("artifacts/cal_scores.npz"),
        help="Path to SHA-256 locked cal_scores.npz (required for M4).",
    )
    parser.add_argument(
        "--clean-cal-cache",
        type=Path,
        default=None,
        help="Clean perception cache used to calibrate homoscedastic M2 quantiles on 'cal'.",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=Path("configs/camera_truckv2x.yaml"),
        help="Path to camera YAML configuration.",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to experiments YAML configuration.",
    )
    parser.add_argument(
        "--aci-feedback-mode",
        choices=["supervised_gt", "kalman_innovation"],
        default=None,
        help=(
            "Online ACI feedback mode (defaults to supervised_gt with GT, "
            "kalman_innovation on video)."
        ),
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        default=None,
        help="Output MP4 clip path under outputs/videos/ (<= 120 s).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory for headless Matplotlib RGB preview PNGs.",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=DEFAULT_DEMO_MAX_DURATION_S,
        help="Clip duration cap in seconds (must be <= 120.0 s, default: 20.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to render.",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GB SSD check (for unit tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute ``scripts/06_demo_visualizer.py`` CLI."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    cam_cfg = load_camera_config(args.camera_config)
    exp_cfg = load_experiments_config(args.experiments_config)
    lock_random_seed(exp_cfg.seed, lock_torch=False)

    gt_table = (
        read_gt_bev_parquet(args.gt_parquet, buffer_gap_frames=exp_cfg.buffer_gap_frames)
        if args.gt_parquet is not None
        else None
    )
    split_filter: SplitName | None = (
        None if args.split == "all" else cast(SplitName, args.split)
    )
    output_video = args.output_video
    if output_video is None and args.preview_dir is None:
        output_video = Path(f"outputs/videos/demo_{args.mode}_{args.weather}.mp4")

    summary = run_demo_visualizer(
        variant=cast(AblationVariant, args.mode),
        homography_path=args.homography,
        cp_params_path=args.cp_params,
        cal_scores_path=args.cal_scores,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        det_cache_path=args.det_cache,
        gt_table=gt_table,
        raw_root=args.raw_root,
        video_path=args.video,
        sequence_id=args.sequence_id,
        sequence_ids=args.sequence_ids,
        all_sequences=bool(args.all_sequences),
        split_filter=split_filter,
        weather=cast(WeatherScenario, args.weather),
        detector_model=cast(DetectorModelName, args.model),
        weights_path=args.weights,
        device=args.device,
        clean_cal_cache=args.clean_cal_cache,
        aci_feedback_mode=cast(ACIFeedbackMode | None, args.aci_feedback_mode),
        output_video_path=output_video,
        preview_dir=args.preview_dir,
        max_duration_s=float(args.max_duration_s),
        max_frames=args.max_frames,
        check_disk=not bool(args.no_check_disk),
    )

    out_buf = io.StringIO()
    alpha_msg = (
        f" | alpha_t={summary.final_alpha_t:.4f}" if summary.final_alpha_t is not None else ""
    )
    out_buf.write(
        f"AURA-BEV Visualizer Complete | mode={summary.variant} weather={summary.weather} "
        f"seq={summary.sequence_id} frames={summary.num_frames_rendered}{alpha_msg}\n"
        f"Render latency: median={summary.render_performance.median_latency_ms:.3f}ms "
        f"p95={summary.render_performance.p95_latency_ms:.3f}ms | "
        f"Pipeline latency: median={summary.pipeline_performance.median_latency_ms:.3f}ms\n"
    )
    if summary.output_video_path is not None:
        out_buf.write(f"Saved MP4: {summary.output_video_path}\n")
    if summary.preview_paths:
        out_buf.write(f"Saved {len(summary.preview_paths)} Matplotlib previews.\n")
    sys.stdout.write(out_buf.getvalue())
    return 0


if __name__ == "__main__":
    sys.exit(main())
