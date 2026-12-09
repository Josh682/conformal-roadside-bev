"""Leakage-free Phase A conformal calibration pipeline (dev -> sigma_hat, cal -> q_hat).

Shared orchestration used by ``scripts/04_calibrate_cp.py``, ``scripts/05_run_ablation.py``
(for M2 homoscedastic baseline calibration on clean ``cal``), and unit/integration tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from src.config import CameraConfig, ExperimentsConfig
from src.contracts import (
    MIN_CAL_SAMPLES,
    CPCalibrationParams,
    DetectorModelName,
    SplitName,
    validate_split_label,
)
from src.data_io.gt_index import GTFrameRecord, load_gt_bev_by_frame
from src.exceptions import (
    DataLeakageError,
    InsufficientCalibrationSamplesError,
    SchemaValidationError,
)
from src.geometry.homography import project_detections_to_bev, validate_homography_matrix
from src.geometry.matching import match_frame_predictions_to_gt
from src.infra import resolve_git_short_commit
from src.kinematics.bev_kalman import BEVKinematicTracker, BEVObservation
from src.perception.detector_tracker import IPerceptionSource
from src.uncertainty.split_cp import (
    DEFAULT_POLY_RIDGE_LAMBDA,
    LocalScaleModel,
    PolyLossType,
    SplitCPCalibrationOutput,
    assert_cal_split_only,
    assert_dev_split_only,
    calibrate_split_cp,
    fit_local_scale_model,
    save_cp_artifacts,
)

CALIBRATION_ALLOWED_SPLITS: Final[frozenset[SplitName]] = frozenset({"dev", "cal"})


@dataclass(frozen=True, slots=True)
class CalibrationSplitSamples:
    """Matched BEV prediction-to-GT residual arrays separated strictly by ``dev`` and ``cal``."""

    sequence_ids: tuple[str, ...]
    num_frames_dev: int
    num_frames_cal: int
    dev_x_pred_m: npt.NDArray[np.float64]
    dev_y_pred_m: npt.NDArray[np.float64]
    dev_x_gt_m: npt.NDArray[np.float64]
    dev_y_gt_m: npt.NDArray[np.float64]
    dev_is_truncated: npt.NDArray[np.bool_]
    dev_splits: tuple[str, ...]
    cal_x_pred_m: npt.NDArray[np.float64]
    cal_y_pred_m: npt.NDArray[np.float64]
    cal_x_gt_m: npt.NDArray[np.float64]
    cal_y_gt_m: npt.NDArray[np.float64]
    cal_is_truncated: npt.NDArray[np.bool_]
    cal_splits: tuple[str, ...]

    @property
    def n_dev(self) -> int:
        """Number of matched ``dev`` samples for scale estimation."""
        return int(self.dev_x_pred_m.shape[0])

    @property
    def n_cal(self) -> int:
        """Number of frozen ``cal`` samples for quantile calibration."""
        return int(self.cal_x_pred_m.shape[0])


@dataclass(frozen=True, slots=True)
class CPCalibrationPipelineResult:
    """Complete Phase A output from ``04_calibrate_cp.py``."""

    cp_params: CPCalibrationParams
    calibration: SplitCPCalibrationOutput
    samples: CalibrationSplitSamples
    cp_params_path: Path
    cal_scores_path: Path
    homography_path: Path


def validate_no_test_in_calibration_splits(splits: Sequence[str]) -> tuple[SplitName, ...]:
    """Enforce Invariant #2: raise ``DataLeakageError`` if ``test`` enters calibration."""
    validated: list[SplitName] = []
    for idx, raw_split in enumerate(splits):
        sp = validate_split_label(raw_split)
        if sp == "test":
            raise DataLeakageError(
                f"System Invariant #2 violation at index {idx}: "
                "'test' split must never enter scripts/04_calibrate_cp.py."
            )
        validated.append(sp)
    return tuple(validated)


def _split_records_to_sample_bucket() -> dict[str, list[object]]:
    return {
        "x_pred": [],
        "y_pred": [],
        "x_gt": [],
        "y_gt": [],
        "trunc": [],
        "split": [],
    }


def collect_calibration_samples(
    *,
    perception_source: IPerceptionSource,
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    calibration_splits: Sequence[str] = ("dev", "cal"),
    scenarios: set[str] | None = None,
    match_gate_m: float | None = None,
    require_dev: bool = True,
) -> CalibrationSplitSamples:
    """Collect matched ``dev`` and ``cal`` BEV prediction/GT pairs without ``test`` leakage.

    Resets ``BEVKinematicTracker`` at every ``sequence_id`` start and every split
    transition (``dev -> cal``) and never reads or evaluates ``split == 'test'`` frames.
    """
    validated_splits = frozenset(validate_no_test_in_calibration_splits(calibration_splits))
    if not validated_splits:
        raise SchemaValidationError("'calibration_splits' must include at least one split.")

    h_mat = validate_homography_matrix(homography_matrix)
    gate_m = (
        float(experiments_config.kinematics.match_gate_m)
        if match_gate_m is None
        else float(match_gate_m)
    )

    all_gt_by_key, all_gt_by_seq = load_gt_bev_by_frame(
        gt_table,
        split_filter=None,
        scenarios=scenarios,
    )
    if not all_gt_by_key:
        raise SchemaValidationError("No GT rows found matching the requested scenario filter.")

    cal_gt_by_key: dict[tuple[str, int], GTFrameRecord] = {}
    has_non_test_rows = False
    for key, rec in all_gt_by_key.items():
        if rec.split != "test":
            has_non_test_rows = True
        if rec.split in validated_splits:
            cal_gt_by_key[key] = rec

    if not has_non_test_rows:
        raise DataLeakageError(
            "System Invariant #2 violation: calibration GT input contains only 'test' split "
            "rows and zero 'dev'/'cal' rows."
        )
    if not cal_gt_by_key:
        raise SchemaValidationError(
            f"No GT rows matched calibration splits {sorted(validated_splits)}."
        )

    available_seqs = set(perception_source.sequence_ids)
    target_sequences = tuple(
        seq
        for seq in sorted(all_gt_by_seq)
        if seq in available_seqs
        and any(rec.split in validated_splits for rec in all_gt_by_seq[seq])
    )
    if not target_sequences:
        raise SchemaValidationError(
            "No overlapping sequence_id values between IPerceptionSource and GT dev/cal splits."
        )

    tracker = BEVKinematicTracker.from_config(experiments_config.kinematics, variant="M1")
    bounds = camera_config.bev_bounds
    x_abs_max_m = max(abs(bounds.x_min), abs(bounds.x_max))

    buckets: dict[SplitName, dict[str, list[object]]] = {
        "dev": _split_records_to_sample_bucket(),
        "cal": _split_records_to_sample_bucket(),
    }
    num_frames_dev = 0
    num_frames_cal = 0

    for seq_id in target_sequences:
        tracker.reset()
        active_split: SplitName | None = None

        for frame_id, timestamp_s, detections in perception_source.iter_sequence_frames(seq_id):
            key = (seq_id, frame_id)
            gt_rec = cal_gt_by_key.get(key)
            if gt_rec is None:
                continue

            validate_no_test_in_calibration_splits([gt_rec.split])
            if active_split != gt_rec.split:
                tracker.reset()
                active_split = gt_rec.split

            if gt_rec.split == "dev":
                num_frames_dev += 1
            elif gt_rec.split == "cal":
                num_frames_cal += 1

            projected = project_detections_to_bev(
                detections,
                h_mat,
                image_height=camera_config.image_height,
                y_min_m=bounds.y_min,
                y_max_m=bounds.y_max,
                x_abs_max_m=x_abs_max_m,
                roi_polygon_px=camera_config.roi_polygon_px,
            )
            observations = [BEVObservation.from_projected_detection(proj) for proj in projected]
            states = tracker.update_frame(seq_id, frame_id, timestamp_s, observations)
            matching = match_frame_predictions_to_gt(
                states,
                gt_rec.objects,
                match_gate_m=gate_m,
            )

            bucket = buckets[gt_rec.split]
            for pair in matching.matches:
                pred = states[pair.pred_index]
                gt = gt_rec.objects[pair.gt_index]
                if pred.is_out_of_range:
                    continue
                cast_list = bucket
                cast_list["x_pred"].append(float(pred.x_m))
                cast_list["y_pred"].append(float(pred.y_m))
                cast_list["x_gt"].append(float(gt.x_m))
                cast_list["y_gt"].append(float(gt.y_m))
                cast_list["trunc"].append(bool(pred.is_truncated))
                cast_list["split"].append(gt_rec.split)

    tracker.reset()

    dev_splits = tuple(str(s) for s in buckets["dev"]["split"])
    cal_splits = tuple(str(s) for s in buckets["cal"]["split"])
    assert_dev_split_only(dev_splits)
    assert_cal_split_only(cal_splits)

    if require_dev and len(dev_splits) == 0:
        raise InsufficientCalibrationSamplesError(
            "Zero matched 'dev' samples found to fit local heteroscedastic scale sigma_hat."
        )
    if "cal" in validated_splits and len(cal_splits) < MIN_CAL_SAMPLES:
        raise InsufficientCalibrationSamplesError(
            f"Split CP calibration requires at least {MIN_CAL_SAMPLES} matched 'cal' samples, "
            f"got {len(cal_splits)}."
        )

    return CalibrationSplitSamples(
        sequence_ids=target_sequences,
        num_frames_dev=num_frames_dev,
        num_frames_cal=num_frames_cal,
        dev_x_pred_m=np.asarray(buckets["dev"]["x_pred"], dtype=np.float64),
        dev_y_pred_m=np.asarray(buckets["dev"]["y_pred"], dtype=np.float64),
        dev_x_gt_m=np.asarray(buckets["dev"]["x_gt"], dtype=np.float64),
        dev_y_gt_m=np.asarray(buckets["dev"]["y_gt"], dtype=np.float64),
        dev_is_truncated=np.asarray(buckets["dev"]["trunc"], dtype=bool),
        dev_splits=dev_splits,
        cal_x_pred_m=np.asarray(buckets["cal"]["x_pred"], dtype=np.float64),
        cal_y_pred_m=np.asarray(buckets["cal"]["y_pred"], dtype=np.float64),
        cal_x_gt_m=np.asarray(buckets["cal"]["x_gt"], dtype=np.float64),
        cal_y_gt_m=np.asarray(buckets["cal"]["y_gt"], dtype=np.float64),
        cal_is_truncated=np.asarray(buckets["cal"]["trunc"], dtype=bool),
        cal_splits=cal_splits,
    )


def fit_scale_and_calibrate_from_samples(
    samples: CalibrationSplitSamples,
    *,
    experiments_config: ExperimentsConfig,
    loss: PolyLossType = "huber",
    ridge_lambda: float = DEFAULT_POLY_RIDGE_LAMBDA,
) -> SplitCPCalibrationOutput:
    """Fit ``sigma_hat`` on ``dev`` samples and calibrate quantiles on frozen ``cal`` samples."""
    assert_dev_split_only(samples.dev_splits)
    assert_cal_split_only(samples.cal_splits)

    abs_err_x = np.abs(samples.dev_x_gt_m - samples.dev_x_pred_m)
    abs_err_y = np.abs(samples.dev_y_gt_m - samples.dev_y_pred_m)
    unc_cfg = experiments_config.uncertainty

    scale_model = fit_local_scale_model(
        samples.dev_y_pred_m,
        abs_err_x,
        abs_err_y,
        is_truncated=samples.dev_is_truncated,
        sigma_floor_m=unc_cfg.sigma_floor_m,
        truncation_inflation=unc_cfg.truncation_inflation,
        ridge_lambda=ridge_lambda,
        loss=loss,
        splits=samples.dev_splits,
    )
    return calibrate_split_cp(
        samples.cal_x_pred_m,
        samples.cal_y_pred_m,
        samples.cal_x_gt_m,
        samples.cal_y_gt_m,
        is_truncated=samples.cal_is_truncated,
        scale_model=scale_model,
        alpha=unc_cfg.alpha,
        splits=samples.cal_splits,
    )


def calibrate_homoscedastic_m2_from_samples(
    samples: CalibrationSplitSamples,
    *,
    alpha: float,
) -> SplitCPCalibrationOutput:
    """Calibrate M2 uniform Split CP (``sigma_X = sigma_Y = 1.0``) on frozen ``cal`` samples."""
    assert_cal_split_only(samples.cal_splits)
    return calibrate_split_cp(
        samples.cal_x_pred_m,
        samples.cal_y_pred_m,
        samples.cal_x_gt_m,
        samples.cal_y_gt_m,
        is_truncated=samples.cal_is_truncated,
        scale_model=LocalScaleModel.homoscedastic(1.0, 1.0),
        alpha=alpha,
        splits=samples.cal_splits,
    )


def run_cp_calibration_pipeline(
    *,
    perception_source: IPerceptionSource,
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    homography_path: Path | str,
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    cp_params_path: Path | str,
    cal_scores_path: Path | str,
    model_name: DetectorModelName,
    scenarios: set[str] | None = None,
    match_gate_m: float | None = None,
    loss: PolyLossType = "huber",
    ridge_lambda: float = DEFAULT_POLY_RIDGE_LAMBDA,
    check_disk: bool = True,
    git_commit: str | None = None,
) -> CPCalibrationPipelineResult:
    """End-to-end Phase A CP calibration and atomic SHA-256 locked artifact persistence."""
    samples = collect_calibration_samples(
        perception_source=perception_source,
        gt_table=gt_table,
        homography_matrix=homography_matrix,
        camera_config=camera_config,
        experiments_config=experiments_config,
        calibration_splits=("dev", "cal"),
        scenarios=scenarios,
        match_gate_m=match_gate_m,
        require_dev=True,
    )
    calibration = fit_scale_and_calibrate_from_samples(
        samples,
        experiments_config=experiments_config,
        loss=loss,
        ridge_lambda=ridge_lambda,
    )
    commit = git_commit if git_commit is not None else resolve_git_short_commit()
    h_path = Path(homography_path)
    cp_out = Path(cp_params_path)
    scores_out = Path(cal_scores_path)

    cp_params = save_cp_artifacts(
        calibration,
        homography_path=h_path,
        cp_params_path=cp_out,
        cal_scores_path=scores_out,
        aci_gamma=experiments_config.uncertainty.aci_gamma,
        model_name=model_name,
        git_commit=commit,
        check_disk=check_disk,
    )
    return CPCalibrationPipelineResult(
        cp_params=cp_params,
        calibration=calibration,
        samples=samples,
        cp_params_path=cp_out,
        cal_scores_path=scores_out,
        homography_path=h_path,
    )


__all__ = [
    "CALIBRATION_ALLOWED_SPLITS",
    "CPCalibrationPipelineResult",
    "CalibrationSplitSamples",
    "calibrate_homoscedastic_m2_from_samples",
    "collect_calibration_samples",
    "fit_scale_and_calibrate_from_samples",
    "run_cp_calibration_pipeline",
    "validate_no_test_in_calibration_splits",
]
