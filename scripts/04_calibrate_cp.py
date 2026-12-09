"""CLI calibration runner fitting dev scale sigma_hat and cal quantiles (M4.1).

Strictly reads only ``dev`` and ``cal`` splits from ``gt_bev.parquet`` +
``det_cache_{model}_clean.parquet``, locks outputs to ``homography_H.npy`` via
SHA-256, and writes ``artifacts/cp_params.json`` + ``artifacts/cal_scores.npz``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.config import load_camera_config, load_experiments_config
from src.contracts import MIN_FREE_DISK_GB, VALID_DETECTOR_MODELS, DetectorModelName
from src.data_io.parquet_schema import build_det_cache_filename, read_gt_bev_parquet
from src.exceptions import SchemaValidationError
from src.geometry.homography import load_homography
from src.infra import check_free_disk_space, lock_random_seed
from src.perception.detector_tracker import ParquetCacheReader
from src.uncertainty.calibration_pipeline import (
    CPCalibrationPipelineResult,
    run_cp_calibration_pipeline,
    validate_no_test_in_calibration_splits,
)
from src.uncertainty.split_cp import DEFAULT_POLY_RIDGE_LAMBDA, PolyLossType


def format_calibration_summary(result: CPCalibrationPipelineResult) -> str:
    """Format a concise human-readable report of calibrated CP artifacts."""
    params = result.cp_params
    lines = [
        f"AURA-BEV Stage 4 (M4.1) Conformal Calibration Complete [{params.model_name}]",
        f"Sequences used: {', '.join(result.samples.sequence_ids)}",
        f"Samples: n_dev={result.samples.n_dev} ({result.samples.num_frames_dev} frames), "
        f"n_cal={params.n_cal} ({result.samples.num_frames_cal} frames)",
        f"Target alpha={params.alpha:.3f} | sigma_floor={params.sigma_floor_m:.3f} m | "
        f"truncation_inflation={params.truncation_inflation:.2f} | "
        f"aci_gamma={params.aci_gamma:.4f}",
        f"sigma_x_poly_coeffs={list(params.sigma_x_poly_coeffs)}",
        f"sigma_y_poly_coeffs={list(params.sigma_y_poly_coeffs)}",
        f"Quantiles: q_hat_x={params.q_hat_x:.6f}, q_hat_y={params.q_hat_y:.6f}, "
        f"q_hat_ellipse={params.q_hat_ellipse:.6f}",
        f"homography_sha256={params.homography_sha256}",
        f"cal_scores_sha256={params.cal_scores_sha256}",
        f"git_commit={params.git_commit}",
        f"Saved: cp_params={result.cp_params_path}, cal_scores={result.cal_scores_path}",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``scripts/04_calibrate_cp.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Fit heteroscedastic local scale on 'dev' and calibrate finite-sample "
            "conformal quantiles on frozen 'cal' with SHA-256 locking."
        )
    )
    parser.add_argument(
        "--gt-parquet",
        type=Path,
        default=Path("data/processed/gt_bev.parquet"),
        help="Path to validated gt_bev.parquet.",
    )
    parser.add_argument(
        "--det-cache",
        type=Path,
        default=None,
        help="Path to clean perception cache det_cache_{model}_clean.parquet.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(VALID_DETECTOR_MODELS),
        default="yolo11s",
        help="Detector model tag when --det-cache is omitted (default: yolo11s).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory holding det_cache_{model}_clean.parquet when --det-cache is omitted.",
    )
    parser.add_argument(
        "--homography",
        type=Path,
        default=Path("artifacts/homography_H.npy"),
        help="Path to calibrated homography_H.npy.",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=Path("configs/camera_truckv2x.yaml"),
        help="Path to camera configuration YAML.",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to experiments configuration YAML.",
    )
    parser.add_argument(
        "--cp-params",
        type=Path,
        default=Path("artifacts/cp_params.json"),
        help="Output path for artifacts/cp_params.json.",
    )
    parser.add_argument(
        "--cal-scores",
        type=Path,
        default=Path("artifacts/cal_scores.npz"),
        help="Output path for artifacts/cal_scores.npz.",
    )
    parser.add_argument(
        "--loss",
        choices=["huber", "ridge"],
        default="huber",
        help="Polynomial regression loss for dev local scale fitting (default: huber).",
    )
    parser.add_argument(
        "--ridge-lambda",
        type=float,
        default=DEFAULT_POLY_RIDGE_LAMBDA,
        help="L2 regularization strength for local scale polynomial fit (default: 1e-3).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of sequence_id values to include in calibration.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["dev", "cal"],
        help="Calibration splits (must strictly exclude 'test').",
    )
    parser.add_argument(
        "--match-gate-m",
        type=float,
        default=None,
        help="Optional override for Hungarian matching distance gate (meters).",
    )
    parser.add_argument(
        "--allow-non-clean",
        action="store_true",
        help="Allow non-clean cache filename (debugging only; canonical CP uses clean).",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GB free SSD check (for unit tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Stage 4 M4.1 conformal calibration CLI."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    validate_no_test_in_calibration_splits(args.splits)
    if set(args.splits) != {"dev", "cal"}:
        raise SchemaValidationError(
            f"Calibration requires both 'dev' and 'cal' splits, got {list(args.splits)}."
        )

    check_disk = not bool(args.no_check_disk)
    if check_disk:
        check_free_disk_space(args.cp_params, min_free_gb=MIN_FREE_DISK_GB)

    cam_cfg = load_camera_config(args.camera_config)
    exp_cfg = load_experiments_config(args.experiments_config)
    lock_random_seed(exp_cfg.seed, lock_torch=False)

    h_mat = load_homography(args.homography)
    gt_table = read_gt_bev_parquet(args.gt_parquet, buffer_gap_frames=exp_cfg.buffer_gap_frames)

    default_cache = args.processed_dir / build_det_cache_filename(
        cast(DetectorModelName, args.model),
        "clean",
    )
    det_cache_path = args.det_cache if args.det_cache is not None else default_cache
    reader = ParquetCacheReader(
        det_cache_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )
    if reader.weather != "clean" and not args.allow_non_clean:
        raise SchemaValidationError(
            f"Calibration requires 'clean' perception cache, got weather='{reader.weather}' "
            f"from '{det_cache_path}'. Pass --allow-non-clean only for diagnostic runs."
        )

    scenario_filter = set(args.scenarios) if args.scenarios else None
    result = run_cp_calibration_pipeline(
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        homography_path=args.homography,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        cp_params_path=args.cp_params,
        cal_scores_path=args.cal_scores,
        model_name=reader.model_name,
        scenarios=scenario_filter,
        match_gate_m=args.match_gate_m,
        loss=cast(PolyLossType, args.loss),
        ridge_lambda=float(args.ridge_lambda),
        check_disk=check_disk,
    )
    print(format_calibration_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
