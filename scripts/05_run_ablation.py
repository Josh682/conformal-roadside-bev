"""CLI full ablation orchestrator (M0-M4 across weathers) and paper reporter (M4.2).

Enforces SHA-256 locks between ``homography_H.npy``, ``cp_params.json``, and
``cal_scores.npz``, evaluates strictly on ``split == "test"``, exports CSV tables
stamped with ``git rev-parse --short HEAD`` to ``outputs/tables/``, and generates
depth-zone coverage & ACI ``alpha_t`` trajectory figures to ``outputs/figures/``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.config import load_camera_config, load_experiments_config
from src.contracts import (
    MIN_FREE_DISK_GB,
    VALID_ABLATION_VARIANTS,
    VALID_DETECTOR_MODELS,
    VALID_WEATHERS,
    AblationVariant,
    DetectorModelName,
    WeatherScenario,
)
from src.data_io.parquet_schema import build_det_cache_filename, read_gt_bev_parquet
from src.evaluation.ablation import AblationSuiteResult, run_ablation_suite
from src.exceptions import SchemaValidationError
from src.geometry.homography import load_homography
from src.infra import check_free_disk_space, lock_random_seed
from src.uncertainty.online_aci import ACIFeedbackMode


def format_ablation_suite_report(suite: AblationSuiteResult) -> str:
    """Format compact CLI summary of evaluated ablation cells and output paths."""
    lines = [
        f"AURA-BEV Stage 4 (M4.2) Full Ablation Study Complete [git={suite.git_commit}]",
        f"Evaluated combinations (split == 'test' only): {len(suite.entries)}",
    ]
    for entry in suite.entries:
        pos = entry.result.position_eval
        agg = pos.aggregate
        safe = entry.result.safety_eval
        perf = entry.result.performance_profile
        aci_suffix = ""
        if entry.result.aci_trace:
            aci_suffix = f" | aci_alpha_end={entry.result.aci_trace[-1].alpha_t_after:.4f}"
        lines.append(
            f"  [{entry.model_name} | {entry.weather:5s} | {entry.variant}] "
            f"n={agg.count} | cov2d All={agg.cov_2d:.3f} "
            f"(N={pos.near.cov_2d:.3f}, M={pos.mid.cov_2d:.3f}, F={pos.far.cov_2d:.3f}) "
            f"| miwY={agg.miw_y_m:.2f}m wnkY={agg.winkler_y:.2f} "
            f"| FNR={safe.fnr:.3f} FAR={safe.far:.3f} "
            f"| lat={perf.median_latency_ms:.3f}ms{aci_suffix}"
        )
    if suite.tables_written:
        lines.append(f"Tables: {', '.join(str(p) for p in suite.tables_written)}")
    if suite.figures_written:
        lines.append(f"Figures: {', '.join(str(p) for p in suite.figures_written)}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``scripts/05_run_ablation.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Run Stage 4 full ablation study (M0-M4) across clean/rain/fog/night caches, "
            "export Git-stamped CSV tables, and render evaluation figures."
        )
    )
    parser.add_argument(
        "--gt-parquet",
        type=Path,
        default=Path("data/processed/gt_bev.parquet"),
        help="Path to validated gt_bev.parquet.",
    )
    parser.add_argument(
        "--det-caches",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit list of det_cache_{model}_{weather}.parquet paths to evaluate.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help=(
            "Directory scanned for det_cache_{model}_{weather}.parquet when "
            "--det-caches is omitted."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(VALID_DETECTOR_MODELS),
        default=None,
        help="Detector model tags to resolve from --processed-dir (defaults to experiments.yaml).",
    )
    parser.add_argument(
        "--weathers",
        nargs="+",
        choices=sorted(VALID_WEATHERS),
        default=None,
        help="Weather scenarios to resolve from --processed-dir (defaults to experiments.yaml).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VALID_ABLATION_VARIANTS),
        default=list(sorted(VALID_ABLATION_VARIANTS)),
        help="Ablation variants to run (default: M0 M1 M2 M3 M4).",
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
        help="Path to SHA-256 locked artifacts/cp_params.json.",
    )
    parser.add_argument(
        "--cal-scores",
        type=Path,
        default=Path("artifacts/cal_scores.npz"),
        help="Path to SHA-256 locked artifacts/cal_scores.npz.",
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
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of sequence_id values to evaluate.",
    )
    parser.add_argument(
        "--match-gate-m",
        type=float,
        default=None,
        help="Optional override for Hungarian matching distance gate (meters).",
    )
    parser.add_argument(
        "--aci-feedback-mode",
        choices=["supervised_gt", "kalman_innovation"],
        default="supervised_gt",
        help="Online ACI feedback source (default: supervised_gt for TruckV2X ablation).",
    )
    parser.add_argument(
        "--output-tables-dir",
        type=Path,
        default=Path("outputs/tables"),
        help="Directory for Git-stamped output CSV tables.",
    )
    parser.add_argument(
        "--output-figures-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory for output coverage and ACI plots.",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip Matplotlib PNG generation and write CSV tables only.",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GB free SSD check (for unit tests only).",
    )
    return parser


def _resolve_det_cache_paths(
    *,
    explicit_paths: Sequence[Path] | None,
    processed_dir: Path,
    models: Sequence[DetectorModelName],
    weathers: Sequence[WeatherScenario],
) -> list[Path]:
    if explicit_paths is not None:
        missing = [str(p) for p in explicit_paths if not Path(p).is_file()]
        if missing:
            raise SchemaValidationError(f"Requested det_cache files do not exist: {missing}")
        return [Path(p) for p in explicit_paths]

    resolved: list[Path] = []
    missing_candidates: list[str] = []
    for model in models:
        for weather in weathers:
            candidate = processed_dir / build_det_cache_filename(model, weather)
            if candidate.is_file():
                resolved.append(candidate)
            else:
                missing_candidates.append(str(candidate))
    if not resolved:
        raise SchemaValidationError(
            "No detection caches found for requested models/weathers under "
            f"'{processed_dir}'. Missing: {missing_candidates}"
        )
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    """Execute Stage 4 M4.2 ablation suite CLI."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)

    check_disk = not bool(args.no_check_disk)
    if check_disk:
        check_free_disk_space(args.output_tables_dir, min_free_gb=MIN_FREE_DISK_GB)

    cam_cfg = load_camera_config(args.camera_config)
    exp_cfg = load_experiments_config(args.experiments_config)
    lock_random_seed(exp_cfg.seed, lock_torch=False)

    models = (
        tuple(cast(list[DetectorModelName], args.models))
        if args.models is not None
        else exp_cfg.perception.models
    )
    weathers = (
        tuple(cast(list[WeatherScenario], args.weathers))
        if args.weathers is not None
        else exp_cfg.perception.weathers
    )
    det_cache_paths = _resolve_det_cache_paths(
        explicit_paths=args.det_caches,
        processed_dir=args.processed_dir,
        models=models,
        weathers=weathers,
    )

    h_mat = load_homography(args.homography)
    gt_table = read_gt_bev_parquet(args.gt_parquet, buffer_gap_frames=exp_cfg.buffer_gap_frames)
    scenario_filter = set(args.scenarios) if args.scenarios else None

    suite = run_ablation_suite(
        det_cache_paths=det_cache_paths,
        gt_table=gt_table,
        homography_matrix=h_mat,
        homography_path=args.homography,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        variants=tuple(cast(list[AblationVariant], args.variants)),
        cp_params_path=args.cp_params,
        cal_scores_path=args.cal_scores,
        scenarios=scenario_filter,
        match_gate_m=args.match_gate_m,
        aci_feedback_mode=cast(ACIFeedbackMode, args.aci_feedback_mode),
        output_tables_dir=args.output_tables_dir,
        output_figures_dir=args.output_figures_dir,
        generate_figures=not bool(args.skip_figures),
        check_disk=check_disk,
    )
    print(format_ablation_suite_report(suite))
    return 0


if __name__ == "__main__":
    sys.exit(main())
