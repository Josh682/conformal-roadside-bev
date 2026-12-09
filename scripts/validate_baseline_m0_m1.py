"""CLI auditor comparing deterministic baseline M0 vs M1 on clean TruckV2X 10 Hz caches.

Supports two execution modes:
1. Real perception cache mode (``--det-cache path/to/det_cache_{model}_{weather}.parquet``):
   Runs Phase B M0 vs M1 directly over YOLO/ByteTrack detections stored on disk.
2. Offline geometry-projected clean audit mode (default when ``--det-cache`` is omitted):
   Projects ``gt_bev.parquet`` tracks through ``np.linalg.inv(homography_H)`` into a temporary
   clean ``det_cache_yolo11n_clean.parquet`` with realistic pixel jitter to audit Kalman +
   sliding window (k=5) velocity error reduction at 10 Hz without needing `.pt` weights.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa

from src.config import CameraConfig, ExperimentsConfig, load_camera_config, load_experiments_config
from src.contracts import COCO_TRAFFIC_CLASSES
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    coerce_det_cache_table,
    read_gt_bev_parquet,
    write_det_cache_parquet,
)
from src.evaluation.pipeline import (
    BaselineComparisonAudit,
    BaselineRunResult,
    audit_m0_vs_m1_baseline,
    load_gt_bev_by_frame,
    write_baseline_audit_csv,
)
from src.geometry.homography import (
    load_homography,
    project_point_to_bev,
    validate_homography_matrix,
)
from src.infra import lock_random_seed
from src.perception.detector_tracker import ParquetCacheReader

_CLASS_NAME_TO_COCO_ID: Final[dict[str, int]] = {
    name: cid for cid, name in COCO_TRAFFIC_CLASSES.items()
}
_CLASS_BBOX_SIZE_PX: Final[dict[str, tuple[float, float]]] = {
    "person": (20.0, 48.0),
    "bicycle": (28.0, 42.0),
    "car": (56.0, 38.0),
    "motorcycle": (28.0, 40.0),
    "bus": (78.0, 62.0),
    "truck": (82.0, 64.0),
}
DEFAULT_PIXEL_JITTER_PX: Final[float] = 1.5


def build_projected_clean_cache_table(
    gt_table: pa.Table,
    homography_matrix: npt.ArrayLike,
    camera_config: CameraConfig,
    *,
    scenarios: set[str] | None = None,
    pixel_jitter_px: float = DEFAULT_PIXEL_JITTER_PX,
    apply_jitter_splits: frozenset[str] = frozenset({"test"}),
    seed: int = 42,
    spike_frame_interval: int = 0,
    spike_shift_px: float = 0.0,
) -> pa.Table:
    """Project clean GT trajectories via ``inv(H)`` into a temporary ``det_cache`` Arrow table.

    Retains only tracks whose projected bottom-center falls inside the camera frame bounds,
    simulating clean camera FOV visibility with optional Gaussian pixel jitter and 1-frame
    outlier spikes for offline M0 vs M1 ablation audits.
    """
    h_mat = validate_homography_matrix(homography_matrix)
    h_inv = np.linalg.inv(h_mat)
    rng = np.random.default_rng(seed)

    _, records_by_seq = load_gt_bev_by_frame(
        gt_table,
        split_filter=None,
        scenarios=scenarios,
    )

    width = float(camera_config.image_width)
    height = float(camera_config.image_height)
    bounds = camera_config.bev_bounds
    x_abs_max_m = max(abs(bounds.x_min), abs(bounds.x_max))
    rows: list[dict[str, object]] = []

    for seq_id in sorted(records_by_seq):
        seq_records = records_by_seq[seq_id]
        for frame_idx, record in enumerate(seq_records):
            for obj in record.objects:
                if not (
                    bounds.y_min <= obj.y_m <= bounds.y_max
                    and bounds.x_min <= obj.x_m <= bounds.x_max
                ):
                    continue
                if (
                    record.split == "test"
                    and spike_frame_interval > 0
                    and spike_shift_px != 0.0
                    and frame_idx >= 15
                    and (frame_idx % spike_frame_interval == 0)
                ):
                    du_spike = spike_shift_px
                else:
                    du_spike = 0.0

                pt_bev = np.array([obj.x_m, obj.y_m, 1.0], dtype=np.float64)
                px_h = h_inv @ pt_bev
                w_val = float(px_h[2])
                if abs(w_val) <= 1e-6:
                    continue

                u_exact = float(px_h[0] / w_val)
                v_exact = float(px_h[1] / w_val)

                # Skip points projecting outside camera ground plane or horizon
                if not (4.0 <= u_exact <= width - 4.0 and 16.0 <= v_exact <= height):
                    continue
                roundtrip = project_point_to_bev(
                    u_exact,
                    v_exact,
                    h_mat,
                    y_min_m=bounds.y_min,
                    y_max_m=bounds.y_max,
                    x_abs_max_m=x_abs_max_m,
                    roi_polygon_px=camera_config.roi_polygon_px,
                )
                if roundtrip.is_out_of_range or not roundtrip.in_roi:
                    continue

                if record.split in apply_jitter_splits and pixel_jitter_px > 0.0:
                    du = float(rng.normal(0.0, pixel_jitter_px)) + du_spike
                    dv = float(rng.normal(0.0, pixel_jitter_px * 0.6))
                else:
                    du = 0.0
                    dv = 0.0

                u_obs = min(max(u_exact + du, 4.0), width - 4.0)
                v_obs = min(max(v_exact + dv, 16.0), height)

                base_w, base_h = _CLASS_BBOX_SIZE_PX.get(obj.class_name, (50.0, 36.0))
                scale = max(0.35, min(1.8, (20.0 / max(obj.y_m, 6.0))))
                box_w = max(8.0, base_w * scale)
                box_h = max(8.0, base_h * scale)

                x1 = max(0.0, min(width - 4.0, u_obs - 0.5 * box_w))
                x2 = min(width, max(x1 + 4.0, u_obs + 0.5 * box_w))
                y2 = min(height, max(8.0, v_obs))
                y1 = max(0.0, y2 - box_h)
                if x2 <= x1 or y2 <= y1:
                    continue

                rows.append(
                    {
                        "sequence_id": seq_id,
                        "frame_id": record.frame_id,
                        "timestamp_s": record.timestamp_s,
                        "track_id": int(obj.gt_track_id),
                        "cls_id": int(_CLASS_NAME_TO_COCO_ID[obj.class_name]),
                        "conf": 0.92,
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "is_truncated": bool(y2 >= height - 5.0),
                    }
                )

    raw_table: pa.Table | pd.DataFrame = (
        pd.DataFrame(rows) if rows else pa.Table.from_pylist([], schema=DET_CACHE_ARROW_SCHEMA)
    )
    return coerce_det_cache_table(
        raw_table,
        gt_table=gt_table,
        image_width=int(width),
        image_height=int(height),
    )


def _format_run_summary_line(run: BaselineRunResult) -> str:
    """Format a compact one-line console summary for one ablation variant."""
    agg = run.position_eval.aggregate
    safe = run.safety_eval
    perf = run.performance_profile
    lead = f"{safe.mean_lead_time_s:.3f}s" if safe.mean_lead_time_s is not None else "n/a"
    vel_mae = f"{agg.mae_vel_ms:.3f}m/s" if agg.mae_vel_ms is not None else "n/a"
    vel_rmse = f"{agg.rmse_vel_ms:.3f}m/s" if agg.rmse_vel_ms is not None else "n/a"
    return (
        f"[{run.variant}] frames={run.num_frames_processed} matched={run.num_matched_samples} "
        f"| pos MAE={agg.mae_pos_m:.3f}m RMSE={agg.rmse_pos_m:.3f}m "
        f"| vel MAE={vel_mae} RMSE={vel_rmse} "
        f"| FNR={safe.fnr:.3f} FAR={safe.far:.3f} lead={lead} "
        f"| lat med={perf.median_latency_ms:.3f}ms p95={perf.p95_latency_ms:.3f}ms "
        f"RSS={perf.peak_rss_mb:.1f}MB"
    )


def format_audit_report(audit: BaselineComparisonAudit, *, source_label: str) -> str:
    """Format human-readable M0 vs M1 comparison table for terminal output."""
    lines = [
        f"AURA-BEV Stage 3 (M3.3) Deterministic Baseline Audit [{source_label}]",
        f"Sequences (test split): {', '.join(audit.m1.sequence_ids)}",
        _format_run_summary_line(audit.m0),
        _format_run_summary_line(audit.m1),
        (
            f"[DELTA M1 vs M0] vel MAE reduction={audit.mae_vel_reduction_ms:+.4f} m/s "
            f"({audit.mae_vel_reduction_pct:+.1f}%), "
            f"vel RMSE reduction={audit.rmse_vel_reduction_ms:+.4f} m/s "
            f"({audit.rmse_vel_reduction_pct:+.1f}%), "
            f"reduces_velocity_error={audit.m1_reduces_velocity_error}"
        ),
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for ``validate_baseline_m0_m1.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate AURA-BEV M0 vs M1 deterministic baseline on 10 Hz TruckV2X clean cache."
        )
    )
    parser.add_argument(
        "--gt-parquet",
        type=Path,
        default=Path("data/processed/gt_bev.parquet"),
        help="Path to validated gt_bev.parquet (default: data/processed/gt_bev.parquet).",
    )
    parser.add_argument(
        "--det-cache",
        type=Path,
        default=None,
        help=(
            "Optional path to det_cache_{model}_clean.parquet. When omitted, builds a temporary "
            "inv(H)-projected clean cache from gt_bev.parquet for offline verification."
        ),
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
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional subset of sequence_id values to audit (e.g., Town10_9).",
    )
    parser.add_argument(
        "--match-gate-m",
        type=float,
        default=None,
        help="Optional override for Hungarian matching distance gate in meters.",
    )
    parser.add_argument(
        "--pixel-jitter-px",
        type=float,
        default=DEFAULT_PIXEL_JITTER_PX,
        help="Gaussian bottom-center jitter (px) used only when --det-cache is omitted.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional output CSV path for stratified M0/M1 audit summary.",
    )
    return parser


def _audit_cache_path(
    det_cache_path: Path,
    *,
    gt_table: pa.Table,
    homography_matrix: npt.NDArray[np.float64],
    camera_config: CameraConfig,
    experiments_config: ExperimentsConfig,
    scenarios: set[str] | None,
    match_gate_m: float | None,
) -> BaselineComparisonAudit:
    """Load ParquetCacheReader and run M0 vs M1 baseline audit."""
    reader = ParquetCacheReader(
        det_cache_path,
        gt_table=gt_table,
        image_width=camera_config.image_width,
        image_height=camera_config.image_height,
    )
    return audit_m0_vs_m1_baseline(
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=homography_matrix,
        camera_config=camera_config,
        experiments_config=experiments_config,
        scenarios=scenarios,
        match_gate_m=match_gate_m,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI audit and print M0 vs M1 comparison."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    cam_cfg = load_camera_config(args.camera_config)
    exp_cfg: ExperimentsConfig = load_experiments_config(args.experiments_config)
    lock_random_seed(exp_cfg.seed, lock_torch=False)

    h_mat = load_homography(args.homography)
    gt_table = read_gt_bev_parquet(args.gt_parquet, buffer_gap_frames=exp_cfg.buffer_gap_frames)
    scenario_filter = set(args.scenarios) if args.scenarios else None

    if args.det_cache is not None:
        source_label = f"cache:{args.det_cache}"
        audit = _audit_cache_path(
            args.det_cache,
            gt_table=gt_table,
            homography_matrix=h_mat,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            scenarios=scenario_filter,
            match_gate_m=args.match_gate_m,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="aura_bev_m3_3_") as tmp_dir:
            tmp_cache_path = Path(tmp_dir) / "det_cache_yolo11n_clean.parquet"
            proj_table = build_projected_clean_cache_table(
                gt_table,
                h_mat,
                cam_cfg,
                scenarios=scenario_filter,
                pixel_jitter_px=float(args.pixel_jitter_px),
                seed=exp_cfg.seed,
            )
            write_det_cache_parquet(
                tmp_cache_path,
                proj_table,
                gt_table=gt_table,
                image_width=cam_cfg.image_width,
                image_height=cam_cfg.image_height,
                check_disk=False,
            )
            source_label = f"offline-projected(jitter={args.pixel_jitter_px:.2f}px)"
            audit = _audit_cache_path(
                tmp_cache_path,
                gt_table=gt_table,
                homography_matrix=h_mat,
                camera_config=cam_cfg,
                experiments_config=exp_cfg,
                scenarios=scenario_filter,
                match_gate_m=args.match_gate_m,
            )

    print(format_audit_report(audit, source_label=source_label))
    if args.output_csv is not None:
        written = write_baseline_audit_csv(audit, args.output_csv)
        print(f"Audit CSV written to: {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
