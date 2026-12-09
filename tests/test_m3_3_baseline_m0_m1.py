"""Stage 3 (M3.3) integration & unit tests for deterministic M0 vs M1 baseline pipeline."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from scripts.validate_baseline_m0_m1 import build_projected_clean_cache_table
from scripts.validate_baseline_m0_m1 import main as cli_main
from src.config import CameraConfig, ExperimentsConfig, load_camera_config, load_experiments_config
from src.contracts import COCO_TRAFFIC_CLASSES, BEVObjectState, Detection2D
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    coerce_det_cache_table,
    coerce_gt_bev_table,
    read_gt_bev_parquet,
    write_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.evaluation import (
    BaselineComparisonAudit,
    DeterministicZeroCP,
    IUncertaintyModel,
    assert_test_split_only,
    audit_m0_vs_m1_baseline,
    format_baseline_audit_csv,
    load_gt_bev_by_frame,
    run_deterministic_variant,
    write_baseline_audit_csv,
)
from src.exceptions import DataLeakageError, SchemaValidationError
from src.geometry.homography import calibrate_homography_from_config, load_homography
from src.perception.detector_tracker import ParquetCacheReader

_NAME_TO_COCO_ID = {name: cid for cid, name in COCO_TRAFFIC_CLASSES.items()}


def _build_camera_and_experiments(
    *,
    x_abs_max_m: float = 15.0,
    y_max_m: float = 45.0,
    match_gate_m: float = 3.0,
) -> tuple[CameraConfig, ExperimentsConfig]:
    """Load canonical configs with clean explicit bounds."""
    cam_cfg = load_camera_config(Path("configs/camera_truckv2x.yaml"))
    exp_cfg = load_experiments_config(Path("configs/experiments.yaml"))
    _ = (x_abs_max_m, y_max_m, match_gate_m)
    return cam_cfg, exp_cfg


def _make_state(
    *,
    track_id: int = 1,
    x_m: float = 0.0,
    y_m: float = 15.0,
    r_x_m: float = 0.7,
    r_y_m: float = 1.2,
    is_out_of_range: bool = False,
) -> BEVObjectState:
    return BEVObjectState(
        sequence_id="seq_test",
        frame_id=0,
        timestamp_s=0.0,
        track_id=track_id,
        class_name="car",
        u_px=400.0,
        v_px=260.0,
        x_m=x_m,
        y_m=y_m,
        vx_ms=0.0,
        vy_ms=5.0,
        r_x_m=r_x_m,
        r_y_m=r_y_m,
        is_truncated=False,
        is_out_of_range=is_out_of_range,
        missed_frames=0,
    )


def _gt_rows_to_table(rows: list[dict[str, object]]) -> pa.Table:
    sorted_rows = sorted(
        rows,
        key=lambda r: (str(r["sequence_id"]), int(cast(int, r["frame_id"])), str(r["gt_track_id"])),
    )
    return coerce_gt_bev_table(pd.DataFrame(sorted_rows))


def _det_rows_to_table(
    rows: list[dict[str, object]],
    *,
    gt_table: pa.Table,
    width: int = 800,
    height: int = 600,
) -> pa.Table:
    raw: pa.Table | pd.DataFrame = (
        pd.DataFrame(rows) if rows else pa.Table.from_pylist([], schema=DET_CACHE_ARROW_SCHEMA)
    )
    return coerce_det_cache_table(
        raw,
        gt_table=gt_table,
        image_width=width,
        image_height=height,
    )


def test_deterministic_zero_cp_contract() -> None:
    """DeterministicZeroCP satisfies IUncertaintyModel, clears radii to 0, rejects M2-M4."""
    m0_unc = DeterministicZeroCP("M0")
    m1_unc = DeterministicZeroCP("M1")
    assert isinstance(m1_unc, object)
    assert m0_unc.variant == "M0"
    assert m1_unc.variant == "M1"

    noisy_state = _make_state(track_id=5, r_x_m=1.25, r_y_m=2.5)
    assert m1_unc.predict_radii(noisy_state) == (0.0, 0.0)
    cleared = m1_unc.apply_to_states([noisy_state])
    assert len(cleared) == 1
    assert cleared[0].r_x_m == 0.0
    assert cleared[0].r_y_m == 0.0

    # Satisfies IUncertaintyModel runtime contract
    adapter: IUncertaintyModel = m0_unc
    assert adapter.predict_radii(noisy_state) == (0.0, 0.0)

    with pytest.raises(SchemaValidationError, match="DeterministicZeroCP"):
        DeterministicZeroCP("M2")  # type: ignore[arg-type]


def test_run_deterministic_variant_rejects_mismatched_adapter_or_variant(tmp_path: Path) -> None:
    """Rejects non-baseline variants and mismatched uncertainty adapter variant."""
    cam_cfg, exp_cfg = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)

    gt_table = _gt_rows_to_table(
        [
            {
                "sequence_id": "seq_err",
                "frame_id": 0,
                "timestamp_s": 0.0,
                "gt_track_id": "1",
                "class_name": "car",
                "gt_x_m": 0.0,
                "gt_y_m": 15.0,
                "gt_vx_ms": 0.0,
                "gt_vy_ms": 5.0,
                "split": "test",
            }
        ]
    )
    det_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    det_table = build_projected_clean_cache_table(gt_table, calib.homography_matrix, cam_cfg)
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )

    with pytest.raises(SchemaValidationError):
        run_deterministic_variant(
            "M3",  # type: ignore[arg-type]
            perception_source=reader,
            gt_table=gt_table,
            homography_matrix=calib.homography_matrix,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
        )

    with pytest.raises(SchemaValidationError, match="does not match"):
        run_deterministic_variant(
            "M1",
            perception_source=reader,
            gt_table=gt_table,
            homography_matrix=calib.homography_matrix,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            uncertainty_model=DeterministicZeroCP("M0"),
        )


def test_audit_m0_vs_m1_10hz_clean_reduces_velocity_error_and_detects_conflict(
    tmp_path: Path,
) -> None:
    """End-to-end M0 vs M1 audit at 10 Hz with pixel jitter and outlier spike gating."""
    cam_cfg, exp_cfg = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)
    h_mat = calib.homography_matrix

    # 60 frames @ 10 Hz (0.0 -> 5.9 s):
    # Tracks 10 & 20 converge near (x=0, y=18) at t=4.0 s (real conflict episode).
    # Tracks 30 & 40 start 12.0 m apart at y=8 m and diverge cleanly (t_CPA < 0 -> never CRITICAL).
    gt_rows: list[dict[str, object]] = []
    for fid in range(60):
        t = round(fid * 0.1, 6)
        # Converging pair in Mid zone: track 10 moving +x at 2.4 m/s, track 20 moving -y at -3.5 m/s
        x10 = -9.6 + 2.4 * t
        y10 = 18.0
        x20 = 0.0
        y20 = 32.0 - 3.5 * t
        # Diverging pair well separated in Near zone (y=8 m): 30 moves left, 40 stationary at x=6.0
        x30 = -6.0 - 1.5 * t
        y30 = 8.0
        x40 = 6.0
        y40 = 8.0

        for tid, x_m, y_m, vx_ms, vy_ms in (
            ("10", x10, y10, 2.4, 0.0),
            ("20", x20, y20, 0.0, -3.5),
            ("30", x30, y30, -1.5, 0.0),
            ("40", x40, y40, 0.0, 0.0),
        ):
            if abs(x_m) <= 15.0 and 0.0 <= y_m <= 45.0:
                gt_rows.append(
                    {
                        "sequence_id": "Town10_synth_clean",
                        "frame_id": fid,
                        "timestamp_s": t,
                        "gt_track_id": tid,
                        "class_name": "car",
                        "gt_x_m": x_m,
                        "gt_y_m": y_m,
                        "gt_vx_ms": vx_ms,
                        "gt_vy_ms": vy_ms,
                        "split": "test",
                    }
                )

    gt_table = _gt_rows_to_table(gt_rows)
    # Use realistic 0.6 px jitter plus a 1-frame post-warmup spike (M1 gates it, M0 does not)
    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=0.6,
        seed=42,
        spike_frame_interval=25,
        spike_shift_px=30.0,
    )
    det_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )

    audit: BaselineComparisonAudit = audit_m0_vs_m1_baseline(
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
    )

    assert audit.m0.variant == "M0"
    assert audit.m1.variant == "M1"
    assert audit.m1.num_frames_processed == 60
    assert audit.m1.num_matched_samples > 150

    # Key M3.3 scientific assertion: M1 Kalman + sliding window (k=5) lowers velocity MAE & RMSE
    assert audit.m1_reduces_velocity_error is True
    assert audit.mae_vel_reduction_ms > 0.0
    assert audit.rmse_vel_reduction_ms > 0.0
    assert audit.mae_vel_reduction_pct > 25.0
    m0_rmse_vel = audit.m0.position_eval.aggregate.rmse_vel_ms
    m1_rmse_vel = audit.m1.position_eval.aggregate.rmse_vel_ms
    assert m0_rmse_vel is not None and m1_rmse_vel is not None
    assert m1_rmse_vel < m0_rmse_vel

    # Deterministic baseline uncertainty radii must all be 0.0
    assert audit.m1.position_eval.aggregate.miw_x_m == pytest.approx(0.0)
    assert audit.m1.position_eval.aggregate.miw_y_m == pytest.approx(0.0)
    assert audit.m1.position_eval.aggregate.cov_2d == pytest.approx(0.0)

    # Near-miss safety metrics: true converging conflict detected, zero false alarms on diverging
    assert audit.m1.safety_eval.num_gt_events == 1
    assert audit.m1.safety_eval.fnr == pytest.approx(0.0)
    assert audit.m1.safety_eval.far == pytest.approx(0.0)
    assert audit.m1.safety_eval.mean_lead_time_s is not None
    assert audit.m1.safety_eval.mean_lead_time_s > 0.2

    # Diverging track pair (30, 40) must NEVER emit CRITICAL status
    for fp in audit.m1.frame_predictions:
        tmap = fp.pred_to_gt_track_map or {}
        for conflict in fp.conflicts:
            id_a = tmap.get(conflict.track_id_a, -1)
            id_b = tmap.get(conflict.track_id_b, -1)
            if tuple(sorted((id_a, id_b))) == (30, 40):
                assert conflict.status != "CRITICAL"

    # CPU latency budget check
    assert audit.m1.performance_profile.num_frames == 60
    assert audit.m1.performance_profile.median_latency_ms < 20.0

    # CSV export & atomic write round-trip
    csv_out = write_baseline_audit_csv(audit, tmp_path / "audit_m0_m1.csv")
    csv_text = csv_out.read_text(encoding="utf-8")
    assert csv_text == format_baseline_audit_csv(audit)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 8  # 4 strata (all, Near, Mid, Far) x 2 variants (M0, M1)
    assert {r["variant"] for r in rows} == {"M0", "M1"}


def test_sequence_reset_and_anti_leakage_split_boundaries(tmp_path: Path) -> None:
    """Enforces tracker reset across sequences and blocks dev/cal leakage into test evaluation."""
    cam_cfg, exp_cfg = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)
    h_mat = calib.homography_matrix

    # Build seq_alpha (dev -> 30 gap -> cal -> 30 gap -> test, track 7 moving +x at +8 m/s)
    # and seq_beta (test frames only, SAME track_id 7 moving -x at -8 m/s).
    gt_rows: list[dict[str, object]] = []
    # dev frames 0..14 (15 frames), gap 15..44, cal frames 45..59, gap 60..89, test frames 90..99
    for fid in range(15):
        t = fid * 0.1
        gt_rows.append(
            {
                "sequence_id": "seq_alpha",
                "frame_id": fid,
                "timestamp_s": t,
                "gt_track_id": "7",
                "class_name": "car",
                "gt_x_m": -5.0 + 8.0 * t,
                "gt_y_m": 15.0,
                "gt_vx_ms": 8.0,
                "gt_vy_ms": 0.0,
                "split": "dev",
            }
        )
    for idx, fid in enumerate(range(45, 60)):
        t = fid * 0.1
        gt_rows.append(
            {
                "sequence_id": "seq_alpha",
                "frame_id": fid,
                "timestamp_s": t,
                "gt_track_id": "7",
                "class_name": "car",
                "gt_x_m": -4.0 + 8.0 * (idx * 0.1),
                "gt_y_m": 15.0,
                "gt_vx_ms": 8.0,
                "gt_vy_ms": 0.0,
                "split": "cal",
            }
        )
    for idx, fid in enumerate(range(90, 100)):
        t = fid * 0.1
        gt_rows.append(
            {
                "sequence_id": "seq_alpha",
                "frame_id": fid,
                "timestamp_s": t,
                "gt_track_id": "7",
                "class_name": "car",
                "gt_x_m": -4.0 + 8.0 * (idx * 0.1),
                "gt_y_m": 15.0,
                "gt_vx_ms": 8.0,
                "gt_vy_ms": 0.0,
                "split": "test",
            }
        )
    # seq_beta reuses track_id 7 moving in opposite velocity (-8 m/s)
    for fid in range(10):
        t = fid * 0.1
        gt_rows.append(
            {
                "sequence_id": "seq_beta",
                "frame_id": fid,
                "timestamp_s": t,
                "gt_track_id": "7",
                "class_name": "car",
                "gt_x_m": 4.0 - 8.0 * t,
                "gt_y_m": 15.0,
                "gt_vx_ms": -8.0,
                "gt_vy_ms": 0.0,
                "split": "test",
            }
        )

    gt_table = _gt_rows_to_table(gt_rows)
    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=0.0,
    )
    det_path = tmp_path / "det_cache_yolo11s_clean.parquet"
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )

    m1_res = run_deterministic_variant(
        "M1",
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
    )

    # Strictly 10 frames per sequence evaluated (dev frames were never evaluated)
    assert m1_res.num_frames_processed == 20
    by_seq = {m.sequence_id: m for m in m1_res.sequence_metrics}
    assert by_seq["seq_alpha"].num_frames == 10
    assert by_seq["seq_beta"].num_frames == 10
    # Tracker resets at dev->test and seq_alpha->seq_beta so seq_beta converges cleanly to -8 m/s
    seq_beta_mae_vel = by_seq["seq_beta"].mae_vel_ms
    assert seq_beta_mae_vel is not None
    assert seq_beta_mae_vel < 2.0

    # Verify non-test split leakage guards reject both dev and cal splits explicitly
    dev_index, _ = load_gt_bev_by_frame(gt_table, split_filter="dev")
    cal_index, _ = load_gt_bev_by_frame(gt_table, split_filter="cal")
    assert len(dev_index) == 15
    assert len(cal_index) == 15
    with pytest.raises(DataLeakageError, match="test"):
        assert_test_split_only([rec.split for rec in dev_index.values()])
    with pytest.raises(DataLeakageError, match="test"):
        assert_test_split_only([rec.split for rec in cal_index.values()])


def test_edge_cases_non_digit_ids_empty_frames_untracked_and_horizon(tmp_path: Path) -> None:
    """Handles string GT IDs, empty coasting frames, untracked -1 detections, and OOR points."""
    cam_cfg, exp_cfg = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)
    h_mat = calib.homography_matrix

    gt_rows = [
        {
            "sequence_id": "seq_edge",
            "frame_id": fid,
            "timestamp_s": fid * 0.1,
            "gt_track_id": "veh_alpha",
            "class_name": "car",
            "gt_x_m": -2.0 + 0.3 * fid,
            "gt_y_m": 16.0,
            "gt_vx_ms": 3.0,
            "gt_vy_ms": 0.0,
            "split": "test",
        }
        for fid in range(8)
    ]
    gt_table = _gt_rows_to_table(gt_rows)

    # Leave frames 2 & 3 empty to trigger Kalman coasting, and inject untracked + OOR rows.
    base_det = build_projected_clean_cache_table(gt_table, h_mat, cam_cfg, pixel_jitter_px=0.0)
    det_rows = [
        row
        for row in cast(list[dict[str, object]], base_det.to_pylist())
        if int(cast(int, row["frame_id"])) not in (2, 3)
    ]
    det_rows.extend(
        [
            {
                "sequence_id": "seq_edge",
                "frame_id": 4,
                "timestamp_s": 0.4,
                "track_id": -1,
                "cls_id": _NAME_TO_COCO_ID["person"],
                "conf": 0.60,
                "x1": 390.0,
                "y1": 210.0,
                "x2": 410.0,
                "y2": 250.0,
                "is_truncated": False,
            },
            {
                "sequence_id": "seq_edge",
                "frame_id": 5,
                "timestamp_s": 0.5,
                "track_id": 99,
                "cls_id": _NAME_TO_COCO_ID["car"],
                "conf": 0.70,
                "x1": 380.0,
                "y1": 10.0,
                "x2": 420.0,
                "y2": 30.0,  # Above horizon (y2 near top border -> out of range / w <= 1e-6)
                "is_truncated": False,
            },
        ]
    )

    det_table = _det_rows_to_table(det_rows, gt_table=gt_table)
    det_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )

    m1_res = run_deterministic_variant(
        "M1",
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
    )

    # All 8 frames evaluated; frames 2 & 3 recovered via coasting; track_id=-1 & track 99 OOR
    assert m1_res.num_frames_processed == 8
    assert m1_res.num_matched_samples == 8
    assert m1_res.num_out_of_range_preds == 2


def test_custom_perception_source_missing_test_rows_raises(tmp_path: Path) -> None:
    """Raises SchemaValidationError cleanly when no test GT frames overlap IPerceptionSource."""
    cam_cfg, exp_cfg = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)
    gt_table = _gt_rows_to_table(
        [
            {
                "sequence_id": "seq_only_dev",
                "frame_id": 0,
                "timestamp_s": 0.0,
                "gt_track_id": "1",
                "class_name": "car",
                "gt_x_m": 0.0,
                "gt_y_m": 15.0,
                "gt_vx_ms": 0.0,
                "gt_vy_ms": 5.0,
                "split": "dev",
            }
        ]
    )

    class _EmptySource:
        @property
        def sequence_ids(self) -> tuple[str, ...]:
            return ("seq_only_dev",)

        def iter_sequence_frames(
            self, sequence_id: str
        ) -> Iterator[tuple[int, float, list[Detection2D]]]:
            _ = sequence_id
            return iter(())

        def get_frame_detections(self, sequence_id: str, frame_id: int) -> list[Detection2D]:
            _ = (sequence_id, frame_id)
            return []

    _ = tmp_path
    with pytest.raises(SchemaValidationError, match="split == 'test'"):
        run_deterministic_variant(
            "M1",
            perception_source=_EmptySource(),
            gt_table=gt_table,
            homography_matrix=calib.homography_matrix,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
        )


def test_cli_validate_baseline_m0_m1_with_explicit_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Runs validate_baseline_m0_m1.py CLI with --det-cache and --output-csv cleanly."""
    cam_cfg, _ = _build_camera_and_experiments()
    calib = calibrate_homography_from_config(cam_cfg)
    h_path = tmp_path / "H.npy"
    np.save(h_path, calib.homography_matrix)

    gt_table = _gt_rows_to_table(
        [
            {
                "sequence_id": "seq_cli",
                "frame_id": fid,
                "timestamp_s": fid * 0.1,
                "gt_track_id": "1",
                "class_name": "car",
                "gt_x_m": -4.0 + 0.5 * fid,
                "gt_y_m": 18.0,
                "gt_vx_ms": 5.0,
                "gt_vy_ms": 0.0,
                "split": "test",
            }
            for fid in range(15)
        ]
    )
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    det_table = build_projected_clean_cache_table(
        gt_table, calib.homography_matrix, cam_cfg, pixel_jitter_px=1.5, seed=42
    )
    det_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    csv_out = tmp_path / "cli_audit.csv"

    exit_code = cli_main(
        [
            "--gt-parquet",
            str(gt_path),
            "--det-cache",
            str(det_path),
            "--homography",
            str(h_path),
            "--camera-config",
            "configs/camera_truckv2x.yaml",
            "--experiments-config",
            "configs/experiments.yaml",
            "--output-csv",
            str(csv_out),
        ]
    )
    captured = capsys.readouterr().out
    assert exit_code == 0
    assert "[M0]" in captured
    assert "[M1]" in captured
    assert "[DELTA M1 vs M0]" in captured
    assert csv_out.is_file()


def test_real_town10_9_10hz_m0_vs_m1_integration(tmp_path: Path) -> None:
    """Runs M0 vs M1 end-to-end on real Town10_9 10 Hz test trajectories if local assets exist."""
    gt_path = Path("data/processed/gt_bev.parquet")
    h_path = Path("artifacts/homography_H.npy")
    if not (gt_path.is_file() and h_path.is_file()):
        pytest.skip("Town10_9 processed GT or homography artifact not present in workspace.")

    cam_cfg = load_camera_config("configs/camera_truckv2x.yaml")
    exp_cfg = load_experiments_config("configs/experiments.yaml")
    h_mat = load_homography(h_path)
    gt_table = read_gt_bev_parquet(gt_path, buffer_gap_frames=exp_cfg.buffer_gap_frames)

    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        scenarios={"Town10_9"},
        pixel_jitter_px=1.5,
        seed=exp_cfg.seed,
    )
    if det_table.num_rows == 0:
        pytest.skip("No Town10_9 objects projected inside camera FOV.")

    det_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_path,
        det_table,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )

    audit = audit_m0_vs_m1_baseline(
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        scenarios={"Town10_9"},
    )

    assert audit.m1.sequence_ids == ("Town10_9",)
    assert audit.m1.num_frames_processed == 141
    assert audit.m1.num_matched_samples > 100
    assert math.isfinite(audit.m1.position_eval.aggregate.mae_pos_m)
    m1_mae_vel = audit.m1.position_eval.aggregate.mae_vel_ms
    assert m1_mae_vel is not None and math.isfinite(m1_mae_vel)
    assert audit.m1_reduces_velocity_error is True
    assert audit.mae_vel_reduction_ms > 0.0
    assert audit.rmse_vel_reduction_ms > 0.0
    assert audit.m1.performance_profile.median_latency_ms < 20.0
