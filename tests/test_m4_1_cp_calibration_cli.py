"""Stage 4 (M4.1) unit and integration tests for conformal calibration CLI & artifact locking."""

from __future__ import annotations

import importlib
import json
import shutil
from collections import namedtuple
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from scripts.validate_baseline_m0_m1 import build_projected_clean_cache_table
from src.config import CameraConfig, ExperimentsConfig, load_camera_config, load_experiments_config
from src.contracts import BEVObjectState, CPCalibrationParams
from src.data_io.parquet_schema import (
    coerce_gt_bev_table,
    read_gt_bev_parquet,
    write_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.exceptions import (
    DataLeakageError,
    InsufficientCalibrationSamplesError,
    InsufficientDiskSpaceError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.geometry.homography import calibrate_homography_from_config, load_homography
from src.infra import compute_file_sha256
from src.perception.detector_tracker import ParquetCacheReader
from src.uncertainty import (
    AdaptiveDistanceCP,
    OnlineACIAdapter,
    collect_calibration_samples,
    load_cp_artifacts,
    validate_no_test_in_calibration_splits,
)

# Import 04_calibrate_cp dynamically via importlib because filename starts with digits
cal_cli = importlib.import_module("scripts.04_calibrate_cp")


def _gt_rows_to_table(rows: list[dict[str, object]]) -> pa.Table:
    sorted_rows = sorted(
        rows,
        key=lambda r: (str(r["sequence_id"]), int(cast(int, r["frame_id"])), str(r["gt_track_id"])),
    )
    return coerce_gt_bev_table(pd.DataFrame(sorted_rows))


def _build_heteroscedastic_three_split_gt(
    *,
    dev_frames: int = 80,
    cal_frames: int = 80,
    test_frames: int = 40,
    buffer_gap: int = 30,
    sequence_id: str = "Town10_cal_synth",
) -> pa.Table:
    """Create chronological dev / gap / cal / gap / test GT spanning Near/Mid/Far depths."""
    rows: list[dict[str, object]] = []

    def _emit_block(start_fid: int, count: int, split_name: str) -> None:
        for i in range(count):
            fid = start_fid + i
            t = fid * 0.1
            for tid, x0, y0, vx, vy in (
                ("1", -2.5 + 0.03 * i, 9.0 + 0.05 * i, 0.3, 0.5),
                ("2", 2.0 - 0.02 * i, 21.0 + 0.06 * i, -0.2, 0.6),
                ("3", -1.0 + 0.01 * i, 33.0 + 0.05 * i, 0.1, 0.5),
            ):
                rows.append(
                    {
                        "sequence_id": sequence_id,
                        "frame_id": fid,
                        "timestamp_s": t,
                        "gt_track_id": tid,
                        "class_name": "car",
                        "gt_x_m": x0,
                        "gt_y_m": y0,
                        "gt_vx_ms": vx,
                        "gt_vy_ms": vy,
                        "split": split_name,
                    }
                )

    dev_start = 0
    cal_start = dev_start + dev_frames + buffer_gap
    test_start = cal_start + cal_frames + buffer_gap
    _emit_block(dev_start, dev_frames, "dev")
    _emit_block(cal_start, cal_frames, "cal")
    _emit_block(test_start, test_frames, "test")
    return _gt_rows_to_table(rows)


def _load_configs() -> tuple[CameraConfig, ExperimentsConfig, np.ndarray]:
    cam_cfg = load_camera_config(Path("configs/camera_truckv2x.yaml"))
    exp_cfg = load_experiments_config(Path("configs/experiments.yaml"))
    h_mat = calibrate_homography_from_config(cam_cfg).homography_matrix
    return cam_cfg, exp_cfg, h_mat


def test_calibrate_cp_cli_end_to_end_and_sha256_lock(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """End-to-end 04_calibrate_cp.py fits sigma_hat(dev), q_hat(cal), and locks SHA-256."""
    cam_cfg, _, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    gt_table = _build_heteroscedastic_three_split_gt(dev_frames=70, cal_frames=70, test_frames=40)
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=1.0,
        apply_jitter_splits=frozenset({"dev", "cal", "test"}),
        seed=42,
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

    cp_out = tmp_path / "cp_params.json"
    scores_out = tmp_path / "cal_scores.npz"
    rc = cal_cli.main(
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
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(scores_out),
            "--loss",
            "huber",
            "--no-check-disk",
        ]
    )
    stdout = capsys.readouterr().out
    assert rc == 0
    assert "Conformal Calibration Complete [yolo11s]" in stdout
    assert cp_out.is_file()
    assert scores_out.is_file()

    params, bank = load_cp_artifacts(
        cp_params_path=cp_out,
        homography_path=h_path,
        cal_scores_path=scores_out,
    )
    assert bank is not None
    assert isinstance(params, CPCalibrationParams)
    assert params.model_name == "yolo11s"
    assert params.n_cal >= 150
    assert bank.n_cal == params.n_cal
    assert params.homography_sha256 == compute_file_sha256(h_path)
    assert params.cal_scores_sha256 == compute_file_sha256(scores_out)
    assert params.sigma_floor_m >= 0.05
    assert params.truncation_inflation == pytest.approx(1.50)

    # Verify M3 & M4 adapters instantiate cleanly from saved artifacts
    m3_adapter = AdaptiveDistanceCP.from_artifacts(
        cp_params_path=cp_out,
        homography_path=h_path,
        cal_scores_path=scores_out,
    )
    m4_adapter = OnlineACIAdapter.from_artifacts(
        cp_params_path=cp_out,
        homography_path=h_path,
        cal_scores_path=scores_out,
    )
    state_near = BEVObjectState(
        sequence_id="s",
        frame_id=0,
        timestamp_s=0.0,
        track_id=1,
        class_name="car",
        u_px=400.0,
        v_px=260.0,
        x_m=0.0,
        y_m=10.0,
        vx_ms=0.0,
        vy_ms=2.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=False,
        missed_frames=0,
    )
    state_far_trunc = BEVObjectState(
        sequence_id="s",
        frame_id=0,
        timestamp_s=0.0,
        track_id=2,
        class_name="car",
        u_px=400.0,
        v_px=197.0,
        x_m=0.0,
        y_m=38.0,
        vx_ms=0.0,
        vy_ms=2.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=True,
        is_out_of_range=False,
        missed_frames=0,
    )
    r_near = m3_adapter.predict_radii_detail(state_near)
    r_far = m3_adapter.predict_radii_detail(state_far_trunc)
    assert r_near.r_x_m > 0.01 and r_near.r_y_m > 0.01
    assert r_far.r_y_m > r_near.r_y_m
    r_m4_near = m4_adapter.predict_radii(state_near)
    assert r_m4_near[0] == pytest.approx(r_near.r_x_m, rel=0.10)
    assert r_m4_near[1] == pytest.approx(r_near.r_y_m, rel=0.10)

    # Modifying homography_H.npy MUST trigger StaleCalibrationError on load
    np.save(h_path, h_mat * 1.0001)
    with pytest.raises(StaleCalibrationError, match="SHA-256 mismatch"):
        load_cp_artifacts(cp_params_path=cp_out, homography_path=h_path, cal_scores_path=scores_out)


def test_calibrate_cp_zero_test_leakage_invariance_and_rejections(tmp_path: Path) -> None:
    """Blocks 'test' leakage and verifies calibrated params remain invariant to test mutations."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    with pytest.raises(DataLeakageError, match="test"):
        validate_no_test_in_calibration_splits(["dev", "test"])

    with pytest.raises(DataLeakageError, match="test"):
        cal_cli.main(["--splits", "dev", "test", "--no-check-disk"])

    # Reject GT table that contains ONLY test split rows
    test_only_rows = [
        {
            "sequence_id": "seq_test_only",
            "frame_id": fid,
            "timestamp_s": fid * 0.1,
            "gt_track_id": "1",
            "class_name": "car",
            "gt_x_m": 0.0,
            "gt_y_m": 15.0 + 0.1 * fid,
            "gt_vx_ms": 0.0,
            "gt_vy_ms": 1.0,
            "split": "test",
        }
        for fid in range(60)
    ]
    gt_test_only = _gt_rows_to_table(test_only_rows)
    det_test_only = build_projected_clean_cache_table(
        gt_test_only, h_mat, cam_cfg, pixel_jitter_px=0.5
    )
    det_test_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_test_path,
        det_test_only,
        gt_table=gt_test_only,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader_test_only = ParquetCacheReader(
        det_test_path,
        gt_table=gt_test_only,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )
    with pytest.raises(DataLeakageError, match="only 'test'"):
        collect_calibration_samples(
            perception_source=reader_test_only,
            gt_table=gt_test_only,
            homography_matrix=h_mat,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
        )

    # Invariance test: mutating test rows must leave calibrated cp_params bit-for-bit identical
    gt_a = _build_heteroscedastic_three_split_gt(dev_frames=35, cal_frames=35, test_frames=20)
    det_a = build_projected_clean_cache_table(gt_a, h_mat, cam_cfg, pixel_jitter_px=0.8, seed=42)

    df_b = gt_a.to_pandas()
    mask_test = df_b["split"] == "test"
    df_b.loc[mask_test, "gt_y_m"] = 40.0
    gt_b = coerce_gt_bev_table(df_b)

    gt_a_path = tmp_path / "gt_a.parquet"
    gt_b_path = tmp_path / "gt_b.parquet"
    det_a_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_gt_bev_parquet(gt_a_path, gt_a, check_disk=False)
    write_gt_bev_parquet(gt_b_path, gt_b, check_disk=False)
    write_det_cache_parquet(
        det_a_path,
        det_a,
        gt_table=gt_a,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )

    cp_a = tmp_path / "cp_a.json"
    cp_b = tmp_path / "cp_b.json"
    sc_a = tmp_path / "sc_a.npz"
    sc_b = tmp_path / "sc_b.npz"
    cal_cli.main(
        [
            "--gt-parquet",
            str(gt_a_path),
            "--det-cache",
            str(det_a_path),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_a),
            "--cal-scores",
            str(sc_a),
            "--loss",
            "ridge",
            "--no-check-disk",
        ]
    )
    cal_cli.main(
        [
            "--gt-parquet",
            str(gt_b_path),
            "--det-cache",
            str(det_a_path),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_b),
            "--cal-scores",
            str(sc_b),
            "--loss",
            "ridge",
            "--no-check-disk",
        ]
    )
    assert json.loads(cp_a.read_text(encoding="utf-8")) == json.loads(
        cp_b.read_text(encoding="utf-8")
    )


def test_calibrate_cp_insufficient_samples_non_clean_and_disk_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces n_cal >= 50, clean-cache requirement, and >= 30 GB SSD guard."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    # Small cal block: 12 cal frames * 3 tracks = 36 < 50 -> InsufficientCalibrationSamplesError
    gt_small = _build_heteroscedastic_three_split_gt(dev_frames=20, cal_frames=12, test_frames=10)
    gt_small_path = tmp_path / "gt_small.parquet"
    write_gt_bev_parquet(gt_small_path, gt_small, check_disk=False)
    det_small = build_projected_clean_cache_table(gt_small, h_mat, cam_cfg, pixel_jitter_px=0.5)
    det_clean_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        det_clean_path,
        det_small,
        gt_table=gt_small,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    reader_small = ParquetCacheReader(
        det_clean_path,
        gt_table=gt_small,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )
    with pytest.raises(InsufficientCalibrationSamplesError, match="50"):
        collect_calibration_samples(
            perception_source=reader_small,
            gt_table=gt_small,
            homography_matrix=h_mat,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
        )

    # Reject non-clean perception cache unless --allow-non-clean is passed
    det_rain_path = tmp_path / "det_cache_yolo11n_rain.parquet"
    write_det_cache_parquet(
        det_rain_path,
        det_small,
        gt_table=gt_small,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    with pytest.raises(SchemaValidationError, match="clean"):
        cal_cli.main(
            [
                "--gt-parquet",
                str(gt_small_path),
                "--det-cache",
                str(det_rain_path),
                "--homography",
                str(h_path),
                "--no-check-disk",
            ]
        )

    # Disk space guard (< 30 GiB) must abort before calibration writes
    FakeUsage = namedtuple("FakeUsage", ["total", "used", "free"])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _path: FakeUsage(total=200 * 1024**3, used=185 * 1024**3, free=15 * 1024**3),
    )
    with pytest.raises(InsufficientDiskSpaceError):
        cal_cli.main(
            [
                "--gt-parquet",
                str(gt_small_path),
                "--det-cache",
                str(det_clean_path),
                "--homography",
                str(h_path),
                "--cp-params",
                str(tmp_path / "cp_blocked.json"),
                "--cal-scores",
                str(tmp_path / "sc_blocked.npz"),
            ]
        )


def test_real_town10_9_calibrate_cp_integration(tmp_path: Path) -> None:
    """Runs 04_calibrate_cp on real Town10_9 dev/cal splits if local workspace assets exist."""
    gt_path = Path("data/processed/gt_bev.parquet")
    h_path = Path("artifacts/homography_H.npy")
    if not (gt_path.is_file() and h_path.is_file()):
        pytest.skip("Town10_9 processed GT or homography artifact not present.")

    cam_cfg = load_camera_config("configs/camera_truckv2x.yaml")
    exp_cfg = load_experiments_config("configs/experiments.yaml")
    h_mat = load_homography(h_path)
    gt_table = read_gt_bev_parquet(gt_path, buffer_gap_frames=exp_cfg.buffer_gap_frames)

    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        scenarios={"Town10_9"},
        pixel_jitter_px=1.0,
        seed=exp_cfg.seed,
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

    cp_out = tmp_path / "cp_params.json"
    sc_out = tmp_path / "cal_scores.npz"
    rc = cal_cli.main(
        [
            "--gt-parquet",
            str(gt_path),
            "--det-cache",
            str(det_path),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(sc_out),
            "--scenarios",
            "Town10_9",
            "--no-check-disk",
        ]
    )
    assert rc == 0
    params, bank = load_cp_artifacts(
        cp_params_path=cp_out,
        homography_path=h_path,
        cal_scores_path=sc_out,
    )
    assert bank is not None
    assert params.n_cal >= 50
    assert params.homography_sha256 == compute_file_sha256(h_path)
    assert params.cal_scores_sha256 == compute_file_sha256(sc_out)
