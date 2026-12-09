"""Stage 4 (M4.2) unit and integration tests for full M0-M4 ablation, ACI shift, and plots."""

from __future__ import annotations

import csv
import importlib
import io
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
from src.contracts import BEVObjectState, WeatherScenario
from src.data_io.parquet_schema import (
    coerce_gt_bev_table,
    read_gt_bev_parquet,
    write_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.evaluation import (
    AblationSuiteResult,
    run_ablation_suite,
    run_ablation_variant,
)
from src.exceptions import (
    InsufficientDiskSpaceError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.geometry.homography import calibrate_homography_from_config, load_homography
from src.infra import resolve_git_short_commit
from src.perception.detector_tracker import ParquetCacheReader
from src.uncertainty import (
    OnlineACIAdapter,
    SplitConformalCP,
    create_uncertainty_adapter,
    load_cp_artifacts,
)

cal_cli = importlib.import_module("scripts.04_calibrate_cp")
ablation_cli = importlib.import_module("scripts.05_run_ablation")


def _gt_rows_to_table(rows: list[dict[str, object]]) -> pa.Table:
    sorted_rows = sorted(
        rows,
        key=lambda r: (str(r["sequence_id"]), int(cast(int, r["frame_id"])), str(r["gt_track_id"])),
    )
    return coerce_gt_bev_table(pd.DataFrame(sorted_rows))


def _load_configs() -> tuple[CameraConfig, ExperimentsConfig, np.ndarray]:
    cam_cfg = load_camera_config(Path("configs/camera_truckv2x.yaml"))
    exp_cfg = load_experiments_config(Path("configs/experiments.yaml"))
    h_mat = calibrate_homography_from_config(cam_cfg).homography_matrix
    return cam_cfg, exp_cfg, h_mat


def _build_multi_zone_ablation_gt(
    *,
    dev_frames: int = 45,
    cal_frames: int = 45,
    test_frames_seq1: int = 50,
    test_frames_seq2: int = 20,
    buffer_gap: int = 30,
) -> pa.Table:
    """Create heteroscedastic trajectories spanning Near, Mid, and Far depth zones.

    Includes two distinct sequences (``seq_main`` with dev/cal/test and ``seq_second``
    with test) so ACI per-sequence alpha_t resets are directly observable.
    """
    rows: list[dict[str, object]] = []

    def _emit_seq_block(seq_id: str, start_fid: int, n_frames: int, split_name: str) -> None:
        tracks = (
            ("1", -2.5, 9.0, 0.25, 0.4),   # Near (9..11 m)
            ("2", 2.0, 12.0, -0.2, 0.3),   # Near (12..13.5 m)
            ("3", -3.0, 20.0, 0.2, 0.5),   # Mid (20..22.5 m)
            ("4", 2.5, 24.0, -0.15, 0.4),  # Mid (24..26 m)
            ("5", -2.0, 33.0, 0.1, 0.3),   # Far (33..34.5 m)
            ("6", 2.0, 36.0, -0.1, 0.3),   # Far (36..37.5 m)
        )
        for i in range(n_frames):
            fid = start_fid + i
            t = fid * 0.1
            dt_rel = i * 0.1
            for tid, x0, y0, vx, vy in tracks:
                rows.append(
                    {
                        "sequence_id": seq_id,
                        "frame_id": fid,
                        "timestamp_s": t,
                        "gt_track_id": tid,
                        "class_name": "car",
                        "gt_x_m": x0 + vx * dt_rel,
                        "gt_y_m": y0 + vy * dt_rel,
                        "gt_vx_ms": vx,
                        "gt_vy_ms": vy,
                        "split": split_name,
                    }
                )

    _emit_seq_block("seq_main", 0, dev_frames, "dev")
    cal_start = dev_frames + buffer_gap
    _emit_seq_block("seq_main", cal_start, cal_frames, "cal")
    test_start = cal_start + cal_frames + buffer_gap
    _emit_seq_block("seq_main", test_start, test_frames_seq1, "test")
    _emit_seq_block("seq_second", 0, test_frames_seq2, "test")
    return _gt_rows_to_table(rows)


def _inject_weather_test_shift_cache(
    gt_table: pa.Table,
    h_mat: np.ndarray,
    cam_cfg: CameraConfig,
    *,
    base_jitter_px: float,
    test_jitter_px: float,
    seed: int,
) -> pa.Table:
    """Build clean calibration splits with weather-dependent test-split pixel jitter."""
    clean_base = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=base_jitter_px,
        apply_jitter_splits=frozenset({"dev", "cal"}),
        seed=seed,
    )
    shifted_test = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=test_jitter_px,
        apply_jitter_splits=frozenset({"test"}),
        seed=seed + 100,
    )

    _, gt_by_seq = ablation_key_split_map(gt_table)
    df_base = clean_base.to_pandas()
    df_test = shifted_test.to_pandas()

    is_test_base = [
        gt_by_seq[(str(s), int(f))] == "test"
        for s, f in zip(df_base["sequence_id"], df_base["frame_id"], strict=True)
    ]
    is_test_shifted = [
        gt_by_seq[(str(s), int(f))] == "test"
        for s, f in zip(df_test["sequence_id"], df_test["frame_id"], strict=True)
    ]
    combined = pd.concat(
        [
            df_base.loc[[not flag for flag in is_test_base]],
            df_test.loc[is_test_shifted],
        ],
        ignore_index=True,
    ).sort_values(["sequence_id", "frame_id", "track_id", "cls_id"])

    from src.data_io.parquet_schema import coerce_det_cache_table

    return coerce_det_cache_table(
        combined,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )


def ablation_key_split_map(
    gt_table: pa.Table,
) -> tuple[dict[tuple[str, int], str], dict[tuple[str, int], str]]:
    seqs = gt_table["sequence_id"].to_pylist()
    fids = gt_table["frame_id"].to_pylist()
    splits = gt_table["split"].to_pylist()
    mapping = {(str(s), int(f)): str(sp) for s, f, sp in zip(seqs, fids, splits, strict=True)}
    return mapping, mapping


def test_uncertainty_adapters_factory_and_oor_guard() -> None:
    """Validates SplitConformalCP, factory errors, OOR zeroing, and ACI reset behavior."""
    m2 = SplitConformalCP(q_hat_x=1.5, q_hat_y=2.0, q_hat_ellipse=1.2)
    state_in = BEVObjectState(
        sequence_id="s",
        frame_id=0,
        timestamp_s=0.0,
        track_id=1,
        class_name="car",
        u_px=400.0,
        v_px=250.0,
        x_m=0.0,
        y_m=15.0,
        vx_ms=0.0,
        vy_ms=2.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=False,
        missed_frames=0,
    )
    state_oor = BEVObjectState(
        sequence_id="s",
        frame_id=0,
        timestamp_s=0.0,
        track_id=2,
        class_name="car",
        u_px=400.0,
        v_px=20.0,
        x_m=float("nan"),
        y_m=float("nan"),
        vx_ms=0.0,
        vy_ms=0.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=True,
        missed_frames=0,
    )

    detail_in = m2.predict_radii_detail(state_in)
    assert detail_in.r_x_marginal_m == pytest.approx(1.5)
    assert detail_in.r_y_marginal_m == pytest.approx(2.0)
    assert detail_in.r_x_m == pytest.approx(1.8)
    assert detail_in.r_y_m == pytest.approx(2.4)

    detail_oor = m2.predict_radii_detail(state_oor)
    assert (detail_oor.r_x_m, detail_oor.r_y_m) == (0.0, 0.0)
    updated = m2.apply_to_states([state_in, state_oor])
    assert updated[0].r_x_m == pytest.approx(1.8)
    assert updated[1].r_x_m == 0.0

    assert create_uncertainty_adapter("M0").variant == "M0"
    with pytest.raises(SchemaValidationError, match="M2"):
        create_uncertainty_adapter("M2")
    with pytest.raises(SchemaValidationError, match="M3"):
        create_uncertainty_adapter("M3")
    with pytest.raises(SchemaValidationError, match="M4"):
        create_uncertainty_adapter("M4")


def test_full_ablation_cli_m0_to_m4_weather_shift_tables_and_figures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runs M4.1 calibration + M4.2 M0-M4 ablation across 4 weathers, tables, and plots."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    gt_table = _build_multi_zone_ablation_gt()
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    weather_jitters: dict[WeatherScenario, float] = {
        "clean": 0.9,
        "rain": 2.4,
        "fog": 2.8,
        "night": 3.4,
    }
    for idx, (weather, test_jit) in enumerate(weather_jitters.items()):
        det_table = _inject_weather_test_shift_cache(
            gt_table,
            h_mat,
            cam_cfg,
            base_jitter_px=0.9,
            test_jitter_px=test_jit,
            seed=42 + idx,
        )
        write_det_cache_parquet(
            processed_dir / f"det_cache_yolo11n_{weather}.parquet",
            det_table,
            gt_table=gt_table,
            image_width=cam_cfg.image_width,
            image_height=cam_cfg.image_height,
            check_disk=False,
        )

    cp_out = tmp_path / "cp_params.json"
    scores_out = tmp_path / "cal_scores.npz"
    rc_cal = cal_cli.main(
        [
            "--gt-parquet",
            str(gt_path),
            "--model",
            "yolo11n",
            "--processed-dir",
            str(processed_dir),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(scores_out),
            "--loss",
            "huber",
            "--no-check-disk",
        ]
    )
    assert rc_cal == 0

    tables_dir = tmp_path / "outputs" / "tables"
    figs_dir = tmp_path / "outputs" / "figures"
    rc_abl = ablation_cli.main(
        [
            "--gt-parquet",
            str(gt_path),
            "--processed-dir",
            str(processed_dir),
            "--models",
            "yolo11n",
            "--weathers",
            "clean",
            "rain",
            "fog",
            "night",
            "--variants",
            "M0",
            "M1",
            "M2",
            "M3",
            "M4",
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(scores_out),
            "--output-tables-dir",
            str(tables_dir),
            "--output-figures-dir",
            str(figs_dir),
            "--no-check-disk",
        ]
    )
    stdout = capsys.readouterr().out
    assert rc_abl == 0
    expected_commit = resolve_git_short_commit()
    assert f"[git={expected_commit}]" in stdout

    # Inspect CSV outputs & git commit stamp
    summary_csv = tables_dir / "ablation_summary.csv"
    trace_csv = tables_dir / "ablation_aci_trace.csv"
    assert summary_csv.is_file()
    assert trace_csv.is_file()
    assert summary_csv.stat().st_size < 1_000_000

    summary_rows = list(csv.DictReader(io.StringIO(summary_csv.read_text(encoding="utf-8"))))
    # 1 model * 4 weathers * 5 variants * 4 strata = 80 rows
    assert len(summary_rows) == 80
    assert {r["git_commit"] for r in summary_rows} == {expected_commit}

    by_key = {
        (r["weather"], r["variant"], r["stratum"]): r
        for r in summary_rows
    }

    # 1) Clean heteroscedastic depth zones: M3 outperforms M2 on Far coverage & adapts MIW
    m2_clean_far_cov = float(by_key[("clean", "M2", "Far")]["cov_2d"])
    m3_clean_far_cov = float(by_key[("clean", "M3", "Far")]["cov_2d"])
    m3_clean_near_miw = float(by_key[("clean", "M3", "Near")]["miw_y_m"])
    m3_clean_far_miw = float(by_key[("clean", "M3", "Far")]["miw_y_m"])
    assert m3_clean_far_cov > m2_clean_far_cov
    assert m3_clean_far_cov >= 0.80
    assert m3_clean_far_miw > m3_clean_near_miw

    # 2) Strong shift (night): M4 ACI lowers alpha_t and improves coverage vs static M3
    m3_night_cov = float(by_key[("night", "M3", "Aggregate")]["cov_2d"])
    m4_night_cov = float(by_key[("night", "M4", "Aggregate")]["cov_2d"])
    m4_night_final_alpha = float(by_key[("night", "M4", "Aggregate")]["aci_final_alpha_t"])
    assert m4_night_final_alpha < exp_cfg.uncertainty.alpha
    assert m4_night_cov > m3_night_cov

    # 3) Verify cross-sequence alpha_t reset between seq_main and seq_second in ACI trace CSV
    trace_rows = list(csv.DictReader(io.StringIO(trace_csv.read_text(encoding="utf-8"))))
    seq_second_night_first = next(
        r for r in trace_rows if r["weather"] == "night" and r["sequence_id"] == "seq_second"
    )
    assert float(seq_second_night_first["alpha_t_before"]) == pytest.approx(
        exp_cfg.uncertainty.alpha
    )
    assert {r["git_commit"] for r in trace_rows} == {expected_commit}

    # 4) Verify publication PNG figures exist and are non-empty valid PNGs under 1 MB
    cov_png = figs_dir / "coverage_by_zone_yolo11n.png"
    aci_png = figs_dir / "aci_alpha_trajectory_yolo11n.png"
    for png in (cov_png, aci_png):
        assert png.is_file()
        assert png.stat().st_size < 1_000_000
        assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_ablation_stale_lock_missing_clean_m2_no_test_and_disk_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces StaleCalibrationError, clean cal for M2, test-only split check, and SSD cap."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    gt_table = _build_multi_zone_ablation_gt(
        dev_frames=35, cal_frames=35, test_frames_seq1=15, test_frames_seq2=0
    )
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    clean_det = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=0.9,
        apply_jitter_splits=frozenset({"dev", "cal", "test"}),
        seed=42,
    )
    clean_path = tmp_path / "det_cache_yolo11n_clean.parquet"
    write_det_cache_parquet(
        clean_path,
        clean_det,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )

    cp_out = tmp_path / "cp_params.json"
    scores_out = tmp_path / "cal_scores.npz"
    cal_cli.main(
        [
            "--gt-parquet",
            str(gt_path),
            "--det-cache",
            str(clean_path),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(scores_out),
            "--no-check-disk",
        ]
    )

    # 1) M2 without clean cache available must fail explicitly rather than calibrating on rain
    rain_only_dir = tmp_path / "rain_only"
    rain_only_dir.mkdir()
    rain_only_path = rain_only_dir / "det_cache_yolo11n_rain.parquet"
    write_det_cache_parquet(
        rain_only_path,
        clean_det,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    with pytest.raises(SchemaValidationError, match="clean"):
        run_ablation_suite(
            det_cache_paths=[rain_only_path],
            gt_table=gt_table,
            homography_matrix=h_mat,
            homography_path=h_path,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            variants=("M2",),
            cp_params_path=cp_out,
            cal_scores_path=scores_out,
            output_tables_dir=None,
            output_figures_dir=None,
            generate_figures=False,
            check_disk=False,
        )

    # 2) Tampering with homography_H.npy MUST trigger StaleCalibrationError on startup
    h_tampered = tmp_path / "homography_tampered.npy"
    np.save(h_tampered, h_mat * 1.0005)
    with pytest.raises(StaleCalibrationError, match="SHA-256 mismatch"):
        run_ablation_suite(
            det_cache_paths=[clean_path],
            gt_table=gt_table,
            homography_matrix=h_mat * 1.0005,
            homography_path=h_tampered,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            variants=("M3",),
            cp_params_path=cp_out,
            cal_scores_path=scores_out,
            output_tables_dir=None,
            output_figures_dir=None,
            generate_figures=False,
            check_disk=False,
        )

    # 3) Tampering with cal_scores.npz MUST trigger StaleCalibrationError for M4
    tampered_scores = tmp_path / "cal_scores_tampered.npz"
    np.savez(
        tampered_scores,
        scores_x=np.ones(50, dtype=np.float64),
        scores_y=np.ones(50, dtype=np.float64),
        scores_ellipse=np.ones(50, dtype=np.float64),
    )
    with pytest.raises(StaleCalibrationError, match="SHA-256 mismatch"):
        run_ablation_suite(
            det_cache_paths=[clean_path],
            gt_table=gt_table,
            homography_matrix=h_mat,
            homography_path=h_path,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            variants=("M4",),
            cp_params_path=cp_out,
            cal_scores_path=tampered_scores,
            output_tables_dir=None,
            output_figures_dir=None,
            generate_figures=False,
            check_disk=False,
        )

    # 4) Running ablation on matching dev/cal cache & GT table missing 'test' split must fail
    df_no_test = gt_table.to_pandas()
    gt_no_test = coerce_gt_bev_table(df_no_test[df_no_test["split"] != "test"])
    no_test_seqs = gt_no_test["sequence_id"].to_pylist()
    no_test_fids = gt_no_test["frame_id"].to_pylist()
    valid_no_test_keys = {
        (str(s), int(f)) for s, f in zip(no_test_seqs, no_test_fids, strict=True)
    }
    df_det_no_test = clean_det.to_pandas()
    keep_mask = [
        (str(s), int(f)) in valid_no_test_keys
        for s, f in zip(df_det_no_test["sequence_id"], df_det_no_test["frame_id"], strict=True)
    ]
    df_det_no_test = df_det_no_test[keep_mask]
    from src.data_io.parquet_schema import coerce_det_cache_table

    clean_no_test_path = tmp_path / "no_test_sub" / "det_cache_yolo11n_clean.parquet"
    clean_no_test_path.parent.mkdir()
    write_det_cache_parquet(
        clean_no_test_path,
        coerce_det_cache_table(
            df_det_no_test,
            gt_table=gt_no_test,
            image_width=cam_cfg.image_width,
            image_height=cam_cfg.image_height,
        ),
        gt_table=gt_no_test,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )
    with pytest.raises(SchemaValidationError, match="split == 'test'"):
        run_ablation_suite(
            det_cache_paths=[clean_no_test_path],
            gt_table=gt_no_test,
            homography_matrix=h_mat,
            homography_path=h_path,
            camera_config=cam_cfg,
            experiments_config=exp_cfg,
            variants=("M3",),
            cp_params_path=cp_out,
            cal_scores_path=scores_out,
            output_tables_dir=None,
            output_figures_dir=None,
            generate_figures=False,
            check_disk=False,
        )

    # 4) Free SSD disk guard < 30 GiB blocks CLI run before evaluation
    FakeUsage = namedtuple("FakeUsage", ["total", "used", "free"])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: FakeUsage(total=200 * 1024**3, used=180 * 1024**3, free=20 * 1024**3),
    )
    with pytest.raises(InsufficientDiskSpaceError):
        ablation_cli.main(
            [
                "--gt-parquet",
                str(gt_path),
                "--det-caches",
                str(clean_path),
                "--homography",
                str(h_path),
                "--cp-params",
                str(cp_out),
                "--cal-scores",
                str(scores_out),
                "--output-tables-dir",
                str(tmp_path / "blocked_tables"),
                "--output-figures-dir",
                str(tmp_path / "blocked_figs"),
            ]
        )


def test_aci_kalman_innovation_mode_end_to_end(tmp_path: Path) -> None:
    """Runs M4 with feedback_mode='kalman_innovation' end-to-end without GT feedback."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    gt_table = _build_multi_zone_ablation_gt(
        dev_frames=35, cal_frames=35, test_frames_seq1=30, test_frames_seq2=0
    )
    det_table = _inject_weather_test_shift_cache(
        gt_table, h_mat, cam_cfg, base_jitter_px=0.8, test_jitter_px=2.5, seed=99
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
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    cp_out = tmp_path / "cp_params.json"
    scores_out = tmp_path / "cal_scores.npz"
    cal_cli.main(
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
            str(scores_out),
            "--no-check-disk",
        ]
    )
    params, bank = load_cp_artifacts(
        cp_params_path=cp_out, homography_path=h_path, cal_scores_path=scores_out
    )
    assert bank is not None
    reader = ParquetCacheReader(
        det_path,
        gt_table=gt_table,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
    )
    aci_live = OnlineACIAdapter.from_cp_params(
        params, bank, uncertainty_config=exp_cfg.uncertainty, feedback_mode="kalman_innovation"
    )
    res = run_ablation_variant(
        "M4",
        perception_source=reader,
        gt_table=gt_table,
        homography_matrix=h_mat,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        uncertainty_model=aci_live,
    )
    assert len(res.aci_trace) == 30
    # After 3-frame track_age warmup, Kalman innovation feedback produces real updates
    assert any(step.num_validated > 0 for step in res.aci_trace[3:])


def test_real_town10_9_full_ablation_integration(tmp_path: Path) -> None:
    """Runs M4.1 calibration + M4.2 M0-M4 suite on real Town10_9 assets if available."""
    gt_path = Path("data/processed/gt_bev.parquet")
    h_path = Path("artifacts/homography_H.npy")
    if not (gt_path.is_file() and h_path.is_file()):
        pytest.skip("Town10_9 processed GT or homography artifact not present.")

    cam_cfg = load_camera_config("configs/camera_truckv2x.yaml")
    exp_cfg = load_experiments_config("configs/experiments.yaml")
    h_mat = load_homography(h_path)
    gt_table = read_gt_bev_parquet(gt_path, buffer_gap_frames=exp_cfg.buffer_gap_frames)

    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    for idx, (weather, test_jit) in enumerate((("clean", 1.0), ("rain", 2.5))):
        det_table = _inject_weather_test_shift_cache(
            gt_table,
            h_mat,
            cam_cfg,
            base_jitter_px=1.0,
            test_jitter_px=test_jit,
            seed=42 + idx,
        )
        write_det_cache_parquet(
            processed_dir / f"det_cache_yolo11s_{weather}.parquet",
            det_table,
            gt_table=gt_table,
            image_width=cam_cfg.image_width,
            image_height=cam_cfg.image_height,
            check_disk=False,
        )

    cp_out = tmp_path / "cp_params.json"
    scores_out = tmp_path / "cal_scores.npz"
    cal_cli.main(
        [
            "--gt-parquet",
            str(gt_path),
            "--model",
            "yolo11s",
            "--processed-dir",
            str(processed_dir),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(scores_out),
            "--scenarios",
            "Town10_9",
            "--no-check-disk",
        ]
    )

    suite: AblationSuiteResult = run_ablation_suite(
        det_cache_paths=[
            processed_dir / "det_cache_yolo11s_clean.parquet",
            processed_dir / "det_cache_yolo11s_rain.parquet",
        ],
        gt_table=gt_table,
        homography_matrix=h_mat,
        homography_path=h_path,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        cp_params_path=cp_out,
        cal_scores_path=scores_out,
        scenarios={"Town10_9"},
        output_tables_dir=tmp_path / "tables",
        output_figures_dir=tmp_path / "figures",
        generate_figures=True,
        check_disk=False,
    )
    assert len(suite.entries) == 10  # 2 weathers * 5 variants
    assert len(suite.tables_written) == 2
    assert len(suite.figures_written) == 2
