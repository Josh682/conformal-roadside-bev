"""Stage 5 (M5.1) tests for Dual-Pane 1280x720 Visualizer, IVisualSink, and 06_demo_visualizer."""

from __future__ import annotations

import importlib
import shutil
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from scripts.validate_baseline_m0_m1 import build_projected_clean_cache_table
from src.config import CameraConfig, ExperimentsConfig, load_camera_config, load_experiments_config
from src.contracts import BEVObjectState, ConflictPairResult, Detection2D
from src.data_io.parquet_schema import (
    coerce_det_cache_table,
    coerce_gt_bev_table,
    read_gt_bev_parquet,
    write_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.evaluation import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    STATUS_BGR,
    DualPaneVisualizer,
    FrameLatencyProfiler,
    HeadlessMP4Writer,
    MatplotlibPreviewSink,
    bev_meters_to_canvas_px,
    compute_letterbox_transform,
)
from src.evaluation.visualizer import (
    BEV_PLOT_HEIGHT,
    BEV_PLOT_WIDTH,
    BEV_PLOT_X0,
    BEV_PLOT_Y0,
    COLOR_SLATE_BG_BGR,
)
from src.exceptions import (
    InsufficientDiskSpaceError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.geometry.homography import calibrate_homography_from_config, load_homography

cal_cli = importlib.import_module("scripts.04_calibrate_cp")
demo_cli = importlib.import_module("scripts.06_demo_visualizer")


def _load_configs() -> tuple[CameraConfig, ExperimentsConfig, np.ndarray]:
    cam_cfg = load_camera_config(Path("configs/camera_truckv2x.yaml"))
    exp_cfg = load_experiments_config(Path("configs/experiments.yaml"))
    h_mat = calibrate_homography_from_config(cam_cfg).homography_matrix
    return cam_cfg, exp_cfg, h_mat


def _make_state(
    *,
    track_id: int,
    x_m: float,
    y_m: float,
    vx_ms: float = 0.0,
    vy_ms: float = 2.0,
    r_x_m: float = 0.8,
    r_y_m: float = 1.6,
    is_truncated: bool = False,
    is_out_of_range: bool = False,
    missed_frames: int = 0,
    class_name: str = "car",
) -> BEVObjectState:
    return BEVObjectState(
        sequence_id="seq_viz",
        frame_id=0,
        timestamp_s=0.0,
        track_id=track_id,
        class_name=class_name,
        u_px=400.0,
        v_px=260.0,
        x_m=x_m,
        y_m=y_m,
        vx_ms=vx_ms,
        vy_ms=vy_ms,
        r_x_m=r_x_m,
        r_y_m=r_y_m,
        is_truncated=is_truncated,
        is_out_of_range=is_out_of_range,
        missed_frames=missed_frames,
    )


def _make_det(
    *,
    track_id: int = 1,
    x1: float = 360.0,
    y1: float = 220.0,
    x2: float = 440.0,
    y2: float = 280.0,
    is_truncated: bool = False,
    class_name: str = "car",
) -> Detection2D:
    return Detection2D(
        sequence_id="seq_viz",
        frame_id=0,
        timestamp_s=0.0,
        track_id=track_id,
        cls_id=2,
        class_name=class_name,
        conf=0.90,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        is_truncated=is_truncated,
    )


def test_letterbox_and_bev_coordinate_geometry() -> None:
    """Verifies exact 768x592 letterboxing (800x600 & 1080p) and 430x540 BEV plot mapping."""
    lb_rsu = compute_letterbox_transform(800, 600)
    assert lb_rsu.scale == pytest.approx(0.96)
    assert (lb_rsu.scaled_width, lb_rsu.scaled_height) == (768, 576)
    assert (lb_rsu.offset_x, lb_rsu.offset_y) == (0, 8)
    assert lb_rsu.map_point(400.0, 300.0) == (384, 48 + 8 + 288)

    lb_1080p = compute_letterbox_transform(1920, 1080)
    assert lb_1080p.scale == pytest.approx(0.40)
    assert (lb_1080p.scaled_width, lb_1080p.scaled_height) == (768, 432)
    assert (lb_1080p.offset_x, lb_1080p.offset_y) == (0, 80)

    assert BEV_PLOT_WIDTH == 430
    assert BEV_PLOT_HEIGHT == 540
    assert bev_meters_to_canvas_px(-15.0, 0.0) == (BEV_PLOT_X0, BEV_PLOT_Y0 + BEV_PLOT_HEIGHT)
    assert bev_meters_to_canvas_px(15.0, 45.0) == (BEV_PLOT_X0 + BEV_PLOT_WIDTH, BEV_PLOT_Y0)

    with pytest.raises(SchemaValidationError):
        compute_letterbox_transform(0, 600)


def test_dual_pane_renderer_states_blinking_coasting_and_m1_speed_budget() -> None:
    """Tests M0-M4 visual states, 4-frame blinking CPA line, coasting, and < 8 ms/frame render."""
    viz = DualPaneVisualizer()
    cam_bgr = np.full((600, 800, 3), 80, dtype=np.uint8)
    roi = [(60.0, 365.0), (740.0, 365.0), (545.0, 192.0), (255.0, 192.0)]

    # 1) Empty scene keeps grid intact and renders footer status
    empty_canvas = viz.render_frame(
        frame_bgr=cam_bgr,
        detections=(),
        bev_states=(),
        conflicts=(),
        variant="M4",
        weather="clean",
        frame_index=0,
        alpha_t=0.10,
        fps=30.0,
        roi_polygon_px=roi,
    )
    assert empty_canvas.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
    assert empty_canvas.dtype == np.uint8

    # 2) CRITICAL 4-frame CPA blink + HIGH_UNCERTAINTY precedence + truncated + coasting
    st_a = _make_state(track_id=1, x_m=-2.0, y_m=15.0, vx_ms=3.0, vy_ms=0.0, r_x_m=1.0, r_y_m=1.8)
    st_b = _make_state(
        track_id=2,
        x_m=2.0,
        y_m=15.0,
        vx_ms=-3.0,
        vy_ms=0.0,
        r_x_m=1.0,
        r_y_m=1.8,
        is_truncated=True,
    )
    st_coast = _make_state(
        track_id=3,
        x_m=6.0,
        y_m=25.0,
        vx_ms=0.0,
        vy_ms=1.5,
        missed_frames=2,
        class_name="person",
    )
    det_a = _make_det(track_id=1, x1=260.0, y1=220.0, x2=330.0, y2=270.0)
    det_b = _make_det(track_id=2, x1=470.0, y1=220.0, x2=540.0, y2=596.0, is_truncated=True)

    crit_pair = ConflictPairResult(
        track_id_a=1,
        track_id_b=2,
        distance_now_m=4.0,
        t_cpa_s=0.67,
        d_cpa_m=0.0,
        ttc_min_s=0.35,
        ttc_max_s=0.95,
        intersects=True,
        status="CRITICAL",
    )

    # Frame index 0 -> CRITICAL blink ON; frame index 4 -> CRITICAL blink OFF
    c_on = viz.render_frame(
        frame_bgr=cam_bgr,
        detections=[det_a, det_b],
        bev_states=[st_a, st_b, st_coast],
        conflicts=[crit_pair],
        variant="M4",
        weather="rain",
        frame_index=0,
        alpha_t=0.072,
        fps=28.4,
        roi_polygon_px=roi,
    )
    c_off = viz.render_frame(
        frame_bgr=cam_bgr,
        detections=[det_a, det_b],
        bev_states=[st_a, st_b, st_coast],
        conflicts=[crit_pair],
        variant="M4",
        weather="rain",
        frame_index=4,
        alpha_t=0.072,
        fps=28.4,
        roi_polygon_px=roi,
    )
    mid_px = bev_meters_to_canvas_px(0.0, 15.0)
    # Midpoint on grid/line differs between blink ON (CRITICAL red CPA line) and blink OFF
    assert tuple(int(v) for v in c_on[mid_px[1], mid_px[0]]) == STATUS_BGR["CRITICAL"]
    assert tuple(int(v) for v in c_off[mid_px[1], mid_px[0]]) != STATUS_BGR["CRITICAL"]

    # 3) M0/M1 never draws ellipses even if non-zero radii passed in state
    c_m1_with_radii = viz.render_frame(
        frame_bgr=None,
        detections=[],
        bev_states=[st_a],
        conflicts=[],
        variant="M1",
        frame_index=0,
    )
    zero_rad_state = _make_state(
        track_id=1, x_m=-2.0, y_m=15.0, vx_ms=3.0, vy_ms=0.0, r_x_m=0.0, r_y_m=0.0
    )
    c_m1_zero_radii = viz.render_frame(
        frame_bgr=None,
        detections=[],
        bev_states=[zero_rad_state],
        conflicts=[],
        variant="M1",
        frame_index=0,
    )
    assert np.array_equal(c_m1_with_radii, c_m1_zero_radii)

    # 4) Performance check: offscreen render latency median < 8.0 ms/frame
    profiler = FrameLatencyProfiler()
    for f_idx in range(30):
        with profiler.measure_frame():
            _ = viz.render_frame(
                frame_bgr=cam_bgr,
                detections=[det_a, det_b],
                bev_states=[st_a, st_b, st_coast],
                conflicts=[crit_pair],
                variant="M4",
                weather="rain",
                frame_index=f_idx,
                alpha_t=0.072,
                fps=28.4,
                roi_polygon_px=roi,
            )
    perf = profiler.summary()
    assert perf.median_latency_ms < 8.0


def test_headless_mp4_writer_and_matplotlib_preview_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces <= 120 s MP4 duration cap, SSD check, atomic output, and BGR->RGB previews."""
    with HeadlessMP4Writer(
        tmp_path / "valid_120s.mp4",
        fps=10.0,
        max_duration_s=120.0,
        check_disk=False,
    ) as long_writer:
        assert long_writer.max_frames == 1200

    with pytest.raises(SchemaValidationError, match="max_duration_s"):
        HeadlessMP4Writer(tmp_path / "too_long.mp4", max_duration_s=121.0, check_disk=False)

    FakeUsage = namedtuple("FakeUsage", ["total", "used", "free"])
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: FakeUsage(total=200 * 1024**3, used=185 * 1024**3, free=15 * 1024**3),
    )
    with pytest.raises(InsufficientDiskSpaceError):
        HeadlessMP4Writer(tmp_path / "blocked.mp4", max_duration_s=15.0, check_disk=True)

    mp4_path = tmp_path / "demo_clip.mp4"
    preview_dir = tmp_path / "previews"
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), COLOR_SLATE_BG_BGR, dtype=np.uint8)
    canvas[100:200, 100:200] = (0, 0, 255)  # Pure red in BGR -> (255, 0, 0) in RGB

    with HeadlessMP4Writer(mp4_path, fps=10.0, max_duration_s=1.0, check_disk=False) as writer:
        preview = MatplotlibPreviewSink(preview_dir, save_every_n_frames=5, check_disk=False)
        for fid in range(15):  # exceeds 1.0 s * 10 fps = 10 frames
            writer.write_frame(canvas, frame_id=fid, timestamp_s=fid * 0.1)
            preview.write_frame(canvas, frame_id=fid, timestamp_s=fid * 0.1)
        assert writer.frames_written == 10
        assert preview.last_rgb_frame is not None
        assert tuple(int(v) for v in preview.last_rgb_frame[150, 150]) == (255, 0, 0)
        assert len(preview.saved_paths) == 3

    assert mp4_path.is_file()
    cap = cv2.VideoCapture(str(mp4_path))
    try:
        assert cap.isOpened()
        ok, frame = cap.read()
        assert ok and frame is not None
        assert frame.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
    finally:
        cap.release()


def test_demo_visualizer_cli_stale_lock_and_town10_9_replay(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Runs 06_demo_visualizer.py replay, verifies StaleCalibrationError, and optional Town10_9."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)

    rows = []
    def _emit(start: int, count: int, split_val: str) -> None:
        for i in range(count):
            fid = start + i
            t = fid * 0.1
            rows.append(
                {
                    "sequence_id": "seq_demo",
                    "frame_id": fid,
                    "timestamp_s": t,
                    "gt_track_id": "1",
                    "class_name": "car",
                    "gt_x_m": -4.0 + 0.4 * i,
                    "gt_y_m": 16.0,
                    "gt_vx_ms": 4.0,
                    "gt_vy_ms": 0.0,
                    "split": split_val,
                }
            )
            rows.append(
                {
                    "sequence_id": "seq_demo",
                    "frame_id": fid,
                    "timestamp_s": t,
                    "gt_track_id": "2",
                    "class_name": "car",
                    "gt_x_m": 0.0,
                    "gt_y_m": 28.0 - 0.5 * i,
                    "gt_vx_ms": 0.0,
                    "gt_vy_ms": -5.0,
                    "split": split_val,
                }
            )

    _emit(0, 35, "dev")
    _emit(65, 35, "cal")
    _emit(130, 20, "test")

    sorted_rows = sorted(rows, key=lambda r: (r["sequence_id"], r["frame_id"], r["gt_track_id"]))
    gt_table = coerce_gt_bev_table(pd.DataFrame(sorted_rows))
    gt_path = tmp_path / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)

    det_table = build_projected_clean_cache_table(
        gt_table,
        h_mat,
        cam_cfg,
        pixel_jitter_px=0.9,
        apply_jitter_splits=frozenset({"dev", "cal", "test"}),
        seed=42,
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

    cp_out = tmp_path / "cp_params.json"
    sc_out = tmp_path / "cal_scores.npz"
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
            str(sc_out),
            "--no-check-disk",
        ]
    )

    out_mp4 = tmp_path / "demo_m4.mp4"
    preview_dir = tmp_path / "previews"
    rc = demo_cli.main(
        [
            "--mode",
            "M4",
            "--det-cache",
            str(det_path),
            "--gt-parquet",
            str(gt_path),
            "--homography",
            str(h_path),
            "--cp-params",
            str(cp_out),
            "--cal-scores",
            str(sc_out),
            "--output-video",
            str(out_mp4),
            "--preview-dir",
            str(preview_dir),
            "--max-duration-s",
            "5.0",
            "--no-check-disk",
        ]
    )
    stdout = capsys.readouterr().out
    assert rc == 0
    assert "mode=M4" in stdout
    assert out_mp4.is_file()
    assert any(preview_dir.glob("preview_*.png"))

    # Stale homography SHA-256 must fail immediately in visualizer startup
    bad_h = tmp_path / "bad_H.npy"
    np.save(bad_h, h_mat * 1.0005)
    with pytest.raises(StaleCalibrationError, match="SHA-256 mismatch"):
        demo_cli.main(
            [
                "--mode",
                "M3",
                "--det-cache",
                str(det_path),
                "--gt-parquet",
                str(gt_path),
                "--homography",
                str(bad_h),
                "--cp-params",
                str(cp_out),
                "--cal-scores",
                str(sc_out),
                "--output-video",
                str(tmp_path / "blocked.mp4"),
                "--no-check-disk",
            ]
        )

    # Real Town10_9 integration with raw road RGB frames when present
    real_gt = Path("data/processed/gt_bev.parquet")
    real_h = Path("artifacts/homography_H.npy")
    real_raw_dir = Path("data/raw/truckv2x/Town10_9/roadside")
    if real_gt.is_file() and real_h.is_file() and real_raw_dir.is_dir():
        gt_real = read_gt_bev_parquet(real_gt, buffer_gap_frames=exp_cfg.buffer_gap_frames)
        h_real = load_homography(real_h)
        det_real = build_projected_clean_cache_table(
            gt_real, h_real, cam_cfg, scenarios={"Town10_9"}, pixel_jitter_px=1.0, seed=42
        )
        det_real_path = tmp_path / "det_cache_yolo11s_rain.parquet"
        # Use clean cache for calibration then visualize rain cache on real raw RGB
        det_real_clean = tmp_path / "det_cache_yolo11s_clean.parquet"
        write_det_cache_parquet(
            det_real_clean,
            det_real,
            gt_table=gt_real,
            image_width=cam_cfg.image_width,
            image_height=cam_cfg.image_height,
            check_disk=False,
        )
        write_det_cache_parquet(
            det_real_path,
            det_real,
            gt_table=gt_real,
            image_width=cam_cfg.image_width,
            image_height=cam_cfg.image_height,
            check_disk=False,
        )
        cp_t10 = tmp_path / "cp_t10.json"
        sc_t10 = tmp_path / "sc_t10.npz"
        cal_cli.main(
            [
                "--gt-parquet",
                str(real_gt),
                "--det-cache",
                str(det_real_clean),
                "--homography",
                str(real_h),
                "--cp-params",
                str(cp_t10),
                "--cal-scores",
                str(sc_t10),
                "--scenarios",
                "Town10_9",
                "--no-check-disk",
            ]
        )
        t10_mp4 = tmp_path / "town10_m4_rain.mp4"
        rc_t10 = demo_cli.main(
            [
                "--mode",
                "M4",
                "--det-cache",
                str(det_real_path),
                "--gt-parquet",
                str(real_gt),
                "--raw-root",
                "data/raw/truckv2x",
                "--sequence-id",
                "Town10_9",
                "--homography",
                str(real_h),
                "--cp-params",
                str(cp_t10),
                "--cal-scores",
                str(sc_t10),
                "--output-video",
                str(t10_mp4),
                "--max-frames",
                "25",
                "--no-check-disk",
            ]
        )
        assert rc_t10 == 0
        assert t10_mp4.is_file() and t10_mp4.stat().st_size > 1000


def test_demo_visualizer_stitches_multiple_scenarios_up_to_120s(tmp_path: Path) -> None:
    """Combines 3+ TruckV2X sequences sequentially with tracker reset and >30s duration."""
    cam_cfg, exp_cfg, h_mat = _load_configs()
    h_path = tmp_path / "homography_H.npy"
    np.save(h_path, h_mat)
    h_inv = np.linalg.inv(h_mat)

    px_h = h_inv @ np.array([0.0, 18.0, 1.0], dtype=np.float64)
    u = float(px_h[0] / px_h[2])
    v = float(px_h[1] / px_h[2])

    det_rows = []
    for seq_name in ("Town10_9", "Town10_4", "Town10_10"):
        for fid in range(150):  # 15.0 s per sequence -> 45.0 s combined (> 30 s)
            det_rows.append(
                {
                    "sequence_id": seq_name,
                    "frame_id": fid,
                    "timestamp_s": fid * 0.1,
                    "track_id": 1,
                    "cls_id": 2,
                    "conf": 0.92,
                    "x1": max(0.0, u - 25.0),
                    "y1": max(0.0, v - 40.0),
                    "x2": min(float(cam_cfg.image_width), u + 25.0),
                    "y2": min(float(cam_cfg.image_height), v),
                    "is_truncated": False,
                }
            )
    det_path = tmp_path / "det_cache_yolo11s_clean.parquet"
    det_tbl = coerce_det_cache_table(pd.DataFrame(det_rows))
    write_det_cache_parquet(
        det_path,
        det_tbl,
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        check_disk=False,
    )

    out_mp4 = tmp_path / "combined_45s.mp4"
    summary = demo_cli.run_demo_visualizer(
        variant="M1",
        det_cache_path=det_path,
        homography_path=h_path,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        sequence_ids=["Town10_9", "Town10_4", "Town10_10"],
        output_video_path=out_mp4,
        max_duration_s=120.0,
        check_disk=False,
    )
    assert summary.sequence_id == "Town10_9+Town10_4+Town10_10"
    assert summary.num_frames_rendered == 450
    assert out_mp4.is_file()

    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        assert round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 450
    finally:
        cap.release()

    # Verify --all-sequences + --max-duration-s caps cleanly across boundaries
    capped_mp4 = tmp_path / "capped_20s.mp4"
    rc = demo_cli.main(
        [
            "--mode",
            "M1",
            "--det-cache",
            str(det_path),
            "--homography",
            str(h_path),
            "--all-sequences",
            "--max-duration-s",
            "20.0",
            "--output-video",
            str(capped_mp4),
            "--no-check-disk",
        ]
    )
    assert rc == 0
    cap2 = cv2.VideoCapture(str(capped_mp4))
    try:
        assert round(cap2.get(cv2.CAP_PROP_FRAME_COUNT)) == 200
    finally:
        cap2.release()
