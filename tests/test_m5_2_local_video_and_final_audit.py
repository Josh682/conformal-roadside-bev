"""Stage 5 (M5.2) local static video (<500 MB), kalman_innovation ACI, and AGENTS audit tests."""

from __future__ import annotations

import ast
import importlib
import shutil
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from src.config import BevBoundsConfig, CameraConfig, GroundControlPoint, load_experiments_config
from src.contracts import BEVObjectState, Detection2D
from src.evaluation import CANVAS_HEIGHT, CANVAS_WIDTH
from src.exceptions import SchemaValidationError
from src.geometry.homography import calibrate_homography, project_point_to_bev, save_homography
from src.perception import (
    MAX_LOCAL_VIDEO_MB,
    extract_video_reference_frame,
    inspect_local_video,
    iter_local_video_frames,
)
from src.uncertainty import (
    CalibrationScoreBank,
    LocalScaleModel,
    calibrate_split_cp,
    save_cp_artifacts,
)

calib_cli = importlib.import_module("scripts.02_calibrate_homography")
demo_cli = importlib.import_module("scripts.06_demo_visualizer")


def _make_synthetic_1080p_mp4(path: Path, *, num_frames: int = 20, fps: float = 25.0) -> None:
    """Create a lightweight 1920x1080 MP4 clip at custom non-30fps rate."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (1920, 1080))
    assert writer.isOpened()
    try:
        for fid in range(num_frames):
            frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
            # Draw moving rectangle to verify distinct frame timestamps and display updates
            x_off = 520 + fid * 12
            cv2.rectangle(frame, (x_off, 520), (x_off + 90, 590), (200, 180, 50), -1)
            writer.write(frame)
    finally:
        writer.release()


def _synthetic_1080p_homography() -> tuple[npt.NDArray[np.float64], CameraConfig]:
    """Construct an exact 1920x1080 planar ground homography for local JPO video."""
    # Exact synthetic pinhole camera looking down at flat road Z=0 from 8 m high bridge
    cam_points_bev = np.array(
        [
            [-6.0, 10.0],
            [6.0, 10.0],
            [-8.0, 20.0],
            [8.0, 20.0],
            [-10.0, 35.0],
            [10.0, 35.0],
        ],
        dtype=np.float64,
    )
    # Build smooth perspective projection via known 3x3 homography K_proj
    h_true = np.array(
        [
            [65.0, 0.0, 960.0],
            [0.0, -35.0, 1080.0],
            [0.0, 0.08, 1.0],
        ],
        dtype=np.float64,
    )
    # Wait: map BEV -> px using a well-conditioned perspective mapping (Y=10..35 -> v in 600..300)
    # Direct pixel coords using simple pinhole at H_mount=8m, fy=900, pitch=-20deg
    px_points: list[tuple[float, float]] = []
    fx, fy, cx, cy = 900.0, 900.0, 960.0, 540.0
    pitch = np.radians(20.0)
    h_mount = 8.0
    for x_m, y_m in cam_points_bev:
        # World to camera optical axes (pitched down by 20 deg)
        z_cam = y_m * np.cos(pitch) + h_mount * np.sin(pitch)
        y_cam = -y_m * np.sin(pitch) + h_mount * np.cos(pitch)
        u = cx + fx * (x_m / z_cam)
        v = cy + fy * (y_cam / z_cam)
        px_points.append((float(u), float(v)))

    _ = h_true
    pts_px = np.asarray(px_points, dtype=np.float64)
    calib = calibrate_homography(pts_px, cam_points_bev)
    roi = (
        px_points[0],
        px_points[1],
        px_points[5],
        px_points[4],
    )
    gcps = tuple(
        GroundControlPoint(
            px=px_points[i],
            bev_m=(float(cam_points_bev[i, 0]), float(cam_points_bev[i, 1])),
        )
        for i in range(6)
    )
    cam_cfg = CameraConfig(
        image_width=1920,
        image_height=1080,
        roi_polygon_px=roi,
        ground_control_points=gcps,
        ransac_thresh_m=0.15,
        max_reproj_err_m=0.25,
        bev_bounds=BevBoundsConfig(x_min=-15.0, x_max=15.0, y_min=0.0, y_max=45.0),
    )
    return calib.homography_matrix, cam_cfg


def test_local_video_size_cap_and_non30fps_actual_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforces < 500 MB cap, decodes 1080p frames, and honors non-30fps actual timestamps."""
    video_path = tmp_path / "jpo_1080p_25fps.mp4"
    _make_synthetic_1080p_mp4(video_path, num_frames=12, fps=25.0)

    meta = inspect_local_video(video_path)
    assert (meta.width, meta.height) == (1920, 1080)
    assert meta.fps == pytest.approx(25.0)
    assert meta.size_mb < MAX_LOCAL_VIDEO_MB

    ref_rgb = extract_video_reference_frame(video_path, frame_index=2)
    assert ref_rgb.shape == (1080, 1920, 3)
    assert ref_rgb.dtype == np.uint8

    streamed = list(iter_local_video_frames(video_path))
    assert len(streamed) == 12
    timestamps = [ts for _, ts, _ in streamed]
    dts = np.diff(timestamps)
    assert np.allclose(dts, 1.0 / 25.0, atol=1e-3)

    # Size > 500 MB guard must reject oversized local videos
    with pytest.raises(SchemaValidationError, match="exceeding"):
        inspect_local_video(video_path, max_size_mb=0.0001)

    # Also simulate st_size > 500 MiB directly against default limit
    orig_stat = Path.stat
    FakeStat = namedtuple(
        "FakeStat",
        [
            "st_mode",
            "st_ino",
            "st_dev",
            "st_nlink",
            "st_uid",
            "st_gid",
            "st_size",
            "st_atime",
            "st_mtime",
            "st_ctime",
        ],
    )
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *args, **kwargs: (
            FakeStat(0o100644, 0, 0, 1, 0, 0, 520 * 1024 * 1024, 0, 0, 0)
            if self == video_path
            else orig_stat(self, *args, **kwargs)
        ),
    )
    with pytest.raises(SchemaValidationError, match=r"500\.0 MiB"):
        inspect_local_video(video_path)


def test_02_calibrate_homography_from_local_video_reference_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supports manual 6-point road calibration directly from a local --video reference frame."""
    h_expected, cam_cfg = _synthetic_1080p_homography()
    video_path = tmp_path / "jpo_local.mp4"
    _make_synthetic_1080p_mp4(video_path, num_frames=5, fps=25.0)

    px_clicks = [gcp.px for gcp in cam_cfg.ground_control_points]
    bev_targets = [gcp.bev_m for gcp in cam_cfg.ground_control_points]
    bev_file = tmp_path / "bev_targets.json"
    import json

    bev_file.write_text(json.dumps([list(pt) for pt in bev_targets]), encoding="utf-8")

    # Monkeypatch InteractiveHomographyCalibrator.run_gui to replay clicks headlessly
    def _fake_run_gui(self: calib_cli.InteractiveHomographyCalibrator) -> object:
        assert self.image_width == 1920 and self.image_height == 1080
        for u_px, v_px in px_clicks:
            self.add_point(u_px, v_px)
        assert self.preview_result is not None
        return self.preview_result

    monkeypatch.setattr(calib_cli.InteractiveHomographyCalibrator, "run_gui", _fake_run_gui)

    out_h = tmp_path / "homography_local_H.npy"
    rc = calib_cli.main(
        [
            "--interactive",
            "--video",
            str(video_path),
            "--frame-index",
            "0",
            "--bev-points",
            str(bev_file),
            "--output",
            str(out_h),
            "--no-check-disk",
        ]
    )
    assert rc == 0
    assert out_h.is_file()
    h_loaded = np.load(out_h)
    pt_check = project_point_to_bev(px_clicks[0][0], px_clicks[0][1], h_loaded)
    assert pt_check.x_m == pytest.approx(bev_targets[0][0], abs=1e-3)
    assert pt_check.y_m == pytest.approx(bev_targets[0][1], abs=1e-3)
    _ = h_expected


def test_local_1080p_video_m4_kalman_innovation_visualizer_end_to_end(tmp_path: Path) -> None:
    """Runs 06_demo_visualizer in M4 kalman_innovation mode over a 25 fps 1080p video."""
    h_mat, cam_cfg = _synthetic_1080p_homography()
    exp_cfg = load_experiments_config("configs/experiments.yaml")
    calib_res = calibrate_homography(
        [gcp.px for gcp in cam_cfg.ground_control_points],
        [gcp.bev_m for gcp in cam_cfg.ground_control_points],
    )
    h_path = save_homography(calib_res, tmp_path / "homography_H.npy", check_disk=False)

    # Calibrate tight synthetic bank so dynamic JPO trajectory triggers active ACI alpha_t updates
    rng = np.random.default_rng(42)
    scale_model = LocalScaleModel(
        sigma_x_poly_coeffs=(0.0, 0.0, 0.05),
        sigma_y_poly_coeffs=(0.0, 0.0, 0.05),
        sigma_floor_m=0.05,
    )
    n_cal = 80
    cal_y = np.linspace(8.0, 32.0, n_cal)
    cal_x = np.zeros(n_cal)
    cal_out = calibrate_split_cp(
        cal_x + rng.normal(0.0, 0.003, n_cal),
        cal_y + rng.normal(0.0, 0.003, n_cal),
        cal_x,
        cal_y,
        scale_model=scale_model,
        alpha=0.10,
    )
    cp_out = tmp_path / "cp_params.json"
    sc_out = tmp_path / "cal_scores.npz"
    save_cp_artifacts(
        cal_out,
        homography_path=h_path,
        cp_params_path=cp_out,
        cal_scores_path=sc_out,
        aci_gamma=0.02,
        model_name="yolo11n",
        git_commit="testsha",
        check_disk=False,
    )

    video_path = tmp_path / "jpo_1080p_demo.mp4"
    _make_synthetic_1080p_mp4(video_path, num_frames=25, fps=25.0)
    h_inv = np.linalg.inv(h_mat)

    class _MockLiveDetector:
        def __init__(self) -> None:
            self.reset_called = False

        def track_frame(
            self,
            frame_bgr: npt.NDArray[np.uint8],
            *,
            sequence_id: str,
            frame_id: int,
            timestamp_s: float,
            apply_weather: bool = True,
        ) -> list[Detection2D]:
            _ = (frame_bgr, apply_weather)
            # Smooth braking + lateral curve (physically < a_max) produces valid Kalman innovations
            y_gt = 22.0 - 4.0 * timestamp_s + 2.5 * (timestamp_s**2)
            x_gt = 0.5 + 0.01 * float(np.sin(2.0 * np.pi * 1.5 * timestamp_s))
            px_h = h_inv @ np.array([x_gt, y_gt, 1.0], dtype=np.float64)
            u = float(px_h[0] / px_h[2])
            v = float(px_h[1] / px_h[2])
            return [
                Detection2D(
                    sequence_id=sequence_id,
                    frame_id=frame_id,
                    timestamp_s=timestamp_s,
                    track_id=1,
                    cls_id=2,
                    class_name="car",
                    conf=0.91,
                    x1=max(0.0, u - 55.0),
                    y1=max(0.0, v - 80.0),
                    x2=min(1920.0, u + 55.0),
                    y2=min(1080.0, v),
                    is_truncated=False,
                )
            ]

        def reset_sequence(self) -> None:
            self.reset_called = True

    out_mp4 = tmp_path / "local_jpo_m4.mp4"
    mock_det = _MockLiveDetector()
    summary = demo_cli.run_demo_visualizer(
        variant="M4",
        homography_path=h_path,
        cp_params_path=cp_out,
        cal_scores_path=sc_out,
        camera_config=cam_cfg,
        experiments_config=exp_cfg,
        video_path=video_path,
        live_detector=mock_det,
        output_video_path=out_mp4,
        max_duration_s=5.0,
        check_disk=False,
    )

    assert summary.num_frames_rendered == 25
    assert summary.variant == "M4"
    assert summary.final_alpha_t is not None
    # Innovation residuals after track_age >= 3 adapt alpha_t dynamically downward
    assert summary.final_alpha_t < 0.09
    assert summary.render_performance.median_latency_ms < 8.0
    assert out_mp4.is_file()

    cap = cv2.VideoCapture(str(out_mp4))
    try:
        assert cap.isOpened()
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25.0, abs=0.5)
        ok, frame = cap.read()
        assert ok and frame is not None
        assert frame.shape == (CANVAS_HEIGHT, CANVAS_WIDTH, 3)
    finally:
        cap.release()


def test_agents_md_constitution_final_reproducibility_audit() -> None:
    """Audits full repo for zero forbidden OpenCV APIs, SSD limits, and zero .pcd bloat."""
    # 1) AST check across all src/ and scripts/ prohibiting cv2.imshow & cv2.warpPerspective
    forbidden_cv2_attrs = {"imshow", "warpPerspective"}
    for root_dir in (Path("src"), Path("scripts")):
        for py_file in sorted(root_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and node.attr in forbidden_cv2_attrs
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "cv2"
                ):
                    pytest.fail(
                        f"AGENTS.md prohibition violated in '{py_file}': cv2.{node.attr}()"
                    )

    # 2) Storage cap: free SSD >= 30 GiB and workspace non-venv artifacts <= 15 GiB
    free_gb = float(shutil.disk_usage(".").free) / float(1024**3)
    assert free_gb >= 30.0, f"SSD free space below 30 GiB guard: {free_gb:.2f} GiB"

    total_bytes = sum(
        p.stat().st_size
        for p in Path(".").rglob("*")
        if p.is_file() and ".venv" not in p.parts and ".git" not in p.parts
    )
    assert total_bytes <= 15 * 1024**3

    # 3) Zero forbidden .pcd files or cav/tractor/trailer dirs under data/
    data_dir = Path("data")
    if data_dir.is_dir():
        pcd_files = list(data_dir.rglob("*.pcd"))
        assert not pcd_files, f"Forbidden .pcd files present: {pcd_files}"
        forbidden_dirs = [
            p
            for p in data_dir.rglob("*")
            if p.is_dir() and p.name in {"cav", "tractor", "trailer"}
        ]
        assert not forbidden_dirs, f"Forbidden agent directories present: {forbidden_dirs}"
    _ = CalibrationScoreBank
    _ = BEVObjectState
