"""Unit and integration tests for Stage 3 M3.1 (TruckV2X I/O, extraction, parser, CLI)."""

from __future__ import annotations

import copy
import importlib
import io
import math
import shutil
import urllib.error
import zipfile
from email.message import Message
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import matplotlib
import numpy as np
import pytest
import yaml
from matplotlib.figure import Figure

from src.config import load_camera_config
from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    TRUCKV2X_TO_COCO_CLASS,
    normalize_truckv2x_class,
)
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    read_gt_bev_parquet,
    validate_det_cache_table,
)
from src.data_io.truckv2x_extractor import (
    extract_roadside_from_url,
    extract_roadside_from_zip,
    find_forbidden_truckv2x_files,
    parse_truckv2x_member_path,
)
from src.data_io.truckv2x_parser import (
    assign_chronological_splits,
    parse_truckv2x_dataset,
)
from src.exceptions import (
    HomographyCalibrationError,
    InsufficientDiskSpaceError,
    InsufficientSequenceLengthError,
    SchemaValidationError,
)
from src.geometry.homography import (
    calibrate_homography,
    load_homography,
    project_point_to_bev,
)

matplotlib.use("Agg")

cli_parse = importlib.import_module("scripts.01_parse_dataset")
cli_calib = importlib.import_module("scripts.02_calibrate_homography")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_truckv2x_camera_dicts(
    *,
    cam_pos: tuple[float, float, float] = (100.0, 20.0, 4.0),
    yaw_deg: float = 180.0,
    pitch_deg: float = -30.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Build exact CARLA/UE4 camera0 extrinsic (4x4) and intrinsic (3x3) dicts."""
    y_rad = math.radians(yaw_deg)
    p_rad = math.radians(pitch_deg)
    cy, sy = math.cos(y_rad), math.sin(y_rad)
    cp, sp = math.cos(p_rad), math.sin(p_rad)
    # roll = 0 -> R_ue4
    rot = np.array(
        [
            [cp * cy, -sy, -cy * sp],
            [sy * cp, cy, -sy * sp],
            [sp, 0.0, cp],
        ],
        dtype=np.float64,
    )
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :3] = rot
    ext[:3, 3] = np.array(cam_pos, dtype=np.float64)

    fx = fy = 230.94010767585038
    k_mat = np.array([[fx, 0.0, 400.0], [0.0, fy, 300.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_dict = {
        "cords": [cam_pos[0], cam_pos[1], cam_pos[2], 0.0, yaw_deg, pitch_deg],
        "extrinsic": ext.tolist(),
        "intrinsic": k_mat.tolist(),
    }
    return cam_dict, ext


def _bev_to_world_xy(
    x_bev: float, y_bev: float, ext_c2w: np.ndarray
) -> tuple[float, float]:
    """Invert horizontal RSU BEV coordinates back to CARLA world (x, y)."""
    origin = ext_c2w[:2, 3]
    fwd = ext_c2w[:2, 0] / np.linalg.norm(ext_c2w[:2, 0])
    right = ext_c2w[:2, 1] / np.linalg.norm(ext_c2w[:2, 1])
    world_xy = origin + x_bev * right + y_bev * fwd
    return float(world_xy[0]), float(world_xy[1])


def _write_synthetic_roadside_frame(
    roadside_dir: Path,
    frame_id: int,
    objects: dict[str, dict[str, Any]],
    *,
    cam_dict: dict[str, Any],
    write_image: bool = True,
) -> None:
    roadside_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{frame_id:06d}"
    payload = {"camera0": cam_dict, "object": objects}
    (roadside_dir / f"{stem}.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
    )
    if write_image:
        img = np.zeros((600, 800, 3), dtype=np.uint8)
        cv2.imwrite(str(roadside_dir / f"{stem}_camera0.jpg"), img)


# ---------------------------------------------------------------------------
# 1. TruckV2X Config, Class Mapping, and 800x600 Det-Cache Boundary Tests
# ---------------------------------------------------------------------------


def test_truckv2x_class_mapping_and_800x600_truncation_boundary() -> None:
    assert len(TRUCKV2X_TO_COCO_CLASS) == 9
    assert normalize_truckv2x_class("Bus") == "bus"
    assert normalize_truckv2x_class("van") == "car"
    assert normalize_truckv2x_class("ego_tractor") == "truck"
    assert normalize_truckv2x_class("ego_trailer") == "truck"
    assert normalize_truckv2x_class("unknown_prop") is None
    assert normalize_truckv2x_class(None) is None

    import pyarrow as pa

    row_ok = {
        "sequence_id": "Town10_9",
        "frame_id": 0,
        "timestamp_s": 0.0,
        "track_id": 1,
        "cls_id": 7,
        "conf": 0.9,
        "x1": 100.0,
        "y1": 200.0,
        "x2": 300.0,
        "y2": 594.99,
        "is_truncated": False,
    }
    row_edge = copy.deepcopy(row_ok)
    row_edge["track_id"] = 2
    row_edge["y2"] = 595.0  # exactly H_img - 5.0 for 800x600

    tbl_bad = pa.Table.from_pylist([row_edge], schema=DET_CACHE_ARROW_SCHEMA)
    with pytest.raises(SchemaValidationError, match="is_truncated=True"):
        validate_det_cache_table(tbl_bad, image_width=800, image_height=600)

    row_edge["is_truncated"] = True
    tbl_ok = pa.Table.from_pylist([row_ok, row_edge], schema=DET_CACHE_ARROW_SCHEMA)
    validated = validate_det_cache_table(tbl_ok, image_width=800, image_height=600)
    assert validated.num_rows == 2


# ---------------------------------------------------------------------------
# 2. Selective Extraction Utility (Local Zip, HTTP Range, Security, SSD Guard)
# ---------------------------------------------------------------------------


def test_selective_zip_extraction_excludes_pcd_and_moving_agents(tmp_path: Path) -> None:
    zip_path = tmp_path / "truckv2x_subset.zip"
    with zipfile.ZipFile(zip_path, mode="w") as zf:
        # Allowed files
        zf.writestr("train/Town10_9/roadside/000000_camera0.jpg", b"jpg-bytes-0")
        zf.writestr("train/Town10_9/roadside/000000.yaml", b"camera0: {}\n")
        zf.writestr("train/Town5_1/roadside/000000_camera0.jpg", b"jpg-bytes-t5")
        zf.writestr("train/Town5_1/roadside/000000.yaml", b"camera0: {}\n")
        # Strictly forbidden anti-bloat files
        zf.writestr("train/Town10_9/roadside/000000.pcd", b"lidar-pcd-bloat")
        zf.writestr("train/Town10_9/roadside/000000_camera1.jpg", b"other-cam")
        zf.writestr("train/Town10_9/cav/000000_camera0.jpg", b"cav-bloat")
        zf.writestr("train/Town10_9/tractor/000000.yaml", b"tractor-bloat")
        zf.writestr("train/Town10_9/trailer/000000.pcd", b"trailer-bloat")

    out_dir = tmp_path / "extracted"
    summary = extract_roadside_from_zip(
        zip_path,
        out_dir,
        scenario_prefixes=("Town10_",),
        delete_zip_after=True,
        check_disk=False,
    )

    assert summary.extracted_files == 2
    assert summary.scenarios == ("Town10_9",)
    assert summary.deleted_zip is True
    assert not zip_path.exists()
    assert (out_dir / "train/Town10_9/roadside/000000_camera0.jpg").is_file()
    assert (out_dir / "train/Town10_9/roadside/000000.yaml").is_file()
    assert not (out_dir / "train/Town5_1").exists()
    assert find_forbidden_truckv2x_files(out_dir) == []


def test_selective_extraction_security_and_disk_space_guard(tmp_path: Path) -> None:
    with pytest.raises(SchemaValidationError, match="path traversal"):
        parse_truckv2x_member_path("train/../../etc/Town10_9/roadside/000000.yaml")
    with pytest.raises(SchemaValidationError, match="absolute path"):
        parse_truckv2x_member_path("/abs/Town10_9/roadside/000000.yaml")
    assert parse_truckv2x_member_path("train/Town10_9/roadside/000000.pcd") is None
    assert parse_truckv2x_member_path("train/Town10_9/cav/000000.yaml") is None

    zip_path = tmp_path / "small.zip"
    with zipfile.ZipFile(zip_path, mode="w") as zf:
        zf.writestr("val/Town10_2/roadside/000000.yaml", b"camera0: {}\n")

    gib = 1024**3
    usage_cls = type(shutil.disk_usage(tmp_path))
    low_disk = usage_cls(100 * gib, 71 * gib, 29 * gib)
    out_dir = tmp_path / "blocked_extract"
    with (
        patch("src.infra.shutil.disk_usage", return_value=low_disk),
        pytest.raises(InsufficientDiskSpaceError, match="Unified Memory Swap"),
    ):
        extract_roadside_from_zip(zip_path, out_dir, delete_zip_after=True, check_disk=True)

    # Zip must NOT be deleted when disk guard aborts before extraction
    assert zip_path.is_file()
    assert not out_dir.exists()


class _MockHttpResponse:
    """Minimal context-managed response emulating HTTP HEAD and 206 Range GET."""

    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = Message()
        for key, val in headers.items():
            self.headers[key] = val
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _MockHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return


def test_selective_extraction_via_http_range_stream(tmp_path: Path) -> None:
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w") as zf:
        zf.writestr("test/Town10_8/roadside/000000_camera0.jpg", b"remote-jpg")
        zf.writestr("test/Town10_8/roadside/000000.yaml", b"remote-yaml")
        zf.writestr("test/Town10_8/roadside/000000.pcd", b"remote-pcd-skip")
        zf.writestr("test/Town10_8/trailer/000000.yaml", b"remote-trailer-skip")
    archive_bytes = zip_buf.getvalue()
    total = len(archive_bytes)
    range_requests: list[str] = []

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _MockHttpResponse:
        del timeout
        method = req.get_method()
        if method == "HEAD":
            # Force fallback path: HEAD 405 -> probe GET Range: bytes=0-0
            raise urllib.error.HTTPError(
                req.full_url, 405, "Method Not Allowed", Message(), None
            )
        range_hdr = req.get_header("Range")
        assert range_hdr is not None and range_hdr.startswith("bytes=")
        range_requests.append(range_hdr)
        start_s, end_s = range_hdr.removeprefix("bytes=").split("-", 1)
        start = int(start_s)
        end = min(int(end_s), total - 1) if end_s else total - 1
        chunk = archive_bytes[start : end + 1]
        return _MockHttpResponse(
            206,
            {
                "Content-Range": f"bytes {start}-{end}/{total}",
                "Content-Length": str(len(chunk)),
                "Accept-Ranges": "bytes",
            },
            chunk,
        )

    out_dir = tmp_path / "http_out"
    with patch("src.data_io.truckv2x_extractor.urllib.request.urlopen", side_effect=_fake_urlopen):
        summary = extract_roadside_from_url(
            "https://example.invalid/TruckV2X/test.zip",
            out_dir,
            check_disk=False,
        )

    assert range_requests  # Verify byte-range requests were issued
    assert summary.extracted_files == 2
    assert summary.skipped_files == 2
    assert (out_dir / "test/Town10_8/roadside/000000_camera0.jpg").read_bytes() == b"remote-jpg"
    assert (out_dir / "test/Town10_8/roadside/000000.yaml").read_bytes() == b"remote-yaml"
    assert find_forbidden_truckv2x_files(out_dir) == []


# ---------------------------------------------------------------------------
# 3. TruckV2X 3D YAML Parser, Coordinate Transforms, & Split Leakage Guards
# ---------------------------------------------------------------------------


def test_chronological_split_boundaries_and_short_sequence_rejection() -> None:
    # Exact minimum length N = 150 (with B = 30)
    mapping_150, dropped_150 = assign_chronological_splits(list(range(150)), buffer_gap_frames=30)
    assert dropped_150 == 60
    assert len(mapping_150) == 90
    assert "buffer" not in set(mapping_150.values())
    dev_fids = [f for f, s in mapping_150.items() if s == "dev"]
    cal_fids = [f for f, s in mapping_150.items() if s == "cal"]
    test_fids = [f for f, s in mapping_150.items() if s == "test"]
    assert dev_fids == list(range(0, 27))
    assert cal_fids == list(range(57, 88))
    assert test_fids == list(range(118, 150))
    assert cal_fids[0] - dev_fids[-1] == 31  # 30 dropped gap frames
    assert test_fids[0] - cal_fids[-1] == 31

    # N = 149 must raise InsufficientSequenceLengthError
    with pytest.raises(InsufficientSequenceLengthError, match="below minimum 150"):
        assign_chronological_splits(list(range(149)), buffer_gap_frames=30)


def test_parser_coordinate_transforms_ego_trailer_offset_fov_and_skipped_frames(
    tmp_path: Path,
) -> None:
    cam_dict, ext_c2w = _make_truckv2x_camera_dicts(
        cam_pos=(114.0, 21.0, 4.0), yaw_deg=180.0, pitch_deg=-30.0
    )
    raw_root = tmp_path / "raw"
    # Build scenario splits under train/val/test to test Mode B + coordinate math cleanly
    roadside_dir = raw_root / "train" / "Synth_1" / "roadside"

    # Place ego_trailer hitch so that after yaw=-90 deg and center=[0, 6.59, 2.0],
    # its corrected footprint center lands at BEV (X=3.0 m, Y=14.0 m)
    hitch_wx, hitch_wy = _bev_to_world_xy(3.0, 14.0, ext_c2w)
    # For yaw=-90 deg, R(-90) @ [0, 6.59] = [6.59, 0] in world -> subtract from hitch
    trailer_loc = [hitch_wx - 6.59, hitch_wy, 0.0]

    car_wx, car_wy = _bev_to_world_xy(-2.0, 20.0, ext_c2w)
    boundary_wx, boundary_wy = _bev_to_world_xy(0.0, BEV_Y_MAX_M, ext_c2w)
    far_wx, far_wy = _bev_to_world_xy(0.0, BEV_Y_MAX_M + 0.1, ext_c2w)
    wide_wx, wide_wy = _bev_to_world_xy(BEV_X_ABS_MAX_M + 0.1, 20.0, ext_c2w)
    behind_wx, behind_wy = _bev_to_world_xy(0.0, -2.0, ext_c2w)
    out_fov_wx, out_fov_wy = _bev_to_world_xy(-24.0, 5.0, ext_c2w)  # outside 120 deg FOV

    objs_template: dict[str, dict[str, Any]] = {
        "4099": {
            "type": "ego_trailer",
            "location": trailer_loc,
            "center": [0.0, 6.59, 2.0],
            "extent": [7.1, 1.35, 2.0],
            "angle": [0.0, -90.0, 0.0],
            "speed": [0.0, -4.0, 0.0],
        },
        "4152": {
            "type": "Bus",
            "location": [car_wx, car_wy, 0.0],
            "center": [0.0, 0.0, 2.1],
            "extent": [5.0, 1.9, 2.1],
            "angle": [0.0, 0.0, 0.0],
            "speed": [-5.0, 0.0, 0.0],
        },
        "4999": {
            "type": "car",
            "location": [boundary_wx, boundary_wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
        "5000": {
            "type": "car",
            "location": [far_wx, far_wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
        "5001": {
            "type": "car",
            "location": [wide_wx, wide_wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
        "5002": {
            "type": "car",
            "location": [behind_wx, behind_wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
        "5003": {
            "type": "car",
            "location": [out_fov_wx, out_fov_wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
        "5004": {
            "type": "traffic_cone",
            "location": [car_wx, car_wy, 0.0],
            "center": [0.0, 0.0, 0.3],
            "extent": [0.2, 0.2, 0.3],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        },
    }

    # Intentionally skip frame 1 (frames 0, 2, 5) to verify 10 Hz timestamp = frame_id * 0.1
    for fid in (0, 2, 5):
        _write_synthetic_roadside_frame(roadside_dir, fid, objs_template, cam_dict=cam_dict)

    # Also add val/ and test/ short scenarios
    _write_synthetic_roadside_frame(
        raw_root / "val" / "Synth_2" / "roadside",
        0,
        {"4152": objs_template["4152"]},
        cam_dict=cam_dict,
    )
    _write_synthetic_roadside_frame(
        raw_root / "test" / "Synth_3" / "roadside",
        0,
        {"4152": objs_template["4152"]},
        cam_dict=cam_dict,
    )

    # Chronological mode must reject short Synth_1 (< 150 frames) unless fallback enabled
    with pytest.raises(InsufficientSequenceLengthError):
        parse_truckv2x_dataset(raw_root, split_mode="chronological")

    res = parse_truckv2x_dataset(raw_root, split_mode="scenario")
    df = res.table.to_pandas()

    synth1 = df[df["sequence_id"] == "Synth_1"]
    assert sorted(synth1["frame_id"].unique().tolist()) == [0, 2, 5]
    ts_by_fid = synth1.groupby("frame_id")["timestamp_s"].first().to_dict()
    assert ts_by_fid[0] == pytest.approx(0.0)
    assert ts_by_fid[2] == pytest.approx(0.2)
    assert ts_by_fid[5] == pytest.approx(0.5)

    f0 = synth1[synth1["frame_id"] == 0].set_index("gt_track_id")
    assert set(f0.index) == {"4099", "4152", "4999"}
    assert f0.loc["4099", "class_name"] == "truck"
    assert float(f0.loc["4099", "gt_x_m"]) == pytest.approx(3.0, abs=1e-4)
    assert float(f0.loc["4099", "gt_y_m"]) == pytest.approx(14.0, abs=1e-4)
    assert f0.loc["4152", "class_name"] == "bus"
    assert float(f0.loc["4152", "gt_vx_ms"]) == pytest.approx(0.0, abs=1e-4)
    # fwd=(-1, 0), speed=(-5, 0) -> gt_vy_ms = +5.0 m/s
    assert float(f0.loc["4152", "gt_vy_ms"]) == pytest.approx(5.0, abs=1e-4)
    assert set(df.groupby("sequence_id")["split"].first().to_dict().items()) == {
        ("Synth_1", "dev"),
        ("Synth_2", "cal"),
        ("Synth_3", "test"),
    }


def test_cli_parse_dataset_end_to_end_real_town10_9_if_available(tmp_path: Path) -> None:
    town10_9_dir = PROJECT_ROOT / "data/raw/truckv2x/Town10_9/roadside"
    if not town10_9_dir.is_dir():
        pytest.skip("Real Town10_9 roadside sample not present in workspace.")

    out_parquet = tmp_path / "gt_bev.parquet"
    rc = cli_parse.main(
        [
            "--raw-root",
            str(PROJECT_ROOT / "data/raw/truckv2x"),
            "--scenarios",
            "Town10_9",
            "--split-mode",
            "chronological",
            "--output",
            str(out_parquet),
            "--no-check-disk",
        ]
    )
    assert rc == 0
    assert out_parquet.is_file()

    table = read_gt_bev_parquet(out_parquet)
    df = table.to_pandas()
    assert set(df["sequence_id"].unique()) == {"Town10_9"}
    assert set(df["split"].unique()) == {"dev", "cal", "test"}
    assert "buffer" not in set(df["split"].unique())
    assert bool((df["gt_y_m"] >= 0.0).all() and (df["gt_y_m"] <= BEV_Y_MAX_M).all())
    assert bool((df["gt_x_m"].abs() <= BEV_X_ABS_MAX_M).all())
    # Verify actual 10 Hz timestamps match frame_id * 0.1
    np.testing.assert_allclose(
        df["timestamp_s"].to_numpy(), df["frame_id"].to_numpy() * 0.1, atol=1e-6
    )


# ---------------------------------------------------------------------------
# 4. Homography Calibration CLI (YAML Mode + Interactive Matplotlib Mode)
# ---------------------------------------------------------------------------


def test_cli_calibrate_homography_yaml_modes_and_rejection(tmp_path: Path) -> None:
    out_h = tmp_path / "homography_H.npy"
    rc = cli_calib.main(
        [
            "--config",
            str(PROJECT_ROOT / "configs/camera_truckv2x.yaml"),
            "--output",
            str(out_h),
            "--no-check-disk",
        ]
    )
    assert rc == 0
    assert out_h.is_file()
    h_mat = load_homography(out_h)
    assert math.isclose(abs(float(h_mat[2, 2])), 1.0, abs_tol=1e-9)
    assert project_point_to_bev(400.0, 250.0, h_mat).w_homog > 0.0

    # Create a REJECT config (collinear pixel coordinates -> planar calibration fails)
    raw_cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs/camera_truckv2x.yaml").read_text(encoding="utf-8")
    )
    bad_cfg = copy.deepcopy(raw_cfg)
    for idx in range(len(bad_cfg["ground_control_points"])):
        bad_cfg["ground_control_points"][idx]["px"] = [200.0 + idx * 60.0, 250.0]
    bad_cfg_path = tmp_path / "bad_cam.yaml"
    bad_cfg_path.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")

    reject_out = tmp_path / "reject_H.npy"
    with pytest.raises(HomographyCalibrationError):
        cli_calib.main(
            [
                "--config",
                str(bad_cfg_path),
                "--output",
                str(reject_out),
                "--allow-suboptimal",
                "--no-check-disk",
            ]
        )
    assert not reject_out.exists()

    # Verify CLI --allow-suboptimal gating on a real WARN-tier HomographyCalibrationResult
    cam_cfg = load_camera_config()
    pts_px = np.asarray([g.px for g in cam_cfg.ground_control_points], dtype=np.float64)
    pts_bev = np.asarray([g.bev_m for g in cam_cfg.ground_control_points], dtype=np.float64)
    signs = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    warn_bev = pts_bev.copy()
    warn_bev[:, 1] += 0.26 * signs
    with pytest.warns(UserWarning, match="cv2.undistort"):
        warn_res = calibrate_homography(
            pts_px, warn_bev, method=0, ransac_reproj_thresh_m=0.50, allow_suboptimal=True
        )
    assert warn_res.tier == "WARN"

    warn_out = tmp_path / "warn_H.npy"
    with (
        patch.object(cli_calib, "calibrate_homography_from_config", return_value=warn_res),
        pytest.raises(HomographyCalibrationError, match="allow_suboptimal=True"),
    ):
        cli_calib.main(["--output", str(warn_out), "--no-check-disk"])
    assert not warn_out.exists()

    with patch.object(cli_calib, "calibrate_homography_from_config", return_value=warn_res):
        rc_warn = cli_calib.main(
            ["--output", str(warn_out), "--allow-suboptimal", "--no-check-disk"]
        )
    assert rc_warn == 0
    assert warn_out.is_file()


def test_cli_parse_dataset_extract_zip_and_delete_integration(tmp_path: Path) -> None:
    cam_dict, ext_c2w = _make_truckv2x_camera_dicts(
        cam_pos=(114.0, 21.0, 4.0), yaw_deg=180.0, pitch_deg=-30.0
    )
    wx, wy = _bev_to_world_xy(0.0, 18.0, ext_c2w)
    obj_dict = {
        "101": {
            "type": "car",
            "location": [wx, wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        }
    }
    zip_path = tmp_path / "bundle.zip"
    _, img_buf = cv2.imencode(".jpg", np.zeros((600, 800, 3), dtype=np.uint8))
    jpg_bytes = img_buf.tobytes()

    with zipfile.ZipFile(zip_path, mode="w") as zf:
        for fid in range(150):
            stem = f"{fid:06d}"
            yaml_text = yaml.safe_dump({"camera0": cam_dict, "object": obj_dict}, sort_keys=False)
            zf.writestr(f"Town10_7/roadside/{stem}.yaml", yaml_text)
            zf.writestr(f"Town10_7/roadside/{stem}_camera0.jpg", jpg_bytes)
        zf.writestr("Town10_7/roadside/000000.pcd", b"forbidden-pcd")
        zf.writestr("Town10_7/cav/000000.yaml", "forbidden-cav\n")

    raw_dir = tmp_path / "raw_extracted"
    out_parquet = tmp_path / "gt_bev.parquet"
    rc = cli_parse.main(
        [
            "--raw-root",
            str(raw_dir),
            "--extract-zip",
            str(zip_path),
            "--delete-zip-after",
            "--split-mode",
            "chronological",
            "--output",
            str(out_parquet),
            "--no-check-disk",
        ]
    )
    assert rc == 0
    assert not zip_path.exists()
    assert find_forbidden_truckv2x_files(raw_dir) == []
    tbl = read_gt_bev_parquet(out_parquet)
    assert tbl.num_rows == 90  # 150 - 60 dropped buffer frames
    assert set(tbl["split"].to_pylist()) == {"dev", "cal", "test"}


def test_interactive_homography_calibrator_headless_clicks_undo_and_preview() -> None:
    cam_cfg = load_camera_config()
    blank_rgb = np.zeros((cam_cfg.image_height, cam_cfg.image_width, 3), dtype=np.uint8)
    fig = Figure(figsize=(8, 6))
    session = cli_calib.InteractiveHomographyCalibrator(
        blank_rgb,
        bev_targets=[gcp.bev_m for gcp in cam_cfg.ground_control_points],
        roi_polygon_px=cam_cfg.roi_polygon_px,
        ransac_thresh_m=cam_cfg.ransac_thresh_m,
        max_reproj_err_m=cam_cfg.max_reproj_err_m,
        figure=fig,
    )

    # Add first 5 points -> still below 6-point minimum
    for idx in range(5):
        u_px, v_px = cam_cfg.ground_control_points[idx].px
        assert session.add_point(u_px, v_px) is None
    assert "5/6" in session.ax.get_title()

    # Add remaining 3 points -> live preview activates and shows e_reproj + PASS
    for idx in range(5, 8):
        u_px, v_px = cam_cfg.ground_control_points[idx].px
        session.add_point(u_px, v_px)

    assert len(session.pts_px) == 8
    assert session.preview_result is not None
    assert session.preview_result.tier == "PASS"
    assert "e_reproj =" in session.ax.get_title()
    assert "[PASS]" in session.ax.get_title()
    # Verify numbered P1..P8 text labels exist on the plot
    labels = [txt.get_text() for txt in session.ax.texts]
    assert labels == [f"P{i}" for i in range(1, 9)]

    # Undo P8 and verify label removal & 7-point preview update
    session.undo_last_point()
    assert len(session.pts_px) == 7
    assert [txt.get_text() for txt in session.ax.texts] == [f"P{i}" for i in range(1, 8)]

    # Re-add P8 and finalize strictly
    u8, v8 = cam_cfg.ground_control_points[7].px
    session.add_point(u8, v8)
    final_res = session.finalize()
    assert final_res.tier == "PASS"
    assert final_res.mean_reproj_error_m < 0.05

    # Reject out-of-image clicks
    with pytest.raises(SchemaValidationError, match="outside image"):
        session.add_point(805.0, 300.0)


def test_per_scenario_flat_roadside_archive_and_multi_url_cli(tmp_path: Path) -> None:
    """Supports HF per-scenario zips ('roadside/...') and multiple --extract-url args."""
    assert parse_truckv2x_member_path("roadside/000000.yaml") is None
    spec = parse_truckv2x_member_path(
        "roadside/000000_camera0.jpg",
        default_scenario_id="Town10_4",
    )
    assert spec is not None
    assert spec.scenario_id == "Town10_4"
    assert spec.rel_output_path == Path("Town10_4/roadside/000000_camera0.jpg")

    cam_dict, ext_c2w = _make_truckv2x_camera_dicts(
        cam_pos=(114.0, 21.0, 4.0), yaw_deg=180.0, pitch_deg=-30.0
    )
    wx, wy = _bev_to_world_xy(0.0, 18.0, ext_c2w)
    obj_dict = {
        "101": {
            "type": "car",
            "location": [wx, wy, 0.0],
            "center": [0.0, 0.0, 0.8],
            "extent": [2.2, 1.0, 0.8],
            "angle": [0.0, 0.0, 0.0],
            "speed": [0.0, 0.0, 0.0],
        }
    }
    _, img_buf = cv2.imencode(".jpg", np.zeros((600, 800, 3), dtype=np.uint8))
    jpg_bytes = img_buf.tobytes()

    def _build_flat_zip_bytes() -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w") as zf:
            for fid in range(150):
                stem = f"{fid:06d}"
                yaml_text = yaml.safe_dump(
                    {"camera0": cam_dict, "object": obj_dict}, sort_keys=False
                )
                zf.writestr(f"roadside/{stem}.yaml", yaml_text)
                zf.writestr(f"roadside/{stem}_camera0.jpg", jpg_bytes)
            zf.writestr("roadside/000000.pcd", b"forbidden-pcd")
            zf.writestr("tractor/000000.yaml", b"forbidden-tractor")
        return buf.getvalue()

    zip_a = _build_flat_zip_bytes()
    zip_b = _build_flat_zip_bytes()
    archives = {
        "https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_4.zip": zip_a,
        "https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_10.zip": zip_b,
    }

    def _fake_urlopen(req: Any, timeout: float = 30.0) -> _MockHttpResponse:
        del timeout
        data = archives[req.full_url]
        total = len(data)
        if req.get_method() == "HEAD":
            return _MockHttpResponse(
                200,
                {"Content-Length": str(total), "Accept-Ranges": "bytes"},
                b"",
            )
        range_hdr = req.get_header("Range")
        start_s, end_s = range_hdr.removeprefix("bytes=").split("-", 1)
        start = int(start_s)
        end = min(int(end_s), total - 1) if end_s else total - 1
        chunk = data[start : end + 1]
        return _MockHttpResponse(
            206,
            {"Content-Range": f"bytes {start}-{end}/{total}", "Content-Length": str(len(chunk))},
            chunk,
        )

    raw_dir = tmp_path / "raw_multi"
    out_parquet = tmp_path / "gt_multi.parquet"
    with patch("src.data_io.truckv2x_extractor.urllib.request.urlopen", side_effect=_fake_urlopen):
        rc = cli_parse.main(
            [
                "--raw-root",
                str(raw_dir),
                "--extract-url",
                "https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_4.zip",
                "https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_10.zip",
                "--output",
                str(out_parquet),
                "--no-check-disk",
            ]
        )
    assert rc == 0
    assert (raw_dir / "Town10_4/roadside/000000_camera0.jpg").is_file()
    assert (raw_dir / "Town10_10/roadside/000000_camera0.jpg").is_file()
    assert find_forbidden_truckv2x_files(raw_dir) == []
    tbl = read_gt_bev_parquet(out_parquet)
    assert sorted(set(tbl["sequence_id"].to_pylist())) == ["Town10_10", "Town10_4"]
    assert tbl.num_rows == 180  # 2 * (150 - 60)
