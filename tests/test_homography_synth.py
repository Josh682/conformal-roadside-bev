"""Synthetic unit and integration tests for M2.1 BEV geometry and Hungarian matching."""

from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import load_camera_config
from src.contracts import BEVObjectState, Detection2D
from src.exceptions import HomographyCalibrationError, SchemaValidationError
from src.geometry.homography import (
    HomographyCalibrationResult,
    calibrate_homography,
    calibrate_homography_from_config,
    check_non_collinearity,
    classify_homography_quality,
    compute_bbox_iou_2d,
    compute_truncation_flags,
    is_point_in_roi,
    load_homography,
    project_detections_to_bev,
    project_point_to_bev,
    project_points_to_bev,
    save_homography,
)
from src.geometry.matching import (
    INCOMPATIBLE_CLASS_COST,
    GroundTruthBEVObject,
    are_class_groups_compatible,
    build_bev_cost_matrix,
    match_frame_predictions_to_gt,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_pinhole_ground_correspondences() -> tuple[
    np.ndarray, np.ndarray, np.ndarray
]:
    """Generate exact pinhole camera -> ground plane (Z=0) correspondences.

    World road coordinates: X lateral (m), Y forward depth (m), Z up (m).
    Camera placed at (0, 0, 6.5) tilted downward by 16 degrees toward +Y.
    """
    fx = fy = 1200.0
    cx, cy = 960.0, 600.0
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    pitch = math.radians(16.0)
    # Camera frame: x_c = right, y_c = down, z_c = optical axis
    # World frame: X = right, Y = forward, Z = up
    # At pitch=0 (horizontal looking +Y): r1=[1,0,0], r2=[0,0,-1], r3=[0,1,0]
    r_horiz = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # Tilt camera downward around x_c by +pitch
    r_tilt = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    r_wc = r_tilt @ r_horiz
    cam_pos_w = np.array([[0.0], [0.0], [6.5]], dtype=np.float64)
    t_wc = -r_wc @ cam_pos_w

    # Ground plane Z = 0 -> world-to-pixel homography P_g2p = K [r1, r2, t]
    h_bev_to_px = k_mat @ np.hstack((r_wc[:, :2], t_wc))
    h_px_to_bev_true = np.linalg.inv(h_bev_to_px)
    h_px_to_bev_true /= abs(float(h_px_to_bev_true[2, 2]))

    pts_bev = np.array(
        [
            [-6.0, 10.0],
            [6.0, 10.0],
            [-8.0, 16.0],
            [8.0, 16.0],
            [-10.0, 26.0],
            [10.0, 26.0],
            [-12.0, 38.0],
            [12.0, 38.0],
        ],
        dtype=np.float64,
    )
    homog_bev = np.hstack((pts_bev, np.ones((pts_bev.shape[0], 1), dtype=np.float64)))
    proj_px = homog_bev @ h_bev_to_px.T
    pts_px = proj_px[:, :2] / proj_px[:, 2:3]
    px_homog = np.hstack((pts_px, np.ones((pts_px.shape[0], 1), dtype=np.float64)))
    w_check = (px_homog @ h_px_to_bev_true.T)[:, 2]
    if float(np.median(w_check)) < 0.0:
        h_px_to_bev_true = -h_px_to_bev_true
    return pts_px, pts_bev, h_px_to_bev_true


def _make_det(
    *,
    sequence_id: str = "seq_01",
    frame_id: int = 0,
    timestamp_s: float = 0.0,
    track_id: int = 1,
    cls_id: int = 2,
    class_name: str = "car",
    conf: float = 0.9,
    x1: float = 900.0,
    y1: float = 650.0,
    x2: float = 1020.0,
    y2: float = 800.0,
    is_truncated: bool = False,
) -> Detection2D:
    return Detection2D(
        sequence_id=sequence_id,
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        track_id=track_id,
        cls_id=cls_id,
        class_name=class_name,
        conf=conf,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        is_truncated=is_truncated,
    )


# ---------------------------------------------------------------------------
# F1: Homography Calibration, Non-Collinearity, & 3-Tier Quality Gate
# ---------------------------------------------------------------------------


def test_known_synthetic_planar_projection_and_uv_axis_order() -> None:
    pts_px, pts_bev, h_true = _make_synthetic_pinhole_ground_correspondences()
    result = calibrate_homography(pts_px, pts_bev)

    assert result.tier == "PASS"
    assert result.warning_message is None
    assert result.num_points == 8
    assert result.num_inliers == 8
    assert result.mean_reproj_error_m < 1e-6
    assert math.isclose(
        abs(float(result.homography_matrix[2, 2])), 1.0, rel_tol=0.0, abs_tol=1e-12
    )
    np.testing.assert_allclose(result.homography_matrix, h_true, rtol=1e-6, atol=1e-6)

    # Verify (u, v) vs [v, u] swap detection using an asymmetric point
    test_gt_xy = np.array([3.5, 22.0], dtype=np.float64)
    h_inv = np.linalg.inv(result.homography_matrix)
    px_hom = h_inv @ np.array([test_gt_xy[0], test_gt_xy[1], 1.0], dtype=np.float64)
    u_true = float(px_hom[0] / px_hom[2])
    v_true = float(px_hom[1] / px_hom[2])
    assert abs(u_true - v_true) > 50.0

    proj_correct = project_point_to_bev(u_true, v_true, result.homography_matrix)
    assert not proj_correct.is_out_of_range
    assert math.hypot(proj_correct.x_m - test_gt_xy[0], proj_correct.y_m - test_gt_xy[1]) < 1e-6

    # Swapping (u, v) -> (v, u) must produce a clearly wrong BEV location (> 1.0 m error)
    proj_swapped = project_point_to_bev(v_true, u_true, result.homography_matrix)
    if not proj_swapped.is_out_of_range:
        swap_err = math.hypot(proj_swapped.x_m - test_gt_xy[0], proj_swapped.y_m - test_gt_xy[1])
        assert swap_err > 1.0


def test_canonical_truckv2x_camera_config_calibration_passes() -> None:
    cam_cfg = load_camera_config()
    result = calibrate_homography_from_config(cam_cfg)

    assert cam_cfg.image_width == 800
    assert cam_cfg.image_height == 600
    assert result.tier == "PASS"
    assert result.num_inliers == len(cam_cfg.ground_control_points)
    assert result.mean_reproj_error_m < 0.05
    assert result.condition_number <= 1e8


def test_ransac_rejects_single_gross_outlier() -> None:
    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()
    corrupted_bev = pts_bev.copy()
    corrupted_bev[0] += np.array([4.5, 6.0], dtype=np.float64)

    result = calibrate_homography(pts_px, corrupted_bev)
    assert result.tier == "PASS"
    assert result.num_inliers == 7
    assert not bool(result.inlier_mask[0])
    assert result.mean_reproj_error_m < 1e-5
    assert result.per_point_reproj_errors_m[0] > 3.0


def test_non_collinearity_and_minimum_point_guards() -> None:
    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()

    # Fewer than 6 correspondences rejected
    with pytest.raises(HomographyCalibrationError, match="At least 6"):
        calibrate_homography(pts_px[:5], pts_bev[:5])

    # Collinear BEV points (all along X = 0.0 -> sigma_2 == 0.0 < 0.5 m)
    collinear_bev = np.column_stack((np.zeros(8), np.linspace(8.0, 40.0, 8)))
    with pytest.raises(HomographyCalibrationError, match="nearly collinear"):
        check_non_collinearity(collinear_bev)
    with pytest.raises(HomographyCalibrationError, match="nearly collinear"):
        calibrate_homography(pts_px, collinear_bev)

    # Nearly collinear (sigma_2 = 0.25 m < 0.5 m)
    near_collinear_bev = np.column_stack((np.linspace(-0.25, 0.25, 8), np.linspace(8.0, 40.0, 8)))
    with pytest.raises(HomographyCalibrationError, match="nearly collinear"):
        check_non_collinearity(near_collinear_bev)


def test_three_tier_quality_gate_and_disk_write_blocking(tmp_path: Path) -> None:
    # Exact boundary behavior of classify_homography_quality
    assert classify_homography_quality(0.149999, 4, 1e8) == "PASS"
    assert classify_homography_quality(0.15, 4, 1e8) == "WARN"
    assert classify_homography_quality(0.25, 4, 1e8) == "WARN"
    assert classify_homography_quality(0.250001, 4, 1e8) == "REJECT"
    assert classify_homography_quality(0.05, 3, 1e4) == "REJECT"
    assert classify_homography_quality(0.05, 8, 1e8 + 1.0) == "REJECT"

    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()
    signs = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0], dtype=np.float64)

    # Suboptimal distortion (e_reproj ~ 0.21 m in [0.15, 0.25]) using DLT (method=0)
    warn_bev = pts_bev.copy()
    warn_bev[:, 1] += 0.26 * signs

    with pytest.raises(HomographyCalibrationError, match="allow_suboptimal=True"):
        calibrate_homography(
            pts_px, warn_bev, method=0, ransac_reproj_thresh_m=0.50, allow_suboptimal=False
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_res = calibrate_homography(
            pts_px, warn_bev, method=0, ransac_reproj_thresh_m=0.50, allow_suboptimal=True
        )
    assert warn_res.tier == "WARN"
    assert 0.15 <= warn_res.mean_reproj_error_m <= 0.25
    assert warn_res.warning_message is not None
    assert "cv2.undistort" in warn_res.warning_message
    assert any("cv2.undistort" in str(item.message) for item in caught)

    out_warn = tmp_path / "warn_H.npy"
    with pytest.raises(HomographyCalibrationError, match="allow_suboptimal=True"):
        save_homography(warn_res, out_warn, allow_suboptimal=False)
    assert not out_warn.exists()

    save_homography(warn_res, out_warn, allow_suboptimal=True)
    assert out_warn.is_file()
    loaded_warn = load_homography(out_warn)
    np.testing.assert_allclose(loaded_warn, warn_res.homography_matrix)

    # Hard rejection (e_reproj > 0.25 m) must ALWAYS fail and never write to disk
    reject_bev = pts_bev.copy()
    reject_bev[:, 1] += 0.50 * signs
    with pytest.raises(HomographyCalibrationError, match="REJECT"):
        calibrate_homography(pts_px, reject_bev, method=0, allow_suboptimal=True)

    # Synthetic REJECT result cannot be written even with allow_suboptimal=True
    fake_reject = HomographyCalibrationResult(
        homography_matrix=np.eye(3, dtype=np.float64),
        inlier_mask=np.ones(8, dtype=bool),
        num_points=8,
        num_inliers=8,
        mean_reproj_error_m=0.30,
        all_points_mean_reproj_error_m=0.30,
        per_point_reproj_errors_m=np.full(8, 0.30, dtype=np.float64),
        condition_number=1.0,
        min_singular_value_m=1.0,
        tier="REJECT",
    )
    out_reject = tmp_path / "reject_H.npy"
    with pytest.raises(HomographyCalibrationError, match="REJECT"):
        save_homography(fake_reject, out_reject, allow_suboptimal=True)
    assert not out_reject.exists()


def test_load_homography_rejects_missing_and_ill_conditioned(tmp_path: Path) -> None:
    with pytest.raises(HomographyCalibrationError, match="not found"):
        load_homography(tmp_path / "missing.npy")

    bad_shape = tmp_path / "bad_shape.npy"
    np.save(bad_shape, np.eye(2, dtype=np.float64), allow_pickle=False)
    with pytest.raises(HomographyCalibrationError, match=r"\(3, 3\)"):
        load_homography(bad_shape)

    ill_cond = tmp_path / "ill_cond.npy"
    np.save(ill_cond, np.diag([1.0, 1e-10, 1.0]), allow_pickle=False)
    with pytest.raises(HomographyCalibrationError, match="condition number"):
        load_homography(ill_cond)


# ---------------------------------------------------------------------------
# F2.1: Bottom-Center Projection, Horizon Guard, Bounds, & Truncation Flags
# ---------------------------------------------------------------------------


def test_bottom_center_vs_box_center_invariant() -> None:
    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()
    h_mat = calibrate_homography(pts_px, pts_bev).homography_matrix
    h_inv = np.linalg.inv(h_mat)

    # Place vehicle ground contact at (X=1.5 m, Y=18.0 m)
    p_hom = h_inv @ np.array([1.5, 18.0, 1.0], dtype=np.float64)
    u_bc = float(p_hom[0] / p_hom[2])
    v_bc = float(p_hom[1] / p_hom[2])

    # Tall bounding box whose top is 180 px above the road contact line
    det = _make_det(x1=u_bc - 45.0, y1=v_bc - 180.0, x2=u_bc + 45.0, y2=v_bc)
    projected = project_detections_to_bev([det], h_mat, image_height=1200)
    assert len(projected) == 1
    item = projected[0]

    assert math.isclose(item.u_px, u_bc, abs_tol=1e-9)
    assert math.isclose(item.v_px, v_bc, abs_tol=1e-9)
    assert math.hypot(item.x_m - 1.5, item.y_m - 18.0) < 1e-6

    # Box center would falsely project much farther away in Y due to parallax
    v_box_center = (det.y1 + det.y2) / 2.0
    center_proj = project_point_to_bev(u_bc, v_box_center, h_mat)
    assert center_proj.is_out_of_range or (center_proj.y_m - item.y_m) > 5.0


def test_horizon_and_bev_bounds_gating_without_div_zero_warnings() -> None:
    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()
    h_mat = calibrate_homography(pts_px, pts_bev).homography_matrix

    # Horizon line: h[2,0]*u + h[2,1]*v + h[2,2] == 0
    u_test = 960.0
    v_horizon = -(h_mat[2, 0] * u_test + h_mat[2, 2]) / h_mat[2, 1]
    # Point safely inside w <= 1e-6 (w = 5e-7) and above-horizon w < 0
    v_at_eps = (5e-7 - h_mat[2, 0] * u_test - h_mat[2, 2]) / h_mat[2, 1]
    v_above_horizon = v_horizon - 30.0
    v_below_horizon = v_horizon + 30.0

    # Ensure no RuntimeWarning (divide by zero / invalid value) is emitted
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        pt_zero = project_point_to_bev(u_test, v_horizon, h_mat)
        assert pt_zero.is_out_of_range
        assert math.isnan(pt_zero.x_m) and math.isnan(pt_zero.y_m)

        pt_eps = project_point_to_bev(u_test, v_at_eps, h_mat)
        assert pt_eps.is_out_of_range
        assert math.isnan(pt_eps.x_m) and math.isnan(pt_eps.y_m)

        pt_above = project_point_to_bev(u_test, v_above_horizon, h_mat)
        assert pt_above.is_out_of_range
        assert math.isnan(pt_above.x_m) and math.isnan(pt_above.y_m)

        # Just below horizon -> w > 0, but Y >> 45 m -> is_out_of_range=True with finite coords
        pt_far = project_point_to_bev(u_test, v_below_horizon, h_mat)
        assert pt_far.is_out_of_range
        assert math.isfinite(pt_far.y_m) and pt_far.y_m > 45.0

        # Vectorized batch check
        pts_uv = np.array(
            [
                [u_test, v_horizon],
                [u_test, v_above_horizon],
                [u_test, v_below_horizon],
                pts_px[0],
            ],
            dtype=np.float64,
        )
        xy_m, oor = project_points_to_bev(pts_uv, h_mat)
        assert oor.tolist() == [True, True, True, False]
        assert np.all(np.isnan(xy_m[:2]))
        np.testing.assert_allclose(xy_m[3], pts_bev[0], atol=1e-6)

    # Exact metric boundary checks using identity homography: [u, v, 1] -> [X, Y, 1]
    h_ident = np.eye(3, dtype=np.float64)
    assert not project_point_to_bev(0.0, 0.0, h_ident).is_out_of_range
    assert not project_point_to_bev(25.0, 45.0, h_ident).is_out_of_range
    assert not project_point_to_bev(-25.0, 45.0, h_ident).is_out_of_range
    assert project_point_to_bev(0.0, -0.01, h_ident).is_out_of_range
    assert project_point_to_bev(0.0, 45.01, h_ident).is_out_of_range
    assert project_point_to_bev(25.01, 20.0, h_ident).is_out_of_range
    assert project_point_to_bev(-25.01, 20.0, h_ident).is_out_of_range


def test_truncation_heavy_occlusion_and_roi_flags() -> None:
    # Bottom margin boundary: image_height=1200, threshold at y2 >= 1195.0
    det_clean = _make_det(track_id=1, x1=100.0, y1=500.0, x2=200.0, y2=1194.99)
    det_bottom = _make_det(track_id=2, x1=400.0, y1=500.0, x2=500.0, y2=1195.0)
    assert compute_truncation_flags([det_clean, det_bottom], image_height=1200) == (False, True)

    # Heavy occlusion boundary: IoU > 0.65 vs IoU <= 0.65
    # Two 100x100 boxes shifted by 20 px -> overlap 80x100=8000, union=12000 -> IoU=0.6667
    box_a = _make_det(track_id=10, x1=100.0, y1=400.0, x2=200.0, y2=500.0)
    box_b = _make_det(track_id=11, x1=120.0, y1=400.0, x2=220.0, y2=500.0)
    assert compute_bbox_iou_2d((100.0, 400.0, 200.0, 500.0), (120.0, 400.0, 220.0, 500.0)) > 0.65
    assert compute_truncation_flags([box_a, box_b], image_height=1200) == (True, True)

    # Shifted by 25 px -> overlap 75x100=7500, union=12500 -> IoU=0.60 <= 0.65
    box_c = _make_det(track_id=12, x1=125.0, y1=400.0, x2=225.0, y2=500.0)
    assert compute_truncation_flags([box_a, box_c], image_height=1200) == (False, False)

    # Mixed (sequence_id, frame_id) rejected
    det_other_frame = _make_det(frame_id=1)
    with pytest.raises(SchemaValidationError, match=r"Composite|same"):
        compute_truncation_flags([det_clean, det_other_frame], image_height=1200)

    # ROI test for TruckV2X 800x600 (flat road above bottom RSU mounting dome)
    cam_cfg = load_camera_config()
    assert is_point_in_roi(400.0, 250.0, cam_cfg.roi_polygon_px)
    assert not is_point_in_roi(50.0, 50.0, cam_cfg.roi_polygon_px)
    assert not is_point_in_roi(400.0, 520.0, cam_cfg.roi_polygon_px)


def test_homography_module_forbids_full_frame_warping_and_imshow() -> None:
    source_path = PROJECT_ROOT / "src/geometry/homography.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    called_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            called_attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            called_attrs.add(node.id)
    assert "warpPerspective" not in called_attrs
    assert "imshow" not in called_attrs


# ---------------------------------------------------------------------------
# F2.2: Class-Group-Aware Hungarian Matching
# ---------------------------------------------------------------------------


def _make_bev_state(
    *,
    sequence_id: str = "seq_01",
    frame_id: int = 1,
    track_id: int = 1,
    class_name: str = "car",
    x_m: float = 0.0,
    y_m: float = 15.0,
    is_out_of_range: bool = False,
) -> BEVObjectState:
    return BEVObjectState(
        sequence_id=sequence_id,
        frame_id=frame_id,
        timestamp_s=0.1,
        track_id=track_id,
        class_name=class_name,
        u_px=960.0,
        v_px=700.0,
        x_m=x_m,
        y_m=y_m,
        vx_ms=0.0,
        vy_ms=0.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=is_out_of_range,
        missed_frames=0,
    )


def test_hungarian_matching_global_assignment_class_groups_and_3m_gate() -> None:
    assert are_class_groups_compatible("person", "bicycle")
    assert are_class_groups_compatible("person", "motorcycle")
    assert are_class_groups_compatible("car", "truck")
    assert are_class_groups_compatible("bus", "car")
    assert not are_class_groups_compatible("car", "person")
    assert not are_class_groups_compatible("truck", "motorcycle")

    preds = [
        # 0: car near GT 0 (car) -> 0.5 m
        _make_bev_state(track_id=10, class_name="car", x_m=0.0, y_m=10.5),
        # 1: person near GT 1 (bicycle, same VRU group!) -> 0.4 m
        _make_bev_state(track_id=11, class_name="person", x_m=4.0, y_m=15.4),
        # 2: car right on top of GT 2 (person, incompatible group!) -> 0.1 m
        _make_bev_state(track_id=12, class_name="car", x_m=-3.0, y_m=20.1),
        # 3: truck at exact 3.0 m boundary from GT 3 (bus, compatible) -> accepted
        _make_bev_state(track_id=13, class_name="truck", x_m=5.0, y_m=28.0),
        # 4: car at 3.0001 m from GT 4 (car) -> rejected FP
        _make_bev_state(track_id=14, class_name="car", x_m=-5.0, y_m=33.0001),
        # 5: out-of-range prediction with NaN coords -> excluded safely
        _make_bev_state(
            track_id=15,
            class_name="car",
            x_m=math.nan,
            y_m=math.nan,
            is_out_of_range=True,
        ),
    ]
    gts = [
        GroundTruthBEVObject(
            sequence_id="seq_01", frame_id=1, gt_track_id=100, class_name="truck", x_m=0.0, y_m=10.0
        ),
        GroundTruthBEVObject(
            sequence_id="seq_01",
            frame_id=1,
            gt_track_id=101,
            class_name="bicycle",
            x_m=4.0,
            y_m=15.0,
        ),
        GroundTruthBEVObject(
            sequence_id="seq_01",
            frame_id=1,
            gt_track_id=102,
            class_name="person",
            x_m=-3.0,
            y_m=20.0,
        ),
        GroundTruthBEVObject(
            sequence_id="seq_01", frame_id=1, gt_track_id=103, class_name="bus", x_m=5.0, y_m=25.0
        ),
        GroundTruthBEVObject(
            sequence_id="seq_01", frame_id=1, gt_track_id=104, class_name="car", x_m=-5.0, y_m=30.0
        ),
    ]

    # Verify cost matrix assigns 1e6 to cross-group pair (pred 2 car vs gt 2 person)
    c_mat = build_bev_cost_matrix(preds[:5], gts)
    assert c_mat[2, 2] == INCOMPATIBLE_CLASS_COST

    res = match_frame_predictions_to_gt(preds, gts, match_gate_m=3.0)
    assert res.sequence_id == "seq_01"
    assert res.frame_id == 1

    matched_pairs = {(m.pred_index, m.gt_index): m for m in res.matches}
    assert set(matched_pairs.keys()) == {(0, 0), (1, 1), (3, 3)}
    assert math.isclose(matched_pairs[(0, 0)].dy_m, 0.5, abs_tol=1e-9)
    assert math.isclose(matched_pairs[(3, 3)].distance_m, 3.0, abs_tol=1e-9)

    assert res.unmatched_pred_indices == (2, 4)
    assert res.unmatched_gt_indices == (2, 4)
    assert res.excluded_out_of_range_pred_indices == (5,)


def test_hungarian_matching_empty_cases_and_composite_key_guard() -> None:
    pred = _make_bev_state(sequence_id="seq_01", frame_id=2)
    gt_other_seq = GroundTruthBEVObject(
        sequence_id="seq_02", frame_id=2, gt_track_id=1, class_name="car", x_m=0.0, y_m=15.0
    )
    gt_other_frame = GroundTruthBEVObject(
        sequence_id="seq_01", frame_id=3, gt_track_id=1, class_name="car", x_m=0.0, y_m=15.0
    )

    with pytest.raises(SchemaValidationError, match="Composite key mismatch"):
        match_frame_predictions_to_gt([pred], [gt_other_seq])
    with pytest.raises(SchemaValidationError, match="Composite key mismatch"):
        match_frame_predictions_to_gt([pred], [gt_other_frame])

    empty_res = match_frame_predictions_to_gt([], [])
    assert empty_res.matches == ()
    assert empty_res.unmatched_pred_indices == ()
    assert empty_res.unmatched_gt_indices == ()

    only_pred = match_frame_predictions_to_gt([pred], [])
    assert only_pred.unmatched_pred_indices == (0,)
    assert only_pred.unmatched_gt_indices == ()

    # Ensure ProjectedDetection directly satisfies MatchableBEVPrediction
    pts_px, pts_bev, _ = _make_synthetic_pinhole_ground_correspondences()
    h_mat = calibrate_homography(pts_px, pts_bev).homography_matrix
    det = _make_det(
        sequence_id="seq_01",
        frame_id=2,
        x1=float(pts_px[0, 0]) - 20.0,
        y1=float(pts_px[0, 1]) - 60.0,
        x2=float(pts_px[0, 0]) + 20.0,
        y2=float(pts_px[0, 1]),
    )
    proj_dets = project_detections_to_bev([det], h_mat, image_height=1200)
    gt_match = GroundTruthBEVObject(
        sequence_id="seq_01",
        frame_id=2,
        gt_track_id=99,
        class_name="car",
        x_m=float(pts_bev[0, 0]),
        y_m=float(pts_bev[0, 1]),
    )
    proj_res = match_frame_predictions_to_gt(proj_dets, [gt_match])
    assert len(proj_res.matches) == 1
    assert proj_res.matches[0].distance_m < 1e-6


def test_cv2_ransac_method_enum_available() -> None:
    assert cv2.RANSAC > 0
