"""Unit and integration tests for Stage 1 (M1.1 & M1.2) foundation, contracts, and guards."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import random
import shutil
import tomllib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    CLASS_PHYSICAL_RADIUS_M,
    COCO_TRAFFIC_CLASSES,
    DEFAULT_SEED,
    MIN_CAL_SAMPLES,
    MIN_SIGMA_FLOOR_M,
    TRUCKV2X_TO_COCO_CLASS,
    BEVObjectState,
    ConflictPairResult,
    CPCalibrationParams,
    Detection2D,
    assert_calibration_split_allowed,
    normalize_truckv2x_class,
    validate_split_label,
)
from src.exceptions import (
    AURABEVError,
    DataLeakageError,
    HomographyCalibrationError,
    InsufficientCalibrationSamplesError,
    InsufficientDiskSpaceError,
    InsufficientSequenceLengthError,
    NonMonotonicTimestampError,
    SchemaValidationError,
    StaleCalibrationError,
)
from src.infra import (
    atomic_temp_path,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_npy,
    atomic_write_text,
    check_free_disk_space,
    compute_file_sha256,
    lock_random_seed,
    verify_artifact_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_SHA_A = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
VALID_SHA_B = "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4"


# ---------------------------------------------------------------------------
# M1.1 — Repository Scaffold, pyproject.toml, and Anti-Bloat .gitignore Tests
# ---------------------------------------------------------------------------


def test_m1_1_canonical_directory_scaffold_exists() -> None:
    expected_dirs = [
        "src",
        "src/data_io",
        "src/geometry",
        "src/perception",
        "src/kinematics",
        "src/uncertainty",
        "src/evaluation",
        "scripts",
        "tests",
        "configs",
        "artifacts",
        "outputs/tables",
        "outputs/figures",
    ]
    for rel_dir in expected_dirs:
        dir_path = PROJECT_ROOT / rel_dir
        assert dir_path.is_dir(), f"Missing canonical directory: {rel_dir}"


def test_m1_1_pyproject_dependencies_and_strict_tooling() -> None:
    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()

    with pyproject_path.open("rb") as handle:
        cfg = tomllib.load(handle)

    deps_raw = " ".join(cfg["project"]["dependencies"]).lower()
    for pkg in (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "opencv-python-headless",
        "ultralytics",
        "albumentations",
        "matplotlib",
        "pyyaml",
    ):
        assert pkg in deps_raw, f"Missing required runtime dependency '{pkg}'"

    dev_deps_raw = " ".join(cfg["dependency-groups"]["dev"]).lower()
    for tool_pkg in ("pytest", "ruff", "mypy"):
        assert tool_pkg in dev_deps_raw, f"Missing required verification tool '{tool_pkg}'"

    assert cfg["tool"]["mypy"]["strict"] is True


def test_m1_1_gitignore_enforces_anti_bloat_rules() -> None:
    gitignore_path = PROJECT_ROOT / ".gitignore"
    assert gitignore_path.is_file()
    lines = {
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    required_patterns = {
        "data/raw/",
        "data/processed/*.parquet",
        "*.pt",
        "*.onnx",
        "*.engine",
        "outputs/videos/",
        "*.mp4",
        "*.avi",
        ".DS_Store",
        "__pycache__/",
        ".venv/",
    }
    missing = required_patterns - lines
    assert not missing, f"Missing mandatory anti-bloat .gitignore patterns: {missing}"
    assert "artifacts/" not in lines
    assert "outputs/tables/" not in lines


# ---------------------------------------------------------------------------
# M1.2 — Exception Taxonomy Tests
# ---------------------------------------------------------------------------


def test_exception_hierarchy_inheritance() -> None:
    domain_errors = [
        HomographyCalibrationError,
        StaleCalibrationError,
        DataLeakageError,
        InsufficientCalibrationSamplesError,
        InsufficientSequenceLengthError,
        NonMonotonicTimestampError,
        InsufficientDiskSpaceError,
        SchemaValidationError,
    ]
    for err_cls in domain_errors:
        assert issubclass(err_cls, AURABEVError)
    assert issubclass(InsufficientSequenceLengthError, InsufficientCalibrationSamplesError)


# ---------------------------------------------------------------------------
# M1.2 — Detection2D, BEVObjectState, ConflictPairResult, & CPCalibrationParams
# ---------------------------------------------------------------------------


def test_detection2d_happy_path_immutability_and_bottom_center_invariant() -> None:
    det = Detection2D(
        sequence_id="r01_s01",
        frame_id=0,
        timestamp_s=1700000000.125,
        track_id=-1,  # boundary: untracked detection
        cls_id=2,
        class_name="car",
        conf=1.0,  # boundary: upper confidence bound
        x1=100.0,
        y1=200.0,
        x2=300.0,
        y2=450.0,
        is_truncated=False,
    )
    # System Invariant #1: bottom-center ((x1 + x2)/2, y2), NOT bbox center (200.0, 325.0)
    u_px, v_px = det.bottom_center_uv
    assert u_px == pytest.approx(200.0)
    assert v_px == pytest.approx(450.0)
    assert not hasattr(det, "__dict__")  # slots=True

    with pytest.raises(dataclasses.FrozenInstanceError):
        det.x1 = 120.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("overrides", "expected_match"),
    [
        ({"sequence_id": "   "}, "sequence_id"),
        ({"frame_id": -1}, "frame_id"),
        ({"frame_id": True}, "frame_id"),
        ({"timestamp_s": float("inf")}, "timestamp_s"),
        ({"track_id": -2}, "track_id"),
        ({"cls_id": 15, "class_name": "cat"}, "cls_id"),
        ({"cls_id": 2, "class_name": "person"}, "class_name"),
        ({"conf": 0.0}, "conf"),
        ({"conf": 1.01}, "conf"),
        ({"x1": 300.0, "x2": 300.0}, "bounding box"),
        ({"y1": 500.0, "y2": 450.0}, "bounding box"),
        ({"x1": -0.5}, "bounding box"),
    ],
)
def test_detection2d_rejects_invalid_inputs(
    overrides: dict[str, object], expected_match: str
) -> None:
    base_kwargs: dict[str, object] = {
        "sequence_id": "r01_s01",
        "frame_id": 12,
        "timestamp_s": 1.5,
        "track_id": 7,
        "cls_id": 2,
        "class_name": "car",
        "conf": 0.85,
        "x1": 10.0,
        "y1": 20.0,
        "x2": 50.0,
        "y2": 80.0,
        "is_truncated": False,
    }
    base_kwargs.update(overrides)
    with pytest.raises(SchemaValidationError, match=expected_match):
        Detection2D(**base_kwargs)  # type: ignore[arg-type]


def test_bev_object_state_boundaries_and_horizon_guard() -> None:
    # Exact horizon boundaries: Y=0.0, Y=45.0, X=+-25.0, deterministic r=0.0
    at_horizon = BEVObjectState(
        sequence_id="r01_s01",
        frame_id=5,
        timestamp_s=0.5,
        track_id=3,
        class_name="motorcycle",
        u_px=640.0,
        v_px=360.0,
        x_m=-BEV_X_ABS_MAX_M,
        y_m=BEV_Y_MAX_M,
        vx_ms=0.0,
        vy_ms=12.5,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=False,
        missed_frames=0,
    )
    assert at_horizon.y_m == BEV_Y_MAX_M

    # Above-horizon (w <= 1e-6 -> NaN BEV) is valid ONLY when is_out_of_range=True
    above_horizon = BEVObjectState(
        sequence_id="r01_s01",
        frame_id=5,
        timestamp_s=0.5,
        track_id=4,
        class_name="truck",
        u_px=640.0,
        v_px=120.0,
        x_m=float("nan"),
        y_m=float("nan"),
        vx_ms=0.0,
        vy_ms=0.0,
        r_x_m=0.0,
        r_y_m=0.0,
        is_truncated=False,
        is_out_of_range=True,
        missed_frames=1,
    )
    assert math.isnan(above_horizon.y_m)

    # Edge case: Y > 45.0 m without flagging is_out_of_range=True must be rejected
    with pytest.raises(SchemaValidationError, match="is_out_of_range=True"):
        BEVObjectState(
            sequence_id="r01_s01",
            frame_id=5,
            timestamp_s=0.5,
            track_id=4,
            class_name="car",
            u_px=640.0,
            v_px=210.0,
            x_m=1.0,
            y_m=45.01,
            vx_ms=0.0,
            vy_ms=5.0,
            r_x_m=0.5,
            r_y_m=1.2,
            is_truncated=False,
            is_out_of_range=False,
            missed_frames=0,
        )

    # Negative uncertainty radius is strictly forbidden
    with pytest.raises(SchemaValidationError, match="non-negative"):
        BEVObjectState(
            sequence_id="r01_s01",
            frame_id=5,
            timestamp_s=0.5,
            track_id=4,
            class_name="person",
            u_px=400.0,
            v_px=500.0,
            x_m=2.0,
            y_m=10.0,
            vx_ms=1.2,
            vy_ms=0.3,
            r_x_m=0.2,
            r_y_m=-0.01,
            is_truncated=False,
            is_out_of_range=False,
            missed_frames=0,
        )


def test_conflict_pair_result_enforces_diverging_and_intersection_invariants() -> None:
    critical = ConflictPairResult(
        track_id_a=1,
        track_id_b=2,
        distance_now_m=8.0,
        t_cpa_s=1.2,
        d_cpa_m=0.3,
        ttc_min_s=0.9,
        ttc_max_s=1.5,
        intersects=True,
        status="CRITICAL",
    )
    assert critical.status == "CRITICAL"

    safe_non_intersect = ConflictPairResult(
        track_id_a=1,
        track_id_b=2,
        distance_now_m=14.0,
        t_cpa_s=-2.5,
        d_cpa_m=6.0,
        ttc_min_s=float("inf"),
        ttc_max_s=float("inf"),
        intersects=False,
        status="SAFE",
    )
    assert math.isinf(safe_non_intersect.ttc_min_s)

    # System Invariant #5: diverging objects (t_CPA <= 0) must NEVER trigger WARNING/CRITICAL
    for bad_status in ("WARNING", "CRITICAL"):
        with pytest.raises(SchemaValidationError, match="System Invariant #5"):
            ConflictPairResult(
                track_id_a=1,
                track_id_b=2,
                distance_now_m=4.0,
                t_cpa_s=0.0,
                d_cpa_m=0.2,
                ttc_min_s=0.0,
                ttc_max_s=0.4,
                intersects=True,
                status=bad_status,  # type: ignore[arg-type]
            )

    # Self-pair and inverted TTC bounds must fail
    with pytest.raises(SchemaValidationError, match="itself"):
        ConflictPairResult(
            track_id_a=9,
            track_id_b=9,
            distance_now_m=0.0,
            t_cpa_s=1.0,
            d_cpa_m=0.0,
            ttc_min_s=0.5,
            ttc_max_s=1.0,
            intersects=True,
            status="CRITICAL",
        )

    with pytest.raises(SchemaValidationError, match="Invalid TTC interval"):
        ConflictPairResult(
            track_id_a=1,
            track_id_b=2,
            distance_now_m=5.0,
            t_cpa_s=1.5,
            d_cpa_m=0.2,
            ttc_min_s=2.0,
            ttc_max_s=1.0,
            intersects=True,
            status="WARNING",
        )


def test_cp_calibration_params_and_split_leakage_guards() -> None:
    assert validate_split_label("dev") == "dev"
    assert assert_calibration_split_allowed("cal") == "cal"

    with pytest.raises(DataLeakageError, match="buffer"):
        validate_split_label("buffer")
    with pytest.raises(DataLeakageError, match="test"):
        assert_calibration_split_allowed("test")
    with pytest.raises(SchemaValidationError, match="Invalid split"):
        validate_split_label("random_train")

    params = CPCalibrationParams(
        alpha=0.10,
        n_cal=MIN_CAL_SAMPLES,  # boundary: 50
        q_hat_x=1.62,
        q_hat_y=1.74,
        q_hat_ellipse=1.28,
        sigma_x_poly_coeffs=(0.0006, 0.002, 0.05),
        sigma_y_poly_coeffs=(0.0018, 0.004, 0.06),
        sigma_floor_m=MIN_SIGMA_FLOOR_M,  # boundary: 0.05 m
        truncation_inflation=1.50,
        aci_gamma=0.01,
        homography_sha256=VALID_SHA_A.upper(),
        cal_scores_sha256=VALID_SHA_B,
        model_name="yolo11s",
        git_commit="a1b2c3d",
    )
    roundtrip = CPCalibrationParams.from_dict(params.to_dict())
    assert roundtrip.homography_sha256 == VALID_SHA_A
    assert roundtrip.sigma_floor_m == pytest.approx(0.05)

    # System Invariant #4: sigma_floor_m < 0.05 m must be rejected
    bad_floor = params.to_dict()
    bad_floor["sigma_floor_m"] = 0.049
    with pytest.raises(SchemaValidationError, match="System Invariant #4"):
        CPCalibrationParams.from_dict(bad_floor)

    # Insufficient calibration sample size < 50
    small_cal = params.to_dict()
    small_cal["n_cal"] = 49
    with pytest.raises(InsufficientCalibrationSamplesError):
        CPCalibrationParams.from_dict(small_cal)

    # Immutable domain mapping tables check (TruckV2X -> COCO)
    assert set(COCO_TRAFFIC_CLASSES.values()) == set(CLASS_PHYSICAL_RADIUS_M.keys())
    expected_truckv2x = {
        "pedestrian": "person",
        "bicycle": "bicycle",
        "car": "car",
        "van": "car",
        "motorcycle": "motorcycle",
        "bus": "bus",
        "truck": "truck",
        "ego_tractor": "truck",
        "ego_trailer": "truck",
    }
    assert dict(TRUCKV2X_TO_COCO_CLASS) == expected_truckv2x
    assert normalize_truckv2x_class("Bus") == "bus"
    assert normalize_truckv2x_class("  ego_trailer ") == "truck"
    assert normalize_truckv2x_class("ego_tractor") == "truck"
    assert normalize_truckv2x_class("traffic_cone") is None
    with pytest.raises(TypeError):
        COCO_TRAFFIC_CLASSES[0] = "car"  # type: ignore[index]
    with pytest.raises(TypeError):
        TRUCKV2X_TO_COCO_CLASS["car"] = "bus"  # type: ignore[index]


# ---------------------------------------------------------------------------
# M1.2 — Infrastructure Guards: SSD Space, Atomic Writes, Seed 42, & SHA-256
# ---------------------------------------------------------------------------


def test_disk_space_guard_happy_boundary_and_failure(tmp_path: Path) -> None:
    # Real check on non-existent nested target path via ancestor resolution
    nested_future_file = tmp_path / "data" / "processed" / "gt_bev.parquet"
    actual_free_gb = check_free_disk_space(nested_future_file, min_free_gb=1.0)
    assert actual_free_gb >= 1.0

    gib_bytes = 1024**3
    usage_cls = type(shutil.disk_usage(tmp_path))
    exact_30 = usage_cls(100 * gib_bytes, 70 * gib_bytes, 30 * gib_bytes)
    with patch("src.infra.shutil.disk_usage", return_value=exact_30):
        assert check_free_disk_space(tmp_path, min_free_gb=30.0) == pytest.approx(30.0)

    with (
        patch(
            "src.infra.shutil.disk_usage",
            return_value=usage_cls(100 * gib_bytes, 71 * gib_bytes, 30 * gib_bytes - 1024),
        ),
        pytest.raises(InsufficientDiskSpaceError, match="Unified Memory Swap"),
    ):
        check_free_disk_space(tmp_path, min_free_gb=30.0)

    with pytest.raises(SchemaValidationError):
        check_free_disk_space(tmp_path, min_free_gb=0.0)


def test_atomic_file_replacement_preserves_original_on_mid_write_crash(tmp_path: Path) -> None:
    target = tmp_path / "artifacts" / "state.txt"
    atomic_write_text(target, "stable-v1")
    assert target.read_text(encoding="utf-8") == "stable-v1"

    # Simulate crash halfway through writing v2
    with pytest.raises(RuntimeError, match="simulated power loss"), atomic_temp_path(target) as tmp:
        tmp.write_text("corrupted-half-written-v2", encoding="utf-8")
        raise RuntimeError("simulated power loss")

    # Original artifact must remain 100% intact and zero *.tmp files left behind
    assert target.read_text(encoding="utf-8") == "stable-v1"
    leftover_tmps = list(target.parent.glob("*.tmp"))
    assert leftover_tmps == []

    # Reject non-standard NaN JSON payloads
    with pytest.raises(SchemaValidationError, match="Invalid JSON"):
        atomic_write_json(tmp_path / "bad.json", {"q_hat_x": float("nan")})


def test_atomic_npy_and_sha256_stale_calibration_lock_integration(tmp_path: Path) -> None:
    h_path = tmp_path / "artifacts" / "homography_H.npy"
    scores_path = tmp_path / "artifacts" / "cal_scores.npz"
    cp_json_path = tmp_path / "artifacts" / "cp_params.json"

    h_mat = np.eye(3, dtype=np.float64)
    atomic_write_npy(h_path, h_mat)
    assert h_path.is_file()
    assert list(h_path.parent.glob("*.tmp*")) == []  # No .tmp.npy mangling
    np.testing.assert_allclose(np.load(h_path), h_mat)

    atomic_write_bytes(scores_path, b"compact-sorted-scores-payload")

    h_sha = compute_file_sha256(h_path)
    scores_sha = compute_file_sha256(scores_path)
    params = CPCalibrationParams(
        alpha=0.10,
        n_cal=650,
        q_hat_x=1.62,
        q_hat_y=1.74,
        q_hat_ellipse=1.28,
        sigma_x_poly_coeffs=(0.0006, 0.002, 0.05),
        sigma_y_poly_coeffs=(0.0018, 0.004, 0.06),
        sigma_floor_m=0.05,
        truncation_inflation=1.50,
        aci_gamma=0.01,
        homography_sha256=h_sha,
        cal_scores_sha256=scores_sha,
        model_name="yolo11s",
        git_commit="deadbeef",
    )
    atomic_write_json(cp_json_path, params.to_dict())

    loaded = CPCalibrationParams.from_dict(
        json.loads(cp_json_path.read_text(encoding="utf-8"))
    )
    assert verify_artifact_sha256(h_path, loaded.homography_sha256) == h_sha
    assert verify_artifact_sha256(scores_path, loaded.cal_scores_sha256) == scores_sha

    # System Invariant #6: Mutating homography_H.npy invalidates cp_params.json
    h_mutated = h_mat.copy()
    h_mutated[0, 2] = 0.001
    atomic_write_npy(h_path, h_mutated)

    with pytest.raises(StaleCalibrationError, match=r"04_calibrate_cp\.py"):
        verify_artifact_sha256(h_path, loaded.homography_sha256)

    # Missing file also triggers StaleCalibrationError
    h_path.unlink()
    with pytest.raises(StaleCalibrationError, match="not found"):
        verify_artifact_sha256(h_path, loaded.homography_sha256)


def test_lock_random_seed_reproducibility_and_bounds() -> None:
    rng_1 = lock_random_seed(DEFAULT_SEED, lock_torch=False)
    py_sample_1 = [random.random() for _ in range(5)]
    np_legacy_1 = np.random.rand(5)
    np_gen_1 = rng_1.normal(size=5)

    rng_2 = lock_random_seed(DEFAULT_SEED, lock_torch=False)
    py_sample_2 = [random.random() for _ in range(5)]
    np_legacy_2 = np.random.rand(5)
    np_gen_2 = rng_2.normal(size=5)

    assert os.environ["PYTHONHASHSEED"] == "42"
    assert py_sample_1 == py_sample_2
    np.testing.assert_array_equal(np_legacy_1, np_legacy_2)
    np.testing.assert_array_equal(np_gen_1, np_gen_2)

    # Boundary seeds + PyTorch CPU/MPS determinism integration
    import torch

    lock_random_seed(DEFAULT_SEED, lock_torch=True)
    torch_sample_1 = torch.rand(4)
    lock_random_seed(DEFAULT_SEED, lock_torch=True)
    torch_sample_2 = torch.rand(4)
    assert torch.equal(torch_sample_1, torch_sample_2)

    lock_random_seed(0, lock_torch=False)
    lock_random_seed(2**32 - 1, lock_torch=False)

    # Invalid seeds (negative, overflow, and boolean masquerading as int)
    for bad_seed in (-1, 2**32, True, False):
        with pytest.raises(SchemaValidationError, match="seed"):
            lock_random_seed(bad_seed, lock_torch=False)  # type: ignore[arg-type]
