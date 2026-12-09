"""Unit and integration tests for Stage 1 M1.3 (YAML configs & PyArrow Parquet validators)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pytest
import yaml

from src.config import (
    CameraConfig,
    ExperimentsConfig,
    load_camera_config,
    load_experiments_config,
)
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    GT_BEV_ARROW_SCHEMA,
    build_det_cache_filename,
    coerce_det_cache_table,
    coerce_gt_bev_table,
    parse_det_cache_filename,
    read_det_cache_parquet,
    read_gt_bev_parquet,
    validate_composite_join_keys,
    validate_det_cache_table,
    validate_gt_bev_table,
    write_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.exceptions import (
    DataLeakageError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_raw_yaml(rel_path: str) -> dict[str, Any]:
    raw = yaml.safe_load((PROJECT_ROOT / rel_path).read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def _make_valid_gt_rows() -> list[dict[str, Any]]:
    """Build multi-sequence chronological GT rows with exact 30-frame buffer gaps."""
    rows: list[dict[str, Any]] = []
    for seq_id in ("r01_s01", "r01_s02"):
        # dev: frames 0, 10; buffer gap 11..40 (30 dropped frames) -> cal starts at 41
        # cal: frames 41, 50; buffer gap 51..80 (30 dropped frames) -> test starts at 81
        frame_specs = [
            (0, 100.0, "dev"),
            (10, 101.0, "dev"),
            (41, 104.1, "cal"),
            (50, 105.0, "cal"),
            (81, 108.1, "test"),
        ]
        for fid, ts, split_label in frame_specs:
            rows.append(
                {
                    "sequence_id": seq_id,
                    "frame_id": fid,
                    "timestamp_s": ts,
                    "gt_track_id": "gt_001",
                    "class_name": "car",
                    "gt_x_m": 1.5,
                    "gt_y_m": 12.0 if fid == 0 else 15.0,
                    "gt_vx_ms": 0.2,
                    "gt_vy_ms": 8.5,
                    "split": split_label,
                }
            )
    return rows


def _gt_table_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=GT_BEV_ARROW_SCHEMA)


def _make_valid_det_rows() -> list[dict[str, Any]]:
    """Build multi-sequence detections sharing frame_id=0 and including untracked rows."""
    return [
        {
            "sequence_id": "r01_s01",
            "frame_id": 0,
            "timestamp_s": 100.0,
            "track_id": 1,
            "cls_id": 2,
            "conf": 0.92,
            "x1": 100.0,
            "y1": 200.0,
            "x2": 220.0,
            "y2": 360.0,
            "is_truncated": False,
        },
        {
            "sequence_id": "r01_s01",
            "frame_id": 0,
            "timestamp_s": 100.0,
            "track_id": -1,
            "cls_id": 0,
            "conf": 0.45,
            "x1": 300.0,
            "y1": 500.0,
            "x2": 340.0,
            "y2": 620.0,
            "is_truncated": False,
        },
        {
            "sequence_id": "r01_s01",
            "frame_id": 0,
            "timestamp_s": 100.0,
            "track_id": -1,
            "cls_id": 3,
            "conf": 0.61,
            "x1": 400.0,
            "y1": 1100.0,
            "x2": 480.0,
            "y2": 1195.0,
            "is_truncated": True,
        },
        {
            "sequence_id": "r01_s02",
            "frame_id": 0,
            "timestamp_s": 100.0,
            "track_id": 1,
            "cls_id": 5,
            "conf": 0.88,
            "x1": 800.0,
            "y1": 420.0,
            "x2": 1020.0,
            "y2": 720.0,
            "is_truncated": False,
        },
        {
            "sequence_id": "r01_s02",
            "frame_id": 41,
            "timestamp_s": 104.1,
            "track_id": 1,
            "cls_id": 5,
            "conf": 0.84,
            "x1": 810.0,
            "y1": 430.0,
            "x2": 1030.0,
            "y2": 730.0,
            "is_truncated": False,
        },
    ]


def _det_table_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=DET_CACHE_ARROW_SCHEMA)


# ---------------------------------------------------------------------------
# YAML Configurations: Happy Path, Boundaries, and Negative Paths
# ---------------------------------------------------------------------------


def test_m1_3_yaml_configs_load_canonical_defaults() -> None:
    cam = load_camera_config(PROJECT_ROOT / "configs" / "camera_tumtraf.yaml")
    exp = load_experiments_config(PROJECT_ROOT / "configs" / "experiments.yaml")

    assert cam.image_width == 1920
    assert cam.image_height == 1200
    assert len(cam.ground_control_points) == 8
    assert cam.ransac_thresh_m == pytest.approx(0.15)
    assert cam.max_reproj_err_m == pytest.approx(0.25)
    assert cam.bev_bounds.x_min == pytest.approx(-15.0)
    assert cam.bev_bounds.y_max == pytest.approx(45.0)

    assert exp.seed == 42
    assert exp.buffer_gap_frames == 30
    assert exp.perception.device == "mps"
    assert exp.perception.models == ("yolo11n", "yolo11s")
    assert exp.perception.weathers == ("clean", "rain", "fog", "night")
    assert exp.kinematics.window_size_k == 5
    assert exp.kinematics.min_rel_speed_ms == pytest.approx(0.1)
    assert exp.uncertainty.alpha == pytest.approx(0.10)
    assert exp.uncertainty.sigma_floor_m == pytest.approx(0.05)
    assert exp.risk_thresholds.ttc_critical_s == pytest.approx(1.5)
    assert exp.risk_thresholds.ttc_warning_s == pytest.approx(3.0)


def test_camera_config_boundaries_and_rejections(tmp_path: Path) -> None:
    base = _load_raw_yaml("configs/camera_tumtraf.yaml")

    # Boundary: exact minimum 6 non-collinear GCPs succeeds
    six_gcps = copy.deepcopy(base)
    six_gcps["ground_control_points"] = six_gcps["ground_control_points"][:6]
    assert len(CameraConfig.from_dict(six_gcps).ground_control_points) == 6

    # Negative: < 6 GCPs
    five_gcps = copy.deepcopy(base)
    five_gcps["ground_control_points"] = five_gcps["ground_control_points"][:5]
    with pytest.raises(SchemaValidationError, match="at least 6"):
        CameraConfig.from_dict(five_gcps)

    # Negative: collinear GCPs along X = 0
    collinear = copy.deepcopy(base)
    collinear["ground_control_points"] = [
        {"px": [960.0, 450.0 + idx * 80.0], "bev_m": [0.0, 8.0 + idx * 5.0]}
        for idx in range(6)
    ]
    with pytest.raises(SchemaValidationError, match="collinear"):
        CameraConfig.from_dict(collinear)

    # Negative: GCP outside image dimensions
    outside_img = copy.deepcopy(base)
    outside_img["ground_control_points"][0]["px"] = [1921.0, 800.0]
    with pytest.raises(SchemaValidationError, match="outside image"):
        CameraConfig.from_dict(outside_img)

    # Negative: GCP outside bev_bounds
    outside_bev = copy.deepcopy(base)
    outside_bev["ground_control_points"][0]["bev_m"] = [-16.0, 10.0]
    with pytest.raises(SchemaValidationError, match="outside bev_bounds"):
        CameraConfig.from_dict(outside_bev)

    # Negative: degenerate collinear ROI polygon
    bad_roi = copy.deepcopy(base)
    bad_roi["roi_polygon_px"] = [[100.0, 100.0], [200.0, 200.0], [300.0, 300.0]]
    with pytest.raises(SchemaValidationError, match="degenerate/collinear"):
        CameraConfig.from_dict(bad_roi)

    # Negative: max_reproj_err_m > 0.25 m or y_max > 45.0 m
    bad_err = copy.deepcopy(base)
    bad_err["max_reproj_err_m"] = 0.26
    with pytest.raises(SchemaValidationError, match="max_reproj_err_m"):
        CameraConfig.from_dict(bad_err)

    bad_ymax = copy.deepcopy(base)
    bad_ymax["bev_bounds"]["y_max"] = 45.1
    with pytest.raises(SchemaValidationError, match="y_max"):
        CameraConfig.from_dict(bad_ymax)

    # Negative: unknown extra YAML key & malformed YAML file
    extra_key = copy.deepcopy(base)
    extra_key["unexpected_field"] = True
    with pytest.raises(SchemaValidationError, match="Unknown extra keys"):
        CameraConfig.from_dict(extra_key)

    bad_yaml_file = tmp_path / "broken.yaml"
    bad_yaml_file.write_text("image_width: [1, 2\n", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="Failed to parse YAML"):
        load_camera_config(bad_yaml_file)


def test_experiments_config_boundaries_and_rejections() -> None:
    base = _load_raw_yaml("configs/experiments.yaml")

    # Boundary: window_size_k = 5 and 10 both allowed
    for valid_k in (5, 10):
        cfg = copy.deepcopy(base)
        cfg["kinematics"]["window_size_k"] = valid_k
        assert ExperimentsConfig.from_dict(cfg).kinematics.window_size_k == valid_k

    # Negative: window_size_k outside [5, 10]
    for bad_k in (4, 11):
        cfg = copy.deepcopy(base)
        cfg["kinematics"]["window_size_k"] = bad_k
        with pytest.raises(SchemaValidationError, match="window_size_k"):
            ExperimentsConfig.from_dict(cfg)

    # Negative: buffer_gap_frames < 30
    bad_gap = copy.deepcopy(base)
    bad_gap["buffer_gap_frames"] = 29
    with pytest.raises(SchemaValidationError, match="buffer_gap_frames"):
        ExperimentsConfig.from_dict(bad_gap)

    # Negative: split_ratios not summing to 1.0
    bad_split = copy.deepcopy(base)
    bad_split["split_ratios"]["test"] = 0.40
    with pytest.raises(SchemaValidationError, match=r"sum to 1\.0"):
        ExperimentsConfig.from_dict(bad_split)

    # Negative: sigma_floor_m < 0.05 and min_rel_speed_ms < 0.1
    bad_floor = copy.deepcopy(base)
    bad_floor["uncertainty"]["sigma_floor_m"] = 0.049
    with pytest.raises(SchemaValidationError, match="sigma_floor_m"):
        ExperimentsConfig.from_dict(bad_floor)

    bad_speed = copy.deepcopy(base)
    bad_speed["kinematics"]["min_rel_speed_ms"] = 0.05
    with pytest.raises(SchemaValidationError, match="min_rel_speed_ms"):
        ExperimentsConfig.from_dict(bad_speed)

    # Negative: missing 'clean' weather, inverted TTC thresholds, boolean seed, extra key
    no_clean = copy.deepcopy(base)
    no_clean["perception"]["weathers"] = ["rain", "fog"]
    with pytest.raises(SchemaValidationError, match="'clean'"):
        ExperimentsConfig.from_dict(no_clean)

    bad_ttc = copy.deepcopy(base)
    bad_ttc["risk_thresholds"]["ttc_warning_s"] = 1.5
    with pytest.raises(SchemaValidationError, match="ttc_critical_s < ttc_warning_s"):
        ExperimentsConfig.from_dict(bad_ttc)

    bool_seed = copy.deepcopy(base)
    bool_seed["seed"] = True
    with pytest.raises(SchemaValidationError, match="seed"):
        ExperimentsConfig.from_dict(bool_seed)

    extra_nested = copy.deepcopy(base)
    extra_nested["uncertainty"]["unknown_knob"] = 1.0
    with pytest.raises(SchemaValidationError, match="Unknown extra keys"):
        ExperimentsConfig.from_dict(extra_nested)


# ---------------------------------------------------------------------------
# gt_bev.parquet Validation, Pandas Coercion, & Atomic Snappy Roundtrip
# ---------------------------------------------------------------------------


def test_gt_bev_happy_path_roundtrip_and_pandas_coercion(tmp_path: Path) -> None:
    rows = _make_valid_gt_rows()
    table = _gt_table_from_rows(rows)
    validated = validate_gt_bev_table(table)
    assert validated.num_rows == len(rows)

    parquet_path = tmp_path / "data" / "processed" / "gt_bev.parquet"
    write_gt_bev_parquet(parquet_path, validated, check_disk=False)
    loaded = read_gt_bev_parquet(parquet_path)
    assert loaded.schema.equals(GT_BEV_ARROW_SCHEMA)
    assert loaded.num_rows == len(rows)

    # Pandas 3.1 produces large_string/float64/int64 by default; coercion must normalize it
    df = pd.DataFrame(rows)
    coerced = coerce_gt_bev_table(df)
    assert coerced.schema.equals(GT_BEV_ARROW_SCHEMA)


def test_gt_bev_rejects_wrong_types_nulls_and_buffer_leakage() -> None:
    rows = _make_valid_gt_rows()

    # Wrong Arrow type: large_string / int64 / float64 rejected by strict validator
    inferred_df_table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
    with pytest.raises(SchemaValidationError, match="Arrow type"):
        validate_gt_bev_table(inferred_df_table)

    # Null values rejected
    null_rows = copy.deepcopy(rows)
    null_rows[0]["gt_track_id"] = None
    null_table = pa.Table.from_pylist(null_rows, schema=pa.schema(
        [pa.field(f.name, f.type, nullable=True) for f in GT_BEV_ARROW_SCHEMA]
    ))
    with pytest.raises(SchemaValidationError, match="null values"):
        validate_gt_bev_table(null_table)

    # Buffer label leakage rejected with DataLeakageError
    for leaked_label in ("buffer", "buffer_1"):
        leaked_rows = copy.deepcopy(rows)
        leaked_rows[2]["split"] = leaked_label
        with pytest.raises(DataLeakageError, match="buffer"):
            validate_gt_bev_table(_gt_table_from_rows(leaked_rows))

    # Non-chronological split order (cal before dev) rejected
    swapped_rows = copy.deepcopy(rows)
    swapped_rows[0]["split"] = "cal"
    swapped_rows[1]["split"] = "dev"
    with pytest.raises(DataLeakageError, match="Non-chronological"):
        validate_gt_bev_table(_gt_table_from_rows(swapped_rows))

    # Boundary failure: gap of 29 dropped frames (frame 10 dev -> frame 40 cal; delta=30) fails
    short_gap_rows = copy.deepcopy(rows)
    short_gap_rows[2]["frame_id"] = 40
    with pytest.raises(DataLeakageError, match="29 gap frames"):
        validate_gt_bev_table(_gt_table_from_rows(short_gap_rows))

    # Mixed split labels on the exact same (sequence_id, frame_id) rejected
    mixed_frame_rows = copy.deepcopy(rows)
    dup_same_frame = copy.deepcopy(mixed_frame_rows[0])
    dup_same_frame["gt_track_id"] = "gt_002"
    dup_same_frame["split"] = "cal"
    mixed_frame_rows.insert(1, dup_same_frame)
    with pytest.raises(DataLeakageError, match="mixes multiple splits"):
        validate_gt_bev_table(_gt_table_from_rows(mixed_frame_rows))


def test_gt_bev_rejects_non_monotonic_timestamps_pk_duplicates_and_bad_domain() -> None:
    rows = _make_valid_gt_rows()

    # Non-monotonic timestamp within sequence
    bad_ts = copy.deepcopy(rows)
    bad_ts[1]["timestamp_s"] = 100.0  # equal to frame 0 -> dt == 0
    with pytest.raises(NonMonotonicTimestampError, match="Non-monotonic"):
        validate_gt_bev_table(_gt_table_from_rows(bad_ts))

    # Duplicate composite PK (sequence_id, frame_id, gt_track_id)
    dup_pk = copy.deepcopy(rows)
    dup_pk.insert(1, copy.deepcopy(rows[0]))
    with pytest.raises(SchemaValidationError, match="Duplicate gt_bev primary key"):
        validate_gt_bev_table(_gt_table_from_rows(dup_pk))

    # Unsorted rows
    unsorted = copy.deepcopy(rows)
    unsorted[0], unsorted[1] = unsorted[1], unsorted[0]
    with pytest.raises(SchemaValidationError, match="sorted"):
        validate_gt_bev_table(_gt_table_from_rows(unsorted))

    # Invalid class_name & negative gt_y_m
    bad_cls = copy.deepcopy(rows)
    bad_cls[0]["class_name"] = "traffic_cone"
    with pytest.raises(SchemaValidationError, match="class_name"):
        validate_gt_bev_table(_gt_table_from_rows(bad_cls))

    bad_y = copy.deepcopy(rows)
    bad_y[0]["gt_y_m"] = -0.5
    with pytest.raises(SchemaValidationError, match="gt_y_m"):
        validate_gt_bev_table(_gt_table_from_rows(bad_y))


# ---------------------------------------------------------------------------
# det_cache_{model}_{weather}.parquet Validation & Composite FK Integrity
# ---------------------------------------------------------------------------


def test_det_cache_happy_path_roundtrip_and_composite_guards(tmp_path: Path) -> None:
    gt_table = validate_gt_bev_table(_gt_table_from_rows(_make_valid_gt_rows()))
    det_rows = _make_valid_det_rows()
    det_table = _det_table_from_rows(det_rows)

    validated_det = validate_det_cache_table(
        det_table,
        gt_table=gt_table,
        image_width=1920,
        image_height=1200,
    )
    assert validated_det.num_rows == len(det_rows)

    # Empty det_cache allowed when allow_empty=True
    empty_det = _det_table_from_rows([])
    assert validate_det_cache_table(empty_det, gt_table=gt_table, allow_empty=True).num_rows == 0

    # Filename builder/parser & composite join guard
    fname = build_det_cache_filename("yolo11s", "rain")
    assert fname == "det_cache_yolo11s_rain.parquet"
    assert parse_det_cache_filename(fname) == ("yolo11s", "rain")
    assert validate_composite_join_keys(["frame_id", "sequence_id"]) == (
        "sequence_id",
        "frame_id",
    )

    out_path = tmp_path / "data" / "processed" / fname
    write_det_cache_parquet(
        out_path,
        validated_det,
        gt_table=gt_table,
        image_width=1920,
        image_height=1200,
        check_disk=False,
    )
    loaded = read_det_cache_parquet(
        out_path,
        gt_table=gt_table,
        image_width=1920,
        image_height=1200,
    )
    assert loaded.schema.equals(DET_CACHE_ARROW_SCHEMA)
    assert loaded.num_rows == len(det_rows)

    # Pandas coercion check
    coerced = coerce_det_cache_table(pd.DataFrame(det_rows), gt_table=gt_table)
    assert coerced.schema.equals(DET_CACHE_ARROW_SCHEMA)


def test_det_cache_rejects_schema_join_truncation_fk_and_timestamp_errors(tmp_path: Path) -> None:
    gt_table = validate_gt_bev_table(_gt_table_from_rows(_make_valid_gt_rows()))
    det_rows = _make_valid_det_rows()

    # Forbidden frame_id-only join
    with pytest.raises(SchemaValidationError, match="frame_id"):
        validate_composite_join_keys(["frame_id"])

    # Invalid cache filename
    with pytest.raises(SchemaValidationError, match="Invalid detection cache filename"):
        parse_det_cache_filename("det_cache_yolov8_sunny.parquet")
    with pytest.raises(SchemaValidationError, match="Invalid detection cache filename"):
        write_det_cache_parquet(
            tmp_path / "det_cache_bad_clean.parquet",
            _det_table_from_rows(det_rows),
            check_disk=False,
        )

    # Missing sequence_id column
    missing_seq = _det_table_from_rows(det_rows).drop(["sequence_id"])
    with pytest.raises(SchemaValidationError, match="column mismatch"):
        validate_det_cache_table(missing_seq)

    # Duplicate tracked (sequence_id, frame_id, track_id) when track_id >= 0
    dup_tracked = copy.deepcopy(det_rows)
    dup_tracked[1]["track_id"] = 1  # clashes with row 0 (r01_s01, 0, 1)
    with pytest.raises(SchemaValidationError, match="Duplicate det_cache unique key"):
        validate_det_cache_table(_det_table_from_rows(dup_tracked))

    # Truncation boundary: y2 >= H - 5.0 (1195.0) with is_truncated=False must fail
    bad_trunc = copy.deepcopy(det_rows)
    bad_trunc[2]["is_truncated"] = False
    with pytest.raises(SchemaValidationError, match="is_truncated=True"):
        validate_det_cache_table(
            _det_table_from_rows(bad_trunc),
            image_width=1920,
            image_height=1200,
        )

    # Exceeding image_width
    bad_w = copy.deepcopy(det_rows)
    bad_w[0]["x2"] = 1920.5
    with pytest.raises(SchemaValidationError, match="image_width"):
        validate_det_cache_table(
            _det_table_from_rows(bad_w),
            image_width=1920,
            image_height=1200,
        )

    # Non-monotonic timestamp within sequence
    bad_ts = copy.deepcopy(det_rows)
    bad_ts[4]["timestamp_s"] = 99.0  # r01_s02 frame 41 <= frame 0 (100.0)
    with pytest.raises(NonMonotonicTimestampError, match="Non-monotonic"):
        validate_det_cache_table(_det_table_from_rows(bad_ts))

    # Orphan (sequence_id, frame_id) missing from gt_table (e.g. dropped buffer frame 25)
    orphan = copy.deepcopy(det_rows)
    orphan[4]["frame_id"] = 25
    with pytest.raises(SchemaValidationError, match="Orphan det_cache frame"):
        validate_det_cache_table(_det_table_from_rows(orphan), gt_table=gt_table)

    # Timestamp drift against gt_table
    drift = copy.deepcopy(det_rows)
    drift[4]["timestamp_s"] = 104.2
    with pytest.raises(SchemaValidationError, match="Timestamp drift"):
        validate_det_cache_table(_det_table_from_rows(drift), gt_table=gt_table)
