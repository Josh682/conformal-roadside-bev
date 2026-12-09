"""PyArrow Parquet schema definitions, anti-leakage validators, and atomic I/O."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.contracts import (
    CLASS_PHYSICAL_RADIUS_M,
    COCO_TRAFFIC_CLASSES,
    MIN_BUFFER_GAP_FRAMES,
    MIN_FREE_DISK_GB,
    VALID_DETECTOR_MODELS,
    VALID_SPLITS,
    VALID_WEATHERS,
    DetectorModelName,
    WeatherScenario,
)
from src.exceptions import (
    DataLeakageError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)
from src.infra import atomic_temp_path

_SPLIT_RANK: Final[dict[str, int]] = {"dev": 0, "cal": 1, "test": 2}
_TRUNCATION_BOTTOM_MARGIN_PX: Final[float] = 5.0
_TIMESTAMP_MATCH_TOL_S: Final[float] = 1e-6
_DET_CACHE_FILENAME_RE: Final[re.Pattern[str]] = re.compile(
    r"^det_cache_(yolo11n|yolo11s)_(clean|rain|fog|night)\.parquet$"
)

GT_BEV_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("sequence_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int32(), nullable=False),
        pa.field("timestamp_s", pa.float64(), nullable=False),
        pa.field("gt_track_id", pa.string(), nullable=False),
        pa.field("class_name", pa.string(), nullable=False),
        pa.field("gt_x_m", pa.float32(), nullable=False),
        pa.field("gt_y_m", pa.float32(), nullable=False),
        pa.field("gt_vx_ms", pa.float32(), nullable=False),
        pa.field("gt_vy_ms", pa.float32(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
    ]
)

DET_CACHE_ARROW_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        pa.field("sequence_id", pa.string(), nullable=False),
        pa.field("frame_id", pa.int32(), nullable=False),
        pa.field("timestamp_s", pa.float64(), nullable=False),
        pa.field("track_id", pa.int32(), nullable=False),
        pa.field("cls_id", pa.int16(), nullable=False),
        pa.field("conf", pa.float32(), nullable=False),
        pa.field("x1", pa.float32(), nullable=False),
        pa.field("y1", pa.float32(), nullable=False),
        pa.field("x2", pa.float32(), nullable=False),
        pa.field("y2", pa.float32(), nullable=False),
        pa.field("is_truncated", pa.bool_(), nullable=False),
    ]
)


def build_det_cache_filename(model: DetectorModelName, weather: WeatherScenario) -> str:
    """Return canonical detection cache filename det_cache_{model}_{weather}.parquet."""
    if model not in VALID_DETECTOR_MODELS:
        raise SchemaValidationError(
            f"Invalid detector model '{model}'. Expected {sorted(VALID_DETECTOR_MODELS)}."
        )
    if weather not in VALID_WEATHERS:
        raise SchemaValidationError(
            f"Invalid weather scenario '{weather}'. Expected {sorted(VALID_WEATHERS)}."
        )
    return f"det_cache_{model}_{weather}.parquet"


def parse_det_cache_filename(path: Path | str) -> tuple[DetectorModelName, WeatherScenario]:
    """Validate and extract (model, weather) from a detection cache Parquet path."""
    basename = Path(path).name
    match = _DET_CACHE_FILENAME_RE.match(basename)
    if match is None:
        raise SchemaValidationError(
            f"Invalid detection cache filename '{basename}'. "
            "Expected 'det_cache_{yolo11n|yolo11s}_{clean|rain|fog|night}.parquet'."
        )
    return cast(DetectorModelName, match.group(1)), cast(WeatherScenario, match.group(2))


def validate_composite_join_keys(join_keys: Sequence[str]) -> tuple[str, str]:
    """Enforce AGENTS.md rule prohibiting joins on frame_id alone without sequence_id."""
    if isinstance(join_keys, (str, bytes)):
        raise SchemaValidationError(
            "'join_keys' must be a sequence of column names including "
            "('sequence_id', 'frame_id')."
        )
    key_set = set(join_keys)
    if "sequence_id" not in key_set or "frame_id" not in key_set:
        raise SchemaValidationError(
            "Joining gt_bev and det_cache on 'frame_id' alone is forbidden; "
            f"composite key ('sequence_id', 'frame_id') required, got {list(join_keys)!r}."
        )
    return ("sequence_id", "frame_id")


def _validate_arrow_schema_and_nulls(
    table: object,
    expected_schema: pa.Schema,
    table_label: str,
) -> pa.Table:
    if not isinstance(table, pa.Table):
        raise SchemaValidationError(
            f"{table_label} must be a pyarrow.Table, got {type(table)}."
        )
    actual_names = list(table.schema.names)
    expected_names = list(expected_schema.names)
    if actual_names != expected_names:
        raise SchemaValidationError(
            f"{table_label} column mismatch: expected {expected_names}, got {actual_names}."
        )

    for expected_field in expected_schema:
        actual_field = table.schema.field(expected_field.name)
        if actual_field.type != expected_field.type:
            raise SchemaValidationError(
                f"{table_label} column '{expected_field.name}' must have Arrow type "
                f"'{expected_field.type}', got '{actual_field.type}'."
            )
        null_count = int(table[expected_field.name].null_count)
        if null_count > 0:
            raise SchemaValidationError(
                f"{table_label} column '{expected_field.name}' contains {null_count} null values."
            )
    return table


def _extract_gt_frame_lookup(gt_table: pa.Table) -> dict[tuple[str, int], float]:
    """Build unique (sequence_id, frame_id) -> timestamp_s map from a validated GT table."""
    seqs = cast(list[str], gt_table["sequence_id"].to_pylist())
    fids = cast(list[int], gt_table["frame_id"].to_pylist())
    tss = cast(list[float], gt_table["timestamp_s"].to_pylist())
    lookup: dict[tuple[str, int], float] = {}
    for seq, fid, ts in zip(seqs, fids, tss, strict=True):
        lookup[(seq, fid)] = ts
    return lookup


def validate_gt_bev_table(
    table: pa.Table,
    *,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
    allow_empty: bool = False,
) -> pa.Table:
    """Validate gt_bev.parquet Arrow schema, domain bounds, PK sort order, and zero leakage."""
    if isinstance(buffer_gap_frames, bool) or not isinstance(buffer_gap_frames, int):
        raise SchemaValidationError("'buffer_gap_frames' must be an integer.")
    if buffer_gap_frames < MIN_BUFFER_GAP_FRAMES:
        raise SchemaValidationError(
            f"System Invariant #2 requires buffer_gap_frames >= {MIN_BUFFER_GAP_FRAMES}, "
            f"got {buffer_gap_frames}."
        )

    validated = _validate_arrow_schema_and_nulls(table, GT_BEV_ARROW_SCHEMA, "gt_bev")
    if validated.num_rows == 0:
        if allow_empty:
            return cast(pa.Table, validated.cast(GT_BEV_ARROW_SCHEMA))
        raise SchemaValidationError("gt_bev table must not be empty.")

    splits = cast(list[str], validated["split"].to_pylist())
    for row_idx, split_val in enumerate(splits):
        if split_val == "buffer" or split_val.strip().lower().startswith("buffer"):
            raise DataLeakageError(
                f"System Invariant #2 violation at row {row_idx}: buffer gap label "
                f"'{split_val}' must be dropped before storage."
            )
        if split_val not in VALID_SPLITS:
            raise SchemaValidationError(
                f"Invalid split label '{split_val}' at row {row_idx}; "
                f"expected one of {sorted(VALID_SPLITS)}."
            )

    seqs = cast(list[str], validated["sequence_id"].to_pylist())
    fids = validated["frame_id"].to_numpy(zero_copy_only=False)
    tss = validated["timestamp_s"].to_numpy(zero_copy_only=False)
    gt_tids = cast(list[str], validated["gt_track_id"].to_pylist())
    classes = cast(list[str], validated["class_name"].to_pylist())
    gt_x = validated["gt_x_m"].to_numpy(zero_copy_only=False)
    gt_y = validated["gt_y_m"].to_numpy(zero_copy_only=False)
    gt_vx = validated["gt_vx_ms"].to_numpy(zero_copy_only=False)
    gt_vy = validated["gt_vy_ms"].to_numpy(zero_copy_only=False)

    if np.any(fids < 0):
        raise SchemaValidationError("gt_bev 'frame_id' must be >= 0.")
    for col_name, arr in (
        ("timestamp_s", tss),
        ("gt_x_m", gt_x),
        ("gt_y_m", gt_y),
        ("gt_vx_ms", gt_vx),
        ("gt_vy_ms", gt_vy),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise SchemaValidationError(f"gt_bev '{col_name}' contains non-finite values.")
    if np.any(gt_y < 0.0):
        raise SchemaValidationError("gt_bev 'gt_y_m' must be >= 0.0 m (in front of camera).")

    prev_pk: tuple[str, int, str] | None = None
    frame_meta: dict[tuple[str, int], tuple[float, str]] = {}
    seq_frames: dict[str, list[tuple[int, float, str]]] = {}

    for row_idx in range(validated.num_rows):
        seq = seqs[row_idx]
        tid = gt_tids[row_idx]
        cls_name = classes[row_idx]
        if not seq.strip():
            raise SchemaValidationError(f"gt_bev 'sequence_id' is empty at row {row_idx}.")
        if not tid.strip():
            raise SchemaValidationError(f"gt_bev 'gt_track_id' is empty at row {row_idx}.")
        if cls_name not in CLASS_PHYSICAL_RADIUS_M:
            raise SchemaValidationError(
                f"gt_bev 'class_name' '{cls_name}' at row {row_idx} is outside "
                f"canonical COCO classes {sorted(CLASS_PHYSICAL_RADIUS_M)}."
            )

        fid = int(fids[row_idx])
        ts = float(tss[row_idx])
        split_val = splits[row_idx]
        pk = (seq, fid, tid)
        if prev_pk is not None:
            if pk == prev_pk:
                raise SchemaValidationError(
                    f"Duplicate gt_bev primary key (sequence_id, frame_id, gt_track_id)={pk}."
                )
            if pk < prev_pk:
                raise SchemaValidationError(
                    f"gt_bev must be sorted by (sequence_id ASC, frame_id ASC, gt_track_id ASC); "
                    f"found {pk} after {prev_pk}."
                )
        prev_pk = pk

        frame_key = (seq, fid)
        existing_meta = frame_meta.get(frame_key)
        if existing_meta is None:
            frame_meta[frame_key] = (ts, split_val)
            seq_frames.setdefault(seq, []).append((fid, ts, split_val))
        else:
            prev_frame_ts, prev_frame_split = existing_meta
            if ts != prev_frame_ts:
                raise SchemaValidationError(
                    f"Inconsistent timestamp_s within gt_bev frame {frame_key}: "
                    f"{ts} vs {prev_frame_ts}."
                )
            if split_val != prev_frame_split:
                raise DataLeakageError(
                    f"Frame {frame_key} mixes multiple splits "
                    f"('{prev_frame_split}' and '{split_val}')."
                )

    for seq, frames in seq_frames.items():
        for idx in range(1, len(frames)):
            f_prev, ts_prev, split_prev = frames[idx - 1]
            f_curr, ts_curr, split_curr = frames[idx]
            if ts_curr <= ts_prev:
                raise NonMonotonicTimestampError(
                    f"Non-monotonic timestamp in sequence '{seq}': "
                    f"frame {f_curr} ({ts_curr}s) <= frame {f_prev} ({ts_prev}s)."
                )
            rank_prev = _SPLIT_RANK[split_prev]
            rank_curr = _SPLIT_RANK[split_curr]
            if rank_curr < rank_prev:
                raise DataLeakageError(
                    f"Non-chronological split order in sequence '{seq}': "
                    f"'{split_curr}' at frame {f_curr} follows '{split_prev}' at frame {f_prev}."
                )
            if rank_curr > rank_prev:
                rank_jump = rank_curr - rank_prev
                min_frame_delta = rank_jump * buffer_gap_frames + 1
                actual_delta = f_curr - f_prev
                if actual_delta < min_frame_delta:
                    dropped = actual_delta - 1
                    raise DataLeakageError(
                        f"Insufficient buffer gap in sequence '{seq}' between "
                        f"'{split_prev}' (frame {f_prev}) and '{split_curr}' (frame {f_curr}): "
                        f"only {dropped} gap frames dropped, require >= "
                        f"{rank_jump * buffer_gap_frames}."
                    )

    return cast(pa.Table, validated.cast(GT_BEV_ARROW_SCHEMA))


def validate_det_cache_table(
    table: pa.Table,
    *,
    gt_table: pa.Table | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    allow_empty: bool = True,
) -> pa.Table:
    """Validate det_cache_{model}_{weather}.parquet schema, bbox bounds, and GT composite FK."""
    if image_width is not None and (
        isinstance(image_width, bool) or not isinstance(image_width, int) or image_width <= 10
    ):
        raise SchemaValidationError("'image_width' must be an integer > 10.")
    if image_height is not None and (
        isinstance(image_height, bool) or not isinstance(image_height, int) or image_height <= 10
    ):
        raise SchemaValidationError("'image_height' must be an integer > 10.")

    validated = _validate_arrow_schema_and_nulls(table, DET_CACHE_ARROW_SCHEMA, "det_cache")

    gt_frames: dict[tuple[str, int], float] | None = None
    if gt_table is not None:
        validated_gt = validate_gt_bev_table(gt_table)
        gt_frames = _extract_gt_frame_lookup(validated_gt)

    if validated.num_rows == 0:
        if allow_empty:
            return cast(pa.Table, validated.cast(DET_CACHE_ARROW_SCHEMA))
        raise SchemaValidationError("det_cache table must not be empty.")

    seqs = cast(list[str], validated["sequence_id"].to_pylist())
    fids = validated["frame_id"].to_numpy(zero_copy_only=False)
    tss = validated["timestamp_s"].to_numpy(zero_copy_only=False)
    track_ids = validated["track_id"].to_numpy(zero_copy_only=False)
    cls_ids = validated["cls_id"].to_numpy(zero_copy_only=False)
    confs = validated["conf"].to_numpy(zero_copy_only=False)
    x1_arr = validated["x1"].to_numpy(zero_copy_only=False)
    y1_arr = validated["y1"].to_numpy(zero_copy_only=False)
    x2_arr = validated["x2"].to_numpy(zero_copy_only=False)
    y2_arr = validated["y2"].to_numpy(zero_copy_only=False)
    truncs = validated["is_truncated"].to_numpy(zero_copy_only=False)

    if np.any(fids < 0):
        raise SchemaValidationError("det_cache 'frame_id' must be >= 0.")
    if np.any(track_ids < -1):
        raise SchemaValidationError("det_cache 'track_id' must be >= -1.")

    for col_name, arr in (
        ("timestamp_s", tss),
        ("conf", confs),
        ("x1", x1_arr),
        ("y1", y1_arr),
        ("x2", x2_arr),
        ("y2", y2_arr),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise SchemaValidationError(f"det_cache '{col_name}' contains non-finite values.")

    if np.any((confs <= 0.0) | (confs > 1.0)):
        raise SchemaValidationError("det_cache 'conf' must lie in (0.0, 1.0].")
    if np.any((x1_arr < 0.0) | (y1_arr < 0.0) | (x1_arr >= x2_arr) | (y1_arr >= y2_arr)):
        raise SchemaValidationError(
            "det_cache bounding boxes must satisfy 0 <= x1 < x2 and 0 <= y1 < y2."
        )

    if image_width is not None and np.any(x2_arr > float(image_width)):
        raise SchemaValidationError(
            f"det_cache bounding box 'x2' exceeds image_width={image_width}."
        )
    if image_height is not None:
        if np.any(y2_arr > float(image_height)):
            raise SchemaValidationError(
                f"det_cache bounding box 'y2' exceeds image_height={image_height}."
            )
        bottom_margin = float(image_height) - _TRUNCATION_BOTTOM_MARGIN_PX
        if np.any((y2_arr >= bottom_margin) & (~truncs)):
            raise SchemaValidationError(
                f"det_cache rows with y2 >= {bottom_margin:.1f} px must set is_truncated=True."
            )

    seen_tracked_keys: set[tuple[str, int, int]] = set()
    frame_timestamps: dict[tuple[str, int], float] = {}
    seq_frame_map: dict[str, dict[int, float]] = {}

    for row_idx in range(validated.num_rows):
        seq = seqs[row_idx]
        if not seq.strip():
            raise SchemaValidationError(f"det_cache 'sequence_id' is empty at row {row_idx}.")
        cls_id = int(cls_ids[row_idx])
        if cls_id not in COCO_TRAFFIC_CLASSES:
            raise SchemaValidationError(
                f"det_cache 'cls_id'={cls_id} at row {row_idx} is outside "
                f"COCO traffic classes {sorted(COCO_TRAFFIC_CLASSES)}."
            )

        fid = int(fids[row_idx])
        tid = int(track_ids[row_idx])
        ts = float(tss[row_idx])

        if tid >= 0:
            unique_key = (seq, fid, tid)
            if unique_key in seen_tracked_keys:
                raise SchemaValidationError(
                    "Duplicate det_cache unique key (sequence_id, frame_id, track_id)="
                    f"{unique_key}."
                )
            seen_tracked_keys.add(unique_key)

        frame_key = (seq, fid)
        prev_ts = frame_timestamps.get(frame_key)
        if prev_ts is None:
            frame_timestamps[frame_key] = ts
            seq_frame_map.setdefault(seq, {})[fid] = ts
        elif ts != prev_ts:
            raise SchemaValidationError(
                f"Inconsistent timestamp_s within det_cache frame {frame_key}: {ts} vs {prev_ts}."
            )

        if gt_frames is not None:
            gt_ts = gt_frames.get(frame_key)
            if gt_ts is None:
                raise SchemaValidationError(
                    f"Orphan det_cache frame {frame_key}: missing in gt_bev composite key "
                    "(sequence_id, frame_id)."
                )
            if abs(ts - gt_ts) > _TIMESTAMP_MATCH_TOL_S:
                raise SchemaValidationError(
                    f"Timestamp drift for det_cache frame {frame_key}: "
                    f"det={ts} vs gt={gt_ts}."
                )

    for seq, fid_to_ts in seq_frame_map.items():
        ordered = sorted(fid_to_ts.items())
        for idx in range(1, len(ordered)):
            f_prev, ts_prev = ordered[idx - 1]
            f_curr, ts_curr = ordered[idx]
            if ts_curr <= ts_prev:
                raise NonMonotonicTimestampError(
                    f"Non-monotonic timestamp in det_cache sequence '{seq}': "
                    f"frame {f_curr} ({ts_curr}s) <= frame {f_prev} ({ts_prev}s)."
                )

    return cast(pa.Table, validated.cast(DET_CACHE_ARROW_SCHEMA))


def _coerce_dataframe_or_table(
    data: pa.Table | pd.DataFrame,
    target_schema: pa.Schema,
    table_label: str,
) -> pa.Table:
    """Cast a Pandas DataFrame or PyArrow Table safely to the exact canonical Arrow schema."""
    expected_names = list(target_schema.names)
    if isinstance(data, pd.DataFrame):
        if list(data.columns) != expected_names:
            raise SchemaValidationError(
                f"{table_label} DataFrame columns mismatch: "
                f"expected {expected_names}, got {list(data.columns)}."
            )
        if data.isna().any().any():
            raise SchemaValidationError(f"{table_label} DataFrame contains null/NaN values.")
        try:
            converted = pa.Table.from_pandas(
                data, schema=target_schema, preserve_index=False, safe=True
            )
        except (pa.ArrowInvalid, pa.ArrowTypeError, TypeError, ValueError) as exc:
            raise SchemaValidationError(
                f"Failed to coerce {table_label} DataFrame to Arrow schema: {exc}"
            ) from exc
        return cast(pa.Table, converted)

    if isinstance(data, pa.Table):
        if list(data.schema.names) != expected_names:
            raise SchemaValidationError(
                f"{table_label} Table columns mismatch: "
                f"expected {expected_names}, got {list(data.schema.names)}."
            )
        for col_name in expected_names:
            if int(data[col_name].null_count) > 0:
                raise SchemaValidationError(
                    f"{table_label} column '{col_name}' contains null values."
                )
        try:
            casted = data.cast(target_schema, safe=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as exc:
            raise SchemaValidationError(
                f"Failed to cast {table_label} Table to Arrow schema: {exc}"
            ) from exc
        return cast(pa.Table, casted)

    raise SchemaValidationError(
        f"{table_label} expects a pyarrow.Table or pandas.DataFrame, got {type(data)}."
    )


def coerce_gt_bev_table(
    data: pa.Table | pd.DataFrame,
    *,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
    allow_empty: bool = False,
) -> pa.Table:
    """Safely coerce DataFrame/Table into canonical gt_bev Arrow types and validate."""
    table = _coerce_dataframe_or_table(data, GT_BEV_ARROW_SCHEMA, "gt_bev")
    return validate_gt_bev_table(
        table, buffer_gap_frames=buffer_gap_frames, allow_empty=allow_empty
    )


def coerce_det_cache_table(
    data: pa.Table | pd.DataFrame,
    *,
    gt_table: pa.Table | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    allow_empty: bool = True,
) -> pa.Table:
    """Safely coerce DataFrame/Table into canonical det_cache Arrow types and validate."""
    table = _coerce_dataframe_or_table(data, DET_CACHE_ARROW_SCHEMA, "det_cache")
    return validate_det_cache_table(
        table,
        gt_table=gt_table,
        image_width=image_width,
        image_height=image_height,
        allow_empty=allow_empty,
    )


def write_gt_bev_parquet(
    target_path: Path | str,
    table: pa.Table,
    *,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
    check_disk: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Validate gt_bev table and write Snappy Parquet atomically with SSD space guard."""
    validated = validate_gt_bev_table(table, buffer_gap_frames=buffer_gap_frames)
    target = Path(target_path)
    with atomic_temp_path(target, check_disk=check_disk, min_free_gb=min_free_gb) as tmp_path:
        pq.write_table(validated, str(tmp_path), compression="snappy")
    return target


def read_gt_bev_parquet(
    source_path: Path | str,
    *,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
) -> pa.Table:
    """Read and strictly validate gt_bev.parquet from disk."""
    table = cast(pa.Table, pq.read_table(Path(source_path)))
    return validate_gt_bev_table(table, buffer_gap_frames=buffer_gap_frames)


def write_det_cache_parquet(
    target_path: Path | str,
    table: pa.Table,
    *,
    gt_table: pa.Table | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    check_disk: bool = True,
    min_free_gb: float = MIN_FREE_DISK_GB,
) -> Path:
    """Validate det_cache filename & schema, then write Snappy Parquet atomically."""
    parse_det_cache_filename(target_path)
    validated = validate_det_cache_table(
        table,
        gt_table=gt_table,
        image_width=image_width,
        image_height=image_height,
    )
    target = Path(target_path)
    with atomic_temp_path(target, check_disk=check_disk, min_free_gb=min_free_gb) as tmp_path:
        pq.write_table(validated, str(tmp_path), compression="snappy")
    return target


def read_det_cache_parquet(
    source_path: Path | str,
    *,
    gt_table: pa.Table | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
) -> pa.Table:
    """Validate det_cache filename, read Parquet from disk, and verify schema & invariants."""
    parse_det_cache_filename(source_path)
    table = cast(pa.Table, pq.read_table(Path(source_path)))
    return validate_det_cache_table(
        table,
        gt_table=gt_table,
        image_width=image_width,
        image_height=image_height,
    )


__all__ = [
    "DET_CACHE_ARROW_SCHEMA",
    "GT_BEV_ARROW_SCHEMA",
    "build_det_cache_filename",
    "coerce_det_cache_table",
    "coerce_gt_bev_table",
    "parse_det_cache_filename",
    "read_det_cache_parquet",
    "validate_composite_join_keys",
    "validate_det_cache_table",
    "validate_gt_bev_table",
    "write_det_cache_parquet",
    "write_gt_bev_parquet",
]
