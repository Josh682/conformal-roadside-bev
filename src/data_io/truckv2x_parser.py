"""TruckV2X 3D roadside YAML parser, CARLA-to-RSU-BEV transformer, and split builder.

Implements Stage 3 M3.1 data ingestion according to:
- docs/specs/01-data-schema-and-caching.md (Section 1.2, 1.3, 2, 3.1)
- AGENTS.md System Invariants #2, #4, #5, and #7
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import yaml

from src.config import SplitRatiosConfig
from src.contracts import (
    BEV_X_ABS_MAX_M,
    BEV_Y_MAX_M,
    HOMOGENEOUS_W_EPS,
    MIN_BUFFER_GAP_FRAMES,
    SplitName,
    normalize_truckv2x_class,
)
from src.data_io.parquet_schema import GT_BEV_ARROW_SCHEMA, coerce_gt_bev_table
from src.exceptions import (
    InsufficientSequenceLengthError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)

TRUCKV2X_HZ: Final[float] = 10.0
TRUCKV2X_DT_S: Final[float] = 1.0 / TRUCKV2X_HZ
DEFAULT_IMAGE_WIDTH_PX: Final[int] = 800
DEFAULT_IMAGE_HEIGHT_PX: Final[int] = 600
MIN_CHRONOLOGICAL_BODY_FRAMES: Final[int] = 90
OFFICIAL_TO_INTERNAL_SPLIT: Final[Mapping[str, SplitName]] = {
    "train": "dev",
    "val": "cal",
    "test": "test",
}

SplitMode = Literal["chronological", "scenario"]

_YAML_LOADER: Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@dataclass(frozen=True, slots=True)
class TruckV2XScenarioRef:
    """Discovered TruckV2X ``roadside/`` scenario directory."""

    sequence_id: str
    roadside_dir: Path
    official_split: Literal["train", "val", "test"] | None


@dataclass(frozen=True, slots=True)
class TruckV2XParseStats:
    """Summary counts emitted by :func:`parse_truckv2x_dataset`."""

    scenarios_parsed: tuple[str, ...]
    total_frames_scanned: int
    dropped_buffer_frames: int
    total_rows: int
    filtered_out_of_bounds_or_fov: int
    ignored_unknown_classes: int
    split_row_counts: dict[SplitName, int]


@dataclass(frozen=True, slots=True)
class TruckV2XParseResult:
    """Validated Arrow GT table alongside deterministic parsing diagnostics."""

    table: pa.Table
    stats: TruckV2XParseStats


def _require_finite_vector(
    raw: object,
    expected_len: int,
    field_name: str,
) -> npt.NDArray[np.float64]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise SchemaValidationError(f"'{field_name}' must be a sequence of length {expected_len}.")
    if len(raw) != expected_len:
        raise SchemaValidationError(
            f"'{field_name}' must have length {expected_len}, got {len(raw)}."
        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"'{field_name}' must contain numeric values.") from exc
    if not np.all(np.isfinite(arr)):
        raise SchemaValidationError(f"'{field_name}' contains non-finite values.")
    return arr


def _require_matrix(
    raw: object,
    shape: tuple[int, int],
    field_name: str,
) -> npt.NDArray[np.float64]:
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SchemaValidationError(f"'{field_name}' must be a {shape} numeric matrix.") from exc
    if arr.shape != shape or not np.all(np.isfinite(arr)):
        raise SchemaValidationError(
            f"'{field_name}' must be a finite {shape} matrix, got shape {arr.shape}."
        )
    return arr


def ue4_rotation_matrix(
    roll_deg: float, yaw_deg: float, pitch_deg: float
) -> npt.NDArray[np.float64]:
    """Build the 3x3 CARLA/UE4 extrinsic body-to-world rotation matrix from degrees."""
    r, y, p = np.deg2rad([float(roll_deg), float(yaw_deg), float(pitch_deg)])
    cr, sr = math.cos(float(r)), math.sin(float(r))
    cy, sy = math.cos(float(y)), math.sin(float(y))
    cp, sp = math.cos(float(p)), math.sin(float(p))
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def compute_rsu_bev_basis(
    extrinsic_c2w: npt.ArrayLike,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract horizontal RSU origin ``c_xy``, right axis ``r_hat``, and forward axis ``f_hat``.

    Matches 01-data-schema-and-caching.md Section 1.2 Rule 3:
    ``f_hat = normalize(T[0:2, 0])``, ``r_hat = normalize(T[0:2, 1])``, ``c_xy = T[0:2, 3]``.
    """
    mat = _require_matrix(extrinsic_c2w, (4, 4), "camera0.extrinsic")
    origin_xy = mat[:2, 3].copy()
    fwd_raw = mat[:2, 0].copy()
    right_raw = mat[:2, 1].copy()

    fwd_norm = float(np.linalg.norm(fwd_raw))
    right_norm = float(np.linalg.norm(right_raw))
    if fwd_norm <= 1e-9 or right_norm <= 1e-9:
        raise SchemaValidationError(
            "Degenerate camera0.extrinsic: horizontal forward/right basis norm is near zero."
        )
    return origin_xy, right_raw / right_norm, fwd_raw / fwd_norm


def correct_world_footprint_center_xy(
    location_xy: Sequence[float] | npt.NDArray[np.float64],
    center_xy: Sequence[float] | npt.NDArray[np.float64],
    yaw_deg: float,
) -> tuple[float, float]:
    """Rotate local ``center[:2]`` by ``yaw_deg`` and add to world ``location[:2]``.

    Crucial for ``ego_trailer``, whose ``location`` sits at the hitch point while the
    body centroid lies at longitudinal offset ``center ≈ 6.59 m``.
    """
    if not math.isfinite(float(yaw_deg)):
        raise SchemaValidationError(f"'yaw_deg' must be finite, got {yaw_deg!r}.")
    psi = math.radians(float(yaw_deg))
    cos_p = math.cos(psi)
    sin_p = math.sin(psi)
    cx = float(center_xy[0])
    cy = float(center_xy[1])
    px = float(location_xy[0]) + cos_p * cx - sin_p * cy
    py = float(location_xy[1]) + sin_p * cx + cos_p * cy
    return px, py


def project_world_point_to_camera_uv(
    world_xyz: Sequence[float] | npt.NDArray[np.float64],
    extrinsic_w2c: npt.ArrayLike,
    intrinsic_k: npt.ArrayLike,
) -> tuple[float, float, float]:
    """Project a 3D CARLA world point into OpenCV pixel ``(u, v)`` and depth ``z_cv``."""
    w2c = _require_matrix(extrinsic_w2c, (4, 4), "extrinsic_w2c")
    k_mat = _require_matrix(intrinsic_k, (3, 3), "camera0.intrinsic")
    pt_h = np.array(
        [float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2]), 1.0],
        dtype=np.float64,
    )
    pt_ue = (w2c @ pt_h)[:3]
    # UE4 (X fwd, Y right, Z up) -> OpenCV (x right, y down, z fwd)
    pt_cv = np.array([float(pt_ue[1]), -float(pt_ue[2]), float(pt_ue[0])], dtype=np.float64)
    z_cv = float(pt_cv[2])
    if not math.isfinite(z_cv) or z_cv <= HOMOGENEOUS_W_EPS:
        return math.nan, math.nan, z_cv

    uv_hom = k_mat @ pt_cv
    u_px = float(uv_hom[0] / z_cv)
    v_px = float(uv_hom[1] / z_cv)
    return u_px, v_px, z_cv


def parse_frame_id_from_yaml_path(yaml_path: Path) -> int:
    """Extract non-negative integer ``frame_id`` from a ``{frame_id}.yaml`` filename."""
    stem = yaml_path.stem
    if not stem.isdigit():
        raise SchemaValidationError(
            f"TruckV2X frame YAML filename must have numeric stem, got '{yaml_path.name}'."
        )
    return int(stem)


def assign_chronological_splits(
    frame_ids: Sequence[int],
    *,
    split_ratios: SplitRatiosConfig | None = None,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
) -> tuple[dict[int, SplitName], int]:
    """Assign leakage-free chronological ``dev / cal / test`` splits for one sequence.

    Enforces System Invariant #2:
    - Requires ``N >= 2 * B + 90`` (150 frames when ``B = 30``), otherwise raises
      :class:`InsufficientSequenceLengthError`.
    - Drops exactly ``B`` buffer frames between ``dev -> cal`` and ``cal -> test``.
    - Never emits ``"buffer"`` in the returned mapping.
    """
    if isinstance(buffer_gap_frames, bool) or not isinstance(buffer_gap_frames, int):
        raise SchemaValidationError("'buffer_gap_frames' must be an integer.")
    if buffer_gap_frames < MIN_BUFFER_GAP_FRAMES:
        raise SchemaValidationError(
            f"System Invariant #2 requires buffer_gap_frames >= {MIN_BUFFER_GAP_FRAMES}, "
            f"got {buffer_gap_frames}."
        )

    ratios = split_ratios or SplitRatiosConfig(dev=0.30, cal=0.35, test=0.35)
    ordered_frames = list(frame_ids)
    for idx in range(1, len(ordered_frames)):
        if ordered_frames[idx] <= ordered_frames[idx - 1]:
            raise NonMonotonicTimestampError(
                f"Frame IDs must be strictly increasing, got {ordered_frames[idx]} "
                f"after {ordered_frames[idx - 1]}."
            )

    n_total = len(ordered_frames)
    min_required = 2 * buffer_gap_frames + MIN_CHRONOLOGICAL_BODY_FRAMES
    if n_total < min_required:
        raise InsufficientSequenceLengthError(
            f"Sequence length N={n_total} is below minimum {min_required} frames "
            f"(2 * {buffer_gap_frames} + {MIN_CHRONOLOGICAL_BODY_FRAMES}) for chronological split."
        )

    n_eff = n_total - 2 * buffer_gap_frames
    n_dev = math.floor(ratios.dev * n_eff)
    n_cal = math.floor(ratios.cal * n_eff)
    test_start = n_dev + 2 * buffer_gap_frames + n_cal
    n_test = n_total - test_start

    if n_dev < 1 or n_cal < 1 or n_test < 1:
        raise InsufficientSequenceLengthError(
            f"Chronological split produced empty partition for N={n_total}: "
            f"dev={n_dev}, cal={n_cal}, test={n_test}."
        )

    frame_to_split: dict[int, SplitName] = {}
    for fid in ordered_frames[:n_dev]:
        frame_to_split[fid] = "dev"
    cal_start = n_dev + buffer_gap_frames
    cal_end = cal_start + n_cal
    for fid in ordered_frames[cal_start:cal_end]:
        frame_to_split[fid] = "cal"
    for fid in ordered_frames[test_start:]:
        frame_to_split[fid] = "test"

    dropped_buffer = 2 * buffer_gap_frames
    assert "buffer" not in frame_to_split.values()
    return frame_to_split, dropped_buffer


def discover_truckv2x_scenarios(
    raw_root: Path | str,
    *,
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
) -> list[TruckV2XScenarioRef]:
    """Discover TruckV2X ``roadside/`` directories under official or flat layouts.

    Supports both:
    - ``raw_root/{train,val,test}/{scenario_id}/roadside/``
    - ``raw_root/{scenario_id}/roadside/``
    """
    root = Path(raw_root)
    if not root.is_dir():
        raise FileNotFoundError(f"TruckV2X raw root directory not found: '{root}'.")

    discovered: dict[str, TruckV2XScenarioRef] = {}
    for roadside_dir in sorted(root.rglob("roadside")):
        if not roadside_dir.is_dir():
            continue
        rel_parts = roadside_dir.relative_to(root).parts
        if len(rel_parts) == 2:
            scenario_id, _ = rel_parts
            official_split: Literal["train", "val", "test"] | None = None
        elif len(rel_parts) == 3 and rel_parts[0] in OFFICIAL_TO_INTERNAL_SPLIT:
            official_split = cast(Literal["train", "val", "test"], rel_parts[0])
            scenario_id = rel_parts[1]
        else:
            continue

        if scenarios is not None and scenario_id not in scenarios:
            continue
        if scenario_prefixes is not None and not any(
            scenario_id.startswith(prefix) for prefix in scenario_prefixes
        ):
            continue

        if scenario_id in discovered:
            raise SchemaValidationError(
                f"Duplicate scenario sequence_id '{scenario_id}' discovered at "
                f"'{roadside_dir}' and '{discovered[scenario_id].roadside_dir}'."
            )
        discovered[scenario_id] = TruckV2XScenarioRef(
            sequence_id=scenario_id,
            roadside_dir=roadside_dir,
            official_split=official_split,
        )

    if not discovered:
        raise FileNotFoundError(
            f"No TruckV2X 'roadside/' scenario directories found under '{root}'."
        )

    return [discovered[key] for key in sorted(discovered)]


def _parse_single_frame_yaml(
    yaml_path: Path,
    *,
    sequence_id: str,
    frame_id: int,
    timestamp_s: float,
    split_label: SplitName,
    image_width: int,
    image_height: int,
    x_abs_max_m: float,
    y_max_m: float,
) -> tuple[list[dict[str, Any]], int, int]:
    """Parse one TruckV2X ``roadside/{frame_id}.yaml`` into canonical GT row dicts."""
    raw_text = yaml_path.read_text(encoding="utf-8")
    try:
        payload = yaml.load(raw_text, Loader=_YAML_LOADER)
    except yaml.YAMLError as exc:
        raise SchemaValidationError(f"Failed to parse YAML '{yaml_path}': {exc}") from exc

    if not isinstance(payload, Mapping) or "camera0" not in payload:
        raise SchemaValidationError(
            f"TruckV2X YAML '{yaml_path}' must be a mapping containing 'camera0'."
        )
    cam0 = payload["camera0"]
    if not isinstance(cam0, Mapping):
        raise SchemaValidationError(f"'camera0' in '{yaml_path}' must be a mapping.")

    ext_c2w = _require_matrix(cam0.get("extrinsic"), (4, 4), "camera0.extrinsic")
    intrinsic_k = _require_matrix(cam0.get("intrinsic"), (3, 3), "camera0.intrinsic")
    try:
        ext_w2c = np.linalg.inv(ext_c2w)
    except np.linalg.LinAlgError as exc:
        raise SchemaValidationError(
            f"Singular camera0.extrinsic in '{yaml_path}'."
        ) from exc

    origin_xy, right_hat, fwd_hat = compute_rsu_bev_basis(ext_c2w)

    raw_objects = payload.get("object")
    if raw_objects is None:
        return [], 0, 0
    if not isinstance(raw_objects, Mapping):
        raise SchemaValidationError(f"'object' in '{yaml_path}' must be a mapping or null.")

    rows: list[dict[str, Any]] = []
    filtered_out = 0
    ignored_classes = 0

    for raw_track_id, obj in raw_objects.items():
        if not isinstance(obj, Mapping):
            raise SchemaValidationError(
                f"Object entry '{raw_track_id}' in '{yaml_path}' must be a mapping."
            )
        gt_track_id = str(raw_track_id).strip()
        if not gt_track_id:
            raise SchemaValidationError(f"Empty gt_track_id in '{yaml_path}'.")

        class_name = normalize_truckv2x_class(obj.get("type"))
        if class_name is None:
            ignored_classes += 1
            continue

        loc = _require_finite_vector(obj.get("location"), 3, f"object[{gt_track_id}].location")
        cen = _require_finite_vector(obj.get("center"), 3, f"object[{gt_track_id}].center")
        ext = _require_finite_vector(obj.get("extent"), 3, f"object[{gt_track_id}].extent")
        angle = _require_finite_vector(obj.get("angle"), 3, f"object[{gt_track_id}].angle")
        speed = _require_finite_vector(obj.get("speed"), 3, f"object[{gt_track_id}].speed")

        px_world, py_world = correct_world_footprint_center_xy(
            loc[:2], cen[:2], float(angle[1])
        )
        delta_xy = np.array([px_world - float(origin_xy[0]), py_world - float(origin_xy[1])])
        gt_x_m = float(np.dot(delta_xy, right_hat))
        gt_y_m = float(np.dot(delta_xy, fwd_hat))

        if not (0.0 <= gt_y_m <= y_max_m) or abs(gt_x_m) > x_abs_max_m:
            filtered_out += 1
            continue

        rot_obj = ue4_rotation_matrix(float(angle[0]), float(angle[1]), float(angle[2]))
        local_bottom = np.array([float(cen[0]), float(cen[1]), float(cen[2]) - float(ext[2])])
        bottom_world = loc + rot_obj @ local_bottom
        u_px, v_px, z_cv = project_world_point_to_camera_uv(
            (px_world, py_world, float(bottom_world[2])),
            ext_w2c,
            intrinsic_k,
        )
        if (
            not math.isfinite(z_cv)
            or z_cv <= 0.0
            or not math.isfinite(u_px)
            or not math.isfinite(v_px)
            or not (0.0 <= u_px <= float(image_width))
            or not (0.0 <= v_px <= float(image_height))
        ):
            filtered_out += 1
            continue

        gt_vx_ms = float(np.dot(speed[:2], right_hat))
        gt_vy_ms = float(np.dot(speed[:2], fwd_hat))
        rows.append(
            {
                "sequence_id": sequence_id,
                "frame_id": frame_id,
                "timestamp_s": timestamp_s,
                "gt_track_id": gt_track_id,
                "class_name": class_name,
                "gt_x_m": float(np.float32(gt_x_m)),
                "gt_y_m": float(np.float32(gt_y_m)),
                "gt_vx_ms": float(np.float32(gt_vx_ms)),
                "gt_vy_ms": float(np.float32(gt_vy_ms)),
                "split": split_label,
            }
        )

    return rows, filtered_out, ignored_classes


def parse_truckv2x_scenario(
    scenario: TruckV2XScenarioRef | Path | str,
    *,
    sequence_id: str | None = None,
    split_mode: SplitMode = "chronological",
    official_split: Literal["train", "val", "test"] | None = None,
    split_ratios: SplitRatiosConfig | None = None,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
    allow_scenario_fallback: bool = False,
    image_width: int = DEFAULT_IMAGE_WIDTH_PX,
    image_height: int = DEFAULT_IMAGE_HEIGHT_PX,
    x_abs_max_m: float = BEV_X_ABS_MAX_M,
    y_max_m: float = BEV_Y_MAX_M,
    dt_s: float = TRUCKV2X_DT_S,
    require_images: bool = True,
) -> tuple[list[dict[str, Any]], int, int, int, int]:
    """Parse one TruckV2X ``roadside/`` directory into sorted GT row dicts."""
    if isinstance(scenario, TruckV2XScenarioRef):
        roadside_dir = scenario.roadside_dir
        seq_id = sequence_id or scenario.sequence_id
        eff_official_split = official_split or scenario.official_split
    else:
        roadside_dir = Path(scenario)
        seq_id = sequence_id or roadside_dir.parent.name
        eff_official_split = official_split

    if not seq_id or not seq_id.strip():
        raise SchemaValidationError("'sequence_id' must be non-empty.")
    if not roadside_dir.is_dir():
        raise FileNotFoundError(f"TruckV2X roadside directory not found: '{roadside_dir}'.")
    if dt_s <= 0.0 or not math.isfinite(dt_s):
        raise SchemaValidationError(f"'dt_s' must be finite and > 0, got {dt_s!r}.")

    yaml_files = sorted(roadside_dir.glob("*.yaml"))
    if not yaml_files:
        raise FileNotFoundError(f"No frame YAML files found in '{roadside_dir}'.")

    frame_entries: list[tuple[int, Path]] = []
    seen_fids: set[int] = set()
    for yf in yaml_files:
        fid = parse_frame_id_from_yaml_path(yf)
        if fid in seen_fids:
            raise SchemaValidationError(f"Duplicate frame_id={fid} in '{roadside_dir}'.")
        seen_fids.add(fid)
        if require_images:
            img_path = roadside_dir / f"{yf.stem}_camera0.jpg"
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Missing paired camera0 RGB frame '{img_path}' for '{yf.name}'."
                )
        frame_entries.append((fid, yf))

    frame_entries.sort(key=lambda pair: pair[0])
    ordered_fids = [fid for fid, _ in frame_entries]

    frame_to_split: dict[int, SplitName]
    dropped_buffer = 0
    if split_mode == "chronological":
        try:
            frame_to_split, dropped_buffer = assign_chronological_splits(
                ordered_fids,
                split_ratios=split_ratios,
                buffer_gap_frames=buffer_gap_frames,
            )
        except InsufficientSequenceLengthError:
            if (
                allow_scenario_fallback
                and eff_official_split is not None
                and eff_official_split in OFFICIAL_TO_INTERNAL_SPLIT
            ):
                mapped_split = OFFICIAL_TO_INTERNAL_SPLIT[eff_official_split]
                frame_to_split = dict.fromkeys(ordered_fids, mapped_split)
            else:
                raise
    elif split_mode == "scenario":
        if eff_official_split is None or eff_official_split not in OFFICIAL_TO_INTERNAL_SPLIT:
            raise SchemaValidationError(
                f"Scenario split mode requires scenario '{seq_id}' to reside under "
                "'train/', 'val/', or 'test/' (or provide official_split explicitly)."
            )
        mapped_split = OFFICIAL_TO_INTERNAL_SPLIT[eff_official_split]
        frame_to_split = dict.fromkeys(ordered_fids, mapped_split)
    else:
        raise SchemaValidationError(
            f"Unsupported split_mode '{split_mode}'. Expected 'chronological' or 'scenario'."
        )

    all_rows: list[dict[str, Any]] = []
    filtered_total = 0
    ignored_total = 0

    for fid, yf in frame_entries:
        split_label = frame_to_split.get(fid)
        if split_label is None:
            # Dropped buffer frame (System Invariant #2)
            continue
        timestamp_s = round(float(fid) * dt_s, 6)
        frame_rows, n_filt, n_ign = _parse_single_frame_yaml(
            yf,
            sequence_id=seq_id,
            frame_id=fid,
            timestamp_s=timestamp_s,
            split_label=split_label,
            image_width=image_width,
            image_height=image_height,
            x_abs_max_m=x_abs_max_m,
            y_max_m=y_max_m,
        )
        all_rows.extend(frame_rows)
        filtered_total += n_filt
        ignored_total += n_ign

    return all_rows, len(frame_entries), dropped_buffer, filtered_total, ignored_total


def parse_truckv2x_dataset(
    raw_root: Path | str,
    *,
    split_mode: SplitMode = "chronological",
    scenarios: Collection[str] | None = None,
    scenario_prefixes: Sequence[str] | None = None,
    split_ratios: SplitRatiosConfig | None = None,
    buffer_gap_frames: int = MIN_BUFFER_GAP_FRAMES,
    allow_scenario_fallback: bool = False,
    image_width: int = DEFAULT_IMAGE_WIDTH_PX,
    image_height: int = DEFAULT_IMAGE_HEIGHT_PX,
    x_abs_max_m: float = BEV_X_ABS_MAX_M,
    y_max_m: float = BEV_Y_MAX_M,
    dt_s: float = TRUCKV2X_DT_S,
    require_images: bool = True,
) -> TruckV2XParseResult:
    """Parse discovered TruckV2X scenarios into a validated ``gt_bev`` Arrow table."""
    refs = discover_truckv2x_scenarios(
        raw_root,
        scenarios=scenarios,
        scenario_prefixes=scenario_prefixes,
    )

    rows: list[dict[str, Any]] = []
    frames_scanned = 0
    dropped_buffer_total = 0
    filtered_total = 0
    ignored_total = 0

    for ref in refs:
        seq_rows, n_frames, n_buf, n_filt, n_ign = parse_truckv2x_scenario(
            ref,
            split_mode=split_mode,
            split_ratios=split_ratios,
            buffer_gap_frames=buffer_gap_frames,
            allow_scenario_fallback=allow_scenario_fallback,
            image_width=image_width,
            image_height=image_height,
            x_abs_max_m=x_abs_max_m,
            y_max_m=y_max_m,
            dt_s=dt_s,
            require_images=require_images,
        )
        rows.extend(seq_rows)
        frames_scanned += n_frames
        dropped_buffer_total += n_buf
        filtered_total += n_filt
        ignored_total += n_ign

    if not rows:
        raise SchemaValidationError(
            "Parsed TruckV2X scenarios produced 0 valid in-FOV BEV ground-truth rows."
        )

    rows.sort(key=lambda r: (str(r["sequence_id"]), int(r["frame_id"]), str(r["gt_track_id"])))
    df = pd.DataFrame(rows, columns=list(GT_BEV_ARROW_SCHEMA.names))
    assert "buffer" not in set(df["split"].unique())
    table = coerce_gt_bev_table(df, buffer_gap_frames=buffer_gap_frames, allow_empty=False)

    split_series = df["split"].value_counts().to_dict()
    split_counts: dict[SplitName, int] = {
        "dev": int(split_series.get("dev", 0)),
        "cal": int(split_series.get("cal", 0)),
        "test": int(split_series.get("test", 0)),
    }
    stats = TruckV2XParseStats(
        scenarios_parsed=tuple(ref.sequence_id for ref in refs),
        total_frames_scanned=frames_scanned,
        dropped_buffer_frames=dropped_buffer_total,
        total_rows=table.num_rows,
        filtered_out_of_bounds_or_fov=filtered_total,
        ignored_unknown_classes=ignored_total,
        split_row_counts=split_counts,
    )
    return TruckV2XParseResult(table=table, stats=stats)


__all__ = [
    "DEFAULT_IMAGE_HEIGHT_PX",
    "DEFAULT_IMAGE_WIDTH_PX",
    "MIN_CHRONOLOGICAL_BODY_FRAMES",
    "OFFICIAL_TO_INTERNAL_SPLIT",
    "TRUCKV2X_DT_S",
    "TRUCKV2X_HZ",
    "SplitMode",
    "TruckV2XParseResult",
    "TruckV2XParseStats",
    "TruckV2XScenarioRef",
    "assign_chronological_splits",
    "compute_rsu_bev_basis",
    "correct_world_footprint_center_xy",
    "discover_truckv2x_scenarios",
    "parse_frame_id_from_yaml_path",
    "parse_truckv2x_dataset",
    "parse_truckv2x_scenario",
    "project_world_point_to_camera_uv",
    "ue4_rotation_matrix",
]
