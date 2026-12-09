"""CLI runner for decoupled 2D perception caching on Apple M1 MPS.

Runs YOLO11 + ByteTrack across TruckV2X ``roadside/*_camera0.jpg`` frames
with on-the-fly in-memory Albumentations weather degradation and writes
validated ``data/processed/det_cache_{model}_{weather}.parquet`` caches.
"""

from __future__ import annotations

import argparse
import gc
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import pyarrow as pa
import torch

from src.config import load_camera_config, load_experiments_config
from src.contracts import (
    MIN_FREE_DISK_GB,
    VALID_DETECTOR_MODELS,
    VALID_WEATHERS,
    Detection2D,
    DetectorModelName,
    WeatherScenario,
)
from src.data_io.parquet_schema import (
    build_det_cache_filename,
    read_gt_bev_parquet,
    write_det_cache_parquet,
)
from src.data_io.truckv2x_parser import TRUCKV2X_DT_S, discover_truckv2x_scenarios
from src.exceptions import SchemaValidationError
from src.infra import check_free_disk_space, lock_random_seed
from src.perception.detector_tracker import (
    FrameInputSpec,
    LiveMPSDetectorTracker,
    build_frame_specs_from_gt,
    detections_to_det_cache_table,
    resolve_weights_path,
)

_CAMERA0_JPG_STEM_RE: Final[re.Pattern[str]] = re.compile(r"^([0-9]+)_camera0\.jpg$")


def build_frame_specs_from_raw(
    roadside_dirs_by_seq: Mapping[str, Path],
    *,
    dt_s: float = TRUCKV2X_DT_S,
) -> list[FrameInputSpec]:
    """Discover ordered ``*_camera0.jpg`` frames directly from raw ``roadside/`` dirs."""
    specs: list[FrameInputSpec] = []
    for seq_id in sorted(roadside_dirs_by_seq):
        roadside_dir = roadside_dirs_by_seq[seq_id]
        seq_specs: list[FrameInputSpec] = []
        for jpg_path in sorted(roadside_dir.glob("*_camera0.jpg")):
            match = _CAMERA0_JPG_STEM_RE.match(jpg_path.name)
            if match is None:
                continue
            fid = int(match.group(1))
            seq_specs.append(
                FrameInputSpec(
                    sequence_id=seq_id,
                    frame_id=fid,
                    timestamp_s=round(float(fid) * dt_s, 6),
                    image_path=jpg_path,
                    split=None,
                )
            )
        if not seq_specs:
            raise FileNotFoundError(
                f"No '*_camera0.jpg' frames found in roadside directory '{roadside_dir}'."
            )
        seq_specs.sort(key=lambda item: item.frame_id)
        specs.extend(seq_specs)
    return specs


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``scripts/03_run_perception_cache.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Run YOLO11 + ByteTrack on Apple M1 MPS with in-memory weather degradation "
            "and export decoupled det_cache_{model}_{weather}.parquet files."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/truckv2x"),
        help="Root directory containing TruckV2X roadside scenarios.",
    )
    parser.add_argument(
        "--gt-parquet",
        type=Path,
        default=Path("data/processed/gt_bev.parquet"),
        help="Validated gt_bev.parquet used for composite (sequence_id, frame_id) filtering.",
    )
    parser.add_argument(
        "--no-gt-filter",
        action="store_true",
        help="Run directly over all raw roadside/*_camera0.jpg frames without gt_bev.parquet.",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to experiments.yaml.",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=Path("configs/camera_truckv2x.yaml"),
        help="Path to camera_truckv2x.yaml.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional detector model subset (choices: yolo11n, yolo11s).",
    )
    parser.add_argument(
        "--weathers",
        nargs="*",
        default=None,
        help="Optional weather scenario subset (choices: clean, rain, fog, night).",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path("."),
        help="Directory to search for local {model}.pt weights before Ultralytics fallback.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for det_cache_{model}_{weather}.parquet files.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional explicit list of scenario sequence_ids to process.",
    )
    parser.add_argument(
        "--scenario-prefix",
        nargs="*",
        default=None,
        help="Optional scenario prefix filter (e.g. Town10_).",
    )
    parser.add_argument(
        "--device",
        choices=["mps", "cpu"],
        default=None,
        help="Inference device override (defaults to perception.device in experiments.yaml).",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=None,
        help="Detection confidence threshold override (defaults to experiments.yaml).",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GiB SSD free-space check (for isolated unit tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute MPS perception + RAM weather degradation and save Parquet caches."""
    args = build_arg_parser().parse_args(argv)
    exp_cfg = load_experiments_config(args.experiments_config)
    cam_cfg = load_camera_config(args.camera_config)

    check_disk = not bool(args.no_check_disk)
    if check_disk:
        check_free_disk_space(args.output_dir, min_free_gb=MIN_FREE_DISK_GB)

    models_list: tuple[DetectorModelName, ...]
    if args.models:
        for m in args.models:
            if m not in VALID_DETECTOR_MODELS:
                raise SchemaValidationError(
                    f"Invalid model {m!r}; expected one of {sorted(VALID_DETECTOR_MODELS)}."
                )
        models_list = cast(tuple[DetectorModelName, ...], tuple(args.models))
    else:
        models_list = exp_cfg.perception.models

    weathers_list: tuple[WeatherScenario, ...]
    if args.weathers:
        for w in args.weathers:
            if w not in VALID_WEATHERS:
                raise SchemaValidationError(
                    f"Invalid weather {w!r}; expected one of {sorted(VALID_WEATHERS)}."
                )
        weathers_list = cast(tuple[WeatherScenario, ...], tuple(args.weathers))
    else:
        weathers_list = exp_cfg.perception.weathers

    device = str(args.device if args.device is not None else exp_cfg.perception.device)
    conf_thresh = float(
        args.conf_thresh if args.conf_thresh is not None else exp_cfg.perception.conf_thresh
    )

    scenarios_filter = set(args.scenarios) if args.scenarios else None
    prefix_filter = tuple(args.scenario_prefix) if args.scenario_prefix else None
    discovered = discover_truckv2x_scenarios(
        args.raw_root,
        scenarios=scenarios_filter,
        scenario_prefixes=prefix_filter,
    )
    roadside_dirs = {ref.sequence_id: ref.roadside_dir for ref in discovered}

    gt_table: pa.Table | None = None
    if not args.no_gt_filter:
        gt_path = Path(args.gt_parquet)
        if not gt_path.is_file():
            raise FileNotFoundError(
                f"GT Parquet not found at '{gt_path}'. Run scripts/01_parse_dataset.py first "
                "or pass --no-gt-filter."
            )
        gt_table = read_gt_bev_parquet(gt_path, buffer_gap_frames=exp_cfg.buffer_gap_frames)
        frame_specs = build_frame_specs_from_gt(
            gt_table,
            roadside_dirs,
            scenarios=set(roadside_dirs.keys()),
        )
    else:
        frame_specs = build_frame_specs_from_raw(roadside_dirs)

    if not frame_specs:
        raise SchemaValidationError("No TruckV2X frames selected for perception caching.")

    for model_name in models_list:
        weights_ref = resolve_weights_path(model_name, args.weights_dir)
        for weather in weathers_list:
            lock_random_seed(exp_cfg.seed, lock_torch=True)
            tracker = LiveMPSDetectorTracker(
                weights_path=weights_ref,
                device=device,
                conf_thresh=conf_thresh,
                weather=weather,
                seed=exp_cfg.seed,
            )
            all_dets: list[Detection2D] = []
            try:
                for _fid, _ts, frame_dets in tracker.track_sequence(
                    frame_specs,
                    image_width=cam_cfg.image_width,
                    image_height=cam_cfg.image_height,
                    reset_on_split_change=True,
                ):
                    all_dets.extend(frame_dets)
            finally:
                tracker.reset_sequence()
                del tracker
                gc.collect()
                if hasattr(torch, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()

            det_table = detections_to_det_cache_table(
                all_dets,
                gt_table=gt_table,
                image_width=cam_cfg.image_width,
                image_height=cam_cfg.image_height,
                allow_empty=True,
            )
            out_path = Path(args.output_dir) / build_det_cache_filename(model_name, weather)
            write_det_cache_parquet(
                out_path,
                det_table,
                gt_table=gt_table,
                image_width=cam_cfg.image_width,
                image_height=cam_cfg.image_height,
                check_disk=check_disk,
            )

            n_tracked = sum(1 for det in all_dets if det.track_id >= 0)
            n_trunc = sum(1 for det in all_dets if det.is_truncated)
            size_kb = out_path.stat().st_size / 1024.0
            print(
                f"[perception-cache] Saved {out_path} ({det_table.num_rows} rows, "
                f"{size_kb:.1f} KiB) | model={model_name} | weather={weather} | "
                f"device={device} | frames={len(frame_specs)} | "
                f"tracked={n_tracked}/{len(all_dets)} | truncated={n_trunc}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
