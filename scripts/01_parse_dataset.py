"""CLI entrypoint to extract (optional) and parse TruckV2X roadside data into gt_bev.parquet."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from src.config import load_camera_config, load_experiments_config
from src.contracts import BEV_X_ABS_MAX_M
from src.data_io.parquet_schema import write_gt_bev_parquet
from src.data_io.truckv2x_extractor import (
    extract_roadside_from_url,
    extract_roadside_from_zip,
)
from src.data_io.truckv2x_parser import SplitMode, parse_truckv2x_dataset
from src.infra import lock_random_seed


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts/01_parse_dataset.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Parse TruckV2X roadside/*.yaml annotations into validated "
            "data/processed/gt_bev.parquet with anti-leakage splits."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("data/raw/truckv2x"),
        help="Root directory containing TruckV2X roadside scenarios.",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=Path("configs/experiments.yaml"),
        help="Path to experiments.yaml (seed, split_ratios, buffer_gap_frames).",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=Path("configs/camera_truckv2x.yaml"),
        help="Path to camera_truckv2x.yaml (image dimensions & BEV bounds).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/gt_bev.parquet"),
        help="Output Parquet path for validated ground-truth BEV annotations.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["chronological", "scenario"],
        default="chronological",
        help="Leakage-free split mode: intra-sequence chronological or train/val/test scenario.",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional explicit list of scenario IDs (e.g. Town10_9 Town10_10).",
    )
    parser.add_argument(
        "--scenario-prefix",
        nargs="*",
        default=None,
        help="Optional scenario prefix filter (e.g. Town10_).",
    )
    parser.add_argument(
        "--allow-scenario-fallback",
        action="store_true",
        help="Fallback to scenario split if a sequence is shorter than 2*buffer + 90 frames.",
    )
    parser.add_argument(
        "--extract-zip",
        nargs="+",
        type=Path,
        default=None,
        help="Optional local TruckV2X .zip archive(s) to selectively extract roadside/ from.",
    )
    parser.add_argument(
        "--extract-url",
        nargs="+",
        type=str,
        default=None,
        help=(
            "Optional remote TruckV2X .zip URL(s) to selectively stream via HTTP Range "
            "requests (e.g. multiple scenario zips from XieTenghu1/TruckV2X)."
        ),
    )
    parser.add_argument(
        "--extract-default-split",
        choices=["train", "val", "test"],
        default=None,
        help="Optional split prefix assigned when extracted archive omits train/val/test.",
    )
    parser.add_argument(
        "--delete-zip-after",
        action="store_true",
        help="Delete --extract-zip immediately after selective extraction.",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GiB SSD free-space check (for isolated unit tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run selective extraction (if requested) and parse TruckV2X into ``gt_bev.parquet``."""
    args = build_arg_parser().parse_args(argv)
    exp_cfg = load_experiments_config(args.experiments_config)
    cam_cfg = load_camera_config(args.camera_config)
    lock_random_seed(exp_cfg.seed, lock_torch=False)

    check_disk = not bool(args.no_check_disk)
    scenarios_filter = set(args.scenarios) if args.scenarios else None
    prefix_filter = tuple(args.scenario_prefix) if args.scenario_prefix else None

    if args.extract_zip is not None and args.extract_url is not None:
        raise ValueError("Provide at most one of --extract-zip or --extract-url.")

    if args.extract_zip is not None:
        for zip_item in args.extract_zip:
            ext_summary = extract_roadside_from_zip(
                zip_item,
                args.raw_root,
                default_split=args.extract_default_split,
                scenarios=scenarios_filter,
                scenario_prefixes=prefix_filter,
                delete_zip_after=bool(args.delete_zip_after),
                check_disk=check_disk,
            )
            print(
                f"[extract-zip] Extracted {ext_summary.extracted_files} roadside files "
                f"from '{zip_item}' ({ext_summary.total_bytes_written / (1024 * 1024):.2f} MiB), "
                f"scenarios={list(ext_summary.scenarios)}, skipped={ext_summary.skipped_files}, "
                f"deleted_zip={ext_summary.deleted_zip}"
            )
    elif args.extract_url is not None:
        for url_item in args.extract_url:
            ext_summary = extract_roadside_from_url(
                url_item,
                args.raw_root,
                default_split=args.extract_default_split,
                scenarios=scenarios_filter,
                scenario_prefixes=prefix_filter,
                check_disk=check_disk,
            )
            print(
                f"[extract-url] Stream-extracted {ext_summary.extracted_files} roadside files "
                f"from '{url_item}' ({ext_summary.total_bytes_written / (1024 * 1024):.2f} MiB), "
                f"scenarios={list(ext_summary.scenarios)}, skipped={ext_summary.skipped_files}"
            )

    result = parse_truckv2x_dataset(
        args.raw_root,
        split_mode=cast(SplitMode, args.split_mode),
        scenarios=scenarios_filter,
        scenario_prefixes=prefix_filter,
        split_ratios=exp_cfg.split_ratios,
        buffer_gap_frames=exp_cfg.buffer_gap_frames,
        allow_scenario_fallback=bool(args.allow_scenario_fallback),
        image_width=cam_cfg.image_width,
        image_height=cam_cfg.image_height,
        x_abs_max_m=BEV_X_ABS_MAX_M,
        y_max_m=cam_cfg.bev_bounds.y_max,
    )

    out_path = write_gt_bev_parquet(
        args.output,
        result.table,
        buffer_gap_frames=exp_cfg.buffer_gap_frames,
        check_disk=check_disk,
    )

    stats = result.stats
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[parse] Saved {out_path} ({stats.total_rows} rows, {size_kb:.1f} KiB) | "
        f"scenarios={list(stats.scenarios_parsed)} | "
        f"frames_scanned={stats.total_frames_scanned} | "
        f"dropped_buffer={stats.dropped_buffer_frames} | "
        f"splits={stats.split_row_counts} | "
        f"filtered_fov_or_bounds={stats.filtered_out_of_bounds_or_fov} | "
        f"ignored_classes={stats.ignored_unknown_classes}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
