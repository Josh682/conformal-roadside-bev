"""Data ingestion, TUMTraf 3D annotation parsing, RAM weather degradation, and Parquet I/O."""

from __future__ import annotations

from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    GT_BEV_ARROW_SCHEMA,
    build_det_cache_filename,
    coerce_det_cache_table,
    coerce_gt_bev_table,
    parse_det_cache_filename,
    read_det_cache_parquet,
    validate_composite_join_keys,
    validate_det_cache_table,
    validate_gt_bev_table,
    write_det_cache_parquet,
    write_gt_bev_parquet,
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
