"""2D object detection, ByteTrack wrapper, and decoupled Parquet perception sources."""

from __future__ import annotations

from src.perception.detector_tracker import (
    DEFAULT_CONF_THRESH,
    DEFAULT_TRACKER_CFG,
    TRAFFIC_COCO_CLASS_IDS,
    FrameInputSpec,
    IPerceptionSource,
    LiveMPSDetectorTracker,
    ParquetCacheReader,
    build_frame_specs_from_gt,
    detections_to_det_cache_table,
    extract_detections_from_result,
    resolve_weights_path,
)
from src.perception.video_source import (
    MAX_LOCAL_VIDEO_MB,
    LocalVideoMetadata,
    extract_video_reference_frame,
    inspect_local_video,
    iter_local_video_frames,
)

__all__ = [
    "DEFAULT_CONF_THRESH",
    "DEFAULT_TRACKER_CFG",
    "MAX_LOCAL_VIDEO_MB",
    "TRAFFIC_COCO_CLASS_IDS",
    "FrameInputSpec",
    "IPerceptionSource",
    "LiveMPSDetectorTracker",
    "LocalVideoMetadata",
    "ParquetCacheReader",
    "build_frame_specs_from_gt",
    "detections_to_det_cache_table",
    "extract_detections_from_result",
    "extract_video_reference_frame",
    "inspect_local_video",
    "iter_local_video_frames",
    "resolve_weights_path",
]
