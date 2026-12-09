"""Local static video stream reader (< 500 MB) and actual-timestamp extractor (M5.2)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import cv2
import numpy as np
import numpy.typing as npt

from src.exceptions import SchemaValidationError

MAX_LOCAL_VIDEO_MB: Final[float] = 500.0
_BYTES_PER_MIB: Final[float] = float(1024 * 1024)


@dataclass(frozen=True, slots=True)
class LocalVideoMetadata:
    """Validated properties of a local static CCTV/JPO video file."""

    path: Path
    size_mb: float
    width: int
    height: int
    fps: float
    frame_count: int


def inspect_local_video(
    video_path: Path | str,
    *,
    max_size_mb: float = MAX_LOCAL_VIDEO_MB,
) -> LocalVideoMetadata:
    """Validate local video existence, < 500 MB cap, resolution, and actual FPS."""
    if max_size_mb <= 0.0 or not math.isfinite(max_size_mb):
        raise SchemaValidationError(f"'max_size_mb' must be > 0, got {max_size_mb}.")
    path = Path(video_path)
    if not path.is_file():
        raise SchemaValidationError(f"Local video file not found: '{path}'.")

    size_mb = float(path.stat().st_size) / _BYTES_PER_MIB
    if size_mb > float(max_size_mb):
        raise SchemaValidationError(
            f"Local video '{path}' is {size_mb:.2f} MiB, exceeding optional study cap of "
            f"{max_size_mb:.1f} MiB."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise SchemaValidationError(f"Failed to open video file via OpenCV: '{path}'.")
        width = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if width < 16 or height < 16:
        raise SchemaValidationError(
            f"Invalid video dimensions ({width}x{height}) in '{path}'."
        )
    if not math.isfinite(fps) or fps <= 0.0:
        raise SchemaValidationError(
            f"Local video '{path}' has invalid/unknown FPS={fps}; actual FPS is required."
        )
    return LocalVideoMetadata(
        path=path,
        size_mb=size_mb,
        width=width,
        height=height,
        fps=fps,
        frame_count=max(0, frame_count),
    )


def extract_video_reference_frame(
    video_path: Path | str,
    *,
    frame_index: int = 0,
    max_size_mb: float = MAX_LOCAL_VIDEO_MB,
) -> npt.NDArray[np.uint8]:
    """Read one reference RGB ``uint8`` frame from local video for homography calibration."""
    if frame_index < 0:
        raise SchemaValidationError(f"'frame_index' must be >= 0, got {frame_index}.")
    inspect_local_video(video_path, max_size_mb=max_size_mb)

    cap = cv2.VideoCapture(str(video_path))
    try:
        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
        ok, frame_bgr = cap.read()
    finally:
        cap.release()

    if not ok or frame_bgr is None:
        raise SchemaValidationError(
            f"Could not decode reference frame index {frame_index} from '{video_path}'."
        )
    return np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def iter_local_video_frames(
    video_path: Path | str,
    *,
    max_size_mb: float = MAX_LOCAL_VIDEO_MB,
    max_duration_s: float | None = None,
    max_frames: int | None = None,
) -> Iterator[tuple[int, float, npt.NDArray[np.uint8]]]:
    """Stream ``(frame_id, timestamp_s, frame_bgr)`` honoring actual video FPS/timestamps."""
    meta = inspect_local_video(video_path, max_size_mb=max_size_mb)
    cap = cv2.VideoCapture(str(meta.path))
    last_ts = -1.0
    frame_idx = 0

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            # OpenCV often returns 0.0 for frame 0; use POS_MSEC only if monotonic
            ts_from_fps = float(frame_idx) / meta.fps
            ts_msec = pos_msec / 1000.0
            ts = ts_msec if (pos_msec > 0.0 and ts_msec > last_ts) else ts_from_fps
            if ts <= last_ts:
                ts = ts_from_fps
            if ts <= last_ts:
                ts = last_ts + (1.0 / meta.fps)

            if max_duration_s is not None and ts > max_duration_s + 1e-6:
                break

            last_ts = ts
            yield (frame_idx, ts, np.ascontiguousarray(frame_bgr, dtype=np.uint8))
            frame_idx += 1
    finally:
        cap.release()


__all__ = [
    "MAX_LOCAL_VIDEO_MB",
    "LocalVideoMetadata",
    "extract_video_reference_frame",
    "inspect_local_video",
    "iter_local_video_frames",
]
