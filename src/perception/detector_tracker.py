"""2D perception wrappers (YOLO11 MPS + ByteTrack) and decoupled Parquet cache reader.

Implements Stage 3 M3.2 and the ``IPerceptionSource`` port from docs/ARCHITECTURE.md:
- ``IPerceptionSource``: Uniform frame-by-frame ``Detection2D`` stream interface.
- ``ParquetCacheReader``: Fast CPU reader over ``det_cache_{model}_{weather}.parquet``.
- ``LiveMPSDetectorTracker``: Streaming Ultralytics YOLO11 + ByteTrack on Apple M1 MPS
  with ``half=False`` (float32), ``stream=True``, RAM weather degradation, and mandatory
  tracker + ``torch.mps.empty_cache()`` cleanup on every sequence/split boundary.
"""

from __future__ import annotations

import gc
import math
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import torch
from ultralytics import YOLO  # type: ignore[attr-defined]
from ultralytics.data.loaders import LoadPilAndNumpy, SourceTypes
from ultralytics.trackers.basetrack import BaseTrack

from src.contracts import (
    COCO_TRAFFIC_CLASSES,
    DEFAULT_SEED,
    Detection2D,
    DetectorModelName,
    SplitName,
    WeatherScenario,
)
from src.data_io.degradation import WeatherDegrader
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    coerce_det_cache_table,
    parse_det_cache_filename,
    read_det_cache_parquet,
    validate_gt_bev_table,
)
from src.exceptions import NonMonotonicTimestampError, SchemaValidationError
from src.geometry.homography import (
    HEAVY_OCCLUSION_IOU_THRESH,
    TRUNCATION_BOTTOM_MARGIN_PX,
    compute_truncation_flags,
)

DEFAULT_TRACKER_CFG: Final[str] = "bytetrack.yaml"
DEFAULT_CONF_THRESH: Final[float] = 0.25
TRAFFIC_COCO_CLASS_IDS: Final[tuple[int, ...]] = tuple(sorted(COCO_TRAFFIC_CLASSES.keys()))


class IPerceptionSource(Protocol):
    """Port interface unifying live MPS inference and Parquet perception caches."""

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        """Sorted sequence identifiers available from this perception source."""
        ...

    def iter_sequence_frames(
        self, sequence_id: str
    ) -> Iterator[tuple[int, float, list[Detection2D]]]:
        """Yield ``(frame_id, timestamp_s, detections)`` in ascending frame order."""
        ...

    def get_frame_detections(self, sequence_id: str, frame_id: int) -> list[Detection2D]:
        """Return detections for a specific ``(sequence_id, frame_id)`` key."""
        ...


@dataclass(frozen=True, slots=True)
class FrameInputSpec:
    """Descriptor for one disk RGB frame in a TruckV2X or local sequence."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    image_path: Path
    split: SplitName | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if (
            isinstance(self.frame_id, bool)
            or not isinstance(self.frame_id, int)
            or self.frame_id < 0
        ):
            raise SchemaValidationError(f"'frame_id' must be an int >= 0, got {self.frame_id!r}.")
        if not math.isfinite(float(self.timestamp_s)):
            raise SchemaValidationError(f"'timestamp_s' must be finite, got {self.timestamp_s!r}.")


class _StreamingBGRSequenceLoader(LoadPilAndNumpy):
    """Lazy Ultralytics ``LOADERS`` adapter reading and degrading one BGR frame at a time."""

    def __init__(
        self,
        frames: Sequence[FrameInputSpec],
        *,
        degrader: WeatherDegrader,
        expected_width: int | None = None,
        expected_height: int | None = None,
    ) -> None:
        if not frames:
            raise SchemaValidationError("Streaming loader requires at least one FrameInputSpec.")
        # Deliberately bypass LoadPilAndNumpy.__init__ so we do NOT preload all frames in RAM.
        self._frames = list(frames)
        self._degrader = degrader
        self._expected_width = expected_width
        self._expected_height = expected_height
        self.paths = [str(item.image_path) for item in self._frames]
        self.im0 = []
        self.mode = "stream"
        self.bs = 1
        self.frames = len(self._frames)
        self.count = 0
        self.frame = 0
        self.source_type = SourceTypes(stream=True, screenshot=False, from_img=True, tensor=False)

    def __len__(self) -> int:
        return len(self._frames)

    def __iter__(self) -> _StreamingBGRSequenceLoader:
        self.count = 0
        self.frame = 0
        return self

    def __next__(self) -> tuple[list[str], list[npt.NDArray[np.uint8]], list[str]]:
        if self.count >= len(self._frames):
            raise StopIteration
        spec = self._frames[self.count]
        img_bgr = cv2.imread(str(spec.image_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read RGB frame at '{spec.image_path}'.")
        h_img, w_img = int(img_bgr.shape[0]), int(img_bgr.shape[1])
        if self._expected_width is not None and w_img != self._expected_width:
            raise SchemaValidationError(
                f"Frame '{spec.image_path}' width={w_img} != expected {self._expected_width}."
            )
        if self._expected_height is not None and h_img != self._expected_height:
            raise SchemaValidationError(
                f"Frame '{spec.image_path}' height={h_img} != expected {self._expected_height}."
            )
        degraded_bgr = self._degrader.apply_bgr(np.ascontiguousarray(img_bgr, dtype=np.uint8))
        self.count += 1
        self.frame = self.count
        return ([str(spec.image_path)], [degraded_bgr], [""])


class _LazyBGRStreamLoader(LoadPilAndNumpy):
    """Single-session lazy Ultralytics loader over an in-flight ``(fid, ts, bgr)`` iterator."""

    def __init__(
        self,
        sequence_id: str,
        frame_iter: Iterator[tuple[int, float, npt.NDArray[np.uint8]]],
        *,
        degrader: WeatherDegrader,
        apply_weather: bool,
        pending_meta: deque[
            tuple[int, float, int, int, npt.NDArray[np.uint8], npt.NDArray[np.uint8]]
        ],
    ) -> None:
        self._sequence_id = sequence_id
        self._frame_iter = frame_iter
        self._degrader = degrader
        self._apply_weather = bool(apply_weather)
        self._pending_meta = pending_meta
        self._last_ts: float | None = None
        self.paths = [f"{sequence_id}_stream"]
        self.im0 = []
        self.mode = "stream"
        self.bs = 1
        self.frames = 0
        self.count = 0
        self.frame = 0
        self.source_type = SourceTypes(stream=True, screenshot=False, from_img=True, tensor=False)

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> _LazyBGRStreamLoader:
        return self

    def __next__(self) -> tuple[list[str], list[npt.NDArray[np.uint8]], list[str]]:
        fid, ts, raw_bgr = next(self._frame_iter)
        if self._last_ts is not None and ts <= self._last_ts:
            raise NonMonotonicTimestampError(
                f"Non-monotonic timestamp in sequence '{self._sequence_id}': "
                f"{ts} <= {self._last_ts}."
            )
        self._last_ts = float(ts)
        raw_u8 = np.ascontiguousarray(raw_bgr, dtype=np.uint8)
        input_bgr = self._degrader.apply_bgr(raw_u8) if self._apply_weather else raw_u8
        h_img, w_img = int(input_bgr.shape[0]), int(input_bgr.shape[1])
        self._pending_meta.append((fid, float(ts), w_img, h_img, raw_u8, input_bgr))
        self.count += 1
        self.frame = self.count
        return ([f"{self._sequence_id}_{fid:06d}.jpg"], [input_bgr], [""])


def _clear_mps_and_gc() -> None:
    """Trigger Python GC and release Apple Silicon MPS allocator cache if available."""
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _reset_ultralytics_trackers(model: Any) -> None:
    """Reset any active ByteTrack instances attached to an Ultralytics model predictor."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for tracker in trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()
        if hasattr(predictor, "vid_path") and isinstance(predictor.vid_path, list):
            predictor.vid_path = [None for _ in predictor.vid_path]
    BaseTrack.reset_id()


def extract_detections_from_result(
    result: Any,
    *,
    sequence_id: str,
    frame_id: int,
    timestamp_s: float,
    image_width: int,
    image_height: int,
    bottom_margin_px: float = TRUNCATION_BOTTOM_MARGIN_PX,
    occlusion_iou_thresh: float = HEAVY_OCCLUSION_IOU_THRESH,
) -> list[Detection2D]:
    """Convert one Ultralytics ``Results`` object into validated ``Detection2D`` objects."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_raw = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(
        boxes.xyxy
    )
    conf_raw = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(
        boxes.conf
    )
    cls_raw = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(
        boxes.cls
    )
    raw_ids_obj = getattr(boxes, "id", None)
    ids_raw: npt.NDArray[Any] | None = None
    if raw_ids_obj is not None:
        ids_raw = (
            raw_ids_obj.detach().cpu().numpy()
            if hasattr(raw_ids_obj, "detach")
            else np.asarray(raw_ids_obj)
        )

    raw_detections: list[Detection2D] = []
    max_w = float(image_width)
    max_h = float(image_height)

    for idx in range(len(xyxy_raw)):
        cls_val = float(cls_raw[idx])
        if not math.isfinite(cls_val):
            continue
        cls_id = round(cls_val)
        if cls_id not in COCO_TRAFFIC_CLASSES:
            continue

        conf_val = float(conf_raw[idx])
        if not math.isfinite(conf_val) or conf_val <= 0.0:
            continue
        conf_clamped = min(1.0, conf_val)

        x1 = max(0.0, min(max_w, float(xyxy_raw[idx, 0])))
        y1 = max(0.0, min(max_h, float(xyxy_raw[idx, 1])))
        x2 = max(0.0, min(max_w, float(xyxy_raw[idx, 2])))
        y2 = max(0.0, min(max_h, float(xyxy_raw[idx, 3])))
        if not (
            math.isfinite(x1)
            and math.isfinite(y1)
            and math.isfinite(x2)
            and math.isfinite(y2)
            and x1 < x2
            and y1 < y2
        ):
            continue

        track_id = -1
        if ids_raw is not None:
            tid_val = float(ids_raw[idx])
            if math.isfinite(tid_val) and round(tid_val) >= 0:
                track_id = round(tid_val)

        raw_detections.append(
            Detection2D(
                sequence_id=sequence_id,
                frame_id=frame_id,
                timestamp_s=timestamp_s,
                track_id=track_id,
                cls_id=cls_id,
                class_name=COCO_TRAFFIC_CLASSES[cls_id],
                conf=conf_clamped,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                is_truncated=False,
            )
        )

    if not raw_detections:
        return []

    trunc_flags = compute_truncation_flags(
        raw_detections,
        image_height=image_height,
        bottom_margin_px=bottom_margin_px,
        occlusion_iou_thresh=occlusion_iou_thresh,
    )
    return [
        replace(det, is_truncated=is_trunc)
        for det, is_trunc in zip(raw_detections, trunc_flags, strict=True)
    ]


def detections_to_det_cache_table(
    detections: Sequence[Detection2D],
    *,
    gt_table: pa.Table | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    allow_empty: bool = True,
) -> pa.Table:
    """Convert ``Detection2D`` objects into a validated ``DET_CACHE_ARROW_SCHEMA`` table."""
    if not detections:
        empty = pa.Table.from_pylist([], schema=DET_CACHE_ARROW_SCHEMA)
        return coerce_det_cache_table(
            empty,
            gt_table=gt_table,
            image_width=image_width,
            image_height=image_height,
            allow_empty=allow_empty,
        )

    ordered_dets = sorted(
        detections,
        key=lambda det: (det.sequence_id, det.frame_id, det.track_id),
    )
    rows = [
        {
            "sequence_id": det.sequence_id,
            "frame_id": int(det.frame_id),
            "timestamp_s": float(det.timestamp_s),
            "track_id": int(det.track_id),
            "cls_id": int(det.cls_id),
            "conf": float(np.float32(det.conf)),
            "x1": float(np.float32(det.x1)),
            "y1": float(np.float32(det.y1)),
            "x2": float(np.float32(det.x2)),
            "y2": float(np.float32(det.y2)),
            "is_truncated": bool(det.is_truncated),
        }
        for det in ordered_dets
    ]
    df = pd.DataFrame(rows, columns=list(DET_CACHE_ARROW_SCHEMA.names))
    return coerce_det_cache_table(
        df,
        gt_table=gt_table,
        image_width=image_width,
        image_height=image_height,
        allow_empty=allow_empty,
    )


class LiveMPSDetectorTracker:
    """Streaming YOLO11 + ByteTrack wrapper enforcing Apple Silicon M1 MPS discipline."""

    def __init__(
        self,
        weights_path: Path | str = "yolo11s.pt",
        *,
        device: str = "mps",
        conf_thresh: float = DEFAULT_CONF_THRESH,
        tracker_cfg: str = DEFAULT_TRACKER_CFG,
        classes: Sequence[int] | None = None,
        weather: WeatherScenario = "clean",
        seed: int = DEFAULT_SEED,
        night_brightness_by_max: bool = False,
        model_override: Any | None = None,
    ) -> None:
        if device not in {"mps", "cpu"}:
            raise SchemaValidationError(f"'device' must be 'mps' or 'cpu', got {device!r}.")
        if device == "mps" and not (hasattr(torch, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError(
                "Requested device='mps' but PyTorch MPS backend is not available on this host."
            )
        if isinstance(conf_thresh, bool) or not isinstance(conf_thresh, (int, float)):
            raise SchemaValidationError("'conf_thresh' must be a float in (0, 1).")
        conf_f = float(conf_thresh)
        if not math.isfinite(conf_f) or not (0.0 < conf_f < 1.0):
            raise SchemaValidationError(f"'conf_thresh' must be in (0.0, 1.0), got {conf_thresh}.")

        cls_list = list(TRAFFIC_COCO_CLASS_IDS if classes is None else classes)
        for cid in cls_list:
            if cid not in COCO_TRAFFIC_CLASSES:
                raise SchemaValidationError(
                    f"Unsupported class id {cid}; expected subset of {TRAFFIC_COCO_CLASS_IDS}."
                )

        self.weights_path = str(weights_path)
        self.device = device
        self.conf_thresh = conf_f
        self.tracker_cfg = tracker_cfg
        self.classes = cls_list
        self.degrader = WeatherDegrader(
            weather,
            seed=seed,
            night_brightness_by_max=night_brightness_by_max,
        )
        self._model: Any = model_override if model_override is not None else YOLO(self.weights_path)
        self._active_sequence_id: str | None = None
        self._last_timestamp_s: float | None = None
        self._registered_sequences: dict[str, list[FrameInputSpec]] = {}

    def register_sequence_frames(
        self,
        sequence_id: str,
        frames: Sequence[FrameInputSpec],
    ) -> None:
        """Register disk frames for ``IPerceptionSource.iter_sequence_frames`` usage."""
        ordered = sorted(frames, key=lambda item: item.frame_id)
        for idx, item in enumerate(ordered):
            if item.sequence_id != sequence_id:
                raise SchemaValidationError(
                    f"FrameInputSpec sequence_id '{item.sequence_id}' != '{sequence_id}'."
                )
            if idx > 0 and item.timestamp_s <= ordered[idx - 1].timestamp_s:
                raise NonMonotonicTimestampError(
                    f"Non-monotonic timestamp in '{sequence_id}': "
                    f"frame {item.frame_id} ({item.timestamp_s}s) <= "
                    f"frame {ordered[idx - 1].frame_id} ({ordered[idx - 1].timestamp_s}s)."
                )
        self._registered_sequences[sequence_id] = ordered

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        """Sorted sequence IDs registered on this live perception source."""
        return tuple(sorted(self._registered_sequences))

    def reset_sequence(self) -> None:
        """Reset ByteTrack state, run GC, and release MPS memory cache."""
        _reset_ultralytics_trackers(self._model)
        self._active_sequence_id = None
        self._last_timestamp_s = None
        _clear_mps_and_gc()

    def _run_track_stream(self, source: Any) -> Iterator[Any]:
        """Invoke Ultralytics ``model.track`` with mandatory MPS float32 streaming args."""
        results = self._model.track(
            source=source,
            stream=True,
            persist=True,
            tracker=self.tracker_cfg,
            device=self.device,
            half=False,
            conf=self.conf_thresh,
            classes=self.classes,
            verbose=False,
        )
        return cast(Iterator[Any], iter(results))

    def track_frame(
        self,
        frame_bgr: npt.NDArray[np.uint8],
        *,
        sequence_id: str,
        frame_id: int,
        timestamp_s: float,
        apply_weather: bool = True,
    ) -> list[Detection2D]:
        """Run streaming YOLO11 + ByteTrack on a single in-memory BGR frame."""
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if self._active_sequence_id is not None and self._active_sequence_id != sequence_id:
            self.reset_sequence()
            self.degrader.reset()
        if (
            self._active_sequence_id == sequence_id
            and self._last_timestamp_s is not None
            and timestamp_s <= self._last_timestamp_s
        ):
            raise NonMonotonicTimestampError(
                f"Non-monotonic timestamp in sequence '{sequence_id}': "
                f"{timestamp_s} <= {self._last_timestamp_s}."
            )

        self._active_sequence_id = sequence_id
        self._last_timestamp_s = float(timestamp_s)

        input_bgr = (
            self.degrader.apply_bgr(frame_bgr)
            if apply_weather
            else np.ascontiguousarray(frame_bgr, dtype=np.uint8)
        )
        h_img, w_img = int(input_bgr.shape[0]), int(input_bgr.shape[1])
        result = next(self._run_track_stream(input_bgr))
        return extract_detections_from_result(
            result,
            sequence_id=sequence_id,
            frame_id=frame_id,
            timestamp_s=timestamp_s,
            image_width=w_img,
            image_height=h_img,
        )

    def track_stream(
        self,
        sequence_id: str,
        frame_iter: Iterator[tuple[int, float, npt.NDArray[np.uint8]]],
        *,
        apply_weather: bool = True,
        return_degraded_display: bool = True,
    ) -> Iterator[tuple[int, float, npt.NDArray[np.uint8], list[Detection2D]]]:
        """Run one persistent YOLO11 + ByteTrack session across a lazy frame iterator.

        Avoids re-initializing ``model.track()`` on every frame (eliminating per-frame
        Ultralytics setup overhead and repeated deprecation warnings).
        """
        if not isinstance(sequence_id, str) or not sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        prev_seq = self._active_sequence_id
        self.reset_sequence()
        if prev_seq is not None and prev_seq != sequence_id:
            self.degrader.reset()
        self._active_sequence_id = sequence_id

        pending_meta: deque[
            tuple[int, float, int, int, npt.NDArray[np.uint8], npt.NDArray[np.uint8]]
        ] = deque()
        loader = _LazyBGRStreamLoader(
            sequence_id,
            frame_iter,
            degrader=self.degrader,
            apply_weather=apply_weather,
            pending_meta=pending_meta,
        )
        try:
            for result in self._run_track_stream(loader):
                fid, ts, w_img, h_img, raw_u8, input_bgr = pending_meta.popleft()
                self._last_timestamp_s = ts
                dets = extract_detections_from_result(
                    result,
                    sequence_id=sequence_id,
                    frame_id=fid,
                    timestamp_s=ts,
                    image_width=w_img,
                    image_height=h_img,
                )
                display_img = input_bgr if (apply_weather and return_degraded_display) else raw_u8
                yield (fid, ts, display_img, dets)
        finally:
            self.reset_sequence()

    def track_sequence(
        self,
        frames: Sequence[FrameInputSpec],
        *,
        image_width: int = 800,
        image_height: int = 600,
        reset_on_split_change: bool = True,
    ) -> Iterator[tuple[int, float, list[Detection2D]]]:
        """Stream and track disk frames in RAM, resetting tracker/MPS per sequence & split."""
        if not frames:
            return
        ordered = sorted(frames, key=lambda item: (item.sequence_id, item.frame_id))

        # Partition into contiguous (sequence_id[, split]) blocks so ByteTrack resets
        # on sequence transitions and across chronological buffer gaps.
        blocks: list[list[FrameInputSpec]] = []
        current_block: list[FrameInputSpec] = []
        current_key: tuple[str, SplitName | None] | None = None

        for idx, spec in enumerate(ordered):
            if idx > 0 and spec.sequence_id == ordered[idx - 1].sequence_id:
                prev_spec = ordered[idx - 1]
                if spec.frame_id == prev_spec.frame_id:
                    raise SchemaValidationError(
                        f"Duplicate frame_id={spec.frame_id} in sequence '{spec.sequence_id}'."
                    )
                if spec.timestamp_s <= prev_spec.timestamp_s:
                    raise NonMonotonicTimestampError(
                        f"Non-monotonic timestamp in sequence '{spec.sequence_id}': "
                        f"frame {spec.frame_id} ({spec.timestamp_s}s) <= "
                        f"frame {prev_spec.frame_id} ({prev_spec.timestamp_s}s)."
                    )
            block_key = (spec.sequence_id, spec.split if reset_on_split_change else None)
            if current_key is None or block_key == current_key:
                current_block.append(spec)
            else:
                blocks.append(current_block)
                current_block = [spec]
            current_key = block_key
        if current_block:
            blocks.append(current_block)

        prev_seq_id: str | None = None
        for block in blocks:
            self.reset_sequence()
            block_seq_id = block[0].sequence_id
            if prev_seq_id is not None and block_seq_id != prev_seq_id:
                self.degrader.reset()
            prev_seq_id = block_seq_id
            self._active_sequence_id = block_seq_id
            loader = _StreamingBGRSequenceLoader(
                block,
                degrader=self.degrader,
                expected_width=image_width,
                expected_height=image_height,
            )
            try:
                results_iter = self._run_track_stream(loader)
                for spec, result in zip(block, results_iter, strict=True):
                    self._last_timestamp_s = spec.timestamp_s
                    dets = extract_detections_from_result(
                        result,
                        sequence_id=spec.sequence_id,
                        frame_id=spec.frame_id,
                        timestamp_s=spec.timestamp_s,
                        image_width=image_width,
                        image_height=image_height,
                    )
                    yield (spec.frame_id, spec.timestamp_s, dets)
            finally:
                self.reset_sequence()

    def iter_sequence_frames(
        self, sequence_id: str
    ) -> Iterator[tuple[int, float, list[Detection2D]]]:
        """Implement ``IPerceptionSource.iter_sequence_frames`` for registered sequences."""
        if sequence_id not in self._registered_sequences:
            raise KeyError(f"Sequence '{sequence_id}' is not registered.")
        yield from self.track_sequence(self._registered_sequences[sequence_id])

    def get_frame_detections(self, sequence_id: str, frame_id: int) -> list[Detection2D]:
        """Run single-frame detection on a registered ``(sequence_id, frame_id)``."""
        if sequence_id not in self._registered_sequences:
            raise KeyError(f"Sequence '{sequence_id}' is not registered.")
        for item in self._registered_sequences[sequence_id]:
            if item.frame_id == frame_id:
                img_bgr = cv2.imread(str(item.image_path))
                if img_bgr is None:
                    raise FileNotFoundError(f"Failed to read frame '{item.image_path}'.")
                return self.track_frame(
                    np.ascontiguousarray(img_bgr, dtype=np.uint8),
                    sequence_id=sequence_id,
                    frame_id=frame_id,
                    timestamp_s=item.timestamp_s,
                    apply_weather=True,
                )
        raise KeyError(f"Frame ({sequence_id!r}, {frame_id}) not found.")


class ParquetCacheReader:
    """CPU-only ``IPerceptionSource`` reader backed by ``det_cache_{model}_{weather}.parquet``."""

    def __init__(
        self,
        cache_path: Path | str,
        *,
        gt_path: Path | str | None = None,
        gt_table: pa.Table | None = None,
        image_width: int | None = None,
        image_height: int | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.model_name: DetectorModelName
        self.weather: WeatherScenario
        self.model_name, self.weather = parse_det_cache_filename(self.cache_path)

        validated_gt: pa.Table | None = None
        if gt_table is not None:
            validated_gt = validate_gt_bev_table(gt_table)
        elif gt_path is not None:
            validated_gt = read_det_gt_table(gt_path)

        self.table = read_det_cache_parquet(
            self.cache_path,
            gt_table=validated_gt,
            image_width=image_width,
            image_height=image_height,
        )

        self._dets_by_key: dict[tuple[str, int], list[Detection2D]] = {}
        self._frames_by_seq: dict[str, list[tuple[int, float]]] = {}
        self._split_by_key: dict[tuple[str, int], SplitName] = {}

        if validated_gt is not None:
            gt_seqs = cast(list[str], validated_gt["sequence_id"].to_pylist())
            gt_fids = cast(list[int], validated_gt["frame_id"].to_pylist())
            gt_tss = cast(list[float], validated_gt["timestamp_s"].to_pylist())
            gt_splits = cast(list[str], validated_gt["split"].to_pylist())
            seen_gt_frames: set[tuple[str, int]] = set()
            for seq, fid, ts, sp in zip(gt_seqs, gt_fids, gt_tss, gt_splits, strict=True):
                key = (seq, int(fid))
                if key not in seen_gt_frames:
                    seen_gt_frames.add(key)
                    self._frames_by_seq.setdefault(seq, []).append((int(fid), float(ts)))
                    self._split_by_key[key] = cast(SplitName, sp)

        seqs = cast(list[str], self.table["sequence_id"].to_pylist())
        fids = cast(list[int], self.table["frame_id"].to_pylist())
        tss = cast(list[float], self.table["timestamp_s"].to_pylist())
        tids = cast(list[int], self.table["track_id"].to_pylist())
        cids = cast(list[int], self.table["cls_id"].to_pylist())
        confs = cast(list[float], self.table["conf"].to_pylist())
        x1s = cast(list[float], self.table["x1"].to_pylist())
        y1s = cast(list[float], self.table["y1"].to_pylist())
        x2s = cast(list[float], self.table["x2"].to_pylist())
        y2s = cast(list[float], self.table["y2"].to_pylist())
        truncs = cast(list[bool], self.table["is_truncated"].to_pylist())

        seen_det_frames: set[tuple[str, int]] = set()
        for seq, fid, ts, tid, cid, conf, x1, y1, x2, y2, trunc in zip(
            seqs, fids, tss, tids, cids, confs, x1s, y1s, x2s, y2s, truncs, strict=True
        ):
            key = (seq, int(fid))
            if validated_gt is None and key not in seen_det_frames:
                seen_det_frames.add(key)
                self._frames_by_seq.setdefault(seq, []).append((int(fid), float(ts)))

            det = Detection2D(
                sequence_id=seq,
                frame_id=int(fid),
                timestamp_s=float(ts),
                track_id=int(tid),
                cls_id=int(cid),
                class_name=COCO_TRAFFIC_CLASSES[int(cid)],
                conf=float(conf),
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                is_truncated=bool(trunc),
            )
            self._dets_by_key.setdefault(key, []).append(det)

        for seq in self._frames_by_seq:
            self._frames_by_seq[seq].sort(key=lambda item: item[0])

    @property
    def sequence_ids(self) -> tuple[str, ...]:
        """Sorted sequence IDs available in the cache/GT index."""
        return tuple(sorted(self._frames_by_seq))

    def get_frame_split(self, sequence_id: str, frame_id: int) -> SplitName | None:
        """Return ``dev`` / ``cal`` / ``test`` split for ``(sequence_id, frame_id)`` if known."""
        return self._split_by_key.get((sequence_id, int(frame_id)))

    def get_frame_detections(self, sequence_id: str, frame_id: int) -> list[Detection2D]:
        """Return detections for ``(sequence_id, frame_id)`` (empty list if 0 objects)."""
        return list(self._dets_by_key.get((sequence_id, int(frame_id)), ()))

    def iter_sequence_frames(
        self,
        sequence_id: str,
        *,
        split: SplitName | None = None,
    ) -> Iterator[tuple[int, float, list[Detection2D]]]:
        """Yield ``(frame_id, timestamp_s, detections)`` sorted ascending for ``sequence_id``."""
        if sequence_id not in self._frames_by_seq:
            raise KeyError(f"Sequence '{sequence_id}' not found in '{self.cache_path}'.")
        for fid, ts in self._frames_by_seq[sequence_id]:
            if split is not None and self._split_by_key.get((sequence_id, fid)) != split:
                continue
            yield (fid, ts, self.get_frame_detections(sequence_id, fid))


def read_det_gt_table(gt_path: Path | str) -> pa.Table:
    """Helper to read and validate ``gt_bev.parquet`` for ParquetCacheReader."""
    from src.data_io.parquet_schema import read_gt_bev_parquet

    return read_gt_bev_parquet(gt_path)


def resolve_weights_path(
    model_name: DetectorModelName,
    weights_dir: Path | str = Path("."),
) -> Path | str:
    """Resolve ``{weights_dir}/{model_name}.pt`` if present on disk, else ``{model_name}.pt``."""
    candidate = Path(weights_dir) / f"{model_name}.pt"
    if candidate.is_file():
        return candidate
    return f"{model_name}.pt"


def build_frame_specs_from_gt(
    gt_table: pa.Table,
    roadside_dirs_by_seq: Mapping[str, Path],
    *,
    scenarios: set[str] | None = None,
) -> list[FrameInputSpec]:
    """Build ordered ``FrameInputSpec`` items matching ``gt_bev.parquet`` composite keys."""
    validated_gt = validate_gt_bev_table(gt_table)
    seqs = cast(list[str], validated_gt["sequence_id"].to_pylist())
    fids = cast(list[int], validated_gt["frame_id"].to_pylist())
    tss = cast(list[float], validated_gt["timestamp_s"].to_pylist())
    splits = cast(list[str], validated_gt["split"].to_pylist())

    seen_keys: set[tuple[str, int]] = set()
    specs: list[FrameInputSpec] = []
    for seq, fid, ts, sp in zip(seqs, fids, tss, splits, strict=True):
        if scenarios is not None and seq not in scenarios:
            continue
        key = (seq, int(fid))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        roadside_dir = roadside_dirs_by_seq.get(seq)
        if roadside_dir is None:
            raise FileNotFoundError(
                f"Scenario '{seq}' present in gt_bev.parquet was not found under raw_root."
            )
        img_path = roadside_dir / f"{int(fid):06d}_camera0.jpg"
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Paired RGB frame '{img_path}' missing for gt_bev key {key}."
            )
        specs.append(
            FrameInputSpec(
                sequence_id=seq,
                frame_id=int(fid),
                timestamp_s=float(ts),
                image_path=img_path,
                split=cast(SplitName, sp),
            )
        )

    specs.sort(key=lambda item: (item.sequence_id, item.frame_id))
    return specs


__all__ = [
    "DEFAULT_CONF_THRESH",
    "DEFAULT_TRACKER_CFG",
    "TRAFFIC_COCO_CLASS_IDS",
    "FrameInputSpec",
    "IPerceptionSource",
    "LiveMPSDetectorTracker",
    "ParquetCacheReader",
    "build_frame_specs_from_gt",
    "detections_to_det_cache_table",
    "extract_detections_from_result",
    "resolve_weights_path",
]
