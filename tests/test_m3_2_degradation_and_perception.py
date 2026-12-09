"""Unit and integration tests for Stage 3 M3.2 (weather degradation, MPS YOLO+ByteTrack, cache)."""

from __future__ import annotations

import ast
import importlib
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pyarrow as pa
import pytest
import torch
from ultralytics import YOLO  # type: ignore[attr-defined]

from src.contracts import DEFAULT_SEED, Detection2D
from src.data_io.degradation import (
    WeatherDegrader,
    build_weather_transform,
    degrade_bgr_frame,
    degrade_rgb_frame,
)
from src.data_io.parquet_schema import (
    DET_CACHE_ARROW_SCHEMA,
    GT_BEV_ARROW_SCHEMA,
    read_det_cache_parquet,
    write_gt_bev_parquet,
)
from src.exceptions import (
    InsufficientDiskSpaceError,
    NonMonotonicTimestampError,
    SchemaValidationError,
)
from src.perception.detector_tracker import (
    FrameInputSpec,
    IPerceptionSource,
    LiveMPSDetectorTracker,
    ParquetCacheReader,
    detections_to_det_cache_table,
    extract_detections_from_result,
)

cli_cache = importlib.import_module("scripts.03_run_perception_cache")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_result(
    rows: list[tuple[float, float, float, float, float, int, int | None]],
) -> Any:
    """Construct a minimal Ultralytics-compatible ``Results`` mock with CPU tensors."""
    if not rows:
        xyxy = torch.empty((0, 4), dtype=torch.float32)
        conf = torch.empty((0,), dtype=torch.float32)
        cls_t = torch.empty((0,), dtype=torch.float32)
        id_t: torch.Tensor | None = None
    else:
        xyxy = torch.tensor([r[:4] for r in rows], dtype=torch.float32)
        conf = torch.tensor([r[4] for r in rows], dtype=torch.float32)
        cls_t = torch.tensor([float(r[5]) for r in rows], dtype=torch.float32)
        if all(r[6] is None for r in rows):
            id_t = None
        else:
            id_vals = [float("nan") if r[6] is None else float(r[6]) for r in rows]
            id_t = torch.tensor(id_vals, dtype=torch.float32)

    boxes_with_len = type(
        "_BoxesProxy",
        (),
        {
            "xyxy": xyxy,
            "conf": conf,
            "cls": cls_t,
            "id": id_t,
            "__len__": lambda self: len(rows),
        },
    )()
    return SimpleNamespace(boxes=boxes_with_len)


def _sample_rgb_scene() -> np.ndarray:
    """Create a deterministic textured 600x800 RGB frame (asphalt + bright sky + vehicles)."""
    img = np.full((600, 800, 3), 115, dtype=np.uint8)
    img[:170, :, :] = 190
    img[220:320, 300:460, :] = (65, 95, 130)
    img[350:480, 120:260, :] = (160, 70, 60)
    return img


# ---------------------------------------------------------------------------
# 1. In-Memory Weather Degradation Tests (clean / rain / fog / night)
# ---------------------------------------------------------------------------


def test_weather_degradation_determinism_color_spaces_and_zero_disk_io() -> None:
    rgb = _sample_rgb_scene()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # clean: bit-for-bit invariant and returns independent copy
    clean_rgb = degrade_rgb_frame(rgb, "clean", seed=DEFAULT_SEED)
    clean_bgr = degrade_bgr_frame(bgr, "clean", seed=DEFAULT_SEED)
    np.testing.assert_array_equal(clean_rgb, rgb)
    np.testing.assert_array_equal(clean_bgr, bgr)
    assert build_weather_transform("clean") is None
    clean_rgb[0, 0, 0] = 0
    assert rgb[0, 0, 0] == 190

    # rain, fog, night: deterministic across repeated runs & preserves shape/dtype
    for weather in ("rain", "fog", "night"):
        out_1 = degrade_rgb_frame(rgb, weather, seed=42)
        out_2 = degrade_rgb_frame(rgb, weather, seed=42)
        assert out_1.shape == (600, 800, 3)
        assert out_1.dtype == np.uint8
        np.testing.assert_array_equal(out_1, out_2)
        assert not np.array_equal(out_1, rgb)

        bgr_1 = degrade_bgr_frame(bgr, weather, seed=42)
        bgr_2 = degrade_bgr_frame(bgr, weather, seed=42)
        assert bgr_1.shape == (600, 800, 3)
        assert bgr_1.dtype == np.uint8
        np.testing.assert_array_equal(bgr_1, bgr_2)

    # Night darkens the frame realistically without crushing the entire scene to 0
    night_rgb = degrade_rgb_frame(rgb, "night", seed=42)
    assert 20.0 < float(night_rgb.mean()) < float(rgb.mean()) * 0.75

    # Stateful WeatherDegrader.reset() replays identical sequence
    degrader = WeatherDegrader("rain", seed=42)
    seq_run_1 = [degrader.apply_rgb(rgb) for _ in range(3)]
    degrader.reset()
    seq_run_2 = [degrader.apply_rgb(rgb) for _ in range(3)]
    for a, b in zip(seq_run_1, seq_run_2, strict=True):
        np.testing.assert_array_equal(a, b)


def test_weather_degradation_validation_and_no_disk_io_ast_audit() -> None:
    rgb = _sample_rgb_scene()

    with pytest.raises(SchemaValidationError, match="Invalid weather"):
        degrade_rgb_frame(rgb, "snow")  # type: ignore[arg-type]

    for bad_seed in (-1, 2**32, True):
        with pytest.raises(SchemaValidationError, match="seed"):
            build_weather_transform("rain", seed=bad_seed)  # type: ignore[arg-type]

    with pytest.raises(SchemaValidationError, match="dtype uint8"):
        degrade_rgb_frame(rgb.astype(np.float32), "fog")  # type: ignore[arg-type]

    with pytest.raises(SchemaValidationError, match=r"shape \(H, W, 3\)"):
        degrade_rgb_frame(np.zeros((600, 800), dtype=np.uint8), "night")

    with pytest.raises(SchemaValidationError, match=r"shape \(H, W, 3\)"):
        degrade_bgr_frame(np.zeros((600, 800, 4), dtype=np.uint8), "rain")

    # AST audit: src/data_io/degradation.py must perform zero disk writes
    src_path = PROJECT_ROOT / "src/data_io/degradation.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    assert "imwrite" not in names
    assert "open" not in names
    assert "write_bytes" not in names


# ---------------------------------------------------------------------------
# 2. Extraction, Truncation Boundaries, Tracker Reset & MPS Discipline
# ---------------------------------------------------------------------------


def test_extract_detections_filters_classes_clips_and_flags_truncation() -> None:
    # Boxes:
    # 0: car well inside (not truncated)
    # 1: truck touching bottom margin y2=595.0 on 800x600 -> is_truncated=True
    # 2: person nearly overlapping box 3 (IoU > 0.65) -> both is_truncated=True
    # 3: bicycle overlapping box 2 (IoU > 0.65) -> both is_truncated=True
    # 4: non-traffic COCO class (cls=9 traffic light) -> ignored
    # 5: untracked valid bus exceeding right boundary (x2=805 -> clipped to 800, track_id=-1)
    result = _make_fake_result(
        [
            (100.0, 200.0, 220.0, 594.99, 0.91, 2, 11),
            (300.0, 400.0, 460.0, 595.0, 0.88, 7, 12),
            (500.0, 300.0, 600.0, 400.0, 0.77, 0, 13),
            (515.0, 300.0, 615.0, 400.0, 0.73, 1, 14),  # IoU=85*100/11500=0.739 > 0.65
            (20.0, 20.0, 40.0, 60.0, 0.95, 9, 15),
            (720.0, 240.0, 805.0, 360.0, 1.05, 5, None),
        ]
    )

    dets = extract_detections_from_result(
        result,
        sequence_id="Town10_9",
        frame_id=4,
        timestamp_s=0.4,
        image_width=800,
        image_height=600,
    )
    assert len(dets) == 5
    by_cls = {d.cls_id: d for d in dets}
    assert 9 not in by_cls
    assert by_cls[2].is_truncated is False  # 594.99 < 595.0
    assert by_cls[7].is_truncated is True  # 595.0 >= H - 5.0
    assert by_cls[0].is_truncated is True  # heavy occlusion IoU > 0.65
    assert by_cls[1].is_truncated is True
    assert by_cls[5].track_id == -1
    assert by_cls[5].x2 == 800.0
    assert by_cls[5].conf == 1.0


def test_offline_mps_yolo_stream_and_sequence_reset_discipline(tmp_path: Path) -> None:
    pt_path = tmp_path / "yolo11n.pt"
    YOLO("yolo11n.yaml").save(str(pt_path))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    img_dir = tmp_path / "Town10_9" / "roadside"
    img_dir.mkdir(parents=True)
    specs: list[FrameInputSpec] = []
    bgr_frame = cv2.cvtColor(_sample_rgb_scene(), cv2.COLOR_RGB2BGR)
    for seq_id, split_name in (("Town10_9", "dev"), ("Town10_9", "cal")):
        base = 0 if split_name == "dev" else 40
        for offset in range(2):
            fid = base + offset
            p = img_dir / f"{seq_id}_{fid:06d}_camera0.jpg"
            cv2.imwrite(str(p), bgr_frame)
            specs.append(
                FrameInputSpec(
                    sequence_id=seq_id,
                    frame_id=fid,
                    timestamp_s=round(fid * 0.1, 6),
                    image_path=p,
                    split=split_name,  # type: ignore[arg-type]
                )
            )

    tracker = LiveMPSDetectorTracker(
        weights_path=pt_path,
        device=device,
        conf_thresh=0.25,
        weather="rain",
        seed=42,
    )
    with patch("src.perception.detector_tracker._clear_mps_and_gc") as spy_clear:
        out = list(tracker.track_sequence(specs, image_width=800, image_height=600))
    assert len(out) == 4
    # Called at start + end of each of the 2 blocks ("dev" and "cal")
    assert spy_clear.call_count == 4


def test_sequence_split_reset_prevents_track_bleed_and_rejects_non_monotonic(
    tmp_path: Path,
) -> None:
    class _SpyTracker:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self) -> None:
            self.reset_calls += 1

    class _FakeYOLO:
        def __init__(self) -> None:
            self.spy_tracker = _SpyTracker()
            self.predictor = SimpleNamespace(trackers=[self.spy_tracker], vid_path=["prev"])
            self.track_calls: list[dict[str, Any]] = []

        def track(self, *, source: Any, **kwargs: Any) -> Any:
            self.track_calls.append(kwargs)
            if isinstance(source, np.ndarray):
                tid = 1 if self.spy_tracker.reset_calls >= 1 else 99
                yield _make_fake_result([(200.0, 200.0, 280.0, 320.0, 0.9, 2, tid)])
                return
            # Consume streaming loader lazily to assert 1-by-1 streaming
            for _item in source:
                tid = 1 if self.spy_tracker.reset_calls >= 1 else 99
                yield _make_fake_result([(200.0, 200.0, 280.0, 320.0, 0.9, 2, tid)])

    fake_model = _FakeYOLO()
    tracker = LiveMPSDetectorTracker(
        weights_path="yolo11s.pt",
        device="cpu",
        weather="fog",
        model_override=fake_model,
    )

    bgr = cv2.cvtColor(_sample_rgb_scene(), cv2.COLOR_RGB2BGR)
    specs: list[FrameInputSpec] = []
    for seq_id, fids, sp in (
        ("seq_A", [0, 1], "dev"),
        ("seq_A", [35, 36], "cal"),
        ("seq_B", [0, 1], "dev"),
    ):
        for fid in fids:
            p = tmp_path / f"{seq_id}_{fid:06d}.jpg"
            cv2.imwrite(str(p), bgr)
            specs.append(
                FrameInputSpec(
                    sequence_id=seq_id,
                    frame_id=fid,
                    timestamp_s=round(fid * 0.1, 6),
                    image_path=p,
                    split=sp,  # type: ignore[arg-type]
                )
            )

    outputs = list(tracker.track_sequence(specs, image_width=800, image_height=600))
    assert len(outputs) == 6
    # 3 blocks -> reset called at start and end of each block (6 times)
    assert fake_model.spy_tracker.reset_calls == 6
    assert len(fake_model.track_calls) == 3
    for call in fake_model.track_calls:
        assert call["stream"] is True
        assert call["half"] is False
        assert call["device"] == "cpu"
        assert call["tracker"] == "bytetrack.yaml"

    # Non-monotonic timestamps within sequence must raise NonMonotonicTimestampError
    bad_specs = [
        FrameInputSpec("seq_bad", 0, 0.5, specs[0].image_path, "dev"),
        FrameInputSpec("seq_bad", 1, 0.5, specs[1].image_path, "dev"),
    ]
    with pytest.raises(NonMonotonicTimestampError, match="Non-monotonic"):
        list(tracker.track_sequence(bad_specs))

    # Single-frame track_frame auto-resets on sequence switch & enforces monotonic timestamps
    resets_before = fake_model.spy_tracker.reset_calls
    dets_f0 = tracker.track_frame(bgr, sequence_id="live_A", frame_id=0, timestamp_s=0.0)
    assert len(dets_f0) == 1
    with pytest.raises(NonMonotonicTimestampError, match="Non-monotonic"):
        tracker.track_frame(bgr, sequence_id="live_A", frame_id=1, timestamp_s=0.0)
    dets_b0 = tracker.track_frame(bgr, sequence_id="live_B", frame_id=0, timestamp_s=0.0)
    assert len(dets_b0) == 1
    assert fake_model.spy_tracker.reset_calls > resets_before


# ---------------------------------------------------------------------------
# 3. End-to-End 03_run_perception_cache.py, ParquetCacheReader, & SSD Guard
# ---------------------------------------------------------------------------


def _build_two_seq_gt_and_images(
    tmp_path: Path,
) -> tuple[Path, Path, pa.Table]:
    """Create valid 2-sequence gt_bev.parquet (with 30-frame buffer gaps) & 800x600 JPGs."""
    raw_root = tmp_path / "raw"
    bgr = cv2.cvtColor(_sample_rgb_scene(), cv2.COLOR_RGB2BGR)
    gt_rows: list[dict[str, Any]] = []

    for seq_id in ("Town10_9", "Town10_10"):
        roadside = raw_root / seq_id / "roadside"
        roadside.mkdir(parents=True)
        # dev: 0, 1; buffer dropped: 2..31; cal: 32, 33; buffer dropped: 34..63; test: 64, 65
        frame_defs = [
            (0, "dev"),
            (1, "dev"),
            (32, "cal"),
            (33, "cal"),
            (64, "test"),
            (65, "test"),
        ]
        # Write ALL contiguous jpgs (including buffer 2..31) to prove buffer frames are excluded
        for fid in range(66):
            cv2.imwrite(str(roadside / f"{fid:06d}_camera0.jpg"), bgr)
        for fid, split_name in frame_defs:
            gt_rows.append(
                {
                    "sequence_id": seq_id,
                    "frame_id": fid,
                    "timestamp_s": round(fid * 0.1, 6),
                    "gt_track_id": "4100",
                    "class_name": "car",
                    "gt_x_m": 1.0,
                    "gt_y_m": 15.0,
                    "gt_vx_ms": 0.0,
                    "gt_vy_ms": 4.0,
                    "split": split_name,
                }
            )

    gt_rows.sort(key=lambda r: (str(r["sequence_id"]), int(r["frame_id"]), str(r["gt_track_id"])))
    gt_table = pa.Table.from_pylist(gt_rows, schema=GT_BEV_ARROW_SCHEMA)
    gt_path = tmp_path / "processed" / "gt_bev.parquet"
    write_gt_bev_parquet(gt_path, gt_table, check_disk=False)
    return raw_root, gt_path, gt_table


def test_cli_perception_cache_and_parquet_cache_reader_roundtrip(tmp_path: Path) -> None:
    raw_root, gt_path, gt_table = _build_two_seq_gt_and_images(tmp_path)
    out_dir = tmp_path / "processed"

    class _MockYOLOPerFrame:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.predictor = SimpleNamespace(trackers=[], vid_path=[])

        def track(self, *, source: Any, **kwargs: Any) -> Any:
            assert kwargs["stream"] is True
            assert kwargs["half"] is False
            for idx, _batch in enumerate(source):
                # Emit 0 detections on the second frame of each block (idx == 1) to verify
                # ParquetCacheReader preserves empty GT frames for Kalman coasting!
                if idx == 1:
                    yield _make_fake_result([])
                else:
                    yield _make_fake_result(
                        [(150.0, 220.0, 260.0, 380.0, 0.87, 2, 1)]
                    )

    with patch("src.perception.detector_tracker.YOLO", _MockYOLOPerFrame):
        rc = cli_cache.main(
            [
                "--raw-root",
                str(raw_root),
                "--gt-parquet",
                str(gt_path),
                "--output-dir",
                str(out_dir),
                "--models",
                "yolo11n",
                "--weathers",
                "clean",
                "fog",
                "--device",
                "cpu",
                "--no-check-disk",
            ]
        )
    assert rc == 0

    clean_path = out_dir / "det_cache_yolo11n_clean.parquet"
    fog_path = out_dir / "det_cache_yolo11n_fog.parquet"
    assert clean_path.is_file()
    assert fog_path.is_file()

    # Strict composite FK validation against gt_bev.parquet (buffer frames absent)
    clean_tbl = read_det_cache_parquet(
        clean_path, gt_table=gt_table, image_width=800, image_height=600
    )
    assert clean_tbl.schema.equals(DET_CACHE_ARROW_SCHEMA)
    # 2 sequences * 3 split blocks * 1 non-empty frame per block = 6 rows
    assert clean_tbl.num_rows == 6

    reader: IPerceptionSource = ParquetCacheReader(
        clean_path, gt_table=gt_table, image_width=800, image_height=600
    )
    assert reader.sequence_ids == ("Town10_10", "Town10_9")

    frames_t9 = list(reader.iter_sequence_frames("Town10_9"))
    assert [fid for fid, _, _ in frames_t9] == [0, 1, 32, 33, 64, 65]
    assert len(frames_t9[0][2]) == 1
    assert isinstance(frames_t9[0][2][0], Detection2D)
    assert frames_t9[1][2] == []  # Empty detection frame preserved via GT composite index!

    assert isinstance(reader, ParquetCacheReader)
    test_only = list(reader.iter_sequence_frames("Town10_9", split="test"))
    assert [fid for fid, _, _ in test_only] == [64, 65]


def test_cli_perception_cache_standalone_no_gt_and_disk_guard(tmp_path: Path) -> None:
    raw_root, gt_path, _ = _build_two_seq_gt_and_images(tmp_path)
    out_dir = tmp_path / "processed"

    # SSD free-space guard must abort before touching disk
    gib = 1024**3
    usage_cls = type(shutil.disk_usage(tmp_path))
    low_disk = usage_cls(100 * gib, 71 * gib, 29 * gib)
    with (
        patch("src.infra.shutil.disk_usage", return_value=low_disk),
        pytest.raises(InsufficientDiskSpaceError, match="Unified Memory Swap"),
    ):
        cli_cache.main(
            [
                "--raw-root",
                str(raw_root),
                "--gt-parquet",
                str(gt_path),
                "--output-dir",
                str(out_dir),
                "--models",
                "yolo11n",
                "--weathers",
                "clean",
                "--device",
                "cpu",
            ]
        )

    # Standalone --no-gt-filter mode reads raw *_camera0.jpg frames with 10 Hz timestamps
    class _EmptyYOLO:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.predictor = SimpleNamespace(trackers=[], vid_path=[])

        def track(self, *, source: Any, **kwargs: Any) -> Any:
            del kwargs
            for _ in source:
                yield _make_fake_result([])

    with patch("src.perception.detector_tracker.YOLO", _EmptyYOLO):
        rc = cli_cache.main(
            [
                "--raw-root",
                str(raw_root),
                "--no-gt-filter",
                "--scenarios",
                "Town10_9",
                "--output-dir",
                str(out_dir),
                "--models",
                "yolo11s",
                "--weathers",
                "night",
                "--device",
                "cpu",
                "--no-check-disk",
            ]
        )
    assert rc == 0
    empty_tbl = read_det_cache_parquet(
        out_dir / "det_cache_yolo11s_night.parquet", image_width=800, image_height=600
    )
    assert empty_tbl.num_rows == 0

    # Direct conversion helper sanity check
    empty_from_helper = detections_to_det_cache_table([], image_width=800, image_height=600)
    assert empty_from_helper.num_rows == 0
