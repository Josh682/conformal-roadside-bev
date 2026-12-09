"""Indexed ground-truth BEV frame loader shared across calibration and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import pyarrow as pa

from src.contracts import SplitName, validate_split_label
from src.data_io.parquet_schema import validate_gt_bev_table
from src.exceptions import SchemaValidationError
from src.geometry.matching import GroundTruthBEVObject


@dataclass(frozen=True, slots=True)
class GTFrameRecord:
    """Ground-truth BEV objects and split metadata for one ``(sequence_id, frame_id)``."""

    sequence_id: str
    frame_id: int
    timestamp_s: float
    split: SplitName
    objects: tuple[GroundTruthBEVObject, ...]


def _build_gt_track_id_map(
    sequences: Sequence[str],
    raw_track_ids: Sequence[str],
) -> dict[tuple[str, str], int]:
    """Deterministically map per-sequence GT string IDs to unique non-negative ints."""
    by_seq: dict[str, set[str]] = {}
    for seq, raw_id in zip(sequences, raw_track_ids, strict=True):
        by_seq.setdefault(seq, set()).add(raw_id)

    mapping: dict[tuple[str, str], int] = {}
    for seq, id_set in by_seq.items():
        if all(tid.isdigit() for tid in id_set):
            parsed = {tid: int(tid) for tid in id_set}
            if len(set(parsed.values())) == len(id_set):
                for tid, tid_int in parsed.items():
                    mapping[(seq, tid)] = tid_int
                continue
        for idx, tid in enumerate(sorted(id_set)):
            mapping[(seq, tid)] = idx
    return mapping


def load_gt_bev_by_frame(
    gt_table: pa.Table,
    *,
    split_filter: SplitName | None = "test",
    allowed_splits: frozenset[SplitName] | None = None,
    scenarios: set[str] | None = None,
) -> tuple[dict[tuple[str, int], GTFrameRecord], dict[str, list[GTFrameRecord]]]:
    """Validate ``gt_bev.parquet`` and index GT BEV objects per sequence and frame."""
    validated = validate_gt_bev_table(gt_table)
    if split_filter is not None:
        validate_split_label(split_filter)
    if allowed_splits is not None:
        for sp_item in allowed_splits:
            validate_split_label(sp_item)

    seqs = cast(list[str], validated["sequence_id"].to_pylist())
    fids = cast(list[int], validated["frame_id"].to_pylist())
    tss = cast(list[float], validated["timestamp_s"].to_pylist())
    tids = cast(list[str], validated["gt_track_id"].to_pylist())
    cnames = cast(list[str], validated["class_name"].to_pylist())
    xs = cast(list[float], validated["gt_x_m"].to_pylist())
    ys = cast(list[float], validated["gt_y_m"].to_pylist())
    vxs = cast(list[float], validated["gt_vx_ms"].to_pylist())
    vys = cast(list[float], validated["gt_vy_ms"].to_pylist())
    splits = cast(list[str], validated["split"].to_pylist())

    id_map = _build_gt_track_id_map(seqs, tids)

    grouped_objects: dict[tuple[str, int], list[GroundTruthBEVObject]] = {}
    frame_meta: dict[tuple[str, int], tuple[float, SplitName]] = {}

    for seq, fid_raw, ts_raw, tid_raw, cname, x_raw, y_raw, vx_raw, vy_raw, sp_raw in zip(
        seqs, fids, tss, tids, cnames, xs, ys, vxs, vys, splits, strict=True
    ):
        if scenarios is not None and seq not in scenarios:
            continue
        sp = validate_split_label(sp_raw)
        if split_filter is not None and sp != split_filter:
            continue
        if allowed_splits is not None and sp not in allowed_splits:
            continue

        fid = int(fid_raw)
        ts = float(ts_raw)
        key = (seq, fid)
        if key not in frame_meta:
            frame_meta[key] = (ts, sp)
            grouped_objects[key] = []
        else:
            prev_ts, prev_sp = frame_meta[key]
            if abs(prev_ts - ts) > 1e-6 or prev_sp != sp:
                raise SchemaValidationError(
                    f"Inconsistent timestamp/split inside GT frame {key}: "
                    f"({prev_ts}, {prev_sp}) vs ({ts}, {sp})."
                )

        grouped_objects[key].append(
            GroundTruthBEVObject(
                sequence_id=seq,
                frame_id=fid,
                gt_track_id=id_map[(seq, tid_raw)],
                class_name=cname,
                x_m=float(x_raw),
                y_m=float(y_raw),
                vx_ms=float(vx_raw),
                vy_ms=float(vy_raw),
            )
        )

    records_by_key: dict[tuple[str, int], GTFrameRecord] = {}
    records_by_seq: dict[str, list[GTFrameRecord]] = {}
    for key in sorted(frame_meta.keys()):
        seq, fid = key
        ts, sp = frame_meta[key]
        objs = tuple(sorted(grouped_objects[key], key=lambda item: item.gt_track_id))
        rec = GTFrameRecord(
            sequence_id=seq,
            frame_id=fid,
            timestamp_s=ts,
            split=sp,
            objects=objs,
        )
        records_by_key[key] = rec
        records_by_seq.setdefault(seq, []).append(rec)

    for seq in records_by_seq:
        records_by_seq[seq].sort(key=lambda item: (item.frame_id, item.timestamp_s))

    return records_by_key, records_by_seq


__all__ = ["GTFrameRecord", "load_gt_bev_by_frame"]
