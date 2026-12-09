"""Class-group-aware Hungarian matching between BEV predictions and ground truth.

Implements F2.2 (Euclidean BEV cost matrix with VRU vs 4-wheel compatibility
checks, linear sum assignment, and 3.0 m distance gating).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, Protocol

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

from src.contracts import CLASS_PHYSICAL_RADIUS_M
from src.exceptions import SchemaValidationError

VRU_CLASSES: Final[frozenset[str]] = frozenset({"person", "bicycle", "motorcycle"})
FOUR_WHEEL_CLASSES: Final[frozenset[str]] = frozenset({"car", "bus", "truck"})
INCOMPATIBLE_CLASS_COST: Final[float] = 1e6
DEFAULT_MATCH_GATE_M: Final[float] = 3.0

ClassGroup = Literal["VRU", "VEHICLE_4W"]


class MatchableBEVPrediction(Protocol):
    """Structural protocol satisfied by ``BEVObjectState`` and ``ProjectedDetection``."""

    @property
    def sequence_id(self) -> str: ...

    @property
    def frame_id(self) -> int: ...

    @property
    def track_id(self) -> int: ...

    @property
    def class_name(self) -> str: ...

    @property
    def x_m(self) -> float: ...

    @property
    def y_m(self) -> float: ...

    @property
    def is_out_of_range(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class GroundTruthBEVObject:
    """Validated metric BEV ground-truth object for a single frame."""

    sequence_id: str
    frame_id: int
    gt_track_id: int
    class_name: str
    x_m: float
    y_m: float
    vx_ms: float = 0.0
    vy_ms: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id.strip():
            raise SchemaValidationError("'sequence_id' must be a non-empty string.")
        if (
            isinstance(self.frame_id, bool)
            or not isinstance(self.frame_id, int)
            or self.frame_id < 0
        ):
            raise SchemaValidationError(
                f"'frame_id' must be an integer >= 0, got {self.frame_id!r}."
            )
        if (
            isinstance(self.gt_track_id, bool)
            or not isinstance(self.gt_track_id, int)
            or self.gt_track_id < 0
        ):
            raise SchemaValidationError(
                f"'gt_track_id' must be an integer >= 0, got {self.gt_track_id!r}."
            )
        if self.class_name not in CLASS_PHYSICAL_RADIUS_M:
            raise SchemaValidationError(
                f"Unknown 'class_name' '{self.class_name}'; expected one of "
                f"{sorted(CLASS_PHYSICAL_RADIUS_M)}."
            )
        for field_name, val in (
            ("x_m", self.x_m),
            ("y_m", self.y_m),
            ("vx_ms", self.vx_ms),
            ("vy_ms", self.vy_ms),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise SchemaValidationError(f"'{field_name}' must be finite, got {val!r}.")


@dataclass(frozen=True, slots=True)
class MatchedPair:
    """Accepted prediction-to-ground-truth BEV correspondence."""

    pred_index: int
    gt_index: int
    pred_track_id: int
    gt_track_id: int
    pred_class_name: str
    gt_class_name: str
    distance_m: float
    dx_m: float
    dy_m: float


@dataclass(frozen=True, slots=True)
class FrameMatchingResult:
    """Full matching summary for a single ``(sequence_id, frame_id)``."""

    sequence_id: str | None
    frame_id: int | None
    matches: tuple[MatchedPair, ...]
    unmatched_pred_indices: tuple[int, ...]
    unmatched_gt_indices: tuple[int, ...]
    excluded_out_of_range_pred_indices: tuple[int, ...]


def get_class_group(class_name: str) -> ClassGroup:
    """Return the matching compatibility group (VRU vs VEHICLE_4W) for a canonical class."""
    if class_name in VRU_CLASSES:
        return "VRU"
    if class_name in FOUR_WHEEL_CLASSES:
        return "VEHICLE_4W"
    raise SchemaValidationError(
        f"Unknown canonical class '{class_name}' for class-group matching."
    )


def are_class_groups_compatible(class_a: str, class_b: str) -> bool:
    """Return True iff two canonical classes belong to the same physical class group."""
    return get_class_group(class_a) == get_class_group(class_b)


def build_bev_cost_matrix(
    predictions: Sequence[MatchableBEVPrediction],
    ground_truths: Sequence[GroundTruthBEVObject],
) -> npt.NDArray[np.float64]:
    """Construct the ``(N_pred, N_gt)`` Euclidean BEV matching cost matrix.

    Incompatible class-group pairs are assigned ``INCOMPATIBLE_CLASS_COST = 1e6``.
    """
    n_pred = len(predictions)
    n_gt = len(ground_truths)
    cost = np.full((n_pred, n_gt), INCOMPATIBLE_CLASS_COST, dtype=np.float64)
    if n_pred == 0 or n_gt == 0:
        return cost

    pred_xy = np.empty((n_pred, 2), dtype=np.float64)
    pred_groups: list[ClassGroup] = []
    for i, pred in enumerate(predictions):
        if pred.is_out_of_range:
            raise SchemaValidationError(
                f"Out-of-range prediction at index {i} cannot enter Hungarian cost matrix."
            )
        if not (math.isfinite(pred.x_m) and math.isfinite(pred.y_m)):
            raise SchemaValidationError(
                f"Prediction at index {i} has non-finite BEV coordinates ({pred.x_m}, {pred.y_m})."
            )
        pred_xy[i, 0] = float(pred.x_m)
        pred_xy[i, 1] = float(pred.y_m)
        pred_groups.append(get_class_group(pred.class_name))

    gt_xy = np.empty((n_gt, 2), dtype=np.float64)
    gt_groups: list[ClassGroup] = []
    for j, gt in enumerate(ground_truths):
        gt_xy[j, 0] = float(gt.x_m)
        gt_xy[j, 1] = float(gt.y_m)
        gt_groups.append(get_class_group(gt.class_name))

    diffs = pred_xy[:, None, :] - gt_xy[None, :, :]
    dists = np.hypot(diffs[:, :, 0], diffs[:, :, 1])
    compatible = np.array(
        [[pg == gg for gg in gt_groups] for pg in pred_groups],
        dtype=bool,
    )
    cost[compatible] = dists[compatible]
    return cost


def _validate_frame_composite_key(
    predictions: Sequence[MatchableBEVPrediction],
    ground_truths: Sequence[GroundTruthBEVObject],
) -> tuple[str | None, int | None]:
    """Ensure all predictions and ground truths belong to a single (sequence_id, frame_id)."""
    seq_id: str | None = None
    frame_id: int | None = None
    for item in predictions:
        item_key = (item.sequence_id, item.frame_id)
        if seq_id is None:
            seq_id, frame_id = item_key
        elif item_key != (seq_id, frame_id):
            raise SchemaValidationError(
                "Composite key mismatch in predictions: "
                f"expected {(seq_id, frame_id)}, got {item_key}."
            )
    for gt in ground_truths:
        gt_key = (gt.sequence_id, gt.frame_id)
        if seq_id is None:
            seq_id, frame_id = gt_key
        elif gt_key != (seq_id, frame_id):
            raise SchemaValidationError(
                "Composite key mismatch between predictions and ground_truths: "
                f"expected {(seq_id, frame_id)}, got {gt_key}."
            )
    return seq_id, frame_id


def match_frame_predictions_to_gt(
    predictions: Sequence[MatchableBEVPrediction],
    ground_truths: Sequence[GroundTruthBEVObject],
    *,
    match_gate_m: float = DEFAULT_MATCH_GATE_M,
) -> FrameMatchingResult:
    """Solve optimal 1-to-1 BEV matching on a single ``(sequence_id, frame_id)``.

    Excludes ``is_out_of_range`` predictions before solving, enforces VRU vs 4-wheel
    class-group compatibility, and rejects assignments with distance ``> match_gate_m``.
    """
    if (
        isinstance(match_gate_m, bool)
        or not isinstance(match_gate_m, (int, float))
        or not math.isfinite(float(match_gate_m))
        or float(match_gate_m) <= 0.0
    ):
        raise SchemaValidationError(
            f"'match_gate_m' must be finite and > 0.0, got {match_gate_m!r}."
        )
    gate_m = float(match_gate_m)
    seq_id, frame_id = _validate_frame_composite_key(predictions, ground_truths)

    valid_indices: list[int] = []
    oor_indices: list[int] = []
    for idx, pred in enumerate(predictions):
        if pred.is_out_of_range or not (math.isfinite(pred.x_m) and math.isfinite(pred.y_m)):
            oor_indices.append(idx)
        else:
            valid_indices.append(idx)

    if not valid_indices or not ground_truths:
        return FrameMatchingResult(
            sequence_id=seq_id,
            frame_id=frame_id,
            matches=(),
            unmatched_pred_indices=tuple(valid_indices),
            unmatched_gt_indices=tuple(range(len(ground_truths))),
            excluded_out_of_range_pred_indices=tuple(oor_indices),
        )

    valid_preds = [predictions[i] for i in valid_indices]
    cost_matrix = build_bev_cost_matrix(valid_preds, ground_truths)
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches: list[MatchedPair] = []
    matched_valid_positions: set[int] = set()
    matched_gt_indices: set[int] = set()

    for r_raw, c_raw in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        r_idx = int(r_raw)
        c_idx = int(c_raw)
        pair_cost = float(cost_matrix[r_idx, c_idx])
        pred = valid_preds[r_idx]
        gt = ground_truths[c_idx]
        if pair_cost <= gate_m and are_class_groups_compatible(pred.class_name, gt.class_name):
            orig_pred_idx = valid_indices[r_idx]
            matches.append(
                MatchedPair(
                    pred_index=orig_pred_idx,
                    gt_index=c_idx,
                    pred_track_id=pred.track_id,
                    gt_track_id=gt.gt_track_id,
                    pred_class_name=pred.class_name,
                    gt_class_name=gt.class_name,
                    distance_m=pair_cost,
                    dx_m=float(pred.x_m) - float(gt.x_m),
                    dy_m=float(pred.y_m) - float(gt.y_m),
                )
            )
            matched_valid_positions.add(r_idx)
            matched_gt_indices.add(c_idx)

    unmatched_preds = tuple(
        valid_indices[i] for i in range(len(valid_indices)) if i not in matched_valid_positions
    )
    unmatched_gts = tuple(j for j in range(len(ground_truths)) if j not in matched_gt_indices)

    return FrameMatchingResult(
        sequence_id=seq_id,
        frame_id=frame_id,
        matches=tuple(matches),
        unmatched_pred_indices=unmatched_preds,
        unmatched_gt_indices=unmatched_gts,
        excluded_out_of_range_pred_indices=tuple(oor_indices),
    )


__all__ = [
    "DEFAULT_MATCH_GATE_M",
    "FOUR_WHEEL_CLASSES",
    "INCOMPATIBLE_CLASS_COST",
    "VRU_CLASSES",
    "ClassGroup",
    "FrameMatchingResult",
    "GroundTruthBEVObject",
    "MatchableBEVPrediction",
    "MatchedPair",
    "are_class_groups_compatible",
    "build_bev_cost_matrix",
    "get_class_group",
    "match_frame_predictions_to_gt",
]
