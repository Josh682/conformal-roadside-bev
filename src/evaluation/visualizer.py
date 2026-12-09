"""Headless offscreen 1280x720 Dual-Pane visualizer and ``IVisualSink`` adapters.

Implements M5.1 visual contracts from ``docs/DESIGN_SYSTEM.md`` and ``docs/ARCHITECTURE.md``:
- Fixed BGR uint8 canvas ``(720, 1280, 3)``: Header HUD (48 px), Left Camera Pane (768x592),
  Right BEV Metric Plot (512x592 -> active 430x540 over [-15, 15]m x [0, 45]m), Footer HUD (80 px).
- Aspect-preserving letterboxing for both ``800x600`` TruckV2X and ``1920x1080`` local CCTV video.
- Strict 4-tier risk precedence (``HIGH_UNCERTAINTY`` > ``CRITICAL`` > ``WARNING`` > ``SAFE``),
  4-frame blinking CPA line on ``CRITICAL``, ``[TRUNC]`` dual amber edge, 50%-opacity dashed
  coasting overlays, and zero ellipses / scalar TTC display in ``M0``/``M1``.
- Headless-only rendering (never calls ``cv2.imshow`` or ``cv2.warpPerspective``).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import cv2
import numpy as np
import numpy.typing as npt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from src.contracts import (
    MIN_FREE_DISK_GB,
    AblationVariant,
    BEVObjectState,
    ConflictPairResult,
    Detection2D,
    RiskStatus,
    WeatherScenario,
)
from src.exceptions import SchemaValidationError
from src.infra import atomic_temp_path, check_free_disk_space

# Canvas geometry constants from docs/DESIGN_SYSTEM.md Section 2
CANVAS_WIDTH: Final[int] = 1280
CANVAS_HEIGHT: Final[int] = 720
HEADER_HEIGHT: Final[int] = 48
BODY_Y0: Final[int] = 48
BODY_HEIGHT: Final[int] = 592
LEFT_PANE_WIDTH: Final[int] = 768
RIGHT_PANE_X0: Final[int] = 768
RIGHT_PANE_WIDTH: Final[int] = 512
FOOTER_Y0: Final[int] = 640
FOOTER_HEIGHT: Final[int] = 80

# BEV plot inner area inside 512x592 right pane (41 px X pad, 26 px Y pad -> 430x540)
BEV_PLOT_PAD_X: Final[int] = 41
BEV_PLOT_PAD_Y: Final[int] = 26
BEV_PLOT_X0: Final[int] = RIGHT_PANE_X0 + BEV_PLOT_PAD_X  # 809
BEV_PLOT_Y0: Final[int] = BODY_Y0 + BEV_PLOT_PAD_Y        # 74
BEV_PLOT_WIDTH: Final[int] = RIGHT_PANE_WIDTH - (2 * BEV_PLOT_PAD_X)  # 430
BEV_PLOT_HEIGHT: Final[int] = BODY_HEIGHT - (2 * BEV_PLOT_PAD_Y)      # 540
BEV_DISPLAY_X_MIN_M: Final[float] = -15.0
BEV_DISPLAY_X_MAX_M: Final[float] = 15.0
BEV_DISPLAY_Y_MIN_M: Final[float] = 0.0
BEV_DISPLAY_Y_MAX_M: Final[float] = 45.0
BEV_SCALE_X_PX_PER_M: Final[float] = BEV_PLOT_WIDTH / (BEV_DISPLAY_X_MAX_M - BEV_DISPLAY_X_MIN_M)
BEV_SCALE_Y_PX_PER_M: Final[float] = BEV_PLOT_HEIGHT / (BEV_DISPLAY_Y_MAX_M - BEV_DISPLAY_Y_MIN_M)

# Clip budget guardrails (raised from 30 s to 120 s / 2 min max clip budget)
MAX_DEMO_CLIP_DURATION_S: Final[float] = 120.0
DEFAULT_R_Y_HIGH_UNC_M: Final[float] = 4.0

# Exact BGR palette from docs/DESIGN_SYSTEM.md Section 3
COLOR_SLATE_BG_BGR: Final[tuple[int, int, int]] = (42, 23, 15)        # #0F172A
COLOR_GRID_BGR: Final[tuple[int, int, int]] = (85, 65, 51)            # #334155
COLOR_BORDER_BGR: Final[tuple[int, int, int]] = (105, 85, 71)
COLOR_ROI_CYAN_BGR: Final[tuple[int, int, int]] = (248, 189, 56)      # #38BDF8
COLOR_WHITE_BGR: Final[tuple[int, int, int]] = (255, 255, 255)
COLOR_TEXT_MUTED_BGR: Final[tuple[int, int, int]] = (203, 213, 225)

STATUS_BGR: Final[dict[RiskStatus, tuple[int, int, int]]] = {
    "HIGH_UNCERTAINTY": (247, 85, 168),  # #A855F7
    "SAFE": (94, 197, 34),               # #22C55E
    "CRITICAL": (68, 68, 239),           # #EF4444
    "WARNING": (11, 158, 245),           # #F59E0B
}
STATUS_ELLIPSE_ALPHA: Final[dict[RiskStatus, float]] = {
    "HIGH_UNCERTAINTY": 0.22,
    "SAFE": 0.20,
    "CRITICAL": 0.35,
    "WARNING": 0.28,
}
STATUS_OUTLINE_THICKNESS: Final[dict[RiskStatus, int]] = {
    "HIGH_UNCERTAINTY": 2,
    "SAFE": 1,
    "CRITICAL": 3,
    "WARNING": 2,
}
RISK_PRECEDENCE_ORDER: Final[dict[RiskStatus, int]] = {
    "HIGH_UNCERTAINTY": 0,
    "CRITICAL": 1,
    "WARNING": 2,
    "SAFE": 3,
}

_VRU_CLASS_NAMES: Final[frozenset[str]] = frozenset({"person", "bicycle", "motorcycle"})
_MODE_LABELS: Final[dict[AblationVariant, str]] = {
    "M0": "M0 (Raw Diff)",
    "M1": "M1 (+Kalman)",
    "M2": "M2 (+Split CP)",
    "M3": "M3 (+Adaptive CP)",
    "M4": "M4 (+Online ACI)",
}


class IVisualSink(Protocol):
    """Output port for rendered ``(720, 1280, 3)`` BGR dual-pane visualization frames."""

    def write_frame(
        self,
        canvas_bgr: npt.NDArray[np.uint8],
        *,
        frame_id: int,
        timestamp_s: float,
    ) -> None:
        """Consume one rendered BGR frame."""
        ...

    def close(self) -> None:
        """Flush and release any open video or figure resources."""
        ...


@dataclass(frozen=True, slots=True)
class LetterboxTransform:
    """Aspect-preserving mapping from camera image coordinates into the 768x592 left pane."""

    src_width: int
    src_height: int
    scale: float
    scaled_width: int
    scaled_height: int
    offset_x: int
    offset_y: int

    def map_point(self, u_px: float, v_px: float) -> tuple[int, int]:
        """Map camera pixel ``(u, v)`` into canvas coordinates inside left pane."""
        u_disp = round(self.scale * float(u_px) + float(self.offset_x))
        v_disp = round(float(BODY_Y0) + self.scale * float(v_px) + float(self.offset_y))
        return (u_disp, v_disp)


def compute_letterbox_transform(
    src_width: int,
    src_height: int,
    *,
    pane_width: int = LEFT_PANE_WIDTH,
    pane_height: int = BODY_HEIGHT,
) -> LetterboxTransform:
    """Compute uniform aspect-preserving letterbox scale and centered offsets."""
    if src_width < 1 or src_height < 1:
        raise SchemaValidationError(
            f"Source dimensions must be >= 1, got ({src_width}, {src_height})."
        )
    scale = min(float(pane_width) / float(src_width), float(pane_height) / float(src_height))
    scaled_w = max(1, min(pane_width, round(scale * float(src_width))))
    scaled_h = max(1, min(pane_height, round(scale * float(src_height))))
    offset_x = (pane_width - scaled_w) // 2
    offset_y = (pane_height - scaled_h) // 2
    return LetterboxTransform(
        src_width=src_width,
        src_height=src_height,
        scale=scale,
        scaled_width=scaled_w,
        scaled_height=scaled_h,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def bev_meters_to_canvas_px(x_m: float, y_m: float) -> tuple[int, int]:
    """Map metric BEV ``(X, Y)`` in meters to ``(px, py)`` inside the Right Panel plot."""
    px = round(float(BEV_PLOT_X0) + (float(x_m) - BEV_DISPLAY_X_MIN_M) * BEV_SCALE_X_PX_PER_M)
    py = round(
        float(BEV_PLOT_Y0 + BEV_PLOT_HEIGHT)
        - (float(y_m) - BEV_DISPLAY_Y_MIN_M) * BEV_SCALE_Y_PX_PER_M
    )
    return (px, py)


def _clamp_point_to_bev_plot(px: int, py: int) -> tuple[int, int]:
    return (
        max(BEV_PLOT_X0, min(BEV_PLOT_X0 + BEV_PLOT_WIDTH - 1, px)),
        max(BEV_PLOT_Y0, min(BEV_PLOT_Y0 + BEV_PLOT_HEIGHT - 1, py)),
    )


def _draw_dashed_line(
    img: npt.NDArray[np.uint8],
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    dash_px: int = 8,
    gap_px: int = 6,
) -> None:
    """Draw an anti-aliased dashed line segment directly on ``img``."""
    x1, y1 = float(pt1[0]), float(pt1[1])
    x2, y2 = float(pt2[0]), float(pt2[1])
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    stride = float(max(1, dash_px + gap_px))
    pos = 0.0
    while pos < dist:
        end_pos = min(dist, pos + float(dash_px))
        p_start = (round(x1 + ux * pos), round(y1 + uy * pos))
        p_end = (round(x1 + ux * end_pos), round(y1 + uy * end_pos))
        cv2.line(img, p_start, p_end, color, thickness, cv2.LINE_AA)
        pos += stride


def _draw_dashed_rect(
    img: npt.NDArray[np.uint8],
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness=thickness, dash_px=6, gap_px=4)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness=thickness, dash_px=6, gap_px=4)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness=thickness, dash_px=6, gap_px=4)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness=thickness, dash_px=6, gap_px=4)


def _draw_dashed_ellipse(
    img: npt.NDArray[np.uint8],
    center: tuple[int, int],
    axes: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
    segments: int = 16,
) -> None:
    step_deg = 360.0 / float(max(4, segments))
    for idx in range(0, segments, 2):
        start_angle = idx * step_deg
        end_angle = start_angle + step_deg * 0.72
        cv2.ellipse(img, center, axes, 0.0, start_angle, end_angle, color, thickness, cv2.LINE_AA)


def _blend_filled_ellipse_roi(
    canvas: npt.NDArray[np.uint8],
    center: tuple[int, int],
    axes: tuple[int, int],
    color: tuple[int, int, int],
    *,
    alpha: float,
    clip_box: tuple[int, int, int, int],
) -> None:
    """Alpha-blend a filled ellipse using only its clipped bounding ROI (<0.1 ms)."""
    rx, ry = axes
    if rx < 1 or ry < 1 or alpha <= 0.0:
        return
    bx0, by0, bx1, by1 = clip_box
    x0 = max(bx0, center[0] - rx - 2)
    y0 = max(by0, center[1] - ry - 2)
    x1 = min(bx1, center[0] + rx + 3)
    y1 = min(by1, center[1] + ry + 3)
    if x1 <= x0 or y1 <= y0:
        return

    roi = canvas[y0:y1, x0:x1]
    overlay = roi.copy()
    local_center = (center[0] - x0, center[1] - y0)
    cv2.ellipse(overlay, local_center, (rx, ry), 0.0, 0.0, 360.0, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _blend_box_roi(
    canvas: npt.NDArray[np.uint8],
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    *,
    alpha: float,
    clip_box: tuple[int, int, int, int],
) -> None:
    bx0, by0, bx1, by1 = clip_box
    x0 = max(bx0, min(pt1[0], pt2[0]))
    y0 = max(by0, min(pt1[1], pt2[1]))
    x1 = min(bx1, max(pt1[0], pt2[0]))
    y1 = min(by1, max(pt1[1], pt2[1]))
    if x1 <= x0 or y1 <= y0 or alpha <= 0.0:
        return
    roi = canvas[y0:y1, x0:x1]
    tint = np.empty_like(roi)
    tint[:, :] = color
    cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _compute_object_status_map(
    states: Sequence[BEVObjectState],
    conflicts: Sequence[ConflictPairResult],
    *,
    r_y_high_unc_m: float = DEFAULT_R_Y_HIGH_UNC_M,
) -> dict[int, RiskStatus]:
    """Determine highest-precedence risk status per object track ID."""
    status_by_tid: dict[int, RiskStatus] = {}
    for st in states:
        is_high_unc = st.is_out_of_range or (float(st.r_y_m) > float(r_y_high_unc_m))
        status_by_tid[st.track_id] = "HIGH_UNCERTAINTY" if is_high_unc else "SAFE"

    for conflict in conflicts:
        c_prio = RISK_PRECEDENCE_ORDER[conflict.status]
        for tid in (conflict.track_id_a, conflict.track_id_b):
            curr = status_by_tid.get(tid, "SAFE")
            if c_prio < RISK_PRECEDENCE_ORDER[curr]:
                status_by_tid[tid] = conflict.status
    return status_by_tid


def _build_static_canvas_template() -> npt.NDArray[np.uint8]:
    """Pre-render static canvas background, HUD dividers, and 5 m BEV grid once."""
    template = np.empty((CANVAS_HEIGHT, CANVAS_WIDTH, 3), dtype=np.uint8)
    template[:, :] = COLOR_SLATE_BG_BGR

    # Header & Footer separators + Left/Right divider
    cv2.line(template, (0, BODY_Y0 - 1), (CANVAS_WIDTH - 1, BODY_Y0 - 1), COLOR_BORDER_BGR, 1)
    cv2.line(template, (0, FOOTER_Y0), (CANVAS_WIDTH - 1, FOOTER_Y0), COLOR_BORDER_BGR, 1)
    cv2.line(
        template,
        (RIGHT_PANE_X0, BODY_Y0),
        (RIGHT_PANE_X0, FOOTER_Y0 - 1),
        COLOR_BORDER_BGR,
        1,
    )

    # Panel title in right pane top margin
    cv2.putText(
        template,
        "BEV METRIC SPACE (5m GRID)",
        (BEV_PLOT_X0, BODY_Y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        COLOR_TEXT_MUTED_BGR,
        1,
        cv2.LINE_AA,
    )

    # 5 m grid lines in active BEV plot
    x_right = BEV_PLOT_X0 + BEV_PLOT_WIDTH
    y_bottom = BEV_PLOT_Y0 + BEV_PLOT_HEIGHT

    for x_m in range(-15, 16, 5):
        px, _ = bev_meters_to_canvas_px(float(x_m), 0.0)
        cv2.line(template, (px, BEV_PLOT_Y0), (px, y_bottom), COLOR_GRID_BGR, 1)
        if x_m in (-15, 0, 15):
            label = f"X={x_m:+d}m" if x_m != 0 else "X=0m"
            cv2.putText(
                template,
                label,
                (px - 18, y_bottom + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.37,
                COLOR_TEXT_MUTED_BGR,
                1,
                cv2.LINE_AA,
            )

    for y_m in range(0, 46, 5):
        _, py = bev_meters_to_canvas_px(0.0, float(y_m))
        cv2.line(template, (BEV_PLOT_X0, py), (x_right, py), COLOR_GRID_BGR, 1)
        if y_m in (0, 15, 30, 45):
            cv2.putText(
                template,
                f"Y={y_m}m",
                (RIGHT_PANE_X0 + 4, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                COLOR_TEXT_MUTED_BGR,
                1,
                cv2.LINE_AA,
            )

    # Plot outer border + camera [CAM] triangle at (X=0, Y=0)
    cv2.rectangle(template, (BEV_PLOT_X0, BEV_PLOT_Y0), (x_right, y_bottom), COLOR_BORDER_BGR, 1)
    cam_px, cam_py = bev_meters_to_canvas_px(0.0, 0.0)
    tri = np.array(
        [[cam_px, cam_py - 8], [cam_px - 7, cam_py + 4], [cam_px + 7, cam_py + 4]],
        dtype=np.int32,
    )
    cv2.fillPoly(template, [tri], COLOR_ROI_CYAN_BGR)
    cv2.putText(
        template,
        "[CAM]",
        (cam_px + 10, cam_py + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        COLOR_ROI_CYAN_BGR,
        1,
        cv2.LINE_AA,
    )
    return template


class DualPaneVisualizer:
    """Stateless offscreen BGR ``(720, 1280, 3)`` dual-pane frame renderer."""

    def __init__(self, *, r_y_high_unc_m: float = DEFAULT_R_Y_HIGH_UNC_M) -> None:
        if r_y_high_unc_m <= 0.0 or not math.isfinite(r_y_high_unc_m):
            raise SchemaValidationError(f"'r_y_high_unc_m' must be > 0, got {r_y_high_unc_m}.")
        self.r_y_high_unc_m = float(r_y_high_unc_m)
        self._base_template = _build_static_canvas_template()
        self._letterbox_cache: dict[tuple[int, int], LetterboxTransform] = {}

    def _get_letterbox(self, width: int, height: int) -> LetterboxTransform:
        key = (width, height)
        cached = self._letterbox_cache.get(key)
        if cached is None:
            cached = compute_letterbox_transform(width, height)
            self._letterbox_cache[key] = cached
        return cached

    def render_frame(
        self,
        *,
        frame_bgr: npt.NDArray[np.uint8] | None,
        detections: Sequence[Detection2D],
        bev_states: Sequence[BEVObjectState],
        conflicts: Sequence[ConflictPairResult],
        variant: AblationVariant,
        weather: WeatherScenario | str = "clean",
        frame_index: int = 0,
        alpha_t: float | None = None,
        fps: float | None = None,
        roi_polygon_px: Sequence[tuple[float, float]] | None = None,
        source_size_wh: tuple[int, int] | None = None,
    ) -> npt.NDArray[np.uint8]:
        """Render a complete ``(720, 1280, 3)`` uint8 BGR dual-pane canvas."""
        canvas = self._base_template.copy()

        # Resolve source image dimensions & draw letterboxed camera image in Left Pane
        if frame_bgr is not None:
            if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
                raise SchemaValidationError(
                    "'frame_bgr' must have shape (H, W, 3) uint8, got "
                    f"shape={frame_bgr.shape}, dtype={frame_bgr.dtype}."
                )
            src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
            lb = self._get_letterbox(src_w, src_h)
            resized = cv2.resize(
                frame_bgr,
                (lb.scaled_width, lb.scaled_height),
                interpolation=cv2.INTER_LINEAR,
            )
            dst_y = BODY_Y0 + lb.offset_y
            dst_x = lb.offset_x
            canvas[dst_y : dst_y + lb.scaled_height, dst_x : dst_x + lb.scaled_width] = resized
        else:
            src_w, src_h = source_size_wh if source_size_wh is not None else (800, 600)
            lb = self._get_letterbox(src_w, src_h)

        # Draw ROI calibration polygon in Left Pane
        if roi_polygon_px is not None and len(roi_polygon_px) >= 3:
            pts = np.array(
                [lb.map_point(u, v) for u, v in roi_polygon_px],
                dtype=np.int32,
            ).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], True, COLOR_ROI_CYAN_BGR, 1, cv2.LINE_AA)

        status_by_tid = _compute_object_status_map(
            bev_states,
            conflicts,
            r_y_high_unc_m=self.r_y_high_unc_m,
        )
        state_by_tid: dict[int, BEVObjectState] = {st.track_id: st for st in bev_states}
        det_by_tid: dict[int, Detection2D] = {
            det.track_id: det for det in detections if det.track_id >= 0
        }

        self._draw_left_pane_overlays(
            canvas,
            lb=lb,
            detections=detections,
            bev_states=bev_states,
            status_by_tid=status_by_tid,
            det_by_tid=det_by_tid,
        )
        self._draw_right_bev_overlays(
            canvas,
            bev_states=bev_states,
            conflicts=conflicts,
            status_by_tid=status_by_tid,
            state_by_tid=state_by_tid,
            variant=variant,
            frame_index=frame_index,
        )
        self._draw_header_hud(
            canvas,
            variant=variant,
            weather=weather,
            alpha_t=alpha_t,
            fps=fps,
        )
        self._draw_footer_hud(
            canvas,
            bev_states=bev_states,
            conflicts=conflicts,
            variant=variant,
        )
        return canvas

    def _draw_left_pane_overlays(
        self,
        canvas: npt.NDArray[np.uint8],
        *,
        lb: LetterboxTransform,
        detections: Sequence[Detection2D],
        bev_states: Sequence[BEVObjectState],
        status_by_tid: Mapping[int, RiskStatus],
        det_by_tid: Mapping[int, Detection2D],
    ) -> None:
        left_clip = (0, BODY_Y0, LEFT_PANE_WIDTH, FOOTER_Y0)

        # Render active detections in Left Pane
        for det in detections:
            status = status_by_tid.get(det.track_id, "SAFE")
            color = STATUS_BGR[status]
            x1_d, y1_d = lb.map_point(det.x1, det.y1)
            x2_d, y2_d = lb.map_point(det.x2, det.y2)
            x1_c = max(0, min(LEFT_PANE_WIDTH - 1, x1_d))
            y1_c = max(BODY_Y0, min(FOOTER_Y0 - 1, y1_d))
            x2_c = max(x1_c + 1, min(LEFT_PANE_WIDTH - 1, x2_d))
            y2_c = max(y1_c + 1, min(FOOTER_Y0 - 1, y2_d))

            cv2.rectangle(canvas, (x1_c, y1_c), (x2_c, y2_c), color, 2, cv2.LINE_AA)
            if det.is_truncated:
                # Dual amber bottom accent + [TRUNC] badge per DESIGN_SYSTEM Section 4
                amber = STATUS_BGR["WARNING"]
                cv2.line(canvas, (x1_c, y2_c), (x2_c, y2_c), amber, 2, cv2.LINE_AA)
                y2_inner = max(y1_c + 1, y2_c - 4)
                cv2.line(canvas, (x1_c, y2_inner), (x2_c, y2_inner), amber, 2, cv2.LINE_AA)

            tid_str = f"#{det.track_id}" if det.track_id >= 0 else "#?"
            trunc_tag = " [TRUNC]" if det.is_truncated else ""
            label = f"{tid_str} {det.class_name}{trunc_tag}"
            text_y = max(BODY_Y0 + 13, y1_c - 5)
            cv2.putText(
                canvas,
                label,
                (x1_c, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

            # Bottom-center ground-plane contact point (white radius 3 + risk ring radius 5)
            u_bc, v_bc = det.bottom_center_uv
            bc_px = lb.map_point(u_bc, v_bc)
            if left_clip[0] <= bc_px[0] < left_clip[2] and left_clip[1] <= bc_px[1] < left_clip[3]:
                cv2.circle(canvas, bc_px, 5, color, 2, cv2.LINE_AA)
                cv2.circle(canvas, bc_px, 3, COLOR_WHITE_BGR, -1, cv2.LINE_AA)

        # Render coasting tracks (1 <= missed_frames <= 5) at 50% opacity in Left Pane
        for st in bev_states:
            if st.missed_frames == 0 or st.track_id in det_by_tid:
                continue
            status = status_by_tid.get(st.track_id, "SAFE")
            color = STATUS_BGR[status]
            u_c, v_c = lb.map_point(st.u_px, st.v_px)
            bx1 = max(0, u_c - 18)
            by1 = max(BODY_Y0, v_c - 28)
            bx2 = min(LEFT_PANE_WIDTH - 1, u_c + 18)
            by2 = min(FOOTER_Y0 - 1, v_c)
            _blend_box_roi(canvas, (bx1, by1), (bx2, by2), color, alpha=0.18, clip_box=left_clip)
            _draw_dashed_rect(canvas, (bx1, by1), (bx2, by2), color, thickness=1)
            cv2.putText(
                canvas,
                f"#{st.track_id} [COAST {st.missed_frames}]",
                (bx1, max(BODY_Y0 + 13, by1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

    def _draw_right_bev_overlays(
        self,
        canvas: npt.NDArray[np.uint8],
        *,
        bev_states: Sequence[BEVObjectState],
        conflicts: Sequence[ConflictPairResult],
        status_by_tid: Mapping[int, RiskStatus],
        state_by_tid: Mapping[int, BEVObjectState],
        variant: AblationVariant,
        frame_index: int,
    ) -> None:
        bev_clip = (
            BEV_PLOT_X0,
            BEV_PLOT_Y0,
            BEV_PLOT_X0 + BEV_PLOT_WIDTH,
            BEV_PLOT_Y0 + BEV_PLOT_HEIGHT,
        )
        draw_ellipses = variant not in ("M0", "M1")

        # 1) Uncertainty ellipses & object footprints
        oor_label_count = 0
        for st in bev_states:
            status = status_by_tid.get(st.track_id, "SAFE")
            color = STATUS_BGR[status]
            is_coasting = st.missed_frames > 0
            if st.is_out_of_range or not (math.isfinite(st.x_m) and math.isfinite(st.y_m)):
                # Border badge at top of BEV plot for Horizon-Guarded / OOR track
                cv2.putText(
                    canvas,
                    f"#{st.track_id} OOR [LOW-CONF]",
                    (BEV_PLOT_X0 + 8, BEV_PLOT_Y0 + 18 + (oor_label_count % 4) * 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    STATUS_BGR["HIGH_UNCERTAINTY"],
                    1,
                    cv2.LINE_AA,
                )
                oor_label_count += 1
                continue

            in_display_bounds = (
                BEV_DISPLAY_X_MIN_M <= st.x_m <= BEV_DISPLAY_X_MAX_M
                and BEV_DISPLAY_Y_MIN_M <= st.y_m <= BEV_DISPLAY_Y_MAX_M
            )
            center = _clamp_point_to_bev_plot(*bev_meters_to_canvas_px(st.x_m, st.y_m))

            if draw_ellipses and st.r_x_m > 0.0 and st.r_y_m > 0.0:
                rx_px = max(2, min(BEV_PLOT_WIDTH, round(st.r_x_m * BEV_SCALE_X_PX_PER_M)))
                ry_px = max(2, min(BEV_PLOT_HEIGHT, round(st.r_y_m * BEV_SCALE_Y_PX_PER_M)))
                alpha = STATUS_ELLIPSE_ALPHA[status] * (0.5 if is_coasting else 1.0)
                _blend_filled_ellipse_roi(
                    canvas,
                    center,
                    (rx_px, ry_px),
                    color,
                    alpha=alpha,
                    clip_box=bev_clip,
                )
                thick = STATUS_OUTLINE_THICKNESS[status]
                if status == "HIGH_UNCERTAINTY" or is_coasting:
                    _draw_dashed_ellipse(canvas, center, (rx_px, ry_px), color, thickness=thick)
                else:
                    cv2.ellipse(
                        canvas, center, (rx_px, ry_px), 0.0, 0.0, 360.0, color, thick, cv2.LINE_AA
                    )

            # Footprint (6x10 rotated vehicle box or 5x5 VRU circle)
            speed = math.hypot(st.vx_ms, st.vy_ms)
            if st.class_name in _VRU_CLASS_NAMES:
                cv2.circle(canvas, center, 3, color, -1 if not is_coasting else 1, cv2.LINE_AA)
            else:
                # Angle from velocity vector (image Y is down, world Y is up)
                angle_deg = (
                    math.degrees(math.atan2(-st.vy_ms, st.vx_ms)) - 90.0
                    if speed > 0.25
                    else 0.0
                )
                rect = ((float(center[0]), float(center[1])), (6.0, 10.0), angle_deg)
                box = cv2.boxPoints(rect).astype(np.int32)
                if is_coasting:
                    cv2.polylines(canvas, [box], True, color, 1, cv2.LINE_AA)
                else:
                    cv2.fillPoly(canvas, [box], color)

            # Velocity arrow proportional to 0.5 * ||v||, capped at 35 px
            if speed > 0.25:
                arrow_px = min(35.0, max(6.0, 0.5 * speed * BEV_SCALE_Y_PX_PER_M))
                vx_norm = st.vx_ms / speed
                vy_norm = st.vy_ms / speed
                tip = (
                    round(center[0] + arrow_px * vx_norm),
                    round(center[1] - arrow_px * vy_norm),
                )
                tip_clamped = _clamp_point_to_bev_plot(*tip)
                cv2.arrowedLine(
                    canvas, center, tip_clamped, COLOR_WHITE_BGR, 1, cv2.LINE_AA, tipLength=0.3
                )

            tag = f"#{st.track_id}" if in_display_bounds else f"#{st.track_id}*"
            cv2.putText(
                canvas,
                tag,
                (min(bev_clip[2] - 28, center[0] + 6), max(bev_clip[1] + 12, center[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                COLOR_WHITE_BGR if not is_coasting else COLOR_TEXT_MUTED_BGR,
                1,
                cv2.LINE_AA,
            )

        # 2) CPA connecting lines & badges (STRICTLY NO LINE on SAFE; 4-frame blink on CRITICAL)
        blink_on = (frame_index // 4) % 2 == 0
        for conflict in conflicts:
            if conflict.status == "SAFE":
                continue
            st_a = state_by_tid.get(conflict.track_id_a)
            st_b = state_by_tid.get(conflict.track_id_b)
            if (
                st_a is None
                or st_b is None
                or st_a.is_out_of_range
                or st_b.is_out_of_range
                or not (math.isfinite(st_a.x_m) and math.isfinite(st_b.x_m))
            ):
                continue
            pt_a = _clamp_point_to_bev_plot(*bev_meters_to_canvas_px(st_a.x_m, st_a.y_m))
            pt_b = _clamp_point_to_bev_plot(*bev_meters_to_canvas_px(st_b.x_m, st_b.y_m))
            c_color = STATUS_BGR[conflict.status]
            mid_pt = ((pt_a[0] + pt_b[0]) // 2, (pt_a[1] + pt_b[1]) // 2)

            if conflict.status == "CRITICAL":
                if blink_on:
                    cv2.line(canvas, pt_a, pt_b, c_color, 2, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        "CPA",
                        (mid_pt[0] + 4, mid_pt[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        c_color,
                        1,
                        cv2.LINE_AA,
                    )
            elif conflict.status == "WARNING":
                _draw_dashed_line(canvas, pt_a, pt_b, c_color, thickness=2)
            elif conflict.status == "HIGH_UNCERTAINTY":
                _draw_dashed_line(canvas, pt_a, pt_b, c_color, thickness=1)
                cv2.putText(
                    canvas,
                    "[LOW-CONFIDENCE WARNING]",
                    (max(BEV_PLOT_X0 + 4, mid_pt[0] - 70), max(BEV_PLOT_Y0 + 16, mid_pt[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    c_color,
                    1,
                    cv2.LINE_AA,
                )

    def _draw_header_hud(
        self,
        canvas: npt.NDArray[np.uint8],
        *,
        variant: AblationVariant,
        weather: WeatherScenario | str,
        alpha_t: float | None,
        fps: float | None,
    ) -> None:
        mode_text = _MODE_LABELS[variant]
        weather_text = str(weather).capitalize()
        if variant in ("M0", "M1") or alpha_t is None or not math.isfinite(alpha_t):
            alpha_text = "alpha_t: N/A"
        else:
            alpha_text = f"alpha_t: {alpha_t:.3f}"
        fps_text = f"{fps:.1f} FPS" if (fps is not None and math.isfinite(fps)) else "-- FPS"
        hud_line = (
            f"AURA-BEV  |  Mode: {mode_text}  |  Weather: {weather_text}  "
            f"|  {alpha_text}  |  {fps_text}"
        )
        cv2.putText(
            canvas,
            hud_line,
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_WHITE_BGR,
            1,
            cv2.LINE_AA,
        )

    def _draw_footer_hud(
        self,
        canvas: npt.NDArray[np.uint8],
        *,
        bev_states: Sequence[BEVObjectState],
        conflicts: Sequence[ConflictPairResult],
        variant: AblationVariant,
    ) -> None:
        active = sorted(
            (c for c in conflicts if c.status != "SAFE"),
            key=lambda c: (
                RISK_PRECEDENCE_ORDER[c.status],
                c.ttc_min_s if math.isfinite(c.ttc_min_s) else 1e9,
                c.distance_now_m,
            ),
        )
        has_oor_high_unc = any(
            st.is_out_of_range or float(st.r_y_m) > self.r_y_high_unc_m for st in bev_states
        )
        if not active and not has_oor_high_unc:
            cv2.putText(
                canvas,
                "STATUS: CLEAR — NO ACTIVE CONFLICT PAIRS",
                (18, FOOTER_Y0 + 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                STATUS_BGR["SAFE"],
                2,
                cv2.LINE_AA,
            )
            return

        if not active and has_oor_high_unc:
            cv2.putText(
                canvas,
                "[LOW-CONFIDENCE WARNING] OBJECT OUT-OF-RANGE OR HIGH UNCERTAINTY (r_Y > 4.0m)",
                (18, FOOTER_Y0 + 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                STATUS_BGR["HIGH_UNCERTAINTY"],
                2,
                cv2.LINE_AA,
            )
            return

        header_color = STATUS_BGR[active[0].status]
        prefix = (
            "LOW-CONFIDENCE PAIRS:"
            if active[0].status == "HIGH_UNCERTAINTY"
            else "CRITICAL / WARNING PAIRS:"
        )
        cv2.putText(
            canvas,
            prefix,
            (18, FOOTER_Y0 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            header_color,
            1,
            cv2.LINE_AA,
        )

        # Render up to 2 highest-priority conflict rows cleanly inside 80 px footer
        for row_idx, conflict in enumerate(active[:2]):
            c_color = STATUS_BGR[conflict.status]
            if variant in ("M0", "M1"):
                ttc_str = (
                    f"TTC: {conflict.ttc_min_s:.2f}s"
                    if math.isfinite(conflict.ttc_min_s)
                    else "TTC: inf"
                )
            else:
                ttc_min_str = (
                    f"{conflict.ttc_min_s:.1f}s" if math.isfinite(conflict.ttc_min_s) else "inf"
                )
                ttc_max_str = (
                    f"{conflict.ttc_max_s:.1f}s" if math.isfinite(conflict.ttc_max_s) else "inf"
                )
                ttc_str = f"TTC=[{ttc_min_str}, {ttc_max_str}]"

            if conflict.status == "CRITICAL":
                badge = "[BAHAYA NEAR-MISS]"
            elif conflict.status == "HIGH_UNCERTAINTY":
                badge = "[LOW-CONFIDENCE WARNING]"
            else:
                badge = "[WASPADA]"

            line = (
                f"(#{conflict.track_id_a} <-> #{conflict.track_id_b})  "
                f"d_CPA={conflict.d_cpa_m:.1f}m  {ttc_str}  {badge}"
            )
            cv2.putText(
                canvas,
                line,
                (18, FOOTER_Y0 + 50 + row_idx * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                c_color,
                1,
                cv2.LINE_AA,
            )


class HeadlessMP4Writer:
    """``IVisualSink`` writing offscreen ``1280x720`` BGR frames to an MP4 clip (<= 120 s)."""

    def __init__(
        self,
        output_path: Path | str,
        *,
        fps: float = 10.0,
        max_duration_s: float = MAX_DEMO_CLIP_DURATION_S,
        codec: str = "mp4v",
        check_disk: bool = True,
    ) -> None:
        if fps <= 0.0 or not math.isfinite(fps):
            raise SchemaValidationError(f"'fps' must be > 0, got {fps}.")
        if max_duration_s <= 0.0 or max_duration_s > MAX_DEMO_CLIP_DURATION_S:
            raise SchemaValidationError(
                f"'max_duration_s' must be in (0, {MAX_DEMO_CLIP_DURATION_S}], "
                f"got {max_duration_s}."
            )
        target = Path(output_path)
        if target.suffix.lower() != ".mp4":
            raise SchemaValidationError(f"HeadlessMP4Writer expects '.mp4' path, got '{target}'.")
        if check_disk:
            check_free_disk_space(target, min_free_gb=MIN_FREE_DISK_GB)

        target.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = target
        self._tmp_path = target.with_name(f"{target.stem}.tmp.mp4")
        if self._tmp_path.exists():
            self._tmp_path.unlink()

        self.fps = float(fps)
        self.max_duration_s = float(max_duration_s)
        self.max_frames = max(1, math.floor(self.fps * self.max_duration_s))
        self.frames_written = 0
        self._closed = False
        self._first_timestamp_s: float | None = None

        fourcc = cv2.VideoWriter_fourcc(*codec)  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(
            str(self._tmp_path),
            fourcc,
            self.fps,
            (CANVAS_WIDTH, CANVAS_HEIGHT),
        )
        if not writer.isOpened():
            raise SchemaValidationError(
                f"Failed to open OpenCV VideoWriter for '{self._tmp_path}' using codec '{codec}'."
            )
        self._writer = writer

    def write_frame(
        self,
        canvas_bgr: npt.NDArray[np.uint8],
        *,
        frame_id: int,
        timestamp_s: float,
    ) -> None:
        """Write one ``(720, 1280, 3)`` frame while enforcing the <= 120 s clip budget."""
        _ = frame_id
        if self._closed:
            raise RuntimeError("Cannot write_frame() to a closed HeadlessMP4Writer.")
        if canvas_bgr.shape != (CANVAS_HEIGHT, CANVAS_WIDTH, 3) or canvas_bgr.dtype != np.uint8:
            raise SchemaValidationError(
                f"Expected BGR canvas ({CANVAS_HEIGHT}, {CANVAS_WIDTH}, 3) uint8, got "
                f"{canvas_bgr.shape} {canvas_bgr.dtype}."
            )
        if self._first_timestamp_s is None:
            self._first_timestamp_s = float(timestamp_s)

        elapsed_s = float(timestamp_s) - self._first_timestamp_s
        if self.frames_written >= self.max_frames or elapsed_s > self.max_duration_s + 1e-6:
            return
        self._writer.write(canvas_bgr)
        self.frames_written += 1

    def close(self) -> None:
        """Finalize MP4 container and atomically move into place."""
        if self._closed:
            return
        self._writer.release()
        self._closed = True
        if self._tmp_path.is_file():
            os.replace(self._tmp_path, self.output_path)

    def __enter__(self) -> HeadlessMP4Writer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class MatplotlibPreviewSink:
    """Headless ``IVisualSink`` rendering BGR -> RGB snapshots via Matplotlib ``Agg``."""

    def __init__(
        self,
        preview_dir: Path | str | None = None,
        *,
        save_every_n_frames: int = 10,
        max_saved_frames: int = 12,
        check_disk: bool = False,
    ) -> None:
        if save_every_n_frames < 1:
            raise SchemaValidationError("'save_every_n_frames' must be >= 1.")
        if max_saved_frames < 1:
            raise SchemaValidationError("'max_saved_frames' must be >= 1.")
        self.preview_dir = Path(preview_dir) if preview_dir is not None else None
        self.save_every_n_frames = int(save_every_n_frames)
        self.max_saved_frames = int(max_saved_frames)
        self.check_disk = check_disk
        self.saved_paths: list[Path] = []
        self.last_rgb_frame: npt.NDArray[np.uint8] | None = None
        self.frames_seen = 0

    def write_frame(
        self,
        canvas_bgr: npt.NDArray[np.uint8],
        *,
        frame_id: int,
        timestamp_s: float,
    ) -> None:
        """Convert BGR -> RGB and optionally persist Matplotlib preview PNG."""
        _ = timestamp_s
        rgb = np.ascontiguousarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        self.last_rgb_frame = rgb
        should_save = (
            self.preview_dir is not None
            and len(self.saved_paths) < self.max_saved_frames
            and (self.frames_seen % self.save_every_n_frames == 0)
        )
        self.frames_seen += 1
        if not should_save or self.preview_dir is None:
            return

        fig = Figure(figsize=(12.8, 7.2), dpi=100)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.imshow(rgb)
        ax.set_axis_off()
        out_path = self.preview_dir / f"preview_{frame_id:06d}.png"
        with atomic_temp_path(out_path, check_disk=self.check_disk) as tmp_path:
            fig.savefig(str(tmp_path), format="png", dpi=100)
        self.saved_paths.append(out_path)

    def close(self) -> None:
        """No persistent file handles to release for MatplotlibPreviewSink."""


__all__ = [
    "BEV_DISPLAY_X_MAX_M",
    "BEV_DISPLAY_X_MIN_M",
    "BEV_DISPLAY_Y_MAX_M",
    "BEV_DISPLAY_Y_MIN_M",
    "BEV_PLOT_HEIGHT",
    "BEV_PLOT_PAD_X",
    "BEV_PLOT_PAD_Y",
    "BEV_PLOT_WIDTH",
    "BEV_PLOT_X0",
    "BEV_PLOT_Y0",
    "BEV_SCALE_X_PX_PER_M",
    "BEV_SCALE_Y_PX_PER_M",
    "BODY_HEIGHT",
    "BODY_Y0",
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "COLOR_BORDER_BGR",
    "COLOR_GRID_BGR",
    "COLOR_ROI_CYAN_BGR",
    "COLOR_SLATE_BG_BGR",
    "FOOTER_HEIGHT",
    "FOOTER_Y0",
    "HEADER_HEIGHT",
    "LEFT_PANE_WIDTH",
    "MAX_DEMO_CLIP_DURATION_S",
    "RIGHT_PANE_WIDTH",
    "RIGHT_PANE_X0",
    "RISK_PRECEDENCE_ORDER",
    "STATUS_BGR",
    "STATUS_ELLIPSE_ALPHA",
    "DualPaneVisualizer",
    "HeadlessMP4Writer",
    "IVisualSink",
    "LetterboxTransform",
    "MatplotlibPreviewSink",
    "bev_meters_to_canvas_px",
    "compute_letterbox_transform",
]
