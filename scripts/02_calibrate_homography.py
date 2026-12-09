"""CLI entrypoint for planar homography calibration (YAML or interactive matplotlib).

Implements F1 (docs/specs/02-geometry-and-kinematics.md & docs/DESIGN_SYSTEM.md):
- Non-collinearity SVD guard (sigma_2 >= 0.5 m)
- RANSAC estimation and H[2, 2] = 1.0 normalization
- 3-tier reprojection acceptance (PASS < 0.15 m, WARN [0.15, 0.25] m requires
  --allow-suboptimal, REJECT > 0.25 m or cond > 1e8 or inliers < 4)
- Interactive matplotlib click-point mode with P1..P8 '+' markers and live
  reprojection error preview in the plot title before saving artifacts/homography_H.npy.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from src.config import CameraConfig, load_camera_config
from src.exceptions import HomographyCalibrationError, SchemaValidationError
from src.geometry.homography import (
    DEFAULT_RANSAC_REPROJ_THRESH_M,
    MAX_REPROJ_ERR_M,
    HomographyCalibrationResult,
    calibrate_homography,
    calibrate_homography_from_config,
    save_homography,
)
from src.infra import atomic_write_text, compute_file_sha256
from src.perception.video_source import extract_video_reference_frame

BevPromptFn = Callable[[int, tuple[float, float]], tuple[float, float]]


def _default_terminal_bev_prompt(index: int, px_uv: tuple[float, float]) -> tuple[float, float]:
    """Prompt the operator in the terminal for metric BEV (X, Y) coordinates in meters."""
    raw = input(
        f"Enter BEV metric coordinates 'X Y' (meters) for P{index + 1} "
        f"at pixel ({px_uv[0]:.1f}, {px_uv[1]:.1f}): "
    ).strip()
    tokens = raw.replace(",", " ").split()
    if len(tokens) != 2:
        raise SchemaValidationError(
            f"Expected two numeric coordinates 'X Y' for P{index + 1}, got {raw!r}."
        )
    return float(tokens[0]), float(tokens[1])


def _load_bev_targets_file(path: Path) -> list[tuple[float, float]]:
    """Load an ordered list of [X_m, Y_m] target coordinates from JSON or YAML."""
    raw_text = path.read_text(encoding="utf-8")
    loaded: Any = (
        json.loads(raw_text) if path.suffix.lower() == ".json" else yaml.safe_load(raw_text)
    )
    if isinstance(loaded, dict) and "ground_control_points" in loaded:
        items = loaded["ground_control_points"]
        targets: list[tuple[float, float]] = []
        for idx, gcp in enumerate(items):
            if not isinstance(gcp, dict) or "bev_m" not in gcp or len(gcp["bev_m"]) != 2:
                raise SchemaValidationError(
                    f"Invalid ground_control_points[{idx}] entry in '{path}'."
                )
            targets.append((float(gcp["bev_m"][0]), float(gcp["bev_m"][1])))
        return targets

    if not isinstance(loaded, list):
        raise SchemaValidationError(
            f"BEV targets file '{path}' must contain a list of [X, Y] pairs."
        )
    out: list[tuple[float, float]] = []
    for idx, item in enumerate(loaded):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise SchemaValidationError(f"BEV target [{idx}] in '{path}' must be [X, Y].")
        out.append((float(item[0]), float(item[1])))
    return out


class InteractiveHomographyCalibrator:
    """Interactive matplotlib click-point homography calibration session.

    Separated from GUI event loops so point picking, ``P1..P8`` '+' overlays,
    undo handling, and live reprojection error title updates can be verified
    automatically under headless ``Agg`` tests.
    """

    def __init__(
        self,
        image_rgb: npt.NDArray[np.uint8],
        *,
        bev_targets: Sequence[tuple[float, float]] | None = None,
        bev_prompt_fn: BevPromptFn | None = None,
        roi_polygon_px: Sequence[tuple[float, float]] | None = None,
        ransac_thresh_m: float = DEFAULT_RANSAC_REPROJ_THRESH_M,
        max_reproj_err_m: float = MAX_REPROJ_ERR_M,
        allow_suboptimal: bool = False,
        figure: Figure | None = None,
    ) -> None:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise SchemaValidationError(
                f"Expected RGB image with shape (H, W, 3), got {image_rgb.shape}."
            )
        self.image_rgb = image_rgb
        self.image_height, self.image_width = int(image_rgb.shape[0]), int(image_rgb.shape[1])
        self.bev_targets = list(bev_targets) if bev_targets is not None else None
        self.bev_prompt_fn: BevPromptFn = bev_prompt_fn or _default_terminal_bev_prompt
        self.roi_polygon_px = list(roi_polygon_px) if roi_polygon_px is not None else None
        self.ransac_thresh_m = float(ransac_thresh_m)
        self.max_reproj_err_m = float(max_reproj_err_m)
        self.allow_suboptimal = bool(allow_suboptimal)

        self.pts_px: list[tuple[float, float]] = []
        self.pts_bev: list[tuple[float, float]] = []
        self.preview_result: HomographyCalibrationResult | None = None
        self.preview_error_msg: str | None = None
        self.confirmed: bool = False

        self._markers: list[Line2D] = []
        self._labels: list[Text] = []

        self.figure: Figure = figure if figure is not None else Figure(figsize=(10, 7.5))
        self.ax: Axes = self.figure.add_subplot(111)
        self.ax.imshow(self.image_rgb)
        self.ax.set_xlim(0.0, float(self.image_width))
        self.ax.set_ylim(float(self.image_height), 0.0)
        self.ax.set_xlabel("u (px)")
        self.ax.set_ylabel("v (px)")

        if self.roi_polygon_px is not None and len(self.roi_polygon_px) >= 3:
            xs = [pt[0] for pt in self.roi_polygon_px] + [self.roi_polygon_px[0][0]]
            ys = [pt[1] for pt in self.roi_polygon_px] + [self.roi_polygon_px[0][1]]
            self.ax.plot(xs, ys, linestyle="--", linewidth=1.2, color="#38BDF8", alpha=0.8)

        self.update_preview_title()

    def _resolve_bev_target(
        self,
        index: int,
        px_uv: tuple[float, float],
        explicit_bev_xy: tuple[float, float] | None,
    ) -> tuple[float, float]:
        if explicit_bev_xy is not None:
            bx, by = float(explicit_bev_xy[0]), float(explicit_bev_xy[1])
        elif self.bev_targets is not None and index < len(self.bev_targets):
            bx, by = self.bev_targets[index]
        else:
            bx, by = self.bev_prompt_fn(index, px_uv)
        if not (math.isfinite(bx) and math.isfinite(by)):
            raise SchemaValidationError(f"BEV target for P{index + 1} must be finite.")
        return (bx, by)

    def add_point(
        self,
        u_px: float,
        v_px: float,
        bev_xy: tuple[float, float] | None = None,
    ) -> HomographyCalibrationResult | None:
        """Register one clicked road correspondence, draw ``P{i}`` '+', and update preview."""
        u = float(u_px)
        v = float(v_px)
        if not (0.0 <= u <= float(self.image_width) and 0.0 <= v <= float(self.image_height)):
            raise SchemaValidationError(
                f"Clicked pixel ({u:.1f}, {v:.1f}) outside image "
                f"[0, {self.image_width}] x [0, {self.image_height}]."
            )

        idx = len(self.pts_px)
        resolved_bev = self._resolve_bev_target(idx, (u, v), bev_xy)
        self.pts_px.append((u, v))
        self.pts_bev.append(resolved_bev)

        (marker_line,) = self.ax.plot(
            [u],
            [v],
            marker="+",
            markersize=14,
            markeredgewidth=2.0,
            color="#22C55E",
            linestyle="None",
        )
        label_text = self.ax.text(
            u + 6.0,
            v - 6.0,
            f"P{idx + 1}",
            color="#F59E0B",
            fontsize=10,
            fontweight="bold",
        )
        self._markers.append(marker_line)
        self._labels.append(label_text)
        return self.update_preview_title()

    def undo_last_point(self) -> HomographyCalibrationResult | None:
        """Remove the last picked point and refresh the preview title."""
        if not self.pts_px:
            return None
        self.pts_px.pop()
        self.pts_bev.pop()
        self._markers.pop().remove()
        self._labels.pop().remove()
        return self.update_preview_title()

    def update_preview_title(self) -> HomographyCalibrationResult | None:
        """Recompute live homography reprojection preview once >= 6 points are picked."""
        n_pts = len(self.pts_px)
        target_hint = ""
        if self.bev_targets is not None and n_pts < len(self.bev_targets):
            nxt_x, nxt_y = self.bev_targets[n_pts]
            target_hint = f" | Next P{n_pts + 1}=({nxt_x:.1f}m, {nxt_y:.1f}m)"

        if n_pts < 6:
            self.preview_result = None
            self.preview_error_msg = None
            self.ax.set_title(
                f"Homography Calibration: {n_pts}/6 min points{target_hint} | "
                "Left-click add, Right-click/'u' undo",
                fontsize=10,
            )
            return None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                res = calibrate_homography(
                    self.pts_px,
                    self.pts_bev,
                    ransac_reproj_thresh_m=self.ransac_thresh_m,
                    max_reproj_err_m=self.max_reproj_err_m,
                    allow_suboptimal=True,
                )
        except HomographyCalibrationError as exc:
            self.preview_result = None
            self.preview_error_msg = str(exc)
            self.ax.set_title(
                f"P1..P{n_pts} | Preview [REJECT]: {exc}",
                fontsize=9,
                color="#EF4444",
            )
            return None

        self.preview_result = res
        self.preview_error_msg = None
        title_color = "#22C55E" if res.tier == "PASS" else "#F59E0B"
        self.ax.set_title(
            f"P1..P{n_pts} | Preview e_reproj = {res.mean_reproj_error_m:.4f} m "
            f"[{res.tier}] (inliers={res.num_inliers}/{n_pts}){target_hint} | "
            "Press 's' or Enter to save",
            fontsize=10,
            color=title_color,
        )
        return res

    def finalize(self) -> HomographyCalibrationResult:
        """Run strict 3-tier calibration on the collected correspondences."""
        return calibrate_homography(
            self.pts_px,
            self.pts_bev,
            ransac_reproj_thresh_m=self.ransac_thresh_m,
            max_reproj_err_m=self.max_reproj_err_m,
            allow_suboptimal=self.allow_suboptimal,
        )

    def run_gui(self) -> HomographyCalibrationResult:
        """Open a matplotlib window for interactive clicking and return final result."""
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(10, 7.5))
        # Rebind to pyplot-managed figure so plt.show() renders interactively.
        self.figure.clear()
        plt.close(self.figure)
        self.figure = fig
        self.ax = fig.add_subplot(111)
        self.ax.imshow(self.image_rgb)
        self.ax.set_xlim(0.0, float(self.image_width))
        self.ax.set_ylim(float(self.image_height), 0.0)
        self.ax.set_xlabel("u (px)")
        self.ax.set_ylabel("v (px)")
        if self.roi_polygon_px is not None and len(self.roi_polygon_px) >= 3:
            xs = [pt[0] for pt in self.roi_polygon_px] + [self.roi_polygon_px[0][0]]
            ys = [pt[1] for pt in self.roi_polygon_px] + [self.roi_polygon_px[0][1]]
            self.ax.plot(xs, ys, linestyle="--", linewidth=1.2, color="#38BDF8", alpha=0.8)
        self.update_preview_title()

        def _on_click(event: Any) -> None:
            if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
                return
            if event.button == 1:
                self.add_point(float(event.xdata), float(event.ydata))
                fig.canvas.draw_idle()
            elif event.button == 3:
                self.undo_last_point()
                fig.canvas.draw_idle()

        def _on_key(event: Any) -> None:
            if event.key in {"u", "backspace"}:
                self.undo_last_point()
                fig.canvas.draw_idle()
            elif event.key in {"s", "enter"} and len(self.pts_px) >= 6:
                self.confirmed = True
                plt.close(fig)

        fig.canvas.mpl_connect("button_press_event", _on_click)
        fig.canvas.mpl_connect("key_press_event", _on_key)
        plt.show()
        return self.finalize()


def _write_updated_camera_yaml(
    target_path: Path,
    base_cfg: CameraConfig | None,
    pts_px: Sequence[tuple[float, float]],
    pts_bev: Sequence[tuple[float, float]],
    image_width: int,
    image_height: int,
) -> Path:
    roi_poly = (
        [list(pt) for pt in base_cfg.roi_polygon_px]
        if base_cfg is not None
        else [
            [0.05 * image_width, 0.90 * image_height],
            [0.95 * image_width, 0.90 * image_height],
            [0.75 * image_width, 0.32 * image_height],
            [0.25 * image_width, 0.32 * image_height],
        ]
    )
    bev_bounds = (
        {
            "x_min": base_cfg.bev_bounds.x_min,
            "x_max": base_cfg.bev_bounds.x_max,
            "y_min": base_cfg.bev_bounds.y_min,
            "y_max": base_cfg.bev_bounds.y_max,
        }
        if base_cfg is not None
        else {"x_min": -15.0, "x_max": 15.0, "y_min": 0.0, "y_max": 45.0}
    )
    payload = {
        "image_width": image_width,
        "image_height": image_height,
        "roi_polygon_px": roi_poly,
        "ground_control_points": [
            {"px": [round(px[0], 2), round(px[1], 2)], "bev_m": [round(bm[0], 3), round(bm[1], 3)]}
            for px, bm in zip(pts_px, pts_bev, strict=True)
        ],
        "ransac_thresh_m": base_cfg.ransac_thresh_m if base_cfg else DEFAULT_RANSAC_REPROJ_THRESH_M,
        "max_reproj_err_m": base_cfg.max_reproj_err_m if base_cfg else MAX_REPROJ_ERR_M,
        "bev_bounds": bev_bounds,
    }
    CameraConfig.from_dict(payload)
    dumped = yaml.safe_dump(payload, sort_keys=False)
    return atomic_write_text(target_path, dumped, check_disk=False)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``scripts/02_calibrate_homography.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate ground-plane homography from configs/camera_truckv2x.yaml "
            "or via interactive matplotlib point-picking."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/camera_truckv2x.yaml"),
        help="Path to camera YAML config (default: configs/camera_truckv2x.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/homography_H.npy"),
        help="Destination path for calibrated 3x3 float64 homography matrix.",
    )
    parser.add_argument(
        "--allow-suboptimal",
        action="store_true",
        help="Allow saving WARN-tier calibration (0.15 m <= e_reproj <= 0.25 m).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open interactive matplotlib click-point calibration on --image.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Reference frame image path (e.g. roadside/000000_camera0.jpg) for --interactive.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help=(
            "Optional local static video (< 500 MB) to extract frame "
            "--frame-index for --interactive."
        ),
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Zero-based frame index extracted when using --video --interactive (default: 0).",
    )
    parser.add_argument(
        "--bev-points",
        type=Path,
        default=None,
        help="Optional JSON/YAML list of [X_m, Y_m] BEV coordinates for --interactive.",
    )
    parser.add_argument(
        "--bev-targets-from-config",
        action="store_true",
        help="Reuse BEV target coordinates from --config during --interactive clicking.",
    )
    parser.add_argument(
        "--save-config",
        type=Path,
        default=None,
        help="Optional output YAML path to persist clicked correspondences.",
    )
    parser.add_argument(
        "--no-check-disk",
        action="store_true",
        help="Skip >= 30 GiB SSD free-space check (for isolated unit tests only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run homography calibration from YAML or interactive matplotlib session."""
    args = build_arg_parser().parse_args(argv)
    allow_suboptimal = bool(args.allow_suboptimal)
    check_disk = not bool(args.no_check_disk)

    cam_cfg: CameraConfig | None = None
    if args.config is not None and args.config.is_file():
        cam_cfg = load_camera_config(args.config)
    elif not args.interactive:
        raise FileNotFoundError(f"Camera config file not found: '{args.config}'.")

    if args.interactive:
        if args.video is not None:
            rgb = extract_video_reference_frame(
                args.video,
                frame_index=int(args.frame_index),
            )
        else:
            if args.image is None or not args.image.is_file():
                raise FileNotFoundError(
                    "--interactive requires a valid --image or --video path, "
                    f"got image='{args.image}'."
                )
            bgr = cv2.imread(str(args.image))
            if bgr is None:
                raise ValueError(f"Failed to read image at '{args.image}'.")
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

        bev_targets: list[tuple[float, float]] | None = None
        if args.bev_points is not None:
            bev_targets = _load_bev_targets_file(args.bev_points)
        elif args.bev_targets_from_config and cam_cfg is not None:
            bev_targets = [gcp.bev_m for gcp in cam_cfg.ground_control_points]

        session = InteractiveHomographyCalibrator(
            rgb,
            bev_targets=bev_targets,
            roi_polygon_px=cam_cfg.roi_polygon_px if cam_cfg is not None else None,
            ransac_thresh_m=(
                cam_cfg.ransac_thresh_m if cam_cfg is not None else DEFAULT_RANSAC_REPROJ_THRESH_M
            ),
            max_reproj_err_m=(
                cam_cfg.max_reproj_err_m if cam_cfg is not None else MAX_REPROJ_ERR_M
            ),
            allow_suboptimal=allow_suboptimal,
        )
        result = session.run_gui()
        if args.save_config is not None:
            saved_cfg = _write_updated_camera_yaml(
                args.save_config,
                cam_cfg,
                session.pts_px,
                session.pts_bev,
                session.image_width,
                session.image_height,
            )
            print(f"[homography] Saved updated camera config to {saved_cfg}")
    else:
        assert cam_cfg is not None
        result = calibrate_homography_from_config(cam_cfg, allow_suboptimal=allow_suboptimal)

    out_path = save_homography(
        result,
        args.output,
        allow_suboptimal=allow_suboptimal,
        check_disk=check_disk,
    )
    h_sha = compute_file_sha256(out_path)
    print(
        f"[homography] Saved {out_path} | tier={result.tier} | "
        f"inliers={result.num_inliers}/{result.num_points} | "
        f"e_reproj={result.mean_reproj_error_m:.6f} m | "
        f"cond={result.condition_number:.2e} | "
        f"sigma_2={result.min_singular_value_m:.3f} m | "
        f"sha256={h_sha}"
    )
    print(
        "[homography] System Invariant #6: re-run scripts/04_calibrate_cp.py "
        "whenever homography_H.npy changes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
