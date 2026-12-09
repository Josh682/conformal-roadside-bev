"""Diagnostic inspection script for raw TruckV2X roadside scenarios."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import yaml

DATA_DIR = Path("data/raw/truckv2x/Town10_9/roadside")
OUT_IMG = Path("outputs/figures/verify_gt_frame0.jpg")


def ue4_rotation_matrix(
    roll_deg: float, yaw_deg: float, pitch_deg: float
) -> npt.NDArray[np.float64]:
    """Compute 3x3 UE4 rotation matrix from roll, yaw, and pitch in degrees."""
    r, y, p = np.deg2rad([roll_deg, yaw_deg, pitch_deg])
    cr, sr = np.cos(r), np.sin(r)
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def world_to_image(
    pts_world: npt.NDArray[np.float64],
    extrinsic_c2w: npt.NDArray[np.float64],
    k_mat: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Project (N, 3) world coordinates into OpenCV (u, v) pixels and depth z."""
    w2c = np.linalg.inv(extrinsic_c2w)
    pts_h = np.hstack([pts_world, np.ones((len(pts_world), 1))])
    pts_ue4 = (w2c @ pts_h.T).T[:, :3]
    # UE4 (X fwd, Y right, Z up) -> OpenCV (x right, y down, z fwd)
    pts_cv = np.column_stack([pts_ue4[:, 1], -pts_ue4[:, 2], pts_ue4[:, 0]])
    z = pts_cv[:, 2]
    uv = (k_mat @ pts_cv.T).T
    uv = uv[:, :2] / np.where(z[:, None] > 1e-6, z[:, None], 1e-6)
    return uv, z


def main() -> None:
    """Inspect Town10_9 roadside frames and emit frame-0 ground footprint overlay."""
    yaml_files = sorted(DATA_DIR.glob("*.yaml"))
    print(f"Total frame YAML: {len(yaml_files)}")

    with open(yaml_files[0], encoding="utf-8") as f:
        d0: dict[str, Any] = yaml.safe_load(f)
    with open(yaml_files[-1], encoding="utf-8") as f:
        d_last: dict[str, Any] = yaml.safe_load(f)

    ext0 = np.array(d0["camera0"]["extrinsic"], dtype=np.float64)
    ext_last = np.array(d_last["camera0"]["extrinsic"], dtype=np.float64)
    k_mat = np.array(d0["camera0"]["intrinsic"], dtype=np.float64)
    max_diff = float(np.max(np.abs(ext0 - ext_last)))
    print(f"Kamera statis (max diff extrinsic frame 0 vs akhir): {max_diff:.6e}")

    img0 = cv2.imread(str(DATA_DIR / "000000_camera0.jpg"))
    if img0 is None:
        raise FileNotFoundError(f"Failed to read '{DATA_DIR / '000000_camera0.jpg'}'.")
    h_img, w_img = img0.shape[:2]
    print(f"Resolusi gambar: {w_img}x{h_img}")

    visible_per_frame: list[int] = []
    type_counts: Counter[str] = Counter()
    z_ground_vals: list[float] = []

    for yf in yaml_files:
        with open(yf, encoding="utf-8") as f:
            data: dict[str, Any] = yaml.safe_load(f)
        objs = data.get("object", {}) or {}
        vis_cnt = 0
        for _oid, obj in objs.items():
            rot = ue4_rotation_matrix(*obj["angle"])
            loc = np.array(obj["location"], dtype=np.float64)
            cen = np.array(obj["center"], dtype=np.float64)
            ext = np.array(obj["extent"], dtype=np.float64)
            bottom_center = loc + rot @ (cen - np.array([0.0, 0.0, ext[2]]))
            uv, z = world_to_image(bottom_center[None, :], ext0, k_mat)
            u, v = float(uv[0, 0]), float(uv[0, 1])
            if z[0] > 0.5 and 0 <= u < w_img and 0 <= v < h_img:
                vis_cnt += 1
                type_counts[str(obj.get("type", "unknown"))] += 1
                z_ground_vals.append(float(bottom_center[2]))
        visible_per_frame.append(vis_cnt)

    print(
        f"Objek terlihat di FOV per frame -> min: {min(visible_per_frame)}, "
        f"median: {np.median(visible_per_frame):.1f}, max: {max(visible_per_frame)}, "
        f"total deteksi: {sum(visible_per_frame)}"
    )
    print(f"Distribusi kelas terlihat: {dict(type_counts)}")
    if z_ground_vals:
        z_min = min(z_ground_vals)
        z_med = float(np.median(z_ground_vals))
        z_max = max(z_ground_vals)
        print(
            "Rentang elevasi aspal Z bottom-center: "
            f"min={z_min:.3f}m, median={z_med:.3f}m, max={z_max:.3f}m"
        )

    with open(yaml_files[1], encoding="utf-8") as f:
        d1: dict[str, Any] = yaml.safe_load(f)
    dts: list[tuple[float, float, float]] = []
    objs0 = d0.get("object", {}) or {}
    objs1 = d1.get("object", {}) or {}
    for oid, obj0 in objs0.items():
        if oid in objs1:
            obj1 = objs1[oid]
            disp = float(
                np.linalg.norm(np.array(obj1["location"][:2]) - np.array(obj0["location"][:2]))
            )
            spd = float(np.linalg.norm(np.array(obj0["speed"][:2])))
            if disp > 0.05 and spd > 0.5:
                dts.append((disp, spd, disp / spd))
    if dts:
        med_dt = float(np.median([x[2] for x in dts]))
        print(f"Estimasi dt = |d_loc| / |speed| (median {len(dts)} objek bergerak): {med_dt:.4f} s")

    vis = img0.copy()
    for oid, obj in objs0.items():
        rot = ue4_rotation_matrix(*obj["angle"])
        loc = np.array(obj["location"], dtype=np.float64)
        cen = np.array(obj["center"], dtype=np.float64)
        ex, ey, ez = obj["extent"]
        local_corners = np.array(
            [
                [cen[0] + ex, cen[1] + ey, cen[2] - ez],
                [cen[0] + ex, cen[1] - ey, cen[2] - ez],
                [cen[0] - ex, cen[1] - ey, cen[2] - ez],
                [cen[0] - ex, cen[1] + ey, cen[2] - ez],
                [cen[0], cen[1], cen[2] - ez],
            ]
        )
        world_pts = loc + (rot @ local_corners.T).T
        uv, z = world_to_image(world_pts, ext0, k_mat)
        if np.all(z > 0.5) and 0 <= uv[4, 0] < w_img and 0 <= uv[4, 1] < h_img:
            poly = uv[:4].astype(np.int32)
            cv2.polylines(vis, [poly], isClosed=True, color=(0, 255, 0), thickness=2)
            cx, cy = int(uv[4, 0]), int(uv[4, 1])
            cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)
            cv2.putText(
                vis,
                f"{oid}:{obj.get('type', '')}",
                (cx + 5, cy - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )

    OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_IMG), vis)
    print(f"Gambar verifikasi disimpan di: {OUT_IMG}")


if __name__ == "__main__":
    main()
