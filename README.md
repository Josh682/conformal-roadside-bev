# AURA-BEV: Adaptive Uncertainty-Aware Roadside Analytics in Bird's-Eye View

[![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Package Manager](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)](pyproject.toml)
[![Platform](https://img.shields.io/badge/Apple%20M1-MPS%20float32-000000?logo=apple&logoColor=white)](configs/experiments.yaml)
[![Tests](https://img.shields.io/badge/pytest-114%20passed-22C55E)](tests/)
[![Static Analysis](https://img.shields.io/badge/ruff%20%7C%20mypy-strict%20clean-38BDF8)](pyproject.toml)

**Uncertainty-Aware Metric BEV & Near-Miss Early Warning System for Monocular Roadside Traffic Cameras**

[Abstract](#abstract) • [Architecture](#1-system-architecture) • [Methodology](#2-methodology--mathematical-formulation) • [Ablation & Results](#3-experimental-protocol--empirical-results) • [Visualizer](#4-dual-pane-audit-visualizer) • [Quickstart](#5-quickstart--reproducibility-guide) • [References](#6-references)

---

## Abstract

Static monocular roadside cameras (Roadside Units / CCTV) offer a cost-effective foundation for intersection safety monitoring, yet projecting 2D bounding boxes onto a metric Bird's-Eye View (BEV) plane introduces severe **heteroskedastic depth uncertainty**—where minor pixel localization errors in the far field ($Y \approx 30\text{--}45\text{ m}$) amplify nonlinearly into multi-meter BEV errors due to perspective foreshortening. Furthermore, adverse weather and illumination shifts (*rain*, *fog*, *night*) break static calibration assumptions, causing deterministic Time-to-Collision (TTC) point estimates to suffer from both missed near-misses and excessive false alarms.

**AURA-BEV** addresses these failure modes through a lightweight, fully local, distribution-free framework executed on consumer hardware (Apple M1, 16 GB Unified Memory) without retraining detector weights or requiring LiDAR point clouds at runtime:
1. **Coordinate-Only Ground-Plane Homography:** Projects bottom-center tire-asphalt contact points $(u, v) = ((x_1 + x_2)/2,\; y_2)$ via RANSAC homography with SVD non-collinearity checks and horizon/range gating—avoiding parallax bias and full-frame image warping.
2. **Actual-Timestamp BEV Kinematics:** Estimates velocity vectors using a 2D constant-velocity Kalman Filter coupled with a $k=5$ sliding window over true frame timestamps ($\Delta t = t_t - t_{t-1}$), rejecting ByteTrack ID-switch spikes ($> 42\text{ m/s}$).
3. **Distance-Adaptive Conformal Prediction & Online ACI:** Models heteroskedastic BEV scale $\hat{\sigma}(\hat{Y}, \text{trunc})$ via regularized degree-2 polynomials, calibrates finite-sample $(n+1)$-corrected marginal and joint 2D elliptical quantiles $(\hat{q}_x, \hat{q}_y, \hat{q}_{\text{ellipse}})$, and adapts $\alpha_t$ online via bounded Adaptive Conformal Inference (ACI) using pure NumPy ($< 0.35\text{ ms/frame}$).
4. **Pairwise Minkowski-Ellipse CPA:** Computes closed-form collision intervals $[\text{TTC}_{\min}, \text{TTC}_{\max}]$ across uncertainty-inflated footprints and enforces a strict 4-tier risk precedence (`HIGH_UNCERTAINTY` $\succ$ `SAFE` $\succ$ `CRITICAL` $\succ$ `WARNING`) so extreme epistemic uncertainty never triggers false red alarms.

---

## 1. System Architecture

AURA-BEV decouples offline calibration and GPU perception caching from CPU uncertainty and ablation experiments via **Decoupled Parquet Caching** (`data/processed/*.parquet`), enabling rapid, bit-for-bit reproducible evaluation across models (`yolo11n`, `yolo11s`), weather conditions (`clean`, `rain`, `fog`, `night`), and conformal baselines (`M0`–`M4`).

```mermaid
flowchart TD
    subgraph PhaseA["Phase A: Offline Initialization, Selective Extraction & Calibration"]
        RAW["TruckV2X roadside/ or Local CCTV Video"] -->|"01_parse_dataset.py (Chronological/Scenario + 30-frame Buffer Drop)"| GT["data/processed/gt_bev.parquet (dev 30% | cal 35% | test 35%)"]
        CFG["configs/camera_truckv2x.yaml (6-8 Road GCPs)"] -->|"02_calibrate_homography.py (RANSAC e_reproj < 0.15 m)"| HMAT["artifacts/homography_H.npy"]
        RAW -->|"03_run_perception_cache.py (MPS float32 + RAM Albumentations)"| CACHE["data/processed/det_cache_{model}_{weather}.parquet"]
        HMAT & GT & CACHE -->|"04_calibrate_cp.py (Fit sigma_hat on dev; Quantiles on cal)"| CP["artifacts/cp_params.json + cal_scores.npz (SHA-256 Locked)"]
    end

    subgraph PhaseB["Phase B: Streaming Inference, Uncertainty & Near-Miss Early Warning"]
        STREAM["RSU / Local Video / Parquet Stream"] -->|"YOLO11 + ByteTrack"| UV["Bottom-Center Contact (u, v)"]
        UV -->|"Coordinate Transform via H (Zero warpPerspective)"| RAWBEV["Raw BEV (X_raw, Y_raw) + Horizon Guard"]
        RAWBEV -->|"2D Kalman + Sliding Window (Actual dt)"| KIN["Filtered State (X_t, Y_t, v_x, v_y)"]
        KIN & CP -->|"Split CP / Distance-Adaptive CP / Online ACI"| ELL["Anisotropic Uncertainty Ellipse (r_X, r_Y)"]
        KIN & ELL -->|"Spatial Gate (<30 m) + Pairwise Minkowski CPA"| RISK["[TTC_min, TTC_max] & 4-Tier Risk Trigger"]
    end
```

### Ports, Adapters & Repository Layout

Three core port abstractions isolate domain mathematics from hardware backends and file I/O:

| Port / Interface | Module | Concrete Adapters | Purpose |
| :--- | :--- | :--- | :--- |
| `IPerceptionSource` | [src/perception/detector_tracker.py](src/perception/detector_tracker.py) | `LiveMPSDetectorTracker`, `ParquetCacheReader` | Unifies live Apple MPS streaming (`track_stream`) and deterministic cached replay |
| `IUncertaintyModel` | [src/uncertainty/adapters.py](src/uncertainty/adapters.py) | `DeterministicZeroCP`, `SplitConformalCP`, `AdaptiveDistanceCP`, `OnlineACIAdapter` | Provides uniform `(r_X, r_Y)` radii across `M0`–`M4` without branching CPA logic |
| `IVisualSink` | [src/evaluation/visualizer.py](src/evaluation/visualizer.py) | `HeadlessMP4Writer`, `MatplotlibPreviewSink` | Renders offscreen `(720, 1280, 3)` BGR canvases without `cv2.imshow()` |

<details>
<summary><b>Complete Repository Structure (Click to expand)</b></summary>

```text
AURA-BEV/
├── AGENTS.md                        # System invariants, storage caps & engineering constitution
├── BACKLOG.md                       # Staged execution roadmap (Stages 1–5 completed)
├── MASTER_BLUEPRINT.md              # Initial design blueprint & academic background
├── pyproject.toml                   # Python 3.10–3.12 dependencies, ruff & strict mypy rules
├── configs/
│   ├── camera_truckv2x.yaml         # 800x600 RSU geometry, ROI polygon & 8 flat-road GCPs
│   └── experiments.yaml             # Locked seed=42, split ratios, kinematics & CP/ACI params
├── artifacts/
│   ├── homography_H.npy             # 3x3 float64 calibrated homography matrix
│   ├── cp_params.json               # Polynomial coeffs, finite-sample quantiles & SHA-256 locks
│   └── cal_scores.npz               # Sorted calibration scores for O(1) Online ACI lookup
├── src/
│   ├── contracts.py                 # Frozen slots dataclasses & canonical COCO class mapping
│   ├── config.py                    # Typed YAML loaders with strict boundary validation
│   ├── exceptions.py                # Domain exception taxonomy (DataLeakage, StaleCalibration, etc.)
│   ├── infra.py                     # Atomic file replacement (*.tmp -> os.replace), SHA-256, SSD guard
│   ├── data_io/                     # Selective HTTP-Range/Zip extractor, TruckV2X YAML parser, Parquet schema, RAM weather degradation
│   ├── geometry/                    # RANSAC homography, bottom-center projection & Hungarian matching
│   ├── perception/                  # MPS YOLO11+ByteTrack wrapper & <500 MB local video stream reader
│   ├── kinematics/                  # Actual-dt 2D BEV Kalman Filter, k=5 window & Minkowski CPA/TTC
│   ├── uncertainty/                 # Local scale fitter, Split/Adaptive CP, Online ACI & calibration runner
│   └── evaluation/                  # Stratified metrics, M0–M4 ablation suite & dual-pane visualizer
├── scripts/
│   ├── 00_inspect_truckv2x.py       # Inspect raw TruckV2X YAML extrinsics, Z-plane & frame-0 footprint
│   ├── 01_parse_dataset.py          # Selective extraction (zip/HTTP Range) & gt_bev.parquet generation
│   ├── 02_calibrate_homography.py   # YAML or interactive matplotlib P1..P8 homography calibration
│   ├── 03_run_perception_cache.py   # MPS float32 YOLO11+ByteTrack + RAM weather degradation caching
│   ├── 04_calibrate_cp.py           # Dev scale fitting + frozen Cal quantile calibration + SHA-256 lock
│   ├── 05_run_ablation.py           # M0–M4 evaluation across weathers -> Git-stamped CSVs & plots
│   ├── 06_demo_visualizer.py        # Offscreen 1280x720 dual-pane MP4 renderer (<=120 s, multi-scenario)
│   └── validate_baseline_m0_m1.py   # Offline M0 vs M1 kinematic smoothing audit
└── tests/                           # 114 deterministic unit, synthetic-physics & integration tests
```

</details>

---

## 2. Methodology & Mathematical Formulation

### 2.1 Ground-Plane Homography & Contact Projection

To eliminate vertical parallax distortion from elevated roadside cameras (TruckV2X RSU `camera0`: `800x600`, FOV $120^\circ$, mounting height $4.0\text{ m}$, pitch $-30^\circ$), every 2D bounding box $(x_1, y_1, x_2, y_2)$ is represented strictly by its **bottom-center** tire-road contact point rather than its box centroid:

$$
u = \frac{x_1 + x_2}{2}, \qquad v = y_2
$$

Given $M \in [6, 8]$ non-collinear road-plane correspondences $\{(\mathbf{u}_i, \mathbf{P}_i)\}$ ($\sigma_2(\tilde{\mathbf{P}}) \ge 0.5\text{ m}$), `cv2.findHomography(..., RANSAC)` estimates $H \in \mathbb{R}^{3\times 3}$ normalized by $H_{2,2} = 1.0$, gated by a 3-tier reprojection error criterion ($e_{\text{reproj}} < 0.15\text{ m}$ `PASS`; $[0.15, 0.25]\text{ m}$ `WARN`; $> 0.25\text{ m}$ or $\text{cond}(H) > 10^8$ `REJECT`). During inference, coordinates transform directly via $H [u, v, 1]^T = [x', y', w]^T$:

$$
(X_{\text{raw}}, Y_{\text{raw}}) = \left(\frac{x'}{w},\; \frac{y'}{w}\right), \qquad \text{flagged } \texttt{is\_out\_of\_range} \text{ if } w \le 10^{-6},\; Y_{\text{raw}} \notin [0, 45.0]\text{ m},\text{ or } |X_{\text{raw}}| > 25.0\text{ m}.
$$

Truncated or heavily occluded objects ($y_2 \ge H_{\text{img}} - 5.0\text{ px}$ or pairwise 2D IoU $> 0.65$) are flagged `is_truncated = True`. Ground-truth evaluation uses Hungarian matching (`scipy.optimize.linear_sum_assignment`) constrained by compatible traffic class groups (VRU `{"person", "bicycle", "motorcycle"}` vs. 4+ wheel `{"car", "bus", "truck"}`) and Euclidean distance gate $d_{\text{match}} \le 3.0\text{ m}$ (configurable via `--match-gate-m`).

---

### 2.2 Actual-Timestamp BEV Kinematics

Every tracked object maintains state $\mathbf{z}_t = [X_t, Y_t, \dot{X}_t, \dot{Y}_t]^T$ updated using the exact elapsed time $\Delta t = t_t - t_{t-1}$ derived from `timestamp_s` (e.g., `frame_id * 0.1` on 10 Hz TruckV2X, or true PTS/FPS timestamps on local CCTV video; non-monotonic $\Delta t \le 0$ raises `NonMonotonicTimestampError`):

$$
F(\Delta t) = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \qquad R_t = \text{diag}\left(\sigma_{r,x}^2,\; \left[\sigma_{r,y}(1 + 0.04\,Y_{\text{raw}})\right]^2\right)
$$

* **Spike Rejection:** Candidate updates exceeding $\|\vec{v}_{\text{cand}}\| > 42.0\text{ m/s}$ or $\|\vec{a}_{\text{cand}}\| > 15.0\text{ m/s}^2$ are rejected as detector/tracker glitches; the track coasts on `predict()` until `max_coast_frames = 5` (or $0.5\text{ s}$).
* **Sliding Window Velocity ($k = 5$):** Smoothed velocity $\vec{v}_t = (\hat{\mathbf{p}}_t - \hat{\mathbf{p}}_{t-k'+1}) / (t_t - t_{t-k'+1})$ spans $k' = \min(\text{age}, 5)$ filtered states (`M0` ablates this with raw 1-step finite differences).

---

### 2.3 Distance-Adaptive Conformal Prediction & Online ACI

To guarantee zero temporal leakage, sequences are partitioned chronologically (`dev` 30% / `cal` 35% / `test` 35%) separated by **30-frame buffer gaps** that are permanently dropped prior to Parquet export (or across disjoint `train`/`val`/`test` scenario splits).

1. **Local Heteroskedastic Scale (`dev` split):** Fits regularized degree-2 polynomials ($\lambda = 10^{-3}$, Huber or Ridge loss) against depth $\hat{Y}$ on non-truncated matched residuals, enforced by a numerical stability floor $\sigma_{\text{floor}} = 0.05\text{ m}$ and truncation inflation $\tau_{\text{trunc}} = 1.50$:
   $$
   \hat{\sigma}_{\text{base}, d}(\hat{Y}) = \max\left(\sigma_{\text{floor}},\; c_{2,d}\hat{Y}^2 + c_{1,d}\hat{Y} + c_{0,d}\right), \qquad \hat{\sigma}_Y(\hat{Y}, \text{trunc}) = \begin{cases} \tau_{\text{trunc}}\,\hat{\sigma}_{\text{base},Y}(\hat{Y}), & \text{if } \texttt{is\_truncated} \\ \hat{\sigma}_{\text{base},Y}(\hat{Y}), & \text{otherwise} \end{cases}
   $$
   *(Lateral scale applies $\sqrt{\tau_{\text{trunc}}}$ when truncated; `M2` fixes $\hat{\sigma}_X = \hat{\sigma}_Y \equiv 1.0\text{ m}$.)*

2. **Finite-Sample Marginal & Joint 2D Elliptical Calibration (`cal` split, $n \ge 50$):**
   Normalized axis scores $s_{x,i} = |X_i^{\text{gt}} - \hat{X}_i| / \hat{\sigma}_X$ and $s_{y,i} = |Y_i^{\text{gt}} - \hat{Y}_i| / \hat{\sigma}_Y$ yield finite-sample quantiles $(\hat{q}_x, \hat{q}_y)$ at corrected level $p_{\text{level}}(\alpha, n) = \min\!\left(1.0,\; \lceil(n+1)(1-\alpha)\rceil / n\right)$ using `method="higher"`. Because independent 1D intervals under-cover in 2D ($\approx 74\%$ at $\alpha = 0.10$), AURA-BEV calibrates an additional anisotropic joint ellipse factor $\hat{q}_{\text{ellipse}}$ over normalized radial scores:
   $$
   s_i^{\text{ellipse}} = \sqrt{\left(\frac{X_i^{\text{gt}} - \hat{X}_i}{\hat{q}_x \hat{\sigma}_X}\right)^2 + \left(\frac{Y_i^{\text{gt}} - \hat{Y}_i}{\hat{q}_y \hat{\sigma}_Y}\right)^2}, \qquad r_X = (\hat{q}_{\text{ellipse}} \cdot \hat{q}_x)\,\hat{\sigma}_X, \qquad r_Y = (\hat{q}_{\text{ellipse}} \cdot \hat{q}_y)\,\hat{\sigma}_Y
   $$

3. **Bounded Online ACI (`M4`, runtime distribution-shift recovery):**
   Using the frozen sorted calibration bank $S_{(1)} \le \dots \le S_{(n)}$ in `artifacts/cal_scores.npz`, `M4` looks up $\hat{q}(\alpha_t)$ in $O(1)$ time and updates $\alpha_t$ frame-by-frame (skipping empty frames):
   $$
   \alpha_{t+1} = \text{clip}\!\left(\alpha_t + \gamma\left(\alpha - \overline{\text{err}}_t\right),\; \alpha_{\min} = 0.005,\; \alpha_{\max} = 0.50\right), \qquad \gamma = 0.01
   $$
   Feedback error $\overline{\text{err}}_t$ supports both `supervised_gt` (for TruckV2X benchmark evaluation) and `kalman_innovation` (using 1-step Kalman prediction residuals on established tracks `age >= 3` for unlabeled live CCTV streams).

---

### 2.4 Pairwise Minkowski-Ellipse CPA & Risk Precedence

For active object pairs $(i, j)$ within spatial gate $\|\Delta \mathbf{p}\| < 30.0\text{ m}$ and relative speed $\|\Delta \vec{v}\| \ge 0.1\text{ m/s}$, diverging pairs ($t_{\text{CPA}} = -(\Delta \mathbf{p}\cdot\Delta \mathbf{v})/\|\Delta \mathbf{v}\|^2 \le 0$) immediately return `SAFE`. Otherwise, combining physical radii $R_{\text{phys}}$ with conformal radii $(r_X, r_Y)$ yields Minkowski semi-axes $a = r_{X,i} + r_{X,j} + R_{\text{phys},i} + R_{\text{phys},j}$ and $b = r_{Y,i} + r_{Y,j} + R_{\text{phys},i} + R_{\text{phys},j}$. Solving the quadratic intersection along relative trajectory $\Delta \mathbf{p} + t\,\Delta \mathbf{v}$:

$$
\left(\frac{\Delta p_x + t\,\Delta v_x}{a}\right)^2 + \left(\frac{\Delta p_y + t\,\Delta v_y}{b}\right)^2 = 1 \iff A t^2 + 2 B t + C = 0
$$

gives closed-form collision entry/exit bounds $[\text{TTC}_{\min}, \text{TTC}_{\max}] = [\max(0, t_1), \max(0, t_2)]$ whenever $D = B^2 - AC \ge 0$ and $t_2 > 0$. Final risk triggers strictly follow 4-tier precedence:

| Priority | Status | Mathematical Trigger Condition | Canvas Color |
| :---: | :--- | :--- | :---: |
| **1** | `HIGH_UNCERTAINTY` | `is_out_of_range`, $\max(r_{Y,i}, r_{Y,j}) > 4.0\text{ m}$, or $(\text{TTC}_{\max} - \text{TTC}_{\min}) > 4.0\text{ s}$ with $\text{TTC}_{\min} \le 3.0\text{ s}$ | `#A855F7` (Magenta) |
| **2** | `SAFE` | $t_{\text{CPA}} \le 0$, $\|\Delta\vec{v}\| < 0.1\text{ m/s}$, no Minkowski intersection, or $\text{TTC}_{\min} > 3.0\text{ s}$ | `#22C55E` (Green) |
| **3** | `CRITICAL` | Intersects with $r_Y \le 4.0\text{ m}$ and $\text{TTC}_{\min} < 1.5\text{ s}$ | `#EF4444` (Red) |
| **4** | `WARNING` | Intersects with $r_Y \le 4.0\text{ m}$ and $1.5\text{ s} \le \text{TTC}_{\min} \le 3.0\text{ s}$ | `#F59E0B` (Amber) |

<details>
<summary><b>System Invariants & Engineering Safety Locks (Click to expand)</b></summary>

1. **SHA-256 Artifact Locking:** `cp_params.json` stores `homography_sha256` and `cal_scores_sha256`; any edit to `homography_H.npy` triggers `StaleCalibrationError` until `04_calibrate_cp.py` is re-run.
2. **Selective Anti-Bloat TruckV2X Extraction:** Streaming HTTP Range (`HttpRangeFile`) and local `.zip` extractors pull **only** `roadside/*_camera0.jpg` and `roadside/*.yaml`, completely skipping `.pcd` LiDAR clouds and moving agents (`cav/`, `tractor/`, `trailer/`).
3. **SSD Swap Cushion Guard:** Write operations verify $\ge 30.0\text{ GiB}$ free disk space (`InsufficientDiskSpaceError`) and use atomic `.tmp` $\rightarrow$ `os.replace()` replacement.
4. **MPS Discipline & Coordinate Safety:** Enforces `device="mps"`, `half=False` (`float32`), `stream=True`, per-sequence tracker/MPS cache cleanup, and strict `(u, v)` OpenCV vs `[row, col]` NumPy separation (audited by AST tests prohibiting `cv2.imshow` and `cv2.warpPerspective`).

</details>

---

## 3. Experimental Protocol & Empirical Results

### 3.1 Ablation Study Matrix (`M0`–`M4`)

| Variant | Kalman + Window ($k=5$) | Local Scale $\hat{\sigma}(\hat{Y})$ | Quantile ($\alpha=0.10$) | Online ACI ($\alpha_{t+1}$) | Scientific Hypothesis Verified |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **`M0`** | Raw 1-step | None ($r=0$) | None | None | Baseline deterministic point-estimate kinematics |
| **`M1`** | Yes ($\Delta t$ actual) | None ($r=0$) | None | None | Isolates velocity smoothing & ID-switch spike rejection |
| **`M2`** | Yes | Constant ($\hat{\sigma} \equiv 1$) | Static | None | Achieves $\approx 90\%$ marginal coverage but under-covers `Far` ($30\text{--}45\text{ m}$) |
| **`M3`** | Yes | Degree-2 poly + floor | Static ($\hat{q}_{\text{ellipse}}$) | None | Stabilizes conditional coverage across `Near`, `Mid`, and `Far` zones |
| **`M4`** | Yes | Degree-2 poly + floor | Dynamic $\hat{q}(\alpha_t)$ | Yes ($\gamma=0.01$) | Recovers target coverage under weather/illumination shift |

### 3.2 Preliminary Empirical Snapshot (`Town10_9`, `yolo11s`, `clean`)

The table below reports observed metrics from [outputs/tables/ablation_summary.csv](outputs/tables/ablation_summary.csv) on the TruckV2X `Town10_9` test split (`git=e62d8dd`, `yolo11s`, `clean`, `match_gate_m=4.0 m`, calibrated with `n_cal=57` yielding `q_hat_x=3.164`, `q_hat_y=2.447`, `q_hat_ellipse=1.206`).

> **Scope Note:** Because `Town10_9` is a single 46.1 s scenario (`n_test = 272–292` matched pairs, only `4` samples in `Far` and `1` GT conflict event), `M0`–`M4` safety rates (`fnr`, `far`) reflect that single test event; multi-scenario `Town10_*` evaluation is supported directly via Section 5.

| Variant | `Cov_2D` (All) | `Cov_2D` Near ($\le 15\text{ m}$) | `Cov_2D` Mid ($15\text{--}30\text{ m}$) | `Cov_2D` Far ($30\text{--}45\text{ m}$) | `MIW_Y` (m) | `Winkler_Y` (All) | Median Latency | Peak RSS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0`** | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 32.30 | 0.102 ms | 374.9 MB |
| **`M1`** | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 32.03 | 0.162 ms | 375.1 MB |
| **`M2`** | 0.979 | 1.000 | 0.983 | **0.250** *(collapse)* | 6.95 | 6.09 | 0.193 ms | 375.3 MB |
| **`M3`** | **0.894** | 0.798 | 0.950 | **1.000** | 7.78 | 6.49 | 0.202 ms | 375.4 MB |
| **`M4`** | **0.870** | 0.881 | 0.860 | **1.000** | 6.89 | **6.11** | 0.207 ms | 375.6 MB |

**Key Observations:**
1. **Far-Zone Collapse in Homoskedastic CP (`M2`):** Uniform scaling achieves high aggregate coverage (`97.9%`) by over-inflating `Near`/`Mid` intervals, yet collapses to **`25.0%` coverage** in the `Far` zone ($30\text{--}45\text{ m}$, `Winkler_Y = 23.38`).
2. **Depth-Adaptive Recovery (`M3` & `M4`):** Polynomial heteroskedastic scaling restores `Far` zone coverage to **`100%`** (`Winkler_Y` in `Far` drops from `23.38` to `10.57–11.49`), while `M4` tightens aggregate `MIW_Y` from `7.78 m` (`M3`) to `6.89 m` (`alpha_t` adapting to `0.046` by end of sequence).
3. **Apple M1 Efficiency:** Post-detection uncertainty + CPA + Kalman overhead remains **~0.2 ms/frame** with **~375 MB** Peak RSS.

---

## 4. Dual-Pane Audit Visualizer

`scripts/06_demo_visualizer.py` renders a headless, offscreen `1280×720` BGR canvas (`< 8 ms/frame` target) combining camera-space overlays (left 60%) with metric BEV geometry and uncertainty ellipses (right 40%), streaming frame-by-frame in $O(1)$ image RAM for clips up to **120 seconds** across single or stitched TruckV2X scenarios (`--sequence-ids` / `--all-sequences`) as well as local 1080p CCTV video (`--video`):

```text
+--------------------------------------------------------------------------------------------------+
| [HEADER 1280x48]  AURA-BEV  | Mode: M4 (+Online ACI) | Weather: clean | alpha_t: 0.299 | 49.0 FPS |
+------------------------------------------------------------+-------------------------------------+
| LEFT PANE: RSU / CCTV Perspective (768 x 592 px | 60%)     | RIGHT PANE: BEV Metric (512 x 592)  |
|                                                            |  Y=45m +-------------------------+  |
|    + - - - - - - - - - - - - - - - - - - +                 |        |    .       |       .    |  |
|   /   Calibration ROI Polygon (#38BDF8)  /                 |  Y=30m +----.-------+-------.----+  |
|  /     +---------+                     /                   |        |   (  [ID7] )       .    |  |
| /      | #7 car  |                    /                    |        |    `---v--'  .          |  |
| + - - -+----O----+ - - - - - - - - - +                     |  Y=15m +---------\---CPA---------+  |
|             ^ Bottom-Center Contact (u, v)                 |        |          v ( [ID3] )    |  |
|                                                            |   Y=0m +-------------[CAM]-------+  |
|                                                            |       X=-15m       X=0m      X=+15m |
+------------------------------------------------------------+-------------------------------------+
| [FOOTER 1280x80] CRITICAL PAIRS:  (#3 <-> #7) d_CPA=0.8m  TTC=[1.1s, 1.9s] [CRITICAL NEAR-MISS]  |
+--------------------------------------------------------------------------------------------------+
```

**Observed Multi-Scenario Demo Run (`Town10_0+Town10_10+Town10_4+Town10_9`, `M4`, `yolo11s`):**
* **Output:** `outputs/videos/demo_M4_combined_120s.mp4` (`33 MB`, **1,012 frames @ 10.0 fps = 101.2 s**)
* **Measured Latency:** Render median **`2.078 ms/frame`** (`p95 = 5.101 ms`), Pipeline median **`0.491 ms/frame`**

---

## 5. Quickstart & Reproducibility Guide

### 5.1 Prerequisites & Installation

* **Hardware / OS:** macOS Apple Silicon (M1/M2/M3 with MPS) or Linux/CPU, Python `3.10–3.12`, [`uv`](https://docs.astral.sh/uv/), and **$\ge 30\text{ GiB}$ free SSD**.

```bash
git clone https://github.com/Josh682/conformal-roadside-bev.git
cd conformal-roadside-bev
uv sync
```

### 5.2 End-to-End TruckV2X Pipeline (Selective HTTP-Range Extraction)

#### Step 1 — Selectively Stream-Extract Scenarios (Zero `.pcd` Bloat) & Parse Ground Truth
Stream only `roadside/*_camera0.jpg` and `roadside/*.yaml` (~15–25 MB per scenario) directly from `XieTenghu1/TruckV2X` without downloading full ~1.5–2.5 GB `.zip` files:

```bash
uv run python scripts/01_parse_dataset.py \
  --extract-url \
    https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_4.zip \
    https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_10.zip \
    https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/val/Town10_9.zip \
    https://huggingface.co/datasets/XieTenghu1/TruckV2X/resolve/main/train/Town10_1.zip
```
*(Or pass `--allow-scenario-fallback` / `--split-mode scenario` if including short clips $< 150$ frames such as `Town10_0`.)*

#### Step 2 — Calibrate Planar Homography
```bash
uv run python scripts/02_calibrate_homography.py --config configs/camera_truckv2x.yaml
```
*(Add `--interactive --image data/raw/truckv2x/Town10_9/roadside/000000_camera0.jpg` for interactive `P1..P8` click-point calibration.)*

#### Step 3 — Generate MPS Perception Cache (with In-Memory Weather Degradation)
```bash
# Single model + weather quick run (downloads yolo11s.pt automatically):
uv run python scripts/03_run_perception_cache.py --models yolo11s --weathers clean

# Or full matrix (yolo11n, yolo11s x clean, rain, fog, night):
uv run python scripts/03_run_perception_cache.py
```

#### Step 4 — Calibrate Conformal Prediction (SHA-256 Locked)
```bash
uv run python scripts/04_calibrate_cp.py --model yolo11s
# Note: pass --match-gate-m 4.0 if calibrating on a single short scenario (< 50 cal matches at 3.0 m)
```

#### Step 5 — Run Full Ablation Study (`M0`–`M4`)
```bash
uv run python scripts/05_run_ablation.py --models yolo11s --weathers clean
```
Outputs Git-stamped tables to `outputs/tables/` and coverage / $\alpha_t$ trajectory figures to `outputs/figures/`.

#### Step 6 — Render Combined Multi-Scenario Demo Video (Up to 120 s)
```bash
uv run python scripts/06_demo_visualizer.py \
  --mode M4 \
  --raw-root data/raw/truckv2x \
  --all-sequences \
  --model yolo11s \
  --max-duration-s 120.0 \
  --output-video outputs/videos/demo_M4_combined_120s.mp4
```

<details>
<summary><b>Optional: Local Static CCTV / JPO 1080p Video Case Study</b></summary>

1. **Calibrate road-plane correspondences directly on a reference video frame:**
   ```bash
   uv run python scripts/02_calibrate_homography.py \
     --interactive \
     --video /path/to/local_cctv.mp4 \
     --frame-index 0 \
     --output artifacts/homography_local.npy \
     --save-config configs/camera_local.yaml
   ```
2. **Run streaming BEV visualizer** (use `--mode M1` for deterministic TTC without CP calibration, or `--mode M4` with `cp_params.json` locked to `homography_local.npy` using automatic `kalman_innovation` ACI feedback):
   ```bash
   uv run python scripts/06_demo_visualizer.py \
     --mode M1 \
     --video /path/to/local_cctv.mp4 \
     --homography artifacts/homography_local.npy \
     --camera-config configs/camera_local.yaml \
     --max-duration-s 120.0 \
     --output-video outputs/videos/demo_local_120s.mp4
   ```

</details>

### 5.3 Self-Verification & Code Quality Checks

```bash
df -h .                               # Verify >= 30 GiB SSD free space
uv run pytest tests/ -v               # Run all 114 synthetic, schema & integration tests
uv run ruff check src/ scripts/ tests/
uv run mypy src/ scripts/             # Strict type checking
```

---

## 6. References

1. Angelopoulos, A. N., & Bates, S. (2021). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*. arXiv:2107.07511.
2. Gibbs, I., & Candès, E. J. (2021). *Adaptive Conformal Inference Under Distribution Shift*. Advances in Neural Information Processing Systems (NeurIPS 2021).
3. Xie, T., et al. (2025). *TruckV2X: A Truck-Centered Perception Dataset*. IEEE Robotics and Automation Letters (RA-L), arXiv:2507.09505.
4. Xu, R., et al. *GSV2X: Geometry-Aware Uncertainty Modeling for Robust Roadside Perception*.
5. Lindemann, L., Cleaveland, M., Shim, G., & Pappas, G. J. (2023). *Safe Planning in Dynamic Environments Using Conformal Prediction*. IEEE Robotics and Automation Letters (RA-L).
6. Zimmer, W., et al. *TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR Roadside Perception*. IEEE ITSC.
