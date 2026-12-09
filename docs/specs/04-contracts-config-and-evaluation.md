# 04 — Data Contracts, Config Schemas, Ablation Metrics & Synthetic Tests

Dokumen ini mendefinisikan kontrak tipe data Python, taksonomi *exception*, skema konfigurasi YAML untuk **TruckV2X**, antarmuka CLI `scripts/01`–`06`, matriks *Ablation Study* (`M0`–`M4`), rumus seluruh metrik evaluasi, serta spesifikasi pengujian unit sintetis di `tests/`.

---

## 1. Kontrak Tipe Data Python & Taksonomi Error

Seluruh pertukaran data antar-modul di `src/` wajib menggunakan `dataclass(frozen=True, slots=True)` bertipe ketat (`mypy` *strict-compatible*):

```python
from dataclasses import dataclass
from typing import Literal

RiskStatus = Literal["SAFE", "WARNING", "CRITICAL", "HIGH_UNCERTAINTY"]
SplitName = Literal["dev", "cal", "test"]
AblationVariant = Literal["M0", "M1", "M2", "M3", "M4"]

@dataclass(frozen=True, slots=True)
class Detection2D:
    sequence_id: str
    frame_id: int
    timestamp_s: float
    track_id: int
    cls_id: int
    class_name: str
    conf: float
    x1: float; y1: float; x2: float; y2: float
    is_truncated: bool

@dataclass(frozen=True, slots=True)
class BEVObjectState:
    sequence_id: str
    frame_id: int
    timestamp_s: float
    track_id: int
    class_name: str
    u_px: float; v_px: float          # Bottom-center ground contact
    x_m: float; y_m: float            # Filtered BEV coordinates (m)
    vx_ms: float; vy_ms: float        # Smoothed BEV velocity (m/s)
    r_x_m: float; r_y_m: float        # Uncertainty ellipse semi-axes (m)
    is_truncated: bool
    is_out_of_range: bool
    missed_frames: int

@dataclass(frozen=True, slots=True)
class ConflictPairResult:
    track_id_a: int
    track_id_b: int
    distance_now_m: float
    t_cpa_s: float
    d_cpa_m: float
    ttc_min_s: float                  # float('inf') jika tidak beririsan
    ttc_max_s: float                  # float('inf') jika tidak beririsan
    intersects: bool
    status: RiskStatus
```

### Taksonomi Kode Error Standar (`src/exceptions.py`)
* `HomographyCalibrationError`: Titik referensi kolinear, $|\mathcal{I}| < 4$, $\text{cond}(H) > 10^8$, atau $e_{\text{reproj}} > 0.25\text{ m}$.
* `StaleCalibrationError`: Hash `homography_sha256` atau `cal_scores_sha256` di `cp_params.json` tidak cocok dengan file artefak di disk.
* `DataLeakageError`: Baris `"test"` atau `"buffer"` masuk ke rutin pelatihan/kalibrasi, atau tumpang-tindih frame antar-split.
* `InsufficientCalibrationSamplesError`: Ukuran sampel kalibrasi $n_{\text{cal}} < 50$ atau sekuens terlalu pendek untuk *buffer gap* 30 frame.
* `NonMonotonicTimestampError`: Selisih waktu antar-frame berurutan $\Delta t \le 0$ dalam satu `sequence_id`.
* `InsufficientDiskSpaceError`: Sisa ruang kosong SSD $< 30.0\text{ GB}$ sebelum operasi penulisan cache/video.
* `SchemaValidationError`: Kolom, tipe data Arrow, atau nilai domain `.parquet` / `.yaml` melanggar spesifikasi.

---

## 2. Skema Konfigurasi YAML & Kontrak CLI `scripts/`

### 2.1 `configs/camera_truckv2x.yaml` & `configs/experiments.yaml`
* **`configs/camera_truckv2x.yaml`:** *(Target migrasi Stage 3 `M3.1` dari placeholder awal Stage 1 `configs/camera_tumtraf.yaml`)* — Menyimpan dimensi gambar RSU TruckV2X (`image_width: 800`, `image_height: 600`), daftar `roi_polygon_px` (`[[u, v], ...]` di atas penyangga RSU), pasangan korespondensi `ground_control_points` (`px: [u, v]`, `bev_m: [X, Y]` untuk bidang jalan datar RSU tinggi $4.0\text{ m}$ & *pitch* $-30^\circ$), `ransac_thresh_m: 0.15`, `max_reproj_err_m: 0.25`, dan batas ruang `bev_bounds: {x_min: -15.0, x_max: 15.0, y_min: 0.0, y_max: 45.0}`.
* **`configs/experiments.yaml`:** Wajib memuat:
  * `seed: 42` (dikunci untuk `numpy`, `torch`, `random`, dan `albumentations`).
  * `split_ratios: {dev: 0.30, cal: 0.35, test: 0.35}` dan `buffer_gap_frames: 30`.
  * `perception: {models: ["yolo11n", "yolo11s"], weathers: ["clean", "rain", "fog", "night"], device: "mps", conf_thresh: 0.25}`.
  * `kinematics: {window_size_k: 5, v_max_ms: 42.0, a_max_ms2: 15.0, max_coast_frames: 5, spatial_gate_m: 30.0, min_rel_speed_ms: 0.1, match_gate_m: 3.0}`.
  * `uncertainty: {alpha: 0.10, sigma_floor_m: 0.05, truncation_inflation: 1.50, aci_gamma: 0.01, alpha_min: 0.005, alpha_max: 0.50, r_y_high_unc_m: 4.0}`.
  * `risk_thresholds: {ttc_critical_s: 1.5, ttc_warning_s: 3.0, max_ttc_width_s: 4.0}`.

### 2.2 Kontrak Antarmuka CLI (`scripts/01` s/d `06`)
| Skrip CLI | Input Utama | Output Artefak | Pemeriksaan Invarian Wajib |
| :--- | :--- | :--- | :--- |
| `01_parse_dataset.py` | `data/raw/truckv2x/`, `experiments.yaml` | `data/processed/gt_bev.parquet` | Konversi CARLA $\rightarrow$ BEV RSU, `timestamp_s = frame_id * 0.1` (`10 Hz`), split kronologis (+ *drop* 30-frame buffer) atau split skenario `train/val/test`, cek monotonisitas `timestamp_s`. |
| `02_calibrate_homography.py` | `configs/camera_truckv2x.yaml` (+ klik titik opsional) | `artifacts/homography_H.npy` | Non-collinearity, RANSAC $e_{\text{reproj}} < 0.15\text{ m}$ (tolak $> 0.25\text{ m}$). |
| `03_run_perception_cache.py` | `data/raw/truckv2x/` (`roadside/*_camera0.jpg`), bobot `.pt`, nama `weather` | `det_cache_{model}_{weather}.parquet` | Cek SSD $\ge 30\text{ GB}$, `device="mps"`, `float32`, `stream=True`, reset per `sequence_id`. |
| `04_calibrate_cp.py` | `gt_bev.parquet`, `det_cache_*_clean.parquet`, `H` | `cp_params.json`, `cal_scores.npz` | Hanya baca `dev` ($\hat{\sigma}$) & `cal` ($\hat{q}$), tulis `homography_sha256`. |
| `05_run_ablation.py` | `gt_bev.parquet`, `det_cache_*.parquet`, artefak | `outputs/tables/*.csv`, `outputs/figures/*` | Validasi SHA-256 `H`, hanya evaluasi pada `split == "test"`, sematkan `git_commit`. |
| `06_demo_visualizer.py` | Video/sequence + cache/live + mode `M0`–`M4` | Klip MP4 (15–30 dtk) / preview `matplotlib` | Offscreen `(720, 1280, 3)` Dual-Pane, tanpa `cv2.imshow` pada headless OpenCV. |

---

## 3. Matriks Ablation Study & Rumus Metrik Evaluasi (`src/evaluation/metrics.py`)

### 3.1 Matriks Varian Ablasi Wajib
| Varian | Kalman + Window ($k=5$) | Skala Lokal $\hat{\sigma}(\hat{Y})$ | Kuantil CP ($\alpha = 0.10$) | Online ACI ($\alpha_{t+1}$) | Tujuan Pembuktian Ilmiah |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M0` (Baseline)** | Tidak (Raw 1-step) | Tidak ($r=0$) | Tidak | Tidak | Baseline deterministik murni (*point TTC*). |
| **`M1` (+ Smoothing)** | Ya ($\Delta t$ aktual) | Tidak ($r=0$) | Tidak | Tidak | Mengisolasi reduksi galat kecepatan & *velocity spike*. |
| **`M2` (+ Split CP)** | Ya | Konstan ($\hat{\sigma}=1$) | Statis | Tidak | *Marginal coverage* $\approx 90\%$ tercapai, tetapi gagal di zona jauh. |
| **`M3` (+ Adaptive CP)** | Ya | Polinomial + floor $0.05\text{ m}$ | Statis | Tidak | *Conditional coverage* stabil $\approx 90\%$ di seluruh zona jarak. |
| **`M4` (+ Online ACI)** | Ya | Polinomial + floor $0.05\text{ m}$ | Dinamis $\hat{q}(\alpha_t)$ | Ya ($\gamma=0.01$) | Ketahanan cakupan saat *distribution shift* (`rain`, `fog`, `night`). |

### 3.2 Definisi Metrik Evaluasi Wajib (Dihitung pada `split == "test"`)
Seluruh metrik posisi dan ketidakpastian dilaporkan secara **agregat** dan **terstratifikasi per zona kedalaman GT**: **Near** ($Y^{\text{gt}} \le 15.0\text{ m}$), **Mid** ($15.0 < Y^{\text{gt}} \le 30.0\text{ m}$), dan **Far** ($30.0 < Y^{\text{gt}} \le 45.0\text{ m}$).

1. **MAE & RMSE Posisi / Kecepatan BEV:** $\text{MAE}_{\text{pos}} = \frac{1}{N}\sum_{i=1}^N \|\hat{\mathbf{p}}_i - \mathbf{p}_i^{\text{gt}}\|_2$ dan $\text{RMSE}_{\text{pos}} = \sqrt{\frac{1}{N}\sum_{i=1}^N \|\hat{\mathbf{p}}_i - \mathbf{p}_i^{\text{gt}}\|_2^2}$.
2. **Empirical Coverage (2D Elliptical & 1D Axis) & Mean Interval Width (MIW):**
   $$
   \text{Cov}_{2\text{D}} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left\{ \left(\frac{X_i^{\text{gt}} - \hat{X}_i}{r_{X,i}}\right)^2 + \left(\frac{Y_i^{\text{gt}} - \hat{Y}_i}{r_{Y,i}}\right)^2 \le 1 \right\}, \qquad \text{MIW}_Y = \frac{1}{N} \sum_{i=1}^N 2 r_{Y,i}
   $$
3. **Winkler Score (Ketajaman + Penalti Pelanggaran Interval pada Level $\alpha$):**
   Untuk interval sumbu kedalaman $[L_i, U_i] = [\hat{Y}_i - r_{Y,i}^{\text{marg}},\; \hat{Y}_i + r_{Y,i}^{\text{marg}}]$ terhadap $y_i = Y_i^{\text{gt}}$ (serta analog pada sumbu $X$):
   $$
   W_\alpha(L_i, U_i; y_i) = (U_i - L_i) + \frac{2}{\alpha}(L_i - y_i)\mathbb{I}(y_i < L_i) + \frac{2}{\alpha}(y_i - U_i)\mathbb{I}(y_i > U_i)
   $$
4. **Metrik Keselamatan Near-Miss (FNR, FAR, & Lead Time):**
   * *Ground-Truth Conflict Event:* Pasangan objek GT $(a, b)$ yang di masa depan pada episode interaksi mencapai kontak/jarak bersih CPA $\le 0.5\text{ m}$ dengan $\text{TTC}_{\text{gt}} < 1.5\text{ s}$ pada waktu puncak bahaya $t_{\text{crit}}^{\text{gt}}$.
   * **Missed Near-Miss Rate (FNR):** Proporsi *GT Conflict Events* yang tidak pernah memicu status `CRITICAL` sebelum $t_{\text{crit}}^{\text{gt}}$.
   * **False Alarm Rate (FAR):** Proporsi alarm `CRITICAL` yang dipicu sistem pada pasangan objek yang tidak pernah menjadi *GT Conflict Event* (catatan: status `HIGH_UNCERTAINTY` `#A855F7` **tidak** dihitung sebagai alarm merah `CRITICAL`).
   * **Lead Time ($\Delta t_{\text{lead}}$, detik):** Rata-rata $t_{\text{crit}}^{\text{gt}} - t_{\text{first\_critical}}^{\text{pred}}$ pada seluruh deteksi benar (*True Positive* near-miss).
5. **Profil Performa M1:** Median & P95 Latensi per frame (`ms/frame` untuk tahap pasca-deteksi maupun *end-to-end* MPS) dan Peak RSS Memory (`MB` via `resource.getrusage` / `psutil`).

---

## 4. Spesifikasi Unit Test Sintetis Wajib (`tests/`)

Seluruh kode harus lulus tiga suite pengujian sintetis deterministik berikut sebelum eksperimen data nyata (serta verifikasi konfigurasi `800x600` dan pemetaan `TRUCKV2X_TO_COCO_CLASS` saat migrasi M3.1):
1. **`tests/test_homography_synth.py`:** Memverifikasi proyeksi bidang sintetis diketahui ($e_{\text{reproj}} < 10^{-6}\text{ m}$), mendeteksi bug penukaran `(u, v)` vs `[v, u]`, memastikan titik *bottom-center* (bukan *center*) yang dipakai, menolak konfigurasi titik dengan $e_{\text{reproj}} > 0.25\text{ m}$, dan menandai `is_out_of_range=True` saat pembagi homogen $w \le 0$.
2. **`tests/test_ttc_cpa_synth.py`:** Menguji tabrakan berhadapan dengan solusi analitik eksak, dua kendaraan melaju sejajar ($\|\Delta \vec{v}\| = 0.02\text{ m/s} < 0.1\text{ m/s}$) tanpa `ZeroDivisionError`, dua objek menjauh ($t_{\text{CPA}} < 0 \rightarrow$ `SAFE`), penolakan *velocity spike* $> 42.0\text{ m/s}$, serta prioritas `HIGH_UNCERTAINTY` ketika $r_Y = 4.5\text{ m} > 4.0\text{ m}$ walau $\text{TTC}_{\min} = 0.9\text{ s}$.
3. **`tests/test_cp_coverage_synth.py`:** Membangkitkan dataset heteroskedastik sintetis ($\sigma_Y(Y) = 0.05 + 0.002 Y^2$), memverifikasi koreksi kuantil $(n+1)$ `method="higher"`, membuktikan `M2` mengalami *undercoverage* di zona `Far` sementara `M3` mencapai *conditional coverage* $\ge 88\%$ (target $90\%$) di ketiga zona, memverifikasi `StaleCalibrationError` saat `homography_H.npy` dimodifikasi, dan membuktikan `M4` (ACI) memulihkan cakupan pasca-injeksi *shift* derau $3\times$.
