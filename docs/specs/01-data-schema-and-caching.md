# 01 — Data Schema, Decoupled Caching & Storage Governance

Dokumen ini mendefinisikan skema tabel Parquet, protokol pembagian data kronologis anti-*leakage*, struktur artefak kalibrasi, pipeline degradasi cuaca sintetis di RAM, serta aturan anggaran penyimpanan SSD untuk **AURA-BEV**.

---

## 1. Sumber Data Eksternal & Pemetaan Kelas

### 1.1 Sumber Data yang Diizinkan & Anggaran SSD (Maks 12–15 GB Total)
1. **TUMTraf Intersection Dataset (Utama):** Unduh **hanya** direktori `images/` (frame RGB), `labels/` (anotasi objek 3D OpenLABEL/JSON), dan `calibration/` (intrinsik/ekstrinsik referensi) ke `data/raw/` dengan total ukuran **~4–6 GB**. **Direktori LiDAR `.pcd` dilarang keras diunduh** demi menjaga minimal **30–35 GB SSD tetap kosong** sebagai bantalan *macOS Unified Memory Swap* pada MacBook Air M1 (16 GB RAM).
2. **Ultralytics Pretrained Weights:** Bobot `yolo11n.pt` dan `yolo11s.pt` (~5–20 MB), diunduh satu kali secara lokal.
3. **Dataset Lokal Opsional ($< 500\text{ MB}$):** Klip video statis 1080p berdurasi 2–3 menit dari JPO atau gedung tinggi untuk studi kasus kualitatif lalu lintas Indonesia (dievaluasi tanpa label 3D LiDAR menggunakan kalibrasi titik marka manual).

### 1.2 Normalisasi Kelas ke Subset Lalu Lintas COCO
Seluruh anotasi 3D TUMTraf dan deteksi YOLO disaring dan dinormalisasi ke **6 kelas lalu lintas COCO**:

| `cls_id` (COCO) | `class_name` Kanonik | Label Asal TUMTraf yang Dipetakan | Radius Fisik $R_{\text{phys}}$ (m) |
| :--- | :--- | :--- | :--- |
| `0` | `person` | `PEDESTRIAN` | `0.35` |
| `1` | `bicycle` | `BICYCLE` | `0.60` |
| `2` | `car` | `CAR`, `VAN` | `1.10` |
| `3` | `motorcycle` | `MOTORCYCLE` | `0.60` |
| `5` | `bus` | `BUS` | `1.40` |
| `7` | `truck` | `TRUCK`, `TRAILER`, `EMERGENCY_VEHICLE` | `1.40` |

*Kelas lain di luar tabel di atas (misal objek statis/rambu) wajib diabaikan pada saat parsing dan inferensi.*

---

## 2. Protokol Split Kronologis & Buffer Gap (*Zero Data Leakage*)

Pembagian data video pada `scripts/01_parse_dataset.py` **dilarang keras menggunakan *random split***. Untuk setiap sekuens kronologis yang diurutkan menaik berdasarkan `(sequence_id, timestamp_s, frame_id)` dengan daftar frame unik $F = [f_0, f_1, \dots, f_{N-1}]$ dan jeda pemisah wajib $B \ge 30\text{ frame}$:

1. Hitung batas indeks blok waktu dengan proporsi efektif **30% `dev` / 35% `cal` / 35% `test`** atas frame bersih $N_{\text{eff}} = N - 2B$:
   * **`"dev"`:** Indeks $[0,\; n_{\text{dev}} - 1]$ dengan $n_{\text{dev}} = \lfloor 0.30 \cdot N_{\text{eff}} \rfloor$. Hanya boleh dipakai melatih matriks $H$ dan estimator skala lokal $\hat{\sigma}$.
   * **`"buffer"` (Gap 1):** Indeks $[n_{\text{dev}},\; n_{\text{dev}} + B - 1]$ ($B \ge 30\text{ frame}$).
   * **`"cal"`:** Indeks $[n_{\text{dev}} + B,\; n_{\text{dev}} + B + n_{\text{cal}} - 1]$ dengan $n_{\text{cal}} = \lfloor 0.35 \cdot N_{\text{eff}} \rfloor$. **Dibekukan mutlak** hanya untuk menghitung kuantil CP.
   * **`"buffer"` (Gap 2):** Indeks $[n_{\text{dev}} + B + n_{\text{cal}},\; n_{\text{dev}} + 2B + n_{\text{cal}} - 1]$ ($B \ge 30\text{ frame}$).
   * **`"test"`:** Sisa frame $[n_{\text{dev}} + 2B + n_{\text{cal}},\; N - 1]$ ($\approx 35\%$).
2. **Aturan Pembuangan Buffer:** Seluruh baris berlabel `"buffer"` wajib **di-*drop* sebelum penyimpanan** (atau ditolak oleh assertion `assert "buffer" not in df["split"].unique()`) sehingga tidak pernah bocor ke pelatihan, kalibrasi, maupun evaluasi.
3. **Negative Path (Sekuens Pendek):** Jika sebuah `sequence_id` memiliki $N < 2B + 90$ frame, sekuens tersebut tidak boleh dipotong internal, melainkan dialokasikan utuh ke salah satu split berdasarkan urutan waktu perekaman sekuens dengan jeda antar-klip $\ge 3.0\text{ detik}$, atau melempar `InsufficientSequenceLengthError`.

---

## 3. Skema Tabel Parquet (*Decoupled Cache*)

Seluruh file `.parquet` ditulis menggunakan `pyarrow` dengan kompresi `snappy` secara atomik (`*.parquet.tmp` $\rightarrow$ `os.replace`) dan ukuran total terjaga **$< 50\text{ MB}$**.

### 3.1 `data/processed/gt_bev.parquet` (Hasil Parsing Anotasi 3D)
* **Composite Primary Key:** `(sequence_id, frame_id, gt_track_id)`
* **Urutan Baris Wajib:** `sequence_id ASC, frame_id ASC, gt_track_id ASC`

| Kolom | Tipe Arrow/Pandas | Constraint & Deskripsi |
| :--- | :--- | :--- |
| `sequence_id` | `string` | Non-null; ID sekuens persimpangan (contoh: `"r01_s01"`). |
| `frame_id` | `int32` | `>= 0`; indeks frame berurutan di dalam `sequence_id`. |
| `timestamp_s` | `float64` | Monotonik naik ketat ($t_{k} > t_{k-1}$) per `sequence_id` dalam detik. |
| `gt_track_id` | `string` | Non-null; ID unik objek dari anotasi 3D TUMTraf. |
| `class_name` | `string` | Wajib salah satu dari `{"person", "bicycle", "car", "motorcycle", "bus", "truck"}`. |
| `gt_x_m` | `float32` | Koordinat lateral pusat bawah (*ground-plane center*) objek dalam meter. |
| `gt_y_m` | `float32` | Koordinat kedalaman optik pusat bawah objek dalam meter ($Y \ge 0$ di depan kamera). |
| `gt_vx_ms` | `float32` | Komponen kecepatan lateral aktual objek ($\text{m/s}$). |
| `gt_vy_ms` | `float32` | Komponen kecepatan kedalaman aktual objek ($\text{m/s}$). |
| `split` | `string` | Wajib salah satu dari `{"dev", "cal", "test"}` (baris `"buffer"` telah dibuang). |

### 3.2 `data/processed/det_cache_{model}_{weather}.parquet` (Cache Persepsi 2D)
* **Penamaan File:** `{model} \in {"yolo11n", "yolo11s"}`, `{weather} \in {"clean", "rain", "fog", "night"}`.
* **Composite Foreign Key ke Frame GT:** `(sequence_id, frame_id)` — *Rekonsiliasi wajib untuk mencegah tabrakan `frame_id` lintas sekuens.*
* **Composite Unique Key:** `(sequence_id, frame_id, track_id)` (untuk baris dengan `track_id >= 0`).

| Kolom | Tipe Arrow/Pandas | Constraint & Deskripsi |
| :--- | :--- | :--- |
| `sequence_id` | `string` | Non-null; bersesuaian eksak dengan `sequence_id` pada `gt_bev.parquet`. |
| `frame_id` | `int32` | `>= 0`; indeks frame di dalam `sequence_id`. |
| `timestamp_s` | `float64` | Salinan *timestamp* frame aktual (detik) untuk kinematika mandiri tanpa join GT. |
| `track_id` | `int32` | ID pelacakan ByteTrack (di-reset setiap ganti `sequence_id`; `-1` jika *untracked*). |
| `cls_id` | `int16` | ID kelas COCO Ultralytics $\in \{0, 1, 2, 3, 5, 7\}$. |
| `conf` | `float32` | Skor *confidence* mentah YOLO $\in (0.0, 1.0]$. |
| `x1`, `y1`, `x2`, `y2` | `float32` | Koordinat *bounding box* piksel (`xyxy`), wajib $0 \le x_1 < x_2 \le W$ dan $0 \le y_1 < y_2 \le H$. |
| `is_truncated` | `bool` | `True` jika $y_2 \ge H_{\text{img}} - 5.0\text{ px}$ atau IoU tumpang-tindih sesama bbox pada frame sama $> 0.65$. |

---

## 4. Pipeline Degradasi Cuaca Sintetis (*In-Memory Albumentations*)

Pada `scripts/03_run_perception_cache.py`, `src/data_io/degradation.py` menerapkan transformasi deterministik (`seed: 42`) pada array RGB di RAM sebelum inferensi YOLO MPS:
* **`clean`:** Frame asli tanpa modifikasi piksel.
* **`rain`:** `A.Compose([A.RandomRain(drop_length=20, drop_width=1, brightness_coefficient=0.85, blur_value=3, p=1.0)])`.
* **`fog`:** `A.Compose([A.RandomFog(fog_coef_lower=0.35, fog_coef_upper=0.50, alpha_coef=0.12, p=1.0)])`.
* **`night`:** `A.Compose([A.RandomBrightnessContrast(brightness_limit=(-0.55, -0.45), contrast_limit=(-0.15, 0.05), p=1.0), A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.2, 0.4), p=1.0)])`.

---

## 5. Skema Artefak Kalibrasi & Aturan `.gitignore`

### 5.1 Artefak di `artifacts/` (Boleh Di-commit ke Git)
1. **`artifacts/homography_H.npy`:** Array NumPy `float64` berdimensi `(3, 3)` dengan normalisasi $H_{2,2} = 1.0$.
2. **`artifacts/cal_scores.npz`:** Arsip terkompresi ringan ($< 50\text{ KB}$) berisi vektor skor nonkonformitas terurut `scores_x`, `scores_y`, dan `scores_ellipse` dari *Cal Set* untuk lookup kuantil $O(1)$ saat $\alpha_t$ berubah secara online pada mode `M4` (ACI).
3. **`artifacts/cp_params.json`:** Parameter terkalibrasi dan kunci integritas SHA-256:
   ```json
   {
     "alpha": 0.10,
     "n_cal": 650,
     "q_hat_x": 1.62,
     "q_hat_y": 1.74,
     "q_hat_ellipse": 1.28,
     "sigma_x_poly_coeffs": [0.0006, 0.002, 0.05],
     "sigma_y_poly_coeffs": [0.0018, 0.004, 0.06],
     "sigma_floor_m": 0.05,
     "truncation_inflation": 1.50,
     "aci_gamma": 0.01,
     "homography_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
     "cal_scores_sha256": "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4",
     "model_name": "yolo11s",
     "git_commit": "a1b2c3d"
   }
   ```

### 5.2 Pola Wajib `.gitignore` (Anti-Bloat $< 100\text{ MB}$)
```gitignore
# Dataset & Cache Besar
data/raw/
data/processed/*.parquet

# Bobot Model Pretrained
*.pt
*.onnx
*.engine

# Video Output Render & File Sementara macOS
outputs/videos/
*.mp4
*.avi
.DS_Store
__pycache__/
.venv/
```
*Diizinkan masuk Git:* `src/`, `scripts/`, `tests/`, `configs/*.yaml`, `docs/`, `AGENTS.md`, `BACKLOG.md`, `artifacts/homography_H.npy`, `artifacts/cal_scores.npz`, `artifacts/cp_params.json`, serta `outputs/tables/*.csv` ($< 1\text{ MB}$) dan `outputs/figures/*.png` / `*.pdf`.
