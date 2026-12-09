# 01 — Data Schema, Decoupled Caching & Storage Governance

Dokumen ini mendefinisikan skema tabel Parquet, ekstraksi selektif dan transformasi koordinat **TruckV2X** (`XieTenghu1/TruckV2X`), protokol pembagian data anti-*leakage*, struktur artefak kalibrasi, pipeline degradasi cuaca sintetis di RAM, serta aturan anggaran penyimpanan SSD untuk **AURA-BEV**.

---

## 1. Sumber Data Eksternal, Struktur TruckV2X, & Pemetaan Kelas

### 1.1 Sumber Data yang Diizinkan & Anggaran SSD (Maks 12–15 GB Total)
1. **TruckV2X Dataset (`XieTenghu1/TruckV2X`, Hugging Face, Lisensi MIT — Utama):**
   * Repositori lengkap TruckV2X terdiri atas **64 skenario** dalam 3 *split* resmi (`train/` 38 skenario, `val/` 9 skenario, `test/` 17 skenario; 22.099 frame total pada **10 Hz**), dengan ukuran total ~108 GB bila seluruh arsip `.zip` diunduh utuh (`train` 64.45 GB, `val` 14.19 GB, `test` 29.33 GB) karena berisi 4 agen (`cav/`, `tractor/`, `trailer/`, `roadside/`) beserta file *point-cloud* LiDAR `*.pcd`.
   * **Protokol Ekstraksi Selektif Wajib (Anti-Bloat):** AURA-BEV **hanya** menggunakan sensor kamera statis *Roadside Unit* (`roadside/`), sehingga yang boleh diekstrak ke `data/raw/truckv2x/{split}/{scenario_id}/roadside/` hanyalah file gambar **`{frame_id}_camera0.jpg`** (`800x600` RGB, FOV $120^\circ$) dan file anotasi/pose **`{frame_id}.yaml`**.
   * **Larangan Keras `.pcd` & Agen Bergerak:** File `*.pcd` serta direktori `cav/`, `tractor/`, dan `trailer/` **dilarang keras disimpan** demi menjaga minimal **30–35 GB SSD tetap kosong** sebagai bantalan *macOS Unified Memory Swap* pada MacBook Air M1 (16 GB RAM). Jika mengunduh `.zip` sementara secara lokal, wajib menghapus arsip `.zip` segera setelah ekstraksi selektif (atau mengekstrak langsung via HTTP *range* stream). Ukuran hasil ekstraksi selektif hanya **~12–29 MB/skenario** (~1.1 GB untuk seluruh 64 skenario, atau **~290 MB** untuk seluruh 11 skenario persimpangan kota `Town10_*`).
2. **Ultralytics Pretrained Weights:** Bobot `yolo11n.pt` dan `yolo11s.pt` (~5–20 MB), diunduh satu kali secara lokal.
3. **Dataset Lokal Opsional ($< 500\text{ MB}$):** Klip video statis 1080p berdurasi 2–3 menit dari JPO atau gedung tinggi untuk studi kasus kualitatif lalu lintas Indonesia (dievaluasi tanpa label 3D LiDAR menggunakan kalibrasi titik marka manual).

### 1.2 Struktur YAML `roadside/{frame_id}.yaml` & Konversi CARLA World $\rightarrow$ BEV RSU
Setiap frame berindeks 6 digit (`000000`, `000001`, ..., `{N-1:06d}`) memiliki pasangan `roadside/{frame_id}_camera0.jpg` (`800x600`) dan `roadside/{frame_id}.yaml` dengan struktur kunci terverifikasi:
* `camera0`:
  * `cords`: `[x_w, y_w, z_w, roll_deg, yaw_deg, pitch_deg]` — pose kamera RSU pada world frame CARLA/UE4 (ketinggian tipikal `4.0 m` di atas muka jalan, `roll ≈ 0°`, `pitch ≈ -30°`).
  * `extrinsic`: matriks homogen $4 \times 4$ $T_{\text{world}\leftarrow\text{cam\_ue}}$ (kolom ke-0 = sumbu maju optik kamera $+X_{\text{ue}}$, kolom ke-1 = sumbu kanan kamera $+Y_{\text{ue}}$, kolom ke-2 = sumbu atas kamera $+Z_{\text{ue}}$, kolom ke-3 = posisi kamera di dunia).
  * `intrinsic`: matriks intrinsik $3 \times 3$ $K$ (`fx = fy ≈ 230.9401`, `cx = 400.0`, `cy = 300.0`, FOV horizontal $120^\circ$).
* `ego_pose`, `lidar0_pose`: pose RSU pada world frame CARLA (`[x, y, z, roll, yaw, pitch]`).
* `object`: dictionary dengan kunci string `gt_track_id` (ID aktor CARLA, misal `"4308"`). Setiap objek memiliki:
  * `type`: string kategori objek CARLA/TruckV2X.
  * `location`: `[x, y, z]` posisi dasar aktor di world frame CARLA (meter).
  * `center`: `[cx, cy, cz]` offset lokal dari `location` ke centroid kotak 3D (penting: pada `ego_trailer`, `location` berada di titik *hitch*, sedangkan offset longitudinal pusat bodi berada di `center[0] ≈ 6.59 m`).
  * `extent`: `[ex, ey, ez]` setengah-dimensi kotak 3D (meter).
  * `angle`: `[roll, yaw, pitch]` orientasi aktor dalam derajat (world frame).
  * `speed`: `[vx, vy, vz]` vektor kecepatan objek dalam world frame CARLA ($\text{m/s}$).

**Aturan Parsing Koordinat & Visibilitas Kamera (`src/data_io/truckv2x_parser.py`):**
1. **Timestamp Aktual 10 Hz:** Karena `roadside/*.yaml` tidak menyimpan field timestamp eksplisit dan TruckV2X direkam pada **10 Hz**, hitung `timestamp_s = float(frame_id) * 0.1` (`dt = 0.1 s` antar frame berurutan).
2. **Koreksi Offset Pusat Footprint (`ego_trailer` & Objek Umum):** Hitung pusat bidang horizontal objek di dunia dengan memutar offset lokal `center[:2]` memakai sudut *yaw* objek $\psi_{\text{obj}} = \text{radians}(\text{angle}[1])$:
   $$
   \mathbf{p}_{xy}^{\text{world}} = \begin{bmatrix} x_{\text{loc}} \\ y_{\text{loc}} \end{bmatrix} + \begin{bmatrix} \cos\psi_{\text{obj}} & -\sin\psi_{\text{obj}} \\ \sin\psi_{\text{obj}} & \cos\psi_{\text{obj}} \end{bmatrix} \begin{bmatrix} c_x \\ c_y \end{bmatrix}
   $$
3. **Transformasi ke Frame BEV Horizontal RSU:** Dari `camera0.extrinsic` $T_{\text{world}\leftarrow\text{cam\_ue}}$, ekstrak proyeksi horizontal sumbu maju kamera $\hat{f}_{xy} = \text{normalize}(T_{0:2, 0})$ dan sumbu kanan kamera $\hat{r}_{xy} = \text{normalize}(T_{0:2, 1})$ serta posisi horizontal kamera $\mathbf{c}_{xy} = T_{0:2, 3}$. Koordinat dan kecepatan GT di ruang BEV RSU adalah:
   $$
   X^{\text{gt}} = (\mathbf{p}_{xy}^{\text{world}} - \mathbf{c}_{xy}) \cdot \hat{r}_{xy}, \qquad Y^{\text{gt}} = (\mathbf{p}_{xy}^{\text{world}} - \mathbf{c}_{xy}) \cdot \hat{f}_{xy}
   $$
   $$
   v_x^{\text{gt}} = \mathbf{v}_{xy}^{\text{world}} \cdot \hat{r}_{xy}, \qquad v_y^{\text{gt}} = \mathbf{v}_{xy}^{\text{world}} \cdot \hat{f}_{xy}
   $$
4. **Filter Depan Kamera & Jangkauan Observasi:** File `*.yaml` menyertakan aktor di seluruh area persimpangan (termasuk di belakang RSU dengan $Y < 0$ atau hingga $> 100\text{ m}$). Sebelum masuk ke `gt_bev.parquet`, wajib saring objek yang memenuhi $0.0 \le Y^{\text{gt}} \le 45.0\text{ m}$ dan $|X^{\text{gt}}| \le 25.0\text{ m}$, serta proyeksikan titik dunia ke piksel menggunakan $K$ dan $R_{\text{ue}\to\text{cv}} (T_{\text{world}\leftarrow\text{cam\_ue}}^{-1})$ untuk membuang objek di luar *field-of-view* kamera `camera0` ($u \notin [0, 800]$ atau $v \notin [0, 600]$ atau $z_{\text{cv}} \le 0$).

### 1.3 Normalisasi Kelas ke Subset Lalu Lintas COCO (`TRUCKV2X_TO_COCO_CLASS`)
Seluruh anotasi `object[*].type` (dibaca *case-insensitive* via `.strip().lower()`) dan deteksi YOLO disaring serta dinormalisasi ke **6 kelas lalu lintas COCO**:

| `cls_id` (COCO) | `class_name` Kanonik | Label Asal TruckV2X (`type`) yang Dipetakan | Radius Fisik $R_{\text{phys}}$ (m) |
| :--- | :--- | :--- | :--- |
| `0` | `person` | `pedestrian` | `0.35` |
| `1` | `bicycle` | `bicycle` | `0.60` |
| `2` | `car` | `car`, `van` | `1.10` |
| `3` | `motorcycle` | `motorcycle` | `0.60` |
| `5` | `bus` | `bus` *(di YAML muncul sebagai `"Bus"`)* | `1.40` |
| `7` | `truck` | `truck`, `ego_tractor`, `ego_trailer` | `1.40` |

*Kelas lain di luar tabel di atas wajib diabaikan pada saat parsing dan inferensi.*

---

## 2. Protokol Split Kronologis & Buffer Gap (*Zero Data Leakage*)

Pembagian data video pada `scripts/01_parse_dataset.py` **dilarang keras menggunakan *random split* per-frame**. AURA-BEV mendukung dua mode split deterministik bebas-leakage:

### Mode A: Split Kronologis Intra-Sekuens (`--split-mode chronological`, Default per Sekuens $N \ge 150$)
Untuk setiap sekuens kronologis yang diurutkan menaik berdasarkan `(sequence_id, timestamp_s, frame_id)` dengan daftar frame unik $F = [f_0, f_1, \dots, f_{N-1}]$ dan jeda pemisah wajib $B \ge 30\text{ frame}$:

1. Hitung batas indeks blok waktu dengan proporsi efektif **30% `dev` / 35% `cal` / 35% `test`** atas frame bersih $N_{\text{eff}} = N - 2B$:
   * **`"dev"`:** Indeks $[0,\; n_{\text{dev}} - 1]$ dengan $n_{\text{dev}} = \lfloor 0.30 \cdot N_{\text{eff}} \rfloor$. Hanya boleh dipakai melatih matriks $H$ dan estimator skala lokal $\hat{\sigma}$.
   * **`"buffer"` (Gap 1):** Indeks $[n_{\text{dev}},\; n_{\text{dev}} + B - 1]$ ($B \ge 30\text{ frame}$).
   * **`"cal"`:** Indeks $[n_{\text{dev}} + B,\; n_{\text{dev}} + B + n_{\text{cal}} - 1]$ dengan $n_{\text{cal}} = \lfloor 0.35 \cdot N_{\text{eff}} \rfloor$. **Dibekukan mutlak** hanya untuk menghitung kuantil CP.
   * **`"buffer"` (Gap 2):** Indeks $[n_{\text{dev}} + B + n_{\text{cal}},\; n_{\text{dev}} + 2B + n_{\text{cal}} - 1]$ ($B \ge 30\text{ frame}$).
   * **`"test"`:** Sisa frame $[n_{\text{dev}} + 2B + n_{\text{cal}},\; N - 1]$ ($\approx 35\%$).
2. **Aturan Pembuangan Buffer:** Seluruh baris berlabel `"buffer"` wajib **di-*drop* sebelum penyimpanan** (atau ditolak oleh assertion `assert "buffer" not in df["split"].unique()`) sehingga tidak pernah bocor ke pelatihan, kalibrasi, maupun evaluasi.
3. **Negative Path (Sekuens Pendek):** Skenario TruckV2X tipikal berdurasi 171–581 frame ($N \ge 2B + 90 = 150$). Jika sebuah `sequence_id` memiliki $N < 2B + 90$ frame, sekuens tersebut tidak boleh dipotong internal; alihkan ke Mode B atau lempar `InsufficientSequenceLengthError`.

### Mode B: Split Lintas-Skenario Selaras TruckV2X (`--split-mode scenario`)
Untuk evaluasi multi-skenario (misal seluruh subset `Town10_*` atau lintas kota datar):
* Skenario dari direktori resmi `train/` dipetakan utuh ke `split = "dev"`.
* Skenario dari direktori resmi `val/` dipetakan utuh ke `split = "cal"`.
* Skenario dari direktori resmi `test/` dipetakan utuh ke `split = "test"`.
* Karena setiap skenario merupakan episode simulasi terpisah tanpa kelanjutan temporal, setiap `sequence_id` hanya memiliki satu label split tunggal sehingga 100% bebas *temporal leakage* dan tetap lolos validasi `validate_gt_bev_table()`.

---

## 3. Skema Tabel Parquet (*Decoupled Cache*)

Seluruh file `.parquet` ditulis menggunakan `pyarrow` dengan kompresi `snappy` secara atomik (`*.parquet.tmp` $\rightarrow$ `os.replace`) dan ukuran total terjaga **$< 50\text{ MB}$**.

### 3.1 `data/processed/gt_bev.parquet` (Hasil Parsing Anotasi 3D)
* **Composite Primary Key:** `(sequence_id, frame_id, gt_track_id)`
* **Urutan Baris Wajib:** `sequence_id ASC, frame_id ASC, gt_track_id ASC`

| Kolom | Tipe Arrow/Pandas | Constraint & Deskripsi |
| :--- | :--- | :--- |
| `sequence_id` | `string` | Non-null; ID skenario TruckV2X (contoh: `"Town10_10"`, `"Town10_9"`). |
| `frame_id` | `int32` | `>= 0`; indeks frame berurutan (`000000` $\rightarrow$ `0`) di dalam `sequence_id`. |
| `timestamp_s` | `float64` | Monotonik naik ketat ($t_{k} > t_{k-1}$) per `sequence_id` dalam detik (`frame_id * 0.1` pada TruckV2X 10 Hz). |
| `gt_track_id` | `string` | Non-null; ID unik aktor CARLA dari kunci dictionary `object` di `roadside/*.yaml` (contoh: `"4308"`). |
| `class_name` | `string` | Wajib salah satu dari `{"person", "bicycle", "car", "motorcycle", "bus", "truck"}`. |
| `gt_x_m` | `float32` | Koordinat lateral objek di bidang BEV horizontal RSU dalam meter ($|X| \le 25.0\text{ m}$). |
| `gt_y_m` | `float32` | Koordinat kedalaman optik objek di bidang BEV horizontal RSU dalam meter ($0.0 \le Y \le 45.0\text{ m}$). |
| `gt_vx_ms` | `float32` | Komponen kecepatan lateral aktual objek di basis RSU ($\text{m/s}$). |
| `gt_vy_ms` | `float32` | Komponen kecepatan kedalaman aktual objek di basis RSU ($\text{m/s}$). |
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
| `x1`, `y1`, `x2`, `y2` | `float32` | Koordinat *bounding box* piksel (`xyxy`), wajib $0 \le x_1 < x_2 \le W$ dan $0 \le y_1 < y_2 \le H$ (`800x600` untuk `camera0` TruckV2X). |
| `is_truncated` | `bool` | `True` jika $y_2 \ge H_{\text{img}} - 5.0\text{ px}$ (`595.0 px` pada TruckV2X) atau IoU tumpang-tindih sesama bbox pada frame sama $> 0.65$. |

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
*.tmp
.DS_Store
__pycache__/
.venv/
```
*Diizinkan masuk Git:* `src/`, `scripts/`, `tests/`, `configs/*.yaml`, `docs/`, `AGENTS.md`, `BACKLOG.md`, `artifacts/homography_H.npy`, `artifacts/cal_scores.npz`, `artifacts/cp_params.json`, serta `outputs/tables/*.csv` ($< 1\text{ MB}$) dan `outputs/figures/*.png` / `*.pdf`.
