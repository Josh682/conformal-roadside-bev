# MASTER BLUEPRINT: AURA-BEV
**Adaptive Uncertainty-Aware Roadside Analytics in Bird's-Eye View**

* **Nama Resmi Proyek:** `AURA-BEV` (*Adaptive Uncertainty-Aware Roadside Analytics in BEV*)
* **Repositori GitHub:** [https://github.com/Josh682/conformal-roadside-bev](https://github.com/Josh682/conformal-roadside-bev)
* **Subjudul Teknis:** Uncertainty-Aware Metric BEV & Near-Miss Early Warning System

Dokumen ini merupakan cetak biru (*single source of truth*) untuk pengembangan, eksperimen riset, dan audit kode **AURA-BEV**—sistem pemantauan keselamatan lalu lintas berbasis kamera CCTV infrastruktur statis yang menggabungkan **Deteksi 2D (Ultralytics YOLO)**, **Proyeksi Metrik Bird's-Eye View (Homography)**, **Kinematika CPA/TTC**, dan **Uncertainty Quantification berbasis Conformal Prediction**.

---

## 1. Tujuan Produk & Aturan Bisnis Mutlak (*Invariants*)

### 1.1 Tujuan Produk & Nilai Riset

AURA-BEV bertujuan mengubah umpan video CCTV lalu lintas statis (2D) menjadi sistem peringatan dini potensi tabrakan (*near-miss early warning*) di ruang koordinat meter nyata (*Bird's-Eye View* / BEV) dengan **jaminan ketidakpastian terkalibrasi secara matematis**.

* **Masalah yang Diselesaikan:** Sistem BEV deterministik standar memperlakukan estimasi jarak dan *Time-to-Collision* (TTC) sebagai angka tunggal pasti (*point estimate*). Padahal, distorsi perspektif (*foreshortening*) membuat galat $2\text{ piksel}$ di kejauhan meledak menjadi galat $>0.75\text{ meter}$, menyebabkan alarm palsu (*false alarm*) atau bahaya terlewat (*missed near-miss*).
* **Kontribusi Inti:** Membungkus posisi BEV menjadi **elips ketidakpastian heteroskedastik** $(r_X, r_Y)$ dan interval $[\text{TTC}_{\text{min}}, \text{TTC}_{\text{max}}]$ menggunakan *Distance-Adaptive Conformal Prediction* dan *Adaptive Conformal Inference* (ACI) tanpa melatih ulang detektor YOLO.

### 1.2 Aturan Bisnis & Matematis Mutlak (*Invariants*)

Aturan berikut **tidak boleh dilanggar** di bagian kode mana pun (termasuk saat menggunakan *AI-assisted programming*):

1. **Invariant Titik Proyeksi (*Ground-Plane Contact*):** Proyeksi ke ruang BEV wajib menggunakan titik *bottom-center* kotak deteksi $(u, v) = \left(\frac{x_1 + x_2}{2}, y_2\right)$, **bukan** titik tengah kotak (*center*), untuk menghindari *parallax error*.
2. **Invariant Pemisahan Data (*Zero Leakage*):**
   * Pembagian dataset video wajib bersifat **kronologis per blok waktu** dengan jeda pemisah (*buffer gap* minimal $30\text{ frame}$), dilarang keras menggunakan pembagian acak (*random split*).
   * *Calibration Set* **harus dibekukan** hanya untuk menghitung kuantil $\hat{q}_x, \hat{q}_y$. Pelatihan matriks *homography* $H$ dan fungsi skala galat lokal $\hat{\sigma}(X, Y)$ hanya boleh menggunakan *Dev Set*.
3. **Invariant Kuantil Sampel Terbatas:** Perhitungan kuantil *Conformal Prediction* wajib menggunakan koreksi sampel terbatas:
   $$
   \hat{q} = \text{Quantile}\left(\min\left(1.0,\; \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}\right);\; \{s_1, \dots, s_n\}\right)
   $$
   dengan metode pembulatan ke atas (`method="higher"`).
4. **Invariant Stabilitas Numerik:** Estimator skala ketidakpastian lokal $\hat{\sigma}(X, Y)$ wajib memiliki batas bawah positif ($\epsilon \ge 0.05\text{ m}$) agar tidak pernah terjadi pembagian dengan nol atau nilai negatif.
5. **Invariant Kinematika & Waktu:** Perhitungan kecepatan wajib menggunakan selisih *timestamp* aktual antar *frame* ($\Delta t = t_k - t_0$) pada jendela geser ($k = 5\text{--}10\text{ frame}$), bukan asumsi konstan `1/30`. Nilai $t_{\text{CPA}} \le 0$ menandakan objek saling menjauh dan tidak boleh memicu alarm.
6. **Invariant Kalibrasi Ulang:** Setiap perubahan pada matriks `homography_H.npy` mewajibkan eksekusi ulang `04_calibrate_cp.py` karena profil galat residu ikut berubah.
7. **Invariant Tanpa *Image Warping* Saat Runtime:** Dilarang menjalankan `cv2.warpPerspective` pada seluruh *frame* video sebelum inferensi YOLO. Hanya titik koordinat objek yang ditransformasikan dengan matriks $H$.

---

## 2. Tech Stack Spesifik & Batasan Infrastruktur

### 2.1 Target Perangkat & Batasan Biaya

* **Perangkat Pengembangan:** MacBook Air M1, 16 GB Unified Memory, sisa penyimpanan SSD 50 GB.
* **Anggaran Infrastruktur:** Rp 0 (100% lokal & *open-source*, tanpa sewa GPU *cloud*).
* **Batas Keras Penyimpanan (*Storage Budget*):** Total proyek + dataset + artefak **maksimal 12–15 GB**. Minimal **30–35 GB SSD wajib dibiarkan kosong** sebagai bantalan *macOS Unified Memory Swap* agar tidak terjadi *kernel panic* atau *memory pressure*.

### 2.2 Tech Stack

| Lapisan | Teknologi / Library | Catatan Konfigurasi Khusus M1 |
| :--- | :--- | :--- |
| **Bahasa & Manajemen Paket** | Python 3.10+ (`uv` atau `venv`) | Dependensi ringan dikelola via `pyproject.toml`. |
| **Deteksi & Tracking 2D** | `ultralytics` (`yolo11n.pt` / `yolo11s.pt`) + ByteTrack | Wajib `device="mps"`, `stream=True`, presisi `float32`, dan `torch.mps.empty_cache()` tiap *sequence*. |
| **Geometri & Visi Komputer** | `opencv-python-headless`, `numpy`, `scipy` | `cv2.findHomography(..., cv2.RANSAC)`, `cv2.perspectiveTransform`, Hungarian matching via `scipy.optimize.linear_sum_assignment`. |
| **Ketidakpastian (CP/ACI)** | `numpy` murni (implementasi sendiri) | Transparan untuk audit akademis & *overhead* inferensi $< 1\text{ ms}$. |
| **Data & Caching** | `pandas`, `pyarrow` (format `.parquet`) | **Decoupled Caching:** Inferensi YOLO dijalankan 1x per skenario cuaca lalu disimpan ke `.parquet` agar eksperimen CP/ablation berjalan dalam hitungan detik di CPU. |
| **Degradasi Cuaca Sintetis** | `albumentations` | Dijalankan *on-the-fly* di RAM (0 GB tambahan di SSD) untuk simulasi hujan, kabut, dan malam hari. |
| **Visualisasi & Evaluasi** | `matplotlib`, `opencv` (untuk klip demo pendek) | Render video MP4 dibatasi hanya 15–30 detik sampel terbaik untuk menghemat SSD. |

---

## 3. Daftar Fitur Utama, Alur Happy Path & Edge Cases

### 3.1 Alur Pipeline Lengkap (2 Fase)

```text
FASE A: OFFLINE INITIALIZATION & CALIBRATION (1x di awal)
  [1] 1 Frame CCTV + 6–8 titik ukur aspal ──▶ RANSAC Homography (err < 0.15 m) ──▶ homography_H.npy
  [2] Dev Set (30%) ──▶ Latih estimator skala galat lokal sigma_hat(X, Y)
  [3] Cal Set (35%) ──▶ Hitung normalized nonconformity scores & kuantil q_hat ──▶ cp_params.json

FASE B: RUNTIME INFERENCE & EARLY WARNING (Setiap Frame)
  [4] Frame CCTV ──▶ YOLO 2D (kelas COCO) + ByteTrack ──▶ Titik Bottom-Center (u, v)
  [5] Kalikan homography_H.npy ──▶ Koordinat BEV Mentah (X_raw, Y_raw)
  [6] Kalman Filter 2D (ruang meter) + Sliding Window ──▶ (X_t, Y_t, v_x, v_y)
  [7] Hitung Elips Ketidakpastian (r_X, r_Y) + Pairwise CPA ──▶ [TTC_min, TTC_max] ──▶ Risk-Aware Trigger
```

### 3.2 Fitur Utama, *Happy Path*, dan *Edge Cases*

| Fitur Utama | Alur *Happy Path* | *Edge Cases* & Strategi Penanganan |
| :--- | :--- | :--- |
| **F1: Kalibrasi Geometri BEV** | Pengguna memilih 6–8 titik acuan marka jalan tidak segaris; RANSAC menghasilkan matriks $H$ dengan *reprojection error* $< 0.15\text{ m}$. | **Lensa melengkung / jalan menanjak:** Jika *reprojection error* $> 0.25\text{ m}$, sistem menolak menyimpan $H$ dan memberi peringatan perlunya koreksi *undistort* atau pembatasan ROI jalan datar. |
| **F2: Deteksi & Proyeksi BEV** | YOLO mendeteksi kelas lalu lintas COCO (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`), ByteTrack menjaga ID, titik *bottom-center* diproyeksikan ke $(X, Y)$ meter. | **Objek terpotong tepi bawah layar / oklusi berat:** Jika $y_2 \ge H_{\text{img}} - 5\text{ px}$ atau kotak tumpang-tindih ekstrem (misal pengendara motor berboncengan), tandai `is_truncated = True` dan perbesar bobot ketidakpastian. |
| **F3: Kinematika & Pelacakan BEV** | Kalman Filter 2D meredam *jitter* perspektif; *sliding window* $k=5$ menghitung vektor kecepatan halus dalam $\text{m/s}$. | **ID Switch / Velocity Spike:** Jika kecepatan terhitung $> 42\text{ m/s}$ ($150\text{ km/jam}$) atau percepatan ekstrem dalam 1 *frame*, tolak pembaruan vektor kecepatan dan pertahankan prediksi Kalman sebelumnya. |
| **F4: Kalibrasi & Inferensi Ketidakpastian (CP + ACI)** | Sistem menghitung radius elips $r_X = \hat{q}_x \hat{\sigma}_X$ dan $r_Y = \hat{q}_y \hat{\sigma}_Y$; saat *distribution shift* cuaca terjadi, ACI memperbarui $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$. | **Objek di luar rentang jarak kalibrasi ($Y > 45\text{ m}$):** Pembagian oleh $w$ mendekati nol membuat proyeksi tidak stabil. Terapkan *distance gating* ($Y_{\max} = 45\text{ m}$) agar objek di dekat cakrawala ditandai *Out-of-Range / High Uncertainty*. |
| **F5: Mesin Peringatan Dini (Pairwise CPA)** | *Spatial gating* menyaring pasangan objek berjarak $< 30\text{ m}$ yang bergerak; CPA menghitung $t_{\text{CPA}}$, $d_{\text{min}}$, dan $\text{TTC}_{\text{min}}$ berdasarkan batas terluar irisan elips. | **Dua kendaraan melaju sejajar beriringan ($\|\Delta \vec{v}\| \approx 0$):** Lewati pembagian jika $\|\Delta \vec{v}\| < 0.1\text{ m/s}$ untuk mencegah *division by zero*. Jika objek saling menjauh ($t_{\text{CPA}} \le 0$), status otomatis **Aman**. |

---

## 4. Rancangan Struktur Data, Tabel & Integrasi Eksternal

### 4.1 Skema Tabel Parquet (*Decoupled Cache*)

#### A. `data/processed/gt_bev.parquet` (Hasil Parsing Dataset 3D)

| Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `sequence_id` | `string` | Nama sekuens persimpangan (misal `r01_s01`). |
| `frame_id` | `int32` | Indeks *frame* berurutan. |
| `timestamp_s` | `float64` | Waktu perekaman dalam detik. |
| `gt_track_id` | `string` | ID unik objek dari anotasi 3D. |
| `class_name` | `string` | Kelas objek ternormalisasi ke skema COCO. |
| `gt_x_m`, `gt_y_m` | `float32` | Koordinat pusat bawah *ground truth* di bidang jalan (meter). |
| `gt_vx_ms`, `gt_vy_ms` | `float32` | Kecepatan aktual objek (meter/detik). |
| `split` | `string` | Label blok kronologis: `"dev"`, `"cal"`, atau `"test"`. |

#### B. `data/processed/det_cache_{model}_{weather}.parquet` (Cache Inferensi YOLO)

| Kolom | Tipe Data | Deskripsi |
| :--- | :--- | :--- |
| `frame_id` | `int32` | Indeks *frame* yang bersesuaian dengan `gt_bev.parquet`. |
| `track_id` | `int32` | ID pelacakan dari ByteTrack. |
| `cls_id` | `int16` | ID kelas COCO Ultralytics. |
| `conf` | `float32` | Skor *confidence* mentah YOLO. |
| `x1`, `y1`, `x2`, `y2` | `float32` | Koordinat *bounding box* piksel (`xyxy`). |
| `is_truncated` | `bool` | Penanda apakah kotak menyentuh tepi bawah *frame*. |

### 4.2 Skema Artefak Kalibrasi

* **`artifacts/homography_H.npy`**: Array NumPy `float64` berukuran `(3, 3)` berisi matriks transformasi projektif piksel ke meter.
* **`artifacts/cp_params.json`**:
  ```json
  {
    "alpha": 0.10,
    "n_cal": 650,
    "q_hat_x": 1.62,
    "q_hat_y": 1.74,
    "sigma_x_poly_coeffs": [0.0006, 0.002, 0.05],
    "sigma_y_poly_coeffs": [0.0018, 0.004, 0.06],
    "sigma_floor_m": 0.05,
    "aci_gamma": 0.01
  }
  ```

### 4.3 Daftar Integrasi Eksternal

1. **TUMTraf Intersection Dataset (Sumber Data Utama):** Hanya mengunduh folder `images/` (RGB), `labels/` (JSON 3D), dan `calibration/` (~4–6 GB). **Folder LiDAR `.pcd` tidak diunduh.**
2. **Ultralytics Hub / Pretrained Weights:** Unduhan satu kali bobot `yolo11n.pt` dan `yolo11s.pt` (~5–20 MB).
3. **Dataset Lokal Opsional (< 500 MB):** Video rekaman kamera statis 1080p durasi 2–3 menit dari JPO/gedung tinggi untuk studi kasus validasi lalu lintas Indonesia.

---

## 5. Aturan Tampilan Utama (UI/UX Visualizer)

Antarmuka visualisasi (`06_demo_visualizer.py`) dirancang sebagai **Dashboard Dual-Pane (Kiri-Kanan)** beresolusi 1280x720 dengan header bertajuk **AURA-BEV** agar mudah diaudit secara visual dan siap ditampilkan pada demonstrasi/sidang:

### 5.1 Tata Letak Layar

* **Panel Kiri (60% lebar) — Tampilan Kamera Perspektif CCTV:**
  * Menampilkan *frame* video asli, kotak deteksi YOLO tipis, nomor `track_id`, dan **titik terang pada *bottom-center*** (penanda titik kontak aspal).
  * Menampilkan garis tipis poligon ROI area kalibrasi jalan datar.
* **Panel Kanan (40% lebar) — Kanvas Grid Metrik BEV (Tampak Atas):**
  * Grid metrik dengan garis marka setiap $5\text{ meter}$ (rentang $X \in [-15, +15]\text{ m}$, $Y \in [0, 45]\text{ m}$) dengan ikon kamera di bagian bawah ($Y = 0$).
  * Setiap objek digambar sebagai persegi panjang/titik berorientasi arah panah vektor kecepatan $\vec{v}$ dan dikelilingi **elips ketidakpastian semi-transparan** $(r_X, r_Y)$ yang memanjang di sepanjang sumbu kedalaman $Y$.
  * Garis putus-putus menghubungkan pasangan objek yang sedang dievaluasi menuju titik *Closest Point of Approach* (CPA).
* **HUD Metrik (Header/Footer Ringkas):** Menampilkan nama sistem `AURA-BEV`, *frame rate* (FPS), mode aktif (`M0`–`M4`), nilai $\alpha_t$ (jika ACI aktif), serta tabel ringkas pasangan objek paling kritis beserta nilai $[\text{TTC}_{\text{min}}, \text{TTC}_{\text{max}}]$.

### 5.2 Kode Warna Status Risiko (*Risk-Aware Trigger*)

| Status | Kondisi Pemicu | Kode Warna Visual |
| :--- | :--- | :--- |
| **Aman** | $\text{TTC}_{\text{min}} > 3.0\text{ s}$ atau lintasan tidak beririsan | Hijau (`#22C55E`) |
| **Waspada** | $1.5\text{ s} \le \text{TTC}_{\text{min}} \le 3.0\text{ s}$ | Kuning / Amber (`#F59E0B`) |
| **Bahaya Near-Miss** | $\text{TTC}_{\text{min}} < 1.5\text{ s}$ dan elips saling beririsan dengan lebar terkendali | Merah (`#EF4444`) + garis hubung berkedip |
| **Ketidakpastian Tinggi** | Lebar interval melebihi ambang guna (misal $r_Y > 4.0\text{ m}$ akibat hujan/jarak ekstrem) | Ungu / Magenta (`#A855F7`) — menandakan *low-confidence warning* |

---

## 6. Desain Eksperimen, Ablation Study & Struktur Folder

### 6.1 Tabel Ablation Study (Wajib untuk Validasi Akademis)

| Varian | Konfigurasi | Tujuan Pengujian |
| :--- | :--- | :--- |
| **M0 (Baseline)** | YOLO + ByteTrack + Homography + Raw Velocity + Point TTC | Garis dasar deterministik tanpa penghalusan dan tanpa ketidakpastian. |
| **M1 (+ Smoothing)** | `M0` + Kalman Filter 2D BEV + *Sliding Window* ($k=5$) | Mengisolasi penurunan galat kecepatan & *velocity spike*. |
| **M2 (+ Split CP)** | `M1` + Split Conformal Prediction standar (radius seragam) | Membuktikan *marginal coverage* tercapai, namun gagal di zona jauh (*conditional*). |
| **M3 (+ Adaptive CP)** | `M1` + Distance-Adaptive CP (normalisasi $\hat{\sigma}_X, \hat{\sigma}_Y$) | Membuktikan *conditional coverage* stabil $\approx 90\%$ di zona dekat, menengah, jauh. |
| **M4 (+ Online ACI)** | `M3` + pembaruan ambang adaptif $\alpha_{t+1}$ lintas *frame* | Membuktikan ketahanan terhadap *distribution shift* (degradasi hujan/kabut/malam). |

**Metrik Evaluasi Wajib:** MAE/RMSE per zona jarak ($\le 15\text{ m}$, $15\text{--}30\text{ m}$, $> 30\text{ m}$), *Empirical Coverage*, *Mean Interval Width*, **Winkler Score**, *Missed Near-Miss Rate* (FNR), *False Alarm Rate* (FAR), *Lead Time* (detik), serta Latensi (ms/frame) & Peak RAM di Apple M1.

### 6.2 Struktur Folder Proyek Modular

```text
conformal-roadside-bev/
├── MASTER_BLUEPRINT.md
├── README.md
├── .gitignore
├── pyproject.toml
├── configs/
│   ├── camera_tumtraf.yaml
│   └── experiments.yaml
├── data/
│   ├── raw/                       # RGB + JSON TUMTraf (~4-6 GB, tanpa .pcd) [IGNORED BY GIT]
│   └── processed/                 # File .parquet ringan (< 50 MB) [IGNORED BY GIT]
├── artifacts/
│   ├── homography_H.npy
│   └── cp_params.json
├── src/
│   ├── data_io/                   # tumtraf_parser.py, degradation.py
│   ├── geometry/                  # homography.py, matching.py
│   ├── perception/                # detector_tracker.py
│   ├── kinematics/                # bev_kalman.py, ttc_cpa.py
│   ├── uncertainty/               # split_cp.py, online_aci.py
│   └── evaluation/                # metrics.py
├── scripts/
│   ├── 01_parse_dataset.py
│   ├── 02_calibrate_homography.py
│   ├── 03_run_perception_cache.py
│   ├── 04_calibrate_cp.py
│   ├── 05_run_ablation.py
│   └── 06_demo_visualizer.py
├── tests/                         # Unit test data sintetis (audit silent bugs AI)
│   ├── test_homography_synth.py
│   ├── test_ttc_cpa_synth.py
│   └── test_cp_coverage_synth.py
└── outputs/
    ├── tables/                    # CSV/LaTeX hasil eksperimen (boleh di-commit jika < 1 MB)
    └── figures/                   # Grafik PDF/PNG untuk laporan/paper
```

---

## 7. Acuan Riset Utama & Checklist Audit AI-Assisted Programming

### 7.1 Rujukan Akademis Inti

1. **Conformal Prediction:** Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (arXiv:2107.07511).
2. **Distribution Shift pada Video:** Gibbs & Candès, *Adaptive Conformal Inference Under Distribution Shift* (NeurIPS 2021).
3. **Roadside Uncertainty & Dataset:** Zimmer dkk., *TUMTraf Intersection Dataset* (IEEE ITSC); Xu dkk., *GSV2X: Geometry-Aware Uncertainty Modeling for Robust Roadside Perception*.
4. **Conformal Safety / Trajectory:** Lindemann dkk., *Safe Planning in Dynamic Environments using Conformal Prediction* (IEEE RA-L).

### 7.2 Checklist Audit Kode Buatan AI (Wajib Dicek Sebelum Commit)

* [ ] Urutan koordinat tidak tertukar antara `(u, v)` OpenCV dan `[v, u]` NumPy.
* [ ] Titik proyeksi memakai `bottom-center`, bukan `center`.
* [ ] Tidak ada *data leakage* antara `dev`, `cal`, dan `test` split.
* [ ] Kuantil CP memakai koreksi `(n + 1)` dan `method="higher"`.
* [ ] Pembagian pada $\hat{\sigma}$ dan $\|\Delta \vec{v}\|$ terlindungi dari pembagian dengan nol.
* [ ] `device="mps"` menggunakan `float32` dan `stream=True` agar RAM 16 GB tetap aman.

---

## 8. GitHub Workflow & Aturan Standar Riset (*Reproducibility*)

Repositori resmi **AURA-BEV** (`https://github.com/Josh682/conformal-roadside-bev`) dikelola mengikuti standar rekayasa perangkat lunak riset agar setiap angka di tabel eksperimen dapat direproduksi secara eksak (*bit-for-bit reproducible*).

### 8.1 Strategi Branching (Terisolasi & Aman)

* **`main` (Protected / Stable):** Hanya berisi kode yang sudah lolos seluruh `pytest` pada folder `tests/` dan terverifikasi bebas *silent bug*. Dilarang melakukan *push* langsung eksperimen mentah ke `main`.
* **`feat/<nama-modul>`:** Untuk membangun fitur inti *pipeline* secara modular (contoh: `feat/homography-calibration`, `feat/bev-kalman-ttc`, `feat/adaptive-cp`).
* **`exp/<id-eksperimen>`:** Khusus untuk menjalankan variasi eksperimen, *tuning* hiperparameter, atau skenario cuaca (contoh: `exp/m3-adaptive-cp-rain`, `exp/yolo11n-vs-yolo11s`).
* **`fix/<deskripsi-bug>`:** Untuk perbaikan bug spesifik (contoh: `fix/numpy-uv-coordinate-swap`).

### 8.2 Konvensi Pesan Commit (*Conventional Commits* untuk Riset)

Gunakan format `<type>(<scope>): <deskripsi singkat>` agar riwayat eksperimen mudah ditelusuri:

* `feat(geometry): implement RANSAC homography and reprojection audit`
* `exp(ablation): add M4 online ACI evaluation under synthetic rain`
* `fix(cp): enforce (n+1) finite-sample quantile correction with method=higher`
* `test(kinematics): add synthetic CPA unit test for diverging objects`
* `docs(blueprint): update AURA-BEV naming and github workflow rules`

### 8.3 Aturan `.gitignore` Ketat (Anti-Bloat Repositori)

GitHub menolak file $> 100\text{ MB}$ dan akan melambat jika menyimpan file biner besar. Wajib masukkan pola berikut ke `.gitignore` sejak *commit* pertama:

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

*Yang **boleh** di-commit ke Git:* seluruh kode sumber (`src/`, `scripts/`, `tests/`), file konfigurasi (`configs/*.yaml`), artefak kalibrasi kecil (`artifacts/homography_H.npy`, `artifacts/cp_params.json`), serta tabel hasil akhir (`outputs/tables/*.csv`) dan grafik ringkas (`outputs/figures/*.png`).

### 8.4 Protokol *Reproducibility* & Release Tagging

1. **Kunci *Random Seed* di Config:** Seluruh eksperimen wajib membaca `seed` tetap (misal `seed: 42`) dari `configs/experiments.yaml` untuk NumPy, PyTorch, dan `albumentations`.
2. **Catat Commit Hash pada Setiap Tabel Hasil:** Skrip `05_run_ablation.py` disarankan otomatis mencatat `git rev-parse --short HEAD` ke dalam metadata hasil eksperimen agar kamu selalu tahu versi kode persis mana yang menghasilkan angka di laporan/paper.
3. **Git Tagging untuk Milestone Akademis:** Gunakan *annotated tag* untuk mengunci versi kode pada setiap tonggak penting:
   * `v0.1.0-synth-verified` — Seluruh modul lulus unit test sintetis (`tests/`).
   * `v0.2.0-baseline-m0-m1` — Baseline deterministik jalan di dataset TUMTraf.
   * `v1.0.0-proposal-ready` — Seluruh ablasi `M0`–`M4` + uji cuaca selesai untuk presentasi/proposal.