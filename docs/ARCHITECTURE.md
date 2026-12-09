# ARCHITECTURE.md — System Topology, Resource Isolation & Governance

Dokumen ini mendefinisikan topologi komponen, isolasi *state*, kontrak abstraksi (*Ports & Adapters*), manajemen sumber daya **Apple Silicon M1 (16 GB Unified Memory)**, serta tata kelola *reproducibility* untuk **AURA-BEV** dengan dataset utama **TruckV2X** (`XieTenghu1/TruckV2X`, kamera statis RSU `roadside/camera0`).

---

## 1. Topologi Sistem & Aliran Data 2-Fase

AURA-BEV memisahkan siklus kalibrasi *offline* dan inferensi *runtime*, serta memisahkan persepsi GPU/MPS dari eksperimen ketidakpastian CPU melalui **Decoupled Parquet Caching**.

```mermaid
flowchart TD
    subgraph PhaseA["FASE A: Offline Initialization & Calibration (1x)"]
        A1["Frame Referensi RSU camera0 (800x600) + 6-8 Titik Marka Aspal"] -->|"RANSAC Homography (err < 0.15 m)"| H["artifacts/homography_H.npy"]
        D_RAW["TruckV2X roadside/ (*_camera0.jpg + *.yaml; Tanpa .pcd & cav/tractor/trailer)"] -->|"01_parse_dataset.py (Chronological/Scenario + 30-frame Buffer)"| GT["gt_bev.parquet (dev 30% | cal 35% | test 35%)"]
        D_RAW -->|"03_run_perception_cache.py (MPS float32 + Albumentations RAM)"| DET["det_cache_{model}_{weather}.parquet"]
        H & GT & DET -->|"Dev Set: Fit Local Scale"| SIGMA["Estimator Skala Lokal sigma_hat(X, Y)"]
        SIGMA & GT & DET -->|"04_calibrate_cp.py (Frozen Cal Set + SHA256 H)"| CP["artifacts/cp_params.json"]
    end

    subgraph PhaseB["FASE B: Runtime Inference & Early Warning (Per Frame)"]
        F["Frame RSU / CCTV / Parquet Cache Stream"] -->|"YOLO11 + ByteTrack"| UV["Bottom-Center Contact (u, v)"]
        UV -->|"Coordinate Transform via H (No Image Warping)"| RAW_BEV["Raw BEV (X_raw, Y_raw) + Horizon Guard"]
        RAW_BEV -->|"2D BEV Kalman + Sliding Window (dt aktual)"| KIN["Filtered State (X_t, Y_t, v_x, v_y)"]
        KIN & CP -->|"Split CP / Adaptive CP / Online ACI"| ELL["Uncertainty Ellipse (r_X, r_Y)"]
        KIN & ELL -->|"Spatial Gate (<30m) + Pairwise Minkowski CPA"| TTC["[TTC_min, TTC_max] & Risk-Aware Trigger"]
    end
```

---

## 2. Dekomposisi State & Manajemen Sumber Daya Apple M1

### 2.1 Isolasi State Sekuensial (*Zero Cross-Sequence Bleed*)
Pipeline bersifat **stateful** pada level sekuens video, tetapi wajib **stateless** antar-sekuens dan antar-split:
1. **Boundary Reset:** Setiap terjadi pergantian `sequence_id` atau pergantian blok `split` (`dev` $\rightarrow$ `cal` $\rightarrow$ `test`), sistem wajib me-reset:
   * Instance pelacak 2D `ByteTrack` (agar `track_id` tidak terbawa lintas klip/skenario TruckV2X).
   * Dictionary `BEVKalmanTracker` dan *deque* *sliding window* per objek.
   * Variabel ambang adaptif $\alpha_t$ pada `OnlineACI` kembali ke $\alpha_0 = \alpha$.
2. **Track Lifecycle & Ghost Prevention:** Setiap `track_id` aktif di ruang BEV memiliki pencacah `missed_frames`. Jika objek tidak menerima pembaruan deteksi selama `max_coast_frames = 5` (atau $\Delta t_{\text{coast}} > 0.5\text{ s}$), *track* segera dieliminasi agar *ghost trajectory* tidak memicu alarm CPA palsu atau kebocoran memori.

### 2.2 Pengendalian Memori & Penyimpanan M1 (16 GB RAM / 50 GB Free SSD)
* **MPS Streaming Discipline:** Inferensi Ultralytics (`yolo11n.pt` / `yolo11s.pt`) wajib dieksekusi dengan `device="mps"`, `stream=True` (generator per-frame, bukan akumulasi list tensor di RAM), dan `half=False` (`float32`) untuk mencegah ketidakstabilan presisi koordinat jauh di backend Metal. Pada akhir tiap `sequence_id`, panggil `torch.mps.empty_cache()` dan `gc.collect()`.
* **In-Memory Weather Degradation:** Simulasi hujan, kabut, dan malam (`albumentations`) diterapkan *on-the-fly* pada frame NumPy `800x600` di RAM sesaat sebelum masuk ke YOLO; frame terdegradasi **dilarang ditulis ke disk** (0 GB overhead SSD).
* **Hard Storage Guard & Ekstraksi Selektif TruckV2X:** Arsip penuh repositori Hugging Face `XieTenghu1/TruckV2X` berukuran ~108 GB (`train/` 64.45 GB, `val/` 14.19 GB, `test/` 29.33 GB) karena memuat file *point-cloud* `.pcd` (64-channel LiDAR) serta tiga agen kendaraan (`cav/`, `tractor/`, `trailer/`). AURA-BEV **wajib melakukan ekstraksi selektif** hanya entri `roadside/*_camera0.jpg` dan `roadside/*.yaml` (~12–29 MB per skenario, sehingga 64 skenario penuh hanya ~1.1 GB, atau ~290 MB untuk seluruh 11 skenario `Town10_*`) dan segera menghapus `.zip` sementara (atau mengekstrak langsung via HTTP *range* stream). Total direktori proyek, dataset mentah selektif, cache `.parquet` ($< 50\text{ MB}$), dan klip demo MP4 (15–30 detik) tidak boleh melampaui **12–15 GB**. Skrip pipeline memeriksa `shutil.disk_usage(".")` sebelum menulis data besar dan membatalkan eksekusi jika ruang bebas SSD $< 30\text{ GB}$ guna menjaga bantalan *macOS Unified Memory Swap*.

---

## 3. Kontrak Abstraksi (*Ports & Adapters*) & Keputusan Arsitektur

Untuk mengisolasi logika matematis dari I/O video, GPU, dan antarmuka visual, modul `src/` menerapkan tiga batas abstraksi utama:

| Port / Abstraksi | Lokasi Modul | Implementasi (*Adapters*) | Alasan Desain (ADR) |
| :--- | :--- | :--- | :--- |
| `IPerceptionSource` | `src/perception/detector_tracker.py` | `LiveMPSDetectorTracker` (YOLO11 + ByteTrack), `ParquetCacheReader` (`.parquet`) | Memungkinkan `05_run_ablation.py` menjalankan ratusan kombinasi `M0`–`M4` di CPU dalam hitungan detik tanpa mengulang inferensi YOLO. |
| `IUncertaintyModel` | `src/uncertainty/split_cp.py`, `online_aci.py` | `DeterministicZeroCP` (`M0`/`M1`), `SplitConformalCP` (`M2`), `AdaptiveDistanceCP` (`M3`), `OnlineACIAdapter` (`M4`) | Menyeragamkan keluaran radius `(r_X, r_Y)` dan status validitas sehingga modul CPA/TTC tidak perlu bercabang per varian ablasi. |
| `IVisualSink` | `src/evaluation/metrics.py` & `scripts/06_demo_visualizer.py` | `HeadlessMP4Writer` (`cv2.VideoWriter`), `MatplotlibPreviewSink` | `opencv-python-headless` tidak mendukung `cv2.imshow` di macOS; seluruh visualisasi dirender ke buffer NumPy BGR `(720, 1280, 3)` terlebih dahulu. |

### Pemetaan Modul Kanonik `src/`
* `src/data_io/`: `truckv2x_parser.py` (ekstraksi selektif `roadside/`, parsing YAML CARLA 3D $\rightarrow$ BEV RSU, & split kronologis/skenario), `parquet_schema.py` (skema Arrow & validasi anti-leakage), `degradation.py` (cuaca sintetis RAM).
* `src/geometry/`: `homography.py` (RANSAC $H$ & proyeksi titik kontak), `matching.py` (Hungarian BEV matching).
* `src/perception/`: `detector_tracker.py` (wrapper YOLO11 MPS + ByteTrack & pembaca cache Parquet).
* `src/kinematics/`: `bev_kalman.py` (Kalman 2D + *sliding window*), `ttc_cpa.py` (Minkowski CPA & pemicu risiko).
* `src/uncertainty/`: `split_cp.py` (skala lokal $\hat{\sigma}$ & kuantil CP), `online_aci.py` (adaptasi $\alpha_{t+1}$ lintas frame).
* `src/evaluation/`: `metrics.py` (MAE/RMSE per zona, Coverage, MIW, Winkler Score, FNR/FAR/Lead Time, profiler M1).

### Architecture Decision Records (ADR) Ringkas
* **ADR-01 (Coordinate-Only Homography):** Transformasi perspektif hanya diterapkan pada array titik kontak `(N, 1, 2)` via `cv2.perspectiveTransform`. Menjalankan `cv2.warpPerspective` pada frame penuh (`800x600` TruckV2X maupun `1080p` CCTV lokal) merusak fitur objek untuk YOLO dan membebani bandwidth memori M1.
* **ADR-02 (Pure NumPy CP & CPA Engine):** Seluruh perhitungan kuantil, skala polinomial $\hat{\sigma}$, ACI, dan irisan elips CPA ditulis dengan operasi vektorisasi `numpy` murni tanpa pustaka *black-box* agar 100% transparan untuk audit akademis dengan *overhead* $< 1\text{ ms/frame}$.

---

## 4. Ketahanan (*Resilience*), Integritas Artefak & Tata Kelola Git

### 4.1 Penulisan Atomik & Penguncian Kalibrasi (*Artifact Integrity Lock*)
1. **Atomic File Replacement:** Semua penulisan `homography_H.npy`, `cp_params.json`, `cal_scores.npz`, dan `*.parquet` wajib menulis ke path sementara (`*.tmp`) di direktori yang sama lalu memanggil `os.replace()` agar artefak tidak pernah berada dalam kondisi korup/setengah tertulis.
2. **SHA-256 Coupling (`homography_H.npy` $\leftrightarrow$ `cp_params.json`):** Sesuai Invariant #6, `04_calibrate_cp.py` wajib menyematkan hash SHA-256 dari `homography_H.npy` ke dalam `cp_params.json` (`homography_sha256`). Setiap *loader* pada `05_run_ablation.py` dan `06_demo_visualizer.py` wajib memvalidasi hash ini saat *startup* dan melempar `StaleCalibrationError` bila tidak cocok.

### 4.2 Integrasi Eksternal yang Diizinkan
1. **TruckV2X Dataset (`XieTenghu1/TruckV2X`, Hugging Face, MIT):** Hanya entri `roadside/*_camera0.jpg` (`800x600` RGB, FOV $120^\circ$) dan `roadside/*.yaml` (intrinsik/ekstrinsik RSU serta anotasi 3D objek di CARLA @ `10 Hz`), diekstrak secara selektif ke `data/raw/truckv2x/` (~1.1 GB penuh atau ~290 MB untuk subset `Town10_*`). File `.pcd` dan agen `cav/`, `tractor/`, `trailer/` dilarang diunduh/disimpan permanen.
2. **Ultralytics Pretrained Weights:** Unduhan lokal satu kali `yolo11n.pt` dan `yolo11s.pt` (~5–20 MB, diabaikan oleh Git).
3. **Dataset Lokal Opsional ($< 500\text{ MB}$):** Rekaman CCTV/kamera statis 1080p berdurasi 2–3 menit dari JPO/gedung tinggi untuk studi kasus kualitatif lalu lintas Indonesia (tanpa anotasi LiDAR 3D; menggunakan kalibrasi titik marka manual & mode proksi inovasi ACI).

### 4.3 Strategi Git Branching, Commit, & Reproducibility
* **Branch Isolation:**
  * `main`: Terlindungi & stabil; wajib lulus seluruh `pytest` di `tests/` dan bebas *silent bug*. Dilarang *push* eksperimen mentah langsung ke `main`.
  * `feat/<nama-modul>`: Pengembangan fitur modular (misal `feat/homography-calibration`, `feat/bev-kalman-ttc`, `feat/adaptive-cp`).
  * `exp/<id-eksperimen>`: Khusus untuk menjalankan variasi eksperimen, *tuning* hiperparameter, atau skenario cuaca (misal `exp/m3-adaptive-cp-rain`, `exp/yolo11n-vs-yolo11s`).
  * `fix/<deskripsi-bug>`: Perbaikan bug terisolasi (misal `fix/numpy-uv-coordinate-swap`).
* **Conventional Commits:** Gunakan format `<type>(<scope>): <deskripsi singkat>` untuk pelacakan riwayat riset:
  * `feat(geometry): implement RANSAC homography and reprojection audit`
  * `exp(ablation): add M4 online ACI evaluation under synthetic rain`
  * `fix(cp): enforce (n+1) finite-sample quantile correction with method=higher`
  * `test(kinematics): add synthetic CPA unit test for diverging objects`
  * `docs(architecture): align AURA-BEV documentation with TruckV2X dataset`
* **Protokol Reproducibility & Milestone Tags:**
  1. Kunci `seed: 42` di `configs/experiments.yaml` untuk `numpy`, `torch`, dan `albumentations`.
  2. Skrip `05_run_ablation.py` wajib menyisipkan output `git rev-parse --short HEAD` ke setiap file hasil di `outputs/tables/`.
  3. Tandai tonggak validasi dengan *annotated Git tags*: `v0.1.0-synth-verified` (lulus seluruh unit test sintetis), `v0.2.0-baseline-m0-m1` (baseline deterministik TruckV2X selesai), dan `v1.0.0-proposal-ready` (ablasi `M0`–`M4` + uji cuaca tuntas).
