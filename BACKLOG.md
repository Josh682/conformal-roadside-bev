# BACKLOG.md — AURA-BEV Staged Execution Roadmap

Dokumen pelacak eksekusi dinamis (**Tier 3**). Setiap sesi kerja agen wajib memilih satu *milestone* berurutan, membaca **hanya** dokumen Tier 2 pada baris `Referensi:`, menjalankan *automated tests*, dan memperbarui status sebelum menutup sesi.

**Legenda Status:**
* `[ ]` Belum dikerjakan
* `[~]` Sedang dikerjakan
* `[x]` Selesai & telah lulus seluruh *automated test* (`pytest`, `ruff`, `mypy`)

---

## Stage 1: Foundation, Contracts, & Data Schema
*Tujuan: Menyiapkan kerangka repositori, aturan `.gitignore` anti-bloat, konfigurasi YAML terkunci (`seed: 42`), serta kontrak tipe data Python murni sebagai kebenaran berbasis kode (Code-as-Docs).*

* `[x]` **M1.1 — Inisialisasi Proyek, `.gitignore` Ketat, & Toolchain Verifikasi**
  * Buat `pyproject.toml` (Python 3.10+, `numpy`, `scipy`, `pandas`, `pyarrow`, `opencv-python-headless`, `ultralytics`, `albumentations`, `matplotlib`, `pyyaml`, serta dev tools `pytest`, `ruff`, `mypy`), `.gitignore` anti-bloat ($< 100\text{ MB}$), dan kerangka folder `src/`, `scripts/`, `tests/`, `configs/`, `artifacts/`, `outputs/`.
  * Referensi: `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/specs/01-data-schema-and-caching.md`

* `[x]` **M1.2 — Kontrak Dataclass, Exception Taxonomy, & Utilitas Guard Infrastruktur**
  * Implementasikan `Detection2D`, `BEVObjectState`, `ConflictPairResult`, taksonomi *exception* (`src/exceptions.py`), utilitas *atomic file replacement* (`*.tmp` $\rightarrow$ `os.replace`), pemeriksaan ruang kosong SSD $\ge 30\text{ GB}$, dan pengunci `seed: 42`. *(Setelah lulus tes, jadikan modul kontrak ini sebagai Single Source of Truth tipe data).*
  * Referensi: `docs/ARCHITECTURE.md`, `docs/specs/04-contracts-config-and-evaluation.md`

* `[x]` **M1.3 — Konfigurasi Kamera & Eksperimen YAML + Validator Skema Parquet**
  * Buat `configs/camera_tumtraf.yaml` *(konfigurasi awal Stage 1 sebelum migrasi ke `configs/camera_truckv2x.yaml` pada M3.1)*, `configs/experiments.yaml`, serta validator skema PyArrow untuk `gt_bev.parquet` dan `det_cache_{model}_{weather}.parquet` (termasuk validasi *composite key* `(sequence_id, frame_id)` dan larangan kebocoran label `"buffer"`).
  * Referensi: `docs/specs/01-data-schema-and-caching.md`, `docs/specs/04-contracts-config-and-evaluation.md`

---

## Stage 2: Core Mathematical Domain Engine & Synthetic Verification
*Tujuan: Mengimplementasikan seluruh rumus geometri BEV, kinematika Kalman/CPA, ketidakpastian CP/ACI, dan metrik evaluasi secara terisolasi dari GPU/UI, serta membuktikan ketiadaan silent bug lewat data sintetis.*

* `[x]` **M2.1 — Mesin Geometri Homography, Proyeksi Bottom-Center, & Hungarian Matching**
  * Implementasikan `src/geometry/homography.py` (cek non-kolinearitas, RANSAC, keputusan 3-tier $e_{\text{reproj}}$, proyeksi titik *bottom-center* tanpa `warpPerspective`, *horizon guard* $w > 10^{-6}$ & $Y_{\max} = 45\text{ m}$) dan `src/geometry/matching.py` (Hungarian matching dengan *class-group check* & *gate* $3.0\text{ m}$), lengkap dengan `tests/test_homography_synth.py`.
  * Referensi: `docs/specs/02-geometry-and-kinematics.md`, `docs/specs/04-contracts-config-and-evaluation.md`

* `[x]` **M2.2 — Mesin Kinematika BEV Kalman 2D, Sliding Window, & Pairwise Minkowski CPA**
  * Implementasikan `src/kinematics/bev_kalman.py` ($\Delta t$ aktual, *sliding window* $k=5$, penolakan *velocity spike* $> 42\text{ m/s}$ & *coasting timeout* 5 frame) dan `src/kinematics/ttc_cpa.py` (*spatial gate* $< 30\text{ m}$, guard sejajar $\|\Delta\vec{v}\| < 0.1\text{ m/s}$, objek menjauh $t_{\text{CPA}} \le 0$, akar analitik elips Minkowski $[\text{TTC}_{\min}, \text{TTC}_{\max}]$, & urutan prioritas 4-status risiko), lengkap dengan `tests/test_ttc_cpa_synth.py`.
  * Referensi: `docs/specs/02-geometry-and-kinematics.md`, `docs/DESIGN_SYSTEM.md`, `docs/specs/04-contracts-config-and-evaluation.md`

* `[x]` **M2.3 — Mesin Ketidakpastian Split CP, Distance-Adaptive CP, & Online ACI**
  * Implementasikan `src/uncertainty/split_cp.py` (regresi polinomial derajat-2 $\hat{\sigma}$ + floor $0.05\text{ m}$ + penalti `is_truncated`, kuantil sampel terbatas $(n+1)$ `method="higher"`, kalibrasi marginal & elips 2D gabungan $\hat{q}_{\text{ellipse}}$, dan verifikasi `homography_sha256`) serta `src/uncertainty/online_aci.py` (lookup $O(1)$ dari `cal_scores.npz`, *bounded* $\alpha_{t+1}$, mode `supervised_gt` & `kalman_innovation`), lengkap dengan `tests/test_cp_coverage_synth.py`.
  * Referensi: `docs/specs/03-uncertainty-cp-and-aci.md`, `docs/specs/04-contracts-config-and-evaluation.md`

* `[x]` **M2.4 — Modul Metrik Evaluasi & Rilis Tag `v0.1.0-synth-verified`**
  * Implementasikan `src/evaluation/metrics.py` (MAE/RMSE per zona Near/Mid/Far, Empirical Coverage, MIW, Winkler Score, FNR, FAR, Lead Time, serta profiler latensi & Peak RAM), jalankan seluruh suite `pytest`, dan kunci *annotated Git tag* `v0.1.0-synth-verified`.
  * Referensi: `docs/ARCHITECTURE.md`, `docs/specs/04-contracts-config-and-evaluation.md`

---

## Stage 3: Dataset I/O, MPS Perception Cache, & Deterministic Baseline
*Tujuan: Menghubungkan mesin domain terverifikasi dengan dataset TruckV2X (`XieTenghu1/TruckV2X`, kamera statis RSU `roadside/*_camera0.jpg` 800x600 @ 10 Hz) dan akselerator Apple M1 MPS melalui Decoupled Parquet Caching.*

* `[x]` **M3.1 — Migrasi Kontrak TruckV2X, Ekstraksi Selektif `roadside/`, Parser YAML 3D, & Kalibrasi Homography CLI**
  * Migrasi konfigurasi & konstanta Stage 1 ke TruckV2X: ganti `configs/camera_tumtraf.yaml` $\rightarrow$ `configs/camera_truckv2x.yaml` (`800x600`, FOV $120^\circ$, $f_x=f_y=230.94$, $c_x=400$, $c_y=300$, ROI di atas tiang RSU, GCP jalan datar), perbarui default `load_camera_config()` di `src/config.py`, ganti `TUMTRAF_TO_COCO_CLASS` $\rightarrow$ `TRUCKV2X_TO_COCO_CLASS` di `src/contracts.py` (`pedestrian`, `bicycle`, `car`, `van`, `motorcycle`, `bus`/`Bus`, `truck`, `ego_tractor`, `ego_trailer`), dan perbarui test terkait.
  * Implementasikan utilitas ekstraksi selektif `roadside/*_camera0.jpg` + `roadside/*.yaml` (tanpa `.pcd`, `cav/`, `tractor/`, `trailer/`), `src/data_io/truckv2x_parser.py` (konversi world CARLA $\rightarrow$ BEV horizontal RSU, koreksi offset `center` untuk `ego_trailer`, filter objek depan/FOV kamera, `timestamp_s = frame_id * 0.1`, dukungan split kronologis 30/35/35 + 30-frame buffer serta mode lintas-skenario `train/val/test`), `scripts/01_parse_dataset.py`, dan `scripts/02_calibrate_homography.py` (mendukung input YAML maupun klik titik via `matplotlib`).
  * Referensi: `docs/specs/01-data-schema-and-caching.md`, `docs/specs/02-geometry-and-kinematics.md`, `docs/specs/04-contracts-config-and-evaluation.md`, `docs/DESIGN_SYSTEM.md`

* `[ ]` **M3.2 — Degradasi Cuaca In-Memory & Perception Cache Runner di Apple M1 MPS**
  * Implementasikan `src/data_io/degradation.py` (`clean`, `rain`, `fog`, `night` di RAM via `albumentations`) serta `src/perception/detector_tracker.py` dan `scripts/03_run_perception_cache.py` (`yolo11n.pt`/`yolo11s.pt` + ByteTrack pada `roadside/*_camera0.jpg` `800x600`, `device="mps"`, `float32`, `stream=True`, reset tracker & `torch.mps.empty_cache()` per `sequence_id`).
  * Referensi: `docs/ARCHITECTURE.md`, `docs/specs/01-data-schema-and-caching.md`

* `[ ]` **M3.3 — Validasi End-to-End Baseline Deterministik (`M0` & `M1`) & Tag `v0.2.0-baseline-m0-m1`**
  * Verifikasi pipeline deterministik `M0` dan `M1` pada cache TruckV2X `clean` (misal subset skenario datar `Town10_*`), audit penurunan galat kecepatan akibat Kalman + *sliding window* pada laju `10 Hz`, dan kunci *annotated Git tag* `v0.2.0-baseline-m0-m1`.
  * Referensi: `docs/ARCHITECTURE.md`, `docs/specs/02-geometry-and-kinematics.md`, `docs/specs/04-contracts-config-and-evaluation.md`

---

## Stage 4: Conformal Calibration, Online ACI Shift, & Full Ablation Study
*Tujuan: Menjalankan kalibrasi ketidakpastian bebas-leakage dan menghasilkan seluruh tabel serta grafik validasi akademis `M0`–`M4` lintas skenario cuaca.*

* `[ ]` **M4.1 — CLI Kalibrasi CP (`04_calibrate_cp.py`) & Penguncian Integritas Artefak**
  * Bangun `scripts/04_calibrate_cp.py` untuk melatih $\hat{\sigma}$ di `dev` dan kuantil $(\hat{q}_x, \hat{q}_y, \hat{q}_{\text{ellipse}})$ di `cal`, mengekspor `artifacts/cp_params.json` dan `artifacts/cal_scores.npz` lengkap dengan `homography_sha256` & `cal_scores_sha256`.
  * Referensi: `docs/specs/01-data-schema-and-caching.md`, `docs/specs/03-uncertainty-cp-and-aci.md`

* `[ ]` **M4.2 — Orkestrator Ablasi Penuh (`05_run_ablation.py`) & Ekspor Tabel/Grafik Paper**
  * Bangun `scripts/05_run_ablation.py` untuk mengevaluasi `M0`–`M4` pada `split == "test"` di ke-4 kondisi cuaca (`clean`, `rain`, `fog`, `night`) pada dataset TruckV2X, menyematkan `git rev-parse --short HEAD` ke `outputs/tables/*.csv`, dan men-*generate* grafik cakupan per zona serta kurva adaptasi $\alpha_t$ ke `outputs/figures/`.
  * Referensi: `docs/ARCHITECTURE.md`, `docs/specs/03-uncertainty-cp-and-aci.md`, `docs/specs/04-contracts-config-and-evaluation.md`

---

## Stage 5: Dual-Pane Visualizer, Local Case Study, & Production Hardening
*Tujuan: Menyajikan dashboard visualisasi siap-sidang dan merampungkan paket eksperimen yang reproducible.*

* `[ ]` **M5.1 — Offscreen Dual-Pane Visualizer (`06_demo_visualizer.py`)**
  * Implementasikan renderer kanvas BGR `1280x720` (Panel Kiri 60% `768x592` dengan letterbox/scale presisi untuk `800x600` TruckV2X & `1080p` lokal + titik kontak *bottom-center* + poligon ROI; Panel Kanan 40% Grid BEV 5m + elips $(r_X, r_Y)$ + vektor $\vec{v}$ + garis CPA berkedip; Header/Footer HUD) dengan dukungan ekspor klip MP4 terbaik (15–30 detik) dan preview `matplotlib`.
  * Referensi: `docs/DESIGN_SYSTEM.md`, `docs/ARCHITECTURE.md`

* `[ ]` **M5.2 — Dukungan Studi Kasus Video Lokal Indonesia & Final Reproducibility Audit (`v1.0.0-proposal-ready`)**
  * Uji mode video statis lokal opsional ($< 500\text{ MB}$, JPO/gedung tinggi) menggunakan kalibrasi titik marka manual & ACI `feedback_mode="kalman_innovation"`, verifikasi total pemakaian SSD $\le 15\text{ GB}$ (sisa kosong $\ge 30\text{ GB}$), jalankan checklist audit penuh di `AGENTS.md`, dan kunci *annotated Git tag* `v1.0.0-proposal-ready`.
  * Referensi: `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/specs/03-uncertainty-cp-and-aci.md`
