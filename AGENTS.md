# AGENTS.md — AURA-BEV Constitution & Context Routing
**Project:** `AURA-BEV` (*Adaptive Uncertainty-Aware Roadside Analytics in Bird's-Eye View*)  
**Subtitle:** Uncertainty-Aware Metric BEV & Near-Miss Early Warning System  
**Repository:** https://github.com/Josh682/conformal-roadside-bev  
**Primary Dataset:** `XieTenghu1/TruckV2X` (Hugging Face, RSU `roadside/camera0` RGB + YAML @ 10 Hz)

## 1. Identitas & Batasan Produk
**AURA-BEV** mengubah umpan video kamera lalu lintas statis (*Roadside Unit* / CCTV 2D) menjadi sistem peringatan dini potensi tabrakan (*near-miss early warning*) di ruang metrik *Bird's-Eye View* (BEV, meter) dengan elips ketidakpastian heteroskedastik $(r_X, r_Y)$ dan interval $[\text{TTC}_{\min}, \text{TTC}_{\max}]$ terkalibrasi via *Distance-Adaptive Conformal Prediction* (CP) & *Adaptive Conformal Inference* (ACI). Target eksekusi adalah **MacBook Air M1 (16 GB Unified Memory, sisa SSD 50 GB)** dengan anggaran infrastruktur **Rp 0** (100% lokal & *open-source*). **Bukan Tujuan Produk:** Sistem ini *bukan* untuk melatih ulang bobot detektor YOLO/3D, *bukan* pemroses *point-cloud* LiDAR (`.pcd` dilarang disimpan/diekstrak) maupun agen kendaraan bergerak (`cav/`, `tractor/`, `trailer/`), dan *bukan* layanan *cloud streaming* multi-kamera.

## 2. Hukum Invarian Sistem (*System Invariants*)
Aturan mutlak berikut **dilarang keras dilanggar** di bagian kode mana pun:
1. **Ground-Plane Contact Projection:** Proyeksi ke ruang BEV wajib memakai titik *bottom-center* kotak deteksi $(u, v) = ((x_1 + x_2)/2,\; y_2)$, **bukan** titik tengah kotak (*center*), demi mencegah *parallax error*.
2. **Zero Data Leakage & Buffer Gap:** Split dataset video wajib bersifat deterministik bebas kebocoran — baik **kronologis per blok waktu dalam sekuens** (`dev` 30% / `cal` 35% / `test` 35% dengan jeda pemisah *buffer gap* minimal **30 frame** berlabel `"buffer"` yang dibuang saat $N \ge 150$), maupun **split lintas-skenario** selaras struktur TruckV2X (`train/*` $\rightarrow$ `dev`, `val/*` $\rightarrow$ `cal`, `test/*` $\rightarrow$ `test`). Dilarang memakai *random split* per-frame. *Dev Set* hanya untuk melatih $H$ dan fungsi skala $\hat{\sigma}$; *Cal Set* **dibekukan** khusus untuk menghitung kuantil CP.
3. **Finite-Sample Quantile Correction:** Kuantil CP wajib memakai koreksi sampel terbatas $\min(1.0,\; \lceil (n + 1)(1 - \alpha) \rceil / n)$ dengan `method="higher"`.
4. **Numerical Stability & Horizon Guard:** Estimator skala lokal $\hat{\sigma}$ wajib memiliki batas bawah positif ($\epsilon = \sigma_{\text{floor}} \ge 0.05\text{ m}$). Pembagi perspektif homogen $w \le 10^{-6}$, jarak $Y > 45.0\text{ m}$ ($Y_{\max}$), $|X| > 25.0\text{ m}$ ($X_{\max}$), atau kecepatan relatif sejajar $\|\Delta \vec{v}\| < 0.1\text{ m/s}$ wajib dijaga agar bebas *division-by-zero*.
5. **Actual Timestamp Kinematics:** Kecepatan wajib dihitung dari selisih *timestamp* aktual ($\Delta t = t_k - t_0$) pada *sliding window* ($k = 5\text{--}10$ frame), dilarang mengasumsikan `1/30` detik konstan. Pada TruckV2X yang direkam pada **10 Hz** tanpa field timestamp eksplisit di YAML, `timestamp_s = frame_id * 0.1` diturunkan dari indeks frame sehingga selisih $\Delta t$ aktual tetap akurat meski ada frame terlewati maupun pada video lokal 30 fps. Jika $t_{\text{CPA}} \le 0$, objek saling menjauh dan dilarang memicu alarm.
6. **Mandatory CP Recalibration (SHA-256 Lock):** Setiap perubahan pada `artifacts/homography_H.npy` mewajibkan eksekusi ulang `scripts/04_calibrate_cp.py`. Loader runtime wajib memverifikasi kecocokan `homography_sha256` di `artifacts/cp_params.json`.
7. **Zero Full-Frame Warping & Storage Cap:** Dilarang menjalankan `cv2.warpPerspective` pada seluruh *frame* gambar saat runtime (hanya transformasikan titik koordinat objek). Total proyek + data + artefak maksimal **12–15 GB** (minimal **30–35 GB SSD wajib kosong** untuk *macOS Unified Memory Swap*). Karena arsip penuh TruckV2X berukuran ~108 GB (didominasi `.pcd` dan 3 agen kendaraan), **wajib ekstraksi selektif** hanya `roadside/*_camera0.jpg` dan `roadside/*.yaml` (~12–29 MB/skenario; ~1.1 GB untuk seluruh 64 skenario atau ~290 MB untuk subset `Town10_*`) dan segera hapus file `.zip` sementara.

## 3. Tech Stack & Struktur Direktori
* **Runtime & Paket:** Python 3.10+ (`uv` / `venv`, `pyproject.toml`), `seed: 42` terkunci lintas eksperimen.
* **Persepsi & Geometri:** `ultralytics` (`yolo11n.pt`, `yolo11s.pt` + ByteTrack; `device="mps"`, `float32`, `stream=True`), `opencv-python-headless`, `numpy`, `scipy` (RANSAC Homography & Hungarian matching).
* **Data, Cuaca & UI:** `pandas` + `pyarrow` (`.parquet` *decoupled cache*), `albumentations` (degradasi cuaca *on-the-fly* di RAM), `numpy` murni untuk CP/ACI ($< 1\text{ ms}$), `matplotlib` + `opencv` (klip MP4 maks 15–30 detik).

```text
conformal-roadside-bev/
├── AGENTS.md                        # [TIER 1] Konstitusi proyek & peta navigasi agen
├── BACKLOG.md                       # [TIER 3] Pelacak tahapan (Stages) & status milestone
├── MASTER_BLUEPRINT.md              # Arsip rancangan induk awal
├── pyproject.toml & .gitignore      # Konfigurasi paket & anti-bloat filter (<100 MB/file)
├── configs/                         # camera_truckv2x.yaml (migrasi dari camera_tumtraf.yaml di M3.1), experiments.yaml
├── data/                            # raw/truckv2x/ (hanya roadside RGB+YAML tanpa .pcd) & processed/ (*.parquet) [GIT-IGNORED]
├── artifacts/                       # homography_H.npy, cp_params.json, cal_scores.npz
├── src/                             # data_io/, geometry/, perception/, kinematics/, uncertainty/, evaluation/
├── scripts/                         # 01_parse_dataset.py s/d 06_demo_visualizer.py
├── tests/                           # test_homography_synth.py, test_ttc_cpa_synth.py, test_cp_coverage_synth.py, ...
└── outputs/                         # tables/ (CSV/LaTeX <1 MB) & figures/ (PDF/PNG)
```

## 4. Peta Navigasi Konteks (*Context Routing Map*)
**PERINTAH KERAS:** Jangan memuat seluruh isi folder `docs/` sekaligus! Baca `BACKLOG.md` di awal sesi, lalu muat **hanya** dokumen Tier 2 yang relevan:
* Menyentuh arsitektur pipeline, manajemen memori MPS/SSD, abstraksi modul, atau alur Git $\rightarrow$ Baca `docs/ARCHITECTURE.md`.
* Menyentuh `06_demo_visualizer.py`, layout kanvas BEV, HUD, atau warna status risiko $\rightarrow$ Baca `docs/DESIGN_SYSTEM.md`.
* Menyentuh parsing TruckV2X (`roadside/*.yaml`), ekstraksi selektif, skema `.parquet`, split kronologis/skenario, degradasi `albumentations`, atau artefak $\rightarrow$ Baca `docs/specs/01-data-schema-and-caching.md`.
* Menyentuh kalibrasi Homography, proyeksi BEV, Hungarian matching, Kalman Filter, atau CPA/TTC $\rightarrow$ Baca `docs/specs/02-geometry-and-kinematics.md`.
* Menyentuh estimator $\hat{\sigma}$, Split CP, Distance-Adaptive CP, atau Online ACI $\rightarrow$ Baca `docs/specs/03-uncertainty-cp-and-aci.md`.
* Menyentuh `configs/*.yaml`, kontrak dataclass/error, metrik ablasi `M0`–`M4`, atau unit test sintetis $\rightarrow$ Baca `docs/specs/04-contracts-config-and-evaluation.md`.
* **Aturan Code-as-Docs:** Setelah kontrak skema & `dataclass` di `src/` terbentuk dan lulus `pytest` pada Stage 1, jadikan kode sumber di `src/` sebagai *Single Source of Truth* tipe data.

## 5. Perintah Verifikasi Mandiri (*Self-Verification Commands*)
Jalankan perintah berikut sebelum menandai milestone `[x]` di `BACKLOG.md` atau melakukan commit:
* **Cek Ruang SSD (Wajib $\ge 30\text{ GB}$ kosong):** `df -h .`
* **Unit Test Sintetis & Regresi:** `uv run pytest tests/ -v`
* **Linter & Format Check:** `uv run ruff check src/ scripts/ tests/`
* **Static Type Check:** `uv run mypy src/ scripts/`

## 6. Daftar Larangan Keras & Checklist Audit (*Do's & Don'ts*)
* **JANGAN** menukar urutan koordinat piksel `(u, v)` = `(col, row)` di OpenCV dengan indeks matriks `[row, col]` = `[v, u]` di NumPy.
* **JANGAN** melakukan *join* `gt_bev.parquet` dan `det_cache_*.parquet` hanya dengan `frame_id`; wajib gunakan *composite key* `(sequence_id, frame_id)` dan reset tracker/Kalman tiap ganti `sequence_id`.
* **JANGAN** menjalankan YOLO di M1 tanpa `device="mps"`, `stream=True`, `half=False` (`float32`), dan `torch.mps.empty_cache()` di setiap akhir *sequence*.
* **JANGAN** memanggil `cv2.imshow()` jika memakai `opencv-python-headless`; render visualisasi ke buffer array NumPy `(720, 1280, 3)` untuk `cv2.VideoWriter` atau tampilkan lewat backend `matplotlib`.
* **JANGAN** mengunduh/menyimpan `.pcd` atau folder `cav/`, `tractor/`, `trailer/` dari TruckV2X secara permanen ke SSD, atau meng-commit `*.parquet`, `data/raw/`, `*.zip`, `*.pt`, `*.mp4`, atau push eksperimen mentah langsung ke branch `main` (gunakan `feat/*`, `exp/*`, `fix/*` dan *Conventional Commits*).
