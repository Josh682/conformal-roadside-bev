# 02 — BEV Geometry, Hungarian Matching & CPA/TTC Kinematics

Dokumen ini menspesifikasikan algoritma untuk **F1 (Kalibrasi Homography)**, **F2 (Proyeksi BEV & Pencocokan GT)**, **F3 (Kalman Filter 2D & Sliding Window)**, dan **F5 (Mesin Peringatan Dini Pairwise CPA)** pada `src/geometry/` dan `src/kinematics/` untuk dataset **TruckV2X** (`roadside/camera0`, `800x600`, FOV $120^\circ$, tinggi RSU $4.0\text{ m}$, *pitch* $-30^\circ$) serta video CCTV lokal opsional.

---

## 1. F1: Kalibrasi Geometri Homography (`src/geometry/homography.py`)

### 1.1 Input, Estimasi RANSAC & Pemeriksaan Kolinearitas
* **Input:** Minimal $M \in [6, 8]$ pasangan titik referensi aspal tak segaris: koordinat piksel $\mathbf{u}_i = (u_i, v_i) \in \mathbb{R}^2$ (urutan OpenCV `(col, row)`, **bukan** `[row, col]`) dan koordinat metrik bidang jalan $\mathbf{P}_i = (X_i, Y_i) \in \mathbb{R}^2$ (meter, dari `Dev Set` / proyeksi kamera pin-hole RSU pada bidang jalan datar $Z_{\text{ground}} = z_{\text{cam}} - 4.0\text{ m}$ atau pengukuran lapangan), serta poligon ROI jalan datar.
* **Karakteristik Geometris RSU TruckV2X (`camera0`):** Pada seluruh skenario jalan datar TruckV2X (`Town1`–`Town10`), RSU `camera0` memiliki intrinsik tetap ($800\times 600$, $f_x=f_y \approx 230.94$, $c_x=400$, $c_y=300$), tinggi pasang $4.0\text{ m}$, $\text{roll} \approx 0^\circ$, dan $\text{pitch} \approx -30^\circ$ sehingga satu kalibrasi `homography_H.npy` dari `configs/camera_truckv2x.yaml` berlaku seragam pada frame RSU lokal seluruh skenario datar tersebut. Untuk peta berbukit curam (misal `Town15` yang memiliki variasi elevasi tanah $\pm 3\text{ m}$), asumsi bidang datar (*planar ground*) melonggar dan akan terdeteksi oleh batas *reprojection error*.
* **Pre-check Non-Collinearity:** Hitung nilai singular dari matriks titik terpusat $\tilde{\mathbf{P}} \in \mathbb{R}^{M \times 2}$. Jika nilai singular terkecil $\sigma_2 < 0.5\text{ m}$, tolak input dengan `HomographyCalibrationError("Reference points are nearly collinear")`.
* **Estimasi:** Jalankan `H, mask = cv2.findHomography(pts_px, pts_bev, method=cv2.RANSAC, ransacReprojThreshold=0.15)` dan normalisasi $H \leftarrow H / H_{2,2}$ (dengan tanda berorientasi $w > 0$ pada area jalan terkalibrasi).

### 1.2 Kriteria Penerimaan 3-Tier Reprojection Error
Hitung rata-rata galat reproyeksi Euclidean pada himpunan *inlier* RANSAC $\mathcal{I} = \{i : \text{mask}_i = 1\}$:
$$
e_{\text{reproj}} = \frac{1}{|\mathcal{I}|} \sum_{i \in \mathcal{I}} \sqrt{(\hat{X}_i - X_i)^2 + (\hat{Y}_i - Y_i)^2}
$$
1. **Optimal (`PASS`):** $|\mathcal{I}| \ge 4$, $\text{cond}(H) \le 10^8$, dan $e_{\text{reproj}} < 0.15\text{ m}$ $\rightarrow$ simpan `artifacts/homography_H.npy`.
2. **Suboptimal (`WARN`):** $0.15\text{ m} \le e_{\text{reproj}} \le 0.25\text{ m}$ $\rightarrow$ tolak secara default; hanya simpan bila flag CLI `--allow-suboptimal` diberikan secara eksplisit, sambil mencetak peringatan perlunya `cv2.undistort` atau penyempitan poligon ROI jalan datar.
3. **Gagal Keras (`REJECT`):** $e_{\text{reproj}} > 0.25\text{ m}$ atau $|\mathcal{I}| < 4$ atau $\text{cond}(H) > 10^8$ (indikasi lensa melengkung ekstrem / jalan menanjak curam seperti `Town15`) $\rightarrow$ lempar `HomographyCalibrationError` dan **dilarang menulis** `homography_H.npy`.

---

## 2. F2: Proyeksi *Ground-Plane Contact* & Hungarian Matching

### 2.1 Transformasi Titik *Bottom-Center* & Horizon Guard
Sesuai **Invariant #1** dan **Invariant #7**, dilarang menjalankan `cv2.warpPerspective` pada gambar penuh. Untuk setiap *bounding box* `(x1, y1, x2, y2)`:
1. Ekstrak titik kontak ban-aspal (*bottom-center*):
   $$
   u = \frac{x_1 + x_2}{2}, \qquad v = y_2
   $$
2. Hitung koordinat homogen via matriks $H \in \mathbb{R}^{3 \times 3}$:
   $$
   \begin{bmatrix} x' \\ y' \\ w \end{bmatrix} = H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
   $$
3. **Horizon & Distance Gating ($Y_{\max} = 45.0\text{ m}$, $|X|_{\max} = 25.0\text{ m}$):**
   * Jika $w \le 10^{-6}$ (titik berada pada atau di atas garis cakrawala kamera; pada `camera0` TruckV2X `800x600` berada di $v \lesssim 167\text{ px}$), jangan lakukan pembagian; tandai `is_out_of_range = True`, set $(X_{\text{raw}}, Y_{\text{raw}}) = (\text{NaN}, \text{NaN})$.
   * Jika $w > 10^{-6}$, hitung $X_{\text{raw}} = x'/w$ dan $Y_{\text{raw}} = y'/w$. Jika $Y_{\text{raw}} < 0.0\text{ m}$, $Y_{\text{raw}} > 45.0\text{ m}$, atau $|X_{\text{raw}}| > 25.0\text{ m}$ (penting pada sudut FOV $120^\circ$ TruckV2X di mana objek tepi kiri/kanan layar dapat melebihi $\pm 25\text{ m}$), tandai `is_out_of_range = True` (*Out-of-Range / High Uncertainty*).
4. **Truncation & Heavy Occlusion Flag:** Tandai `is_truncated = True` apabila $y_2 \ge H_{\text{img}} - 5.0\text{ px}$ (`595.0 px` pada TruckV2X `800x600`) atau kotak deteksi memiliki IoU 2D $> 0.65$ terhadap kotak deteksi lain pada frame yang sama (misal oklusi berat oleh *tractor-trailer* atau pemotor berboncengan).

### 2.2 Hungarian Matching Prediksi vs Ground Truth (`src/geometry/matching.py`)
Untuk evaluasi dan pengumpulan residu kalibrasi pada frame `(sequence_id, frame_id)`:
1. Bentuk matriks biaya jarak Euclidean BEV $C \in \mathbb{R}^{N_{\text{pred}} \times N_{\text{gt}}}$ untuk objek valid (`not is_out_of_range`):
   $$
   C_{ij} = \begin{cases} \sqrt{(\hat{X}_i - X_j^{\text{gt}})^2 + (\hat{Y}_i - Y_j^{\text{gt}})^2}, & \text{jika grup kelas } (i, j) \text{ kompatibel} \\ 10^6, & \text{jika grup kelas tidak kompatibel} \end{cases}
   $$
   *(Grup kelas kompatibel: VRU `{"person", "bicycle", "motorcycle"}` hanya cocok sesama VRU; Kendaraan Roda-4+ `{"car", "bus", "truck"}` hanya cocok sesama Roda-4+).*
2. Selesaikan penugasan optimal dengan `row_ind, col_ind = scipy.optimize.linear_sum_assignment(C)`.
3. **Distance Gating Pencocokan:** Hanya terima pasangan $(i, j)$ yang memenuhi $C_{ij} \le d_{\text{match,max}} = 3.0\text{ m}$. Pasangan dengan $C_{ij} > 3.0\text{ m}$ diklasifikasikan sebagai *Unmatched False Positive* dan *Unmatched False Negative* agar residu CP tidak tercemar salah-sambung objek. *(Catatan untuk `ego_trailer`: karena panjang semi-trailer TruckV2X mencapai ~14 m, selisih antara titik kontak bawah proyeksi kamera dan centroid GT bisa lebih besar di sudut serong — nilai residu tersebut tetap terefleksi secara jujur dalam kalibrasi ketidakpastian atau terfilter bila $> 3.0\text{ m}$).*

---

## 3. F3: Kinematika BEV — Kalman Filter 2D & Sliding Window (`src/kinematics/bev_kalman.py`)

### 3.1 Model State *Constant Velocity* dengan $\Delta t$ Aktual
Untuk mode `M1`–`M4`, setiap `track_id` memelihara vektor state $\mathbf{z}_t = [X_t, Y_t, \dot{X}_t, \dot{Y}_t]^T$ dan kovariansi $P_t \in \mathbb{R}^{4 \times 4}$:
* Hitung $\Delta t = t_t - t_{t-1}$ dari `timestamp_s` aktual (**dilarang** memakai konstanta `1/30`; pada TruckV2X `10 Hz`, $\Delta t = 0.1\text{ s}$ pada frame berurutan dan otomatis membesar bila ada frame terlewati). Jika $\Delta t \le 0$, lempar `NonMonotonicTimestampError`.
* Matriks transisi $F(\Delta t)$ dan observasi $H_{\text{obs}}$:
  $$
  F(\Delta t) = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \qquad H_{\text{obs}} = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}
  $$
* Derau pengukuran $R_t = \text{diag}(\sigma_{r,x}^2,\; (\sigma_{r,y} \cdot (1 + 0.04 Y_{\text{raw}}))^2)$ meningkat terhadap kedalaman untuk meredam *jitter* perspektif di kejauhan.

### 3.2 Sliding Window Velocity ($k = 5$) & Penolakan *ID Switch / Velocity Spike*
1. **Outlier / Spike Gating:** Sebelum memanggil `kalman.update()`, hitung kecepatan sesaat kandidat $\vec{v}_{\text{cand}} = (\mathbf{p}_{\text{raw}, t} - \hat{\mathbf{p}}_{t-1}) / \Delta t$ dan percepatan kandidat $\vec{a}_{\text{cand}} = (\vec{v}_{\text{cand}} - \vec{v}_{t-1}) / \Delta t$.
   * Jika $\|\vec{v}_{\text{cand}}\| > 42.0\text{ m/s}$ ($150\text{ km/jam}$) atau $\|\vec{a}_{\text{cand}}\| > 15.0\text{ m/s}^2$, **tolak pembaruan pengukuran** (indikasi *ID switch* ByteTrack atau lompatan bbox), pertahankan posisi prediksi `kalman.predict()`, dan tambah `missed_frames += 1`.
2. **Sliding Window Estimation:** Simpan $k \in [5, 10]$ (default $k = 5$, yakni bentang $0.4\text{ s}$ pada `10 Hz` TruckV2X) posisi terfilter terakhir $\{(\hat{\mathbf{p}}_{t-m}, t_{t-m})\}_{m=0}^{k'-1}$ dengan $k' = \min(\text{track\_age}, k)$. Vektor kecepatan halus dihitung sebagai:
   $$
   \vec{v}_t = \begin{cases} \dfrac{\hat{\mathbf{p}}_t - \hat{\mathbf{p}}_{t-k'+1}}{t_t - t_{t-k'+1}}, & \text{jika } k' \ge 2 \text{ dan } (t_t - t_{t-k'+1}) > 10^{-4}\text{ s} \\ (0.0,\; 0.0), & \text{jika } k' = 1 \end{cases}
   $$
   *(Khusus baseline `M0`: Kalman Filter dinonaktifkan, $\hat{\mathbf{p}}_t = \mathbf{p}_{\text{raw}, t}$, dan kecepatan dihitung dari selisih 1-langkah mentah $k=2$).*
3. **Track Timeout:** Hapus `track_id` dari memori aktif apabila `missed_frames > 5` atau $(t_t - t_{\text{last\_seen}}) > 0.5\text{ s}$.

---

## 4. F5: Mesin Peringatan Dini Pairwise CPA (`src/kinematics/ttc_cpa.py`)

### 4.1 Spatial Gating & Perlindungan Pembagian Nol
Untuk seluruh pasangan objek aktif $(i, j)$ ($i < j$):
1. **Spatial & Motion Gate:** Lewati pasangan jika jarak pusat Euclidean $\|\Delta \mathbf{p}\| = \|\hat{\mathbf{p}}_i - \hat{\mathbf{p}}_j\| \ge 30.0\text{ m}$ atau kedua objek diam ($\max(\|\vec{v}_i\|, \|\vec{v}_j\|) < 0.5\text{ m/s}$).
2. **Parallel Velocity Guard:** Hitung kecepatan relatif $\Delta \mathbf{v} = \vec{v}_i - \vec{v}_j$. Jika $\|\Delta \mathbf{v}\| < 0.1\text{ m/s}$ (melaju sejajar beriringan), **jangan lakukan pembagian**; tetapkan $t_{\text{CPA}} = +\infty$, status `SAFE`.
3. **Closest Point of Approach (CPA):**
   $$
   t_{\text{CPA}} = -\frac{\Delta \mathbf{p} \cdot \Delta \mathbf{v}}{\|\Delta \mathbf{v}\|^2}, \qquad \mathbf{d}_{\text{CPA}} = \Delta \mathbf{p} + t_{\text{CPA}} \Delta \mathbf{v}, \qquad d_{\min} = \|\mathbf{d}_{\text{CPA}}\|
   $$
   Jika $t_{\text{CPA}} \le 0.0\text{ s}$, kedua objek sedang **saling menjauh** (**Invariant #5**) $\rightarrow$ kembalikan status `SAFE` tanpa evaluasi irisan.

### 4.2 Rumus Tertutup Irisan Elips Minkowski untuk $[\text{TTC}_{\min}, \text{TTC}_{\max}]$
Definisikan semi-axes gabungan Minkowski yang menggabungkan radius ketidakpastian CP $(r_X, r_Y)$ dan footprint fisik kelas $R_{\text{phys}}$:
$$
a = r_{X,i} + r_{X,j} + R_{\text{phys}, i} + R_{\text{phys}, j}, \qquad b = r_{Y,i} + r_{Y,j} + R_{\text{phys}, i} + R_{\text{phys}, j}
$$
*(Pada `M0` dan `M1`, $r_X = r_Y = 0$ sehingga hanya menyisakan kontak fisik deterministik).* Waktu kontak sepanjang lintasan relatif memenuhi persamaan kuadrat $\frac{(\Delta p_x + t \Delta v_x)^2}{a^2} + \frac{(\Delta p_y + t \Delta v_y)^2}{b^2} = 1 \iff A t^2 + 2 B t + C = 0$:
$$
A = \frac{\Delta v_x^2}{a^2} + \frac{\Delta v_y^2}{b^2}, \qquad B = \frac{\Delta p_x \Delta v_x}{a^2} + \frac{\Delta p_y \Delta v_y}{b^2}, \qquad C = \frac{\Delta p_x^2}{a^2} + \frac{\Delta p_y^2}{b^2} - 1
$$
* Jika diskriminan $D = B^2 - A C < 0$: elips tidak beririsan di sepanjang lintasan masa depan $\rightarrow$ `intersects = False`, status `SAFE`.
* Jika $D \ge 0$: hitung akar masuk-keluar $t_1 = \frac{-B - \sqrt{D}}{A}$ dan $t_2 = \frac{-B + \sqrt{D}}{A}$.
  * Jika $t_2 \le 0.0\text{ s}$: irisan berada di masa lalu $\rightarrow$ status `SAFE`.
  * Jika $t_2 > 0.0\text{ s}$: `intersects = True`, $\text{TTC}_{\min} = \max(0.0,\; t_1)$, dan $\text{TTC}_{\max} = \max(0.0,\; t_2)$.
* Terakhir, tetapkan status risiko pasangan mengikuti **urutan prioritas ketat** di `docs/DESIGN_SYSTEM.md` Bagian 3 (`HIGH_UNCERTAINTY` jika `is_out_of_range`, $\max(r_{Y,i}, r_{Y,j}) > 4.0\text{ m}$, atau $(\text{TTC}_{\max} - \text{TTC}_{\min}) > 4.0\text{ s}$ saat `intersects` dan $\text{TTC}_{\min} \le 3.0\text{ s}$; lalu `SAFE` jika tidak beririsan atau $\text{TTC}_{\min} > 3.0\text{ s}$; lalu `CRITICAL` jika $\text{TTC}_{\min} < 1.5\text{ s}$; lalu `WARNING` jika $1.5\text{ s} \le \text{TTC}_{\min} \le 3.0\text{ s}$).
