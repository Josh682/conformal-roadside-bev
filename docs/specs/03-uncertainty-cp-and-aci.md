# 03 — Uncertainty Quantification: Split CP, Distance-Adaptive CP & Online ACI

Dokumen ini menspesifikasikan formulasi matematis dan algoritma **F4 (Kalibrasi & Inferensi Ketidakpastian)** menggunakan `numpy` murni ($< 1\text{ ms/frame}$) pada `src/uncertainty/split_cp.py`, `src/uncertainty/online_aci.py`, dan `scripts/04_calibrate_cp.py` untuk dataset **TruckV2X** dan video CCTV lokal opsional.

---

## 1. Landasan Teoritis & Pemisahan Data Ketat

Implementasi ketidakpastian AURA-BEV didasarkan pada empat rujukan akademis utama:
1. Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (arXiv:2107.07511).
2. Gibbs & Candès, *Adaptive Conformal Inference Under Distribution Shift* (NeurIPS 2021).
3. Xie dkk., *TruckV2X: A Truck-Centered Perception Dataset* (IEEE RA-L, 2025, arXiv:2507.09505) & Xu dkk., *GSV2X: Geometry-Aware Uncertainty Modeling for Robust Roadside Perception*.
4. Lindemann dkk., *Safe Planning in Dynamic Environments using Conformal Prediction* (IEEE RA-L).

**Aturan Anti-Leakage Mutlak (Invariant #2 & #6):**
* Hanya baris terasosiasi Hungarian dari `split == "dev"` yang boleh dipakai untuk melatih koefisien fungsi skala lokal $\hat{\sigma}_X, \hat{\sigma}_Y$.
* Hanya baris terasosiasi Hungarian dari `split == "cal"` yang boleh dipakai untuk menghitung skor nonkonformitas dan kuantil $\hat{q}$. Jika `split == "test"` terdeteksi masuk ke `04_calibrate_cp.py`, lempar `DataLeakageError`.
* Apabila jumlah sampel kalibrasi terasosiasi $n_{\text{cal}} < 50$, lempar `InsufficientCalibrationSamplesError`.

---

## 2. Estimator Skala Ketidakpastian Lokal $\hat{\sigma}(\hat{X}, \hat{Y})$ (*Dev Set*)

Distorsi perspektif kamera jalan (*foreshortening*) menyebabkan galat deteksi kecil beberapa piksel di kejauhan meledak menjadi galat $> 0.75\text{ meter}$ di ruang BEV (tumbuh non-linear/kuadratik terhadap kedalaman optik $Y$), yang memicu *false alarm* atau *missed near-miss* pada sistem *point-estimate* standar. Pada kamera RSU TruckV2X (`800x600`, FOV $120^\circ$, tinggi $4.0\text{ m}$, *pitch* $-30^\circ$), efek ini sangat tajam: pergeseran vertikal $\approx 4\text{ piksel}$ pada jarak $Y \approx 35\text{--}40\text{ m}$ sudah setara $> 5\text{ m}$ kesalahan kedalaman BEV.

### 2.1 Regresi Polinomial Derajat-2 dengan Batas Bawah $\sigma_{\text{floor}}$
Pada `split == "dev"`, kumpulkan pasangan prediksi-GT $\{(\hat{X}_i, \hat{Y}_i, X_i^{\text{gt}}, Y_i^{\text{gt}}, \text{trunc}_i)\}_{i=1}^{n_{\text{dev}}}$ dan hitung galat residu mutlak $e_{x,i} = |X_i^{\text{gt}} - \hat{X}_i|$ serta $e_{y,i} = |Y_i^{\text{gt}} - \hat{Y}_i|$ (untuk sampel non-truncated terlebih dahulu agar kurva dasar tidak bias tepi layar).
1. Fit polinomial kuadratik terhadap kedalaman $\hat{Y}_i \in [0, 45]\text{ m}$ menggunakan *Least Squares / Huber Loss* ter-regularisasi ringan ($\lambda = 10^{-3}$):
   $$
   \tilde{\sigma}_X(\hat{Y}) = a_2 \hat{Y}^2 + a_1 \hat{Y} + a_0, \qquad \tilde{\sigma}_Y(\hat{Y}) = b_2 \hat{Y}^2 + b_1 \hat{Y} + b_0
   $$
   Simpan koefisien `[a2, a1, a0]` sebagai `sigma_x_poly_coeffs` dan `[b2, b1, b0]` sebagai `sigma_y_poly_coeffs`.
2. **Numerical Stability Floor (Invariant #4) & Penalti Truncation/Oklusi:**
   Untuk setiap deteksi dengan kedalaman $\hat{Y}$ dan penanda boolean `is_truncated`, evaluasi skala lokal sebagai:
   $$
   \hat{\sigma}_{\text{base}, X}(\hat{Y}) = \max\left(\sigma_{\text{floor}},\; a_2 \hat{Y}^2 + a_1 \hat{Y} + a_0\right), \quad \hat{\sigma}_{\text{base}, Y}(\hat{Y}) = \max\left(\sigma_{\text{floor}},\; b_2 \hat{Y}^2 + b_1 \hat{Y} + b_0\right)
   $$
   $$
   \hat{\sigma}_X(\hat{Y}, \text{trunc}) = \begin{cases} \sqrt{\tau_{\text{trunc}}} \cdot \hat{\sigma}_{\text{base}, X}(\hat{Y}), & \text{jika } \text{is\_truncated} \\ \hat{\sigma}_{\text{base}, X}(\hat{Y}), & \text{lainnya} \end{cases}, \qquad
   \hat{\sigma}_Y(\hat{Y}, \text{trunc}) = \begin{cases} \tau_{\text{trunc}} \cdot \hat{\sigma}_{\text{base}, Y}(\hat{Y}), & \text{jika } \text{is\_truncated} \\ \hat{\sigma}_{\text{base}, Y}(\hat{Y}), & \text{lainnya} \end{cases}
   $$
   dengan batas bawah wajib $\sigma_{\text{floor}} \ge 0.05\text{ m}$ dan faktor inflasi tepi/oklusi default $\tau_{\text{trunc}} = 1.50$.
3. **Kasus Khusus Varian `M2` (Split CP Homoskedastik Standar):** Tetapkan $\hat{\sigma}_X \equiv 1.0\text{ m}$ dan $\hat{\sigma}_Y \equiv 1.0\text{ m}$ secara seragam di seluruh zona jarak untuk membuktikan kegagalan *conditional coverage* di zona jauh ($> 30\text{ m}$).

---

## 3. Kalibrasi Kuantil Sampel Terbatas & Elips 2D (*Frozen Cal Set*)

### 3.1 Skor Nonkonformitas & Rumus Kuantil Terkoreksi (Invariant #3)
Pada `split == "cal"` dengan $n = n_{\text{cal}}$ pasangan sampel terasosiasi dan target tingkat signifikansi $\alpha \in (0, 1)$ (default $\alpha = 0.10$ untuk target cakupan $90\%$):
1. Hitung skor nonkonformitas ternormalisasi per sumbu:
   $$
   s_{x,i} = \frac{|X_i^{\text{gt}} - \hat{X}_i|}{\hat{\sigma}_X(\hat{Y}_i, \text{trunc}_i)}, \qquad s_{y,i} = \frac{|Y_i^{\text{gt}} - \hat{Y}_i|}{\hat{\sigma}_Y(\hat{Y}_i, \text{trunc}_i)}, \qquad i = 1, \dots, n
   $$
2. Hitung probabilitas kuantil sampel terbatas dan evaluasi menggunakan `method="higher"`:
   $$
   p_{\text{level}}(\alpha, n) = \min\left(1.0,\; \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n}\right)
   $$
   $$
   \hat{q}_x = \text{Quantile}\left(p_{\text{level}}(\alpha, n);\; \{s_{x,1}, \dots, s_{x,n}\},\; \text{method="higher"}\right)
   $$
   $$
   \hat{q}_y = \text{Quantile}\left(p_{\text{level}}(\alpha, n);\; \{s_{y,1}, \dots, s_{y,n}\},\; \text{method="higher"}\right)
   $$

### 3.2 Rekonsiliasi *Axis-Marginal Intervals* vs *Joint 2D Elliptical Coverage*
Kalibrasi $\hat{q}_x$ dan $\hat{q}_y$ secara independen pada level $1-\alpha$ menjamin cakupan marginal 1D $\ge 1-\alpha$ pada masing-masing sumbu, tetapi daerah elips $\left(\frac{\Delta X}{\hat{q}_x \hat{\sigma}_X}\right)^2 + \left(\frac{\Delta Y}{\hat{q}_y \hat{\sigma}_Y}\right)^2 \le 1$ akan mengalami *undercoverage* ($\approx 74\%$ pada derau Gaussian 2D untuk $\alpha = 0.10$) jika tidak dikalibrasi secara gabungan. Untuk menjamin validitas matematis keduanya:
1. Hitung skor nonkonformitas elips anisotropik gabungan pada *Cal Set*:
   $$
   s_i^{\text{ellipse}} = \sqrt{\left(\frac{X_i^{\text{gt}} - \hat{X}_i}{\hat{q}_x \hat{\sigma}_X(\hat{Y}_i, \text{trunc}_i)}\right)^2 + \left(\frac{Y_i^{\text{gt}} - \hat{Y}_i}{\hat{q}_y \hat{\sigma}_Y(\hat{Y}_i, \text{trunc}_i)}\right)^2}
   $$
2. Hitung faktor skala elips gabungan dengan rumus kuantil sampel terbatas yang sama:
   $$
   \hat{q}_{\text{ellipse}} = \text{Quantile}\left(p_{\text{level}}(\alpha, n);\; \{s_1^{\text{ellipse}}, \dots, s_n^{\text{ellipse}}\},\; \text{method="higher"}\right)
   $$
3. **Aturan Penggunaan Saat Inferensi:**
   * **Evaluasi Interval Marginal 1D (Winkler Score 1D per sumbu):** $r_X^{\text{marg}} = \hat{q}_x \hat{\sigma}_X$ dan $r_Y^{\text{marg}} = \hat{q}_y \hat{\sigma}_Y$.
   * **Elips 2D BEV untuk CPA/TTC, Visualisasi, & Joint 2D Coverage:**
     $$
     r_X = (\hat{q}_{\text{ellipse}} \cdot \hat{q}_x) \, \hat{\sigma}_X(\hat{Y}, \text{trunc}), \qquad r_Y = (\hat{q}_{\text{ellipse}} \cdot \hat{q}_y) \, \hat{\sigma}_Y(\hat{Y}, \text{trunc})
     $$
     Konstruksi ini mempertahankan proporsi fisik anisotropik $(r_X : r_Y)$ sekaligus menjamin $\mathbb{P}\left((X^{\text{gt}}, Y^{\text{gt}}) \in \mathcal{E}(\hat{X}, \hat{Y}, r_X, r_Y)\right) \ge 1 - \alpha$ pada sampel terbatas.

---

## 4. Online Adaptive Conformal Inference — ACI (`M4`, `src/uncertainty/online_aci.py`)

Saat terjadi *distribution shift* akibat hujan, kabut, atau malam hari, asumsi *exchangeability* terlanggar sehingga kuantil statis $\alpha$ kehilangan cakupan. ACI menyesuaikan tingkat signifikansi efektif $\alpha_t$ lintas frame secara *real-time*.

### 4.1 Lookup Kuantil $O(1)$ & Pembaruan $\alpha_{t+1}$ Terbatas (*Bounded ACI*)
1. **Inisialisasi:** Set $\alpha_0 = \alpha$ (misal `0.10`), step size $\gamma = \text{aci\_gamma}$ (default `0.01`), dan muat array skor kalibrasi terurut menaik $S_{(1)} \le S_{(2)} \le \dots \le S_{(n)}$ dari `artifacts/cal_scores.npz` (diverifikasi via `cal_scores_sha256`).
2. **Evaluasi Kuantil Dinamis pada Frame $t$:**
   * Jika $\alpha_t \le \frac{1}{n + 1}$: gunakan skor maksimum teramati dengan faktor pengaman $1.10 \cdot S_{(n)}$ (atau picu status `HIGH_UNCERTAINTY` bila $r_Y > 4.0\text{ m}$).
   * Selain itu, ambil indeks berbasis-0 secara eksak sesuai `method="higher"`:
     $$
     k(\alpha_t) = \min\left(n - 1,\; \max\left(0,\; \lceil (n + 1)(1 - \alpha_t) \rceil - 1\right)\right), \qquad \hat{q}(\alpha_t) = S_{(k(\alpha_t) + 1)}
     $$
3. **Aturan Update Frame-Level Multi-Objek:**
   Misalkan $V_t$ adalah himpunan objek tervalidasi pada frame $t$:
   * **Empty-Frame Guard:** Jika $|V_t| = 0$, **jangan perbarui** ambang: $\alpha_{t+1} = \alpha_t$.
   * Jika $|V_t| > 0$, hitung laju pelanggaran cakupan rata-rata frame $t$ dan perbarui $\alpha_{t+1}$ dengan *clamping* anti-*runaway drift*:
     $$
     \overline{\text{err}}_t = \frac{1}{|V_t|} \sum_{j \in V_t} \mathbb{I}\left\{ \left(\frac{\Delta X_{t,j}}{r_{X,t,j}(\alpha_t)}\right)^2 + \left(\frac{\Delta Y_{t,j}}{r_{Y,t,j}(\alpha_t)}\right)^2 > 1 \right\}
     $$
     $$
     \alpha_{t+1} = \text{clip}\left(\alpha_t + \gamma \left(\alpha - \overline{\text{err}}_t\right),\; \alpha_{\min} = 0.005,\; \alpha_{\max} = 0.50\right)
     $$

### 4.2 Dua Mode Umpan Balik $(\Delta X_{t,j}, \Delta Y_{t,j})$
* **`feedback_mode = "supervised_gt"` (Wajib untuk Ablasi `M4` TruckV2X):** $(\Delta X_{t,j}, \Delta Y_{t,j}) = (X_{t,j}^{\text{gt}} - \hat{X}_{t,j},\; Y_{t,j}^{\text{gt}} - \hat{Y}_{t,j})$ dari pasangan objek yang cocok pada Hungarian matching frame $t$.
* **`feedback_mode = "kalman_innovation"` (Untuk Live CCTV Tanpa 3D GT):** Menggunakan residu inovasi prediksi 1-langkah Kalman $(\Delta X_{t,j}, \Delta Y_{t,j}) = (X_{\text{raw}, t, j} - \hat{X}_{t|t-1, j},\; Y_{\text{raw}, t, j} - \hat{Y}_{t|t-1, j})$ pada track mapan (`track_age >= 3`, `missed_frames == 0`) sebagai sinyal deteksi lonjakan *jitter* detektor saat cuaca memburuk.
