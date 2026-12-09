# DESIGN_SYSTEM.md — Dual-Pane Visualizer UX & Visual Contracts

Dokumen ini menetapkan spesifikasi tata letak, kontrak koordinat piksel, palet warna status risiko, dan perilaku visual antarmuka **AURA-BEV** (`scripts/06_demo_visualizer.py` dan alat bantu visual `scripts/02_calibrate_homography.py`).

---

## 1. Prinsip Utama UX & Ergonomi Visualizer

1. **Auditabilitas Akademis Sekilas (*Glanceable Auditability*):** Pengamat sidang/demo harus dapat memverifikasi hubungan sebab-akibat antara titik kontak ban di kamera perspektif RSU/CCTV (kiri), ukuran elips ketidakpastian $(r_X, r_Y)$ di ruang meter BEV (kanan), dan pemicu peringatan $[\text{TTC}_{\min}, \text{TTC}_{\max}]$ dalam satu frame tunggal tanpa perpindahan tab.
2. **Headless-Safe Offscreen Rendering:** Seluruh elemen grafis digambar ke kanvas memori NumPy `uint8` berdimensi tetap `(720, 1280, 3)` dalam ruang warna BGR (`opencv-python-headless`) dengan target waktu render **$< 8\text{ ms/frame}$** di Apple M1. Kanvas ini dialirkan langsung ke `cv2.VideoWriter` (klip demo MP4 dibatasi **15–30 detik** untuk menjaga anggaran SSD) atau ditampilkan via jendela `matplotlib` (konversi BGR $\rightarrow$ RGB).
3. **Kejujuran Ketidakpastian (*Uncertainty Honesty*):** Ketidakpastian ekstrem ($r_Y > 4.0\text{ m}$ atau objek di luar jangkauan kalibrasi $Y > 45.0\text{ m}$ / $|X| > 25.0\text{ m}$) tidak boleh disamarkan sebagai alarm tabrakan merah, melainkan dibedakan secara eksplisit dengan indikator *low-confidence* berwarna ungu/magenta.

---

## 2. Tata Letak Utama (*Wireframe ASCII* & Grid 1280x720)

Resolusi kanvas dikunci pada **1280 $\times$ 720 piksel** dengan pembagian vertikal Header HUD (`48 px`), Area Utama Dual-Pane **60% Kiri (`768 px`) / 40% Kanan (`512 px`)** setinggi `592 px`, dan Footer Tabel Pasangan Kritis (`80 px`).

```text
+--------------------------------------------------------------------------------------------------+
| [HEADER 1280x48]  AURA-BEV  | Mode: M4 (+Online ACI) | Weather: Rain | alpha_t: 0.072 | 28.4 FPS |
+------------------------------------------------------------+-------------------------------------+
| PANEL KIRI: Perspektif RSU/CCTV (768 x 592 px | 60% Lebar) | PANEL KANAN: Metrik BEV (512 x 592) |
|                                                            |  Y=45m +-------------------------+  |
|    + - - - - - - - - - - - - - - - - - - +                 |        |    .       |       .    |  |
|   /   Poligon Tipis ROI Kalibrasi       /                  |  Y=30m +----.-------+-------.----+  |
|  /     +---------+                     /                   |        |   (  [ID7] )       .    |  |
| /      | #7 car  |                    /                    |        |    `---v--'  .          |  |
| + - - -+----O----+ - - - - - - - - - +                     |  Y=15m +---------\---CPA---------+  |
|             ^ Titik Terang Bottom-Center (u, v)            |        |          v ( [ID3] )    |  |
|                                                            |   Y=0m +-------------[CAM]-------+  |
|                                                            |       X=-15m       X=0m      X=+15m |
+------------------------------------------------------------+-------------------------------------+
| [FOOTER 1280x80] CRITICAL PAIRS:  (#3 <-> #7) d_CPA=0.8m  TTC=[1.1s, 1.9s] [BAHAYA NEAR-MISS]    |
+--------------------------------------------------------------------------------------------------+
```

### Pemetaan Koordinat Panel Kiri (`768 x 592 px`) untuk Input `800x600` TruckV2X & `1080p` Lokal
* **Skala Presisi Aspek Rasio (*Aspect-Preserving Letterbox*):** Frame sumber (`800x600` rasio 4:3 dari `roadside/*_camera0.jpg` TruckV2X maupun `1920x1080` rasio 16:9 dari video CCTV lokal) dirender ke area `768 x 592 px` dengan faktor skala seragam $s = \min(768 / W_{\text{img}},\; 592 / H_{\text{img}})$ dan offset tengah $(dx, dy)$ di atas latar belakang `#0F172A` (*padding* minimal $\le 4\text{ px}$ untuk `800x600`).
* **Pemisahan Koordinat Overlay vs Metrik:** Transformasi $(u_{\text{disp}}, v_{\text{disp}}) = (s \cdot u + dx,\; s \cdot v + dy)$ hanya dipakai saat menggambar kotak deteksi, poligon ROI, dan titik *bottom-center* di Panel Kiri. Proyeksi homografi ke BEV tetap memakai piksel asli $(u, v)$ dalam resolusi kamera asal (`800x600` pada TruckV2X).
* **Catatan Visual RSU TruckV2X:** Pada gambar `roadside/*_camera0.jpg`, struktur penyangga/tiang RSU terlihat di bagian tengah bawah kanvas; poligon `roi_polygon_px` membingkai bidang aspal persimpangan di atas area tiang agar penanda ROI dan titik kontak tetap terbaca jernih.

### Pemetaan Koordinat Kanvas BEV (Panel Kanan: `512 x 592 px`)
* **Rentang Metrik Dunia:** Sumbu lateral $X \in [-15.0, +15.0]\text{ m}$ (rentang $30.0\text{ m}$), sumbu kedalaman optik $Y \in [0.0, 45.0]\text{ m}$ (rentang $45.0\text{ m}$).
* **Margin Dalam (*Padding*):** Kiri/Kanan `41 px`, Atas/Bawah `26 px` $\rightarrow$ area plot aktif `430 x 540 px` (skala seragam proporsional $\approx 12.0\text{ px/m}$ pada $Y$ dan $\approx 14.33\text{ px/m}$ pada $X$; radius elips $(r_X, r_Y)$ wajib dikalikan skala piksel per sumbu masing-masing `(scale_x, scale_y)` saat memanggil `cv2.ellipse`).
* **Grid & Referensi Kamera:** Garis grid tipis (`#334155`, `1 px`) digambar setiap **$5\text{ meter}$** pada sumbu $X$ dan $Y$, disertai label angka meter setiap $10\text{ m}$/$15\text{ m}$ dan ikon segitiga kamera `[CAM]` di titik asal $(X = 0, Y = 0)$ bagian bawah tengah.

---

## 3. Matriks Kode Warna Risiko & Urutan Prioritas (*Risk-Aware Trigger*)

**Aturan Urutan Evaluasi (*Strict Precedence*):** Evaluasi status wajib mengikuti urutan prioritas `1 -> 2 -> 3 -> 4` di bawah ini agar ledakan ketidakpastian ($r_Y > 4.0\text{ m}$) tidak pernah salah memicu alarm merah.

| Prioritas & Status | Kondisi Pemicu Matematis | Hex (`#RRGGBB`) | Tuple BGR OpenCV | Perilaku Visual & Opacity |
| :--- | :--- | :--- | :--- | :--- |
| **1. Ketidakpastian Tinggi** (`HIGH_UNCERTAINTY`) | `is_out_of_range` ($Y > 45.0\text{ m}$, $|X| > 25.0\text{ m}$, atau $w \le 10^{-6}$), atau $\max(r_{Y,i}, r_{Y,j}) > 4.0\text{ m}$, atau lebar $\Delta\text{TTC} > 4.0\text{ s}$ saat lintasan berpotensi dekat | `#A855F7` (Ungu / Magenta) | `(247, 85, 168)` | Fill elips $\alpha = 0.22$, outline putus-putus `2 px`, badge `[LOW-CONFIDENCE WARNING]` |
| **2. Aman** (`SAFE`) | $t_{\text{CPA}} \le 0$ (menjauh), $\|\Delta\vec{v}\| < 0.1\text{ m/s}$, elips tidak beririsan di CPA, atau $\text{TTC}_{\min} > 3.0\text{ s}$ | `#22C55E` (Hijau) | `(94, 197, 34)` | Fill elips $\alpha = 0.20$, outline solid `1.5 px`, tanpa garis hubung CPA |
| **3. Bahaya Near-Miss** (`CRITICAL`) | Elips Minkowski beririsan, $r_Y \le 4.0\text{ m}$ (terkendali), dan $\text{TTC}_{\min} < 1.5\text{ s}$ | `#EF4444` (Merah) | `(68, 68, 239)` | Fill elips $\alpha = 0.35$, outline `2.5 px`, **garis hubung CPA berkedip** (on/off tiap 4 frame) |
| **4. Waspada** (`WARNING`) | Elips Minkowski beririsan, $r_Y \le 4.0\text{ m}$ (terkendali), dan $1.5\text{ s} \le \text{TTC}_{\min} \le 3.0\text{ s}$ | `#F59E0B` (Kuning / Amber) | `(11, 158, 245)` | Fill elips $\alpha = 0.28$, outline `2 px`, garis hubung CPA putus-putus statis |

### Palet Dasar Kanvas & Tipografi (`cv2.FONT_HERSHEY_SIMPLEX`)
* **Latar Belakang Kanvas BEV & HUD:** Slate gelap `#0F172A` / BGR `(42, 23, 15)` untuk kontras maksimum terhadap ke-4 warna risiko.
* **Garis Poligon ROI Kalibrasi (Panel Kiri):** Cyan tipis `#38BDF8` / BGR `(248, 189, 56)`, ketebalan `1 px`, *lineType* `cv2.LINE_AA`.
* **Titik Kontak *Bottom-Center* $(u, v)$:** Lingkaran isi putih `#FFFFFF` radius `3 px` dengan cincin luar berwarna sesuai status risiko objek radius `5 px`.

---

## 4. Spesifikasi State Komponen & Layar Khusus

| Komponen / Skenario | Aturan Representasi Visual |
| :--- | :--- |
| **Objek Normal di BEV (`M2`–`M4`)** | Footprint kotak kecil (`6x10 px` untuk kendaraan, `5x5 px` lingkaran untuk `person`/`bicycle`/`motorcycle`) berorientasi arah panah kecepatan $\vec{v}$ (panjang panah proporsional $0.5 \cdot \|\vec{v}\|$, maks `35 px`), dibungkus elips semi-transparan $(r_X, r_Y)$ yang memanjang di sumbu $Y$. |
| **Mode Deterministik (`M0` & `M1`)** | Elips ketidakpastian **tidak digambar** ($r_X = r_Y = 0$); HUD menampilkan `alpha_t: N/A` dan `TTC: {point_ttc:.2f}s` (nilai tunggal, bukan interval). |
| **Objek Terpotong (`is_truncated=True`)** | Tepi bawah *bounding box* di Panel Kiri diberi aksen garis ganda Amber `#F59E0B` dan tag kecil `[TRUNC]` di samping `#{track_id}`. |
| **Coasting Track (`1 <= missed <= 5`)** | Objek yang kehilangan deteksi sementara digambar dengan *opacity* direduksi 50% dan kontur titik-titik hingga deteksi pulih atau terhapus setelah frame ke-5. |
| **Empty Scene / Zero Conflict** | Jika tidak ada objek di layar, Panel Kanan tetap merender grid metrik utuh; Footer menampilkan teks hijau `STATUS: CLEAR — NO ACTIVE CONFLICT PAIRS`. |
| **Kalibrasi Interaktif (`02_calibrate_homography.py`)** | Menampilkan 1 frame referensi statis (`800x600` RSU atau frame CCTV lokal) di `matplotlib` figure; setiap klik titik ke-$i$ (6–8 titik marka jalan tak segaris) menggambar penanda silang `+` bernomor `P1..P8` dan pratinjau nilai *reprojection error* (meter) secara langsung di judul plot sebelum menyimpan `homography_H.npy`. |
