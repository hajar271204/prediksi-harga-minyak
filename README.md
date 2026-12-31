# 🛢️ OilPriceID 2026 — Sistem Prediksi Harga Minyak Mentah (ICP & Dated Brent)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://oilpriceid.streamlit.app)
**🌐 Aplikasi Live:** [https://oilpriceid.streamlit.app](https://oilpriceid.streamlit.app)

**OilPriceID 2026** adalah aplikasi analitik dan prediksi harga minyak mentah (**Indonesian Crude Price / ICP** dan **Dated Brent**) berbasis **Linear Regression** yang dibangun menggunakan **Streamlit** dan **Plotly** untuk memenuhi **Tugas UAS Mata Kuliah Data Analytics — Universitas Tazkia**.

Aplikasi ini dilengkapi tema **Dual Mode (Dark / Light Glassmorphism)** serta integrasi **Data Live U.S. EIA Open Data API v2**.

---

## 1. Tujuan & Keputusan Nyata

- **Pengguna Sasaran:** Staf keuangan sektor energi, analis perencanaan anggaran/APBN, serta pelaku usaha industri yang terdampak fluktuasi biaya energi.
- **Keputusan yang Didukung:** Menyusun estimasi *nowcasting* (**Desember 2026**) dan simulasi skenario anggaran (*scenario-based forecasting* **2027–2028**) ketika harga acuan resmi Kepmen ESDM belum dirilis.
- **Ketersediaan Informasi:** Data rata-rata harga spot global dari **U.S. EIA** (`EIA_Brent_Avg`, `EIA_WTI_Avg`) umumnya tersedia lebih awal dibandingkan rilis bulanan Kepmen ESDM.

---

## 2. Fitur Utama Aplikasi (`app.py`)

1. **Ringkasan & Grafik (Data & Eksplorasi):**
   - KPI harga terkini dengan *delta* terhadap bulan sebelumnya dan ringkasan *nowcasting* Desember 2026.
   - Filter variabel interaktif pada grafik tren bulanan (`Dated Brent`, `ICP`, `EIA Brent Avg`, `EIA WTI Avg`).
   - *Bar chart* interaktif *spread* (`ICP − Dated Brent`) dan tren spot harian EIA dengan *range slider* tanggal.
   - Tabel **Statistik Ringkasan Deskriptif** (`mean`, `median`, `min`, `max`, `std`, *missing values*) serta **Metadata Dataset**.
2. **Evaluasi Model:**
   - Perbandingan 4 model **Linear Regression** melawan **Naive Last-Value Baseline** (`ŷₜ = yₜ₋₁`) pada split kronologis **80:20** yang sama (`MAE`, `RMSE`, `R²`, `MAPE`, `Δ RMSE`).
   - **Benchmark Multi-Model** tambahan: **Linear Regression** vs **Ridge Regression** (`alpha=1.0`) vs **Random Forest** (`200 trees`) vs **Naive Baseline** lengkap dengan grafik perbandingan prediksi pada data uji.
   - Grafik interaktif **Aktual vs Prediksi & Naive Baseline** serta **Scatter Plot `y = x`**.
   - **Analisis Kesalahan Prediksi (Error) Terbesar** lengkap dengan kalkulator simulasi dampak terhadap anggaran (`USD`).
3. **Simulasi Prediksi Interaktif (2026–2028):**
   - Dropdown **Bulan & Tahun Target** (default `Januari 2027`), *slider* & input angka tersinkronisasi *real-time*.
   - Tombol **`⚡ Isi dari Data Live EIA`** untuk menarik rata-rata bulan terbaru langsung dari **EIA API v2**.
   - Kartu prediksi dilengkapi **rentang estimasi (`± RMSE`)**.
   - **Kalkulator Dampak Anggaran (Rupiah / APBN):** input **Kurs `USD/IDR`**, **Volume Paparan (Ribu Barel)**, dan **Asumsi ICP APBN** → otomatis menghitung harga `Rp/barel`, total biaya (`Rp Jt / M / T`), risiko `± RMSE`, selisih vs asumsi APBN, dan grafik sensitivitas Plotly.
   - **Riwayat Simulasi (`st.session_state`)** dengan tombol **Download CSV**, **Download Excel (`.xlsx`)**, dan **Reset Riwayat**.
4. **Upload File & Prediksi Massal:**
   - Mendukung `.csv` dan `.xlsx` dengan validasi kolom otomatis dan tombol **Download Template CSV & Excel**.
   - Menghitung `Prediksi_Dated_Brent` (Model C), `Prediksi_ICP` (Model B), serta opsional `Prediksi_ICP_dari_Dated_Brent` (Model A), lengkap dengan grafik perbandingan Plotly dan ekspor hasil ke CSV & Excel.
5. **Data Live EIA (Open Data API v2):**
   - Menarik harga spot resmi **Europe Brent (`RBRTE`)** dan **WTI (`RWTC`)** langsung dari `api.eia.gov` (di-*cache* 1 jam, dengan *fallback* otomatis ke data lokal).
   - Menampilkan KPI terbaru, *nowcasting* otomatis, grafik harian interaktif, serta tabel rekap bulanan yang bisa diunduh ke CSV/Excel.
6. **Nilai Syariah & Rekomendasi:**
   - Kajian ekonomi Islam (`Al-‘Adl & Ash-Shidq`, mitigasi *gharar*/*maysir*, `Hifz al-Mal`, akad sektor riil) serta rekomendasi strategis untuk pemerintah, industri, dan riset lanjutan.

---

## 3. Ringkasan Evaluasi 4 Model (Data Uji Kronologis 80:20)

| Model | Granularitas | Train / Test | Periode Uji | MAE (USD) | RMSE (USD) | R² | MAPE (%) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **A:** `ICP ~ Dated_Brent` | Bulanan | 8 / 3 | Sep–Nov 2026 | 3.1645 | 3.5859 | 0.8593 | 2.85% |
| **B:** `ICP ~ EIA_Brent_Avg + EIA_WTI_Avg` | Bulanan | 8 / 3 | Sep–Nov 2026 | 3.0327 | 4.2075 | 0.8063 | 2.65% |
| **C:** `Dated_Brent ~ EIA_Brent_Avg` | Bulanan | 8 / 3 | Sep–Nov 2026 | 1.1666 | 1.1715 | 0.9913 | 1.06% |
| **D:** `Brent_t ~ Brent_t-1 + WTI_t` | Harian | 194 / 49 | 16 Okt–24 Des 2026 | 3.1467 | 4.2332 | 0.8824 | 3.14% |

---

## 4. Struktur File Proyek

```text
├── app.py                              # Aplikasi utama Streamlit (6 menu, Dual Mode, EIA API)
├── train_and_evaluate.py               # Skrip pembersihan data, pelatihan, dan evaluasi model
├── data_minyak.csv                     # Dataset resmi bulanan bersih 2026
├── Ringkasan_Bulanan_Minyak_2026.xlsx  # Sumber Excel (Kepmen ESDM & spot harian EIA 2026)
├── contoh_skenario_2027.xlsx           # File contoh 12 bulan (Jan–Des 2027) untuk demo Upload & Prediksi
├── model_minyak_lr.joblib              # Artefak 4 model Linear Regression terlatih
├── requirements.txt                    # Daftar dependensi Python
├── .gitignore                          # Mengecualikan .venv/, __pycache__/, .streamlit/secrets.toml
├── .streamlit/
│   └── secrets.toml.example            # Template aman untuk konfigurasi EIA_API_KEY
├── README.md                           # Dokumentasi proyek
└── Sistem_Prediksi.html                # (Opsional) Mockup antarmuka HTML interaktif
```

---

## 5. Sumber & Skema Data

- **Sumber Data Resmi:**
  - Keputusan Menteri ESDM Republik Indonesia (`Dated_Brent` dan `ICP` Januari–November 2026).
  - U.S. Energy Information Administration / EIA (`RBRTE` Europe Brent Spot & `RWTC` WTI Spot tahun 2026).
- **Unit Observasi:** 1 baris pada `data_minyak.csv` merepresentasikan 1 bulan kalender tahun 2026.

| Nama Kolom | Satuan | Keterangan |
| :--- | :--- | :--- |
| `Bulan` | Teks | Nama bulan kalender (Januari–Desember 2026) |
| `Dated_Brent` | USD/barel | Harga rata-rata bulanan Dated Brent resmi Kepmen ESDM |
| `ICP` | USD/barel | Indonesian Crude Price resmi Kepmen ESDM |
| `Selisih` | USD/barel | Spread (`ICP − Dated_Brent`) |
| `EIA_Brent_Avg` | USD/barel | Rata-rata bulanan harga spot Brent dari EIA |
| `EIA_WTI_Avg` | USD/barel | Rata-rata bulanan harga spot WTI dari EIA |

---

## 6. Menjalankan Secara Lokal & Konfigurasi API Key EIA

```powershell
# 1. Instal dependensi (contoh menggunakan virtual environment .venv)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. (Opsional) Latih ulang model
.\.venv\Scripts\python.exe train_and_evaluate.py

# 3. Jalankan aplikasi Streamlit
.\.venv\Scripts\streamlit.exe run app.py
```

**Mengaktifkan Data Live EIA:**
1. Daftar API Key gratis resmi di [eia.gov/opendata/register.php](https://www.eia.gov/opendata/register.php) lalu aktifkan lewat link verifikasi email.
2. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml` *(jangan upload file ini ke GitHub)* dan isi:
   ```toml
   EIA_API_KEY = "KODE_API_KEY_ANDA"
   ```
3. Saat deploy di **Streamlit Community Cloud**, masukkan baris yang sama pada **App Settings → Secrets**.

---

## 7. Batasan Penggunaan & Risiko Model

- **Keterbatasan Data Historis:** Dataset bulanan mencakup 11 bulan aktual (Januari–November 2026), sehingga belum menangkap pola musiman multi-tahun.
- **Risiko Geopolitik & Eksternal:** Model belum memasukkan kurs dolar (DXY), suku bunga global, maupun guncangan geopolitik mendadak.
- **Status Prediksi 2027+:** Prediksi tahun 2027–2028 bersifat *scenario-based forecasting* berdasarkan asumsi input pengguna.
- **Perbedaan *Cut-Off* Data Statis vs Live:** Angka pada `Ringkasan_Bulanan_Minyak_2026.xlsx` dan `data_minyak.csv` mencerminkan *cut-off* awal (18 hari data EIA Desember 2026), sedangkan menu **Data Live EIA** menarik data spot terbaru secara langsung dari server `api.eia.gov`.

---

## 8. Kontribusi Anggota Kelompok

| Nama Anggota | NIM | Peran | Kontribusi Utama |
| :--- | :---: | :--- | :--- |
| **Muhammad Waqif Al-Ghifary** | `2410102012` | Penanggung Jawab Data & Naskah | Pengumpulan data Kepmen ESDM & EIA, pembersihan, kamus data, artikel SINTA, kajian syariah & audit konsistensi angka |
| **Ibnu Hajar** | `2410102013` | Penanggung Jawab Model & Aplikasi | Pelatihan `train_and_evaluate.py`, evaluasi baseline, pengembangan `app.py`, visualisasi Plotly, fitur upload, EIA API & deployment |
