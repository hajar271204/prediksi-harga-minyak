Sistem Prediksi Harga Minyak Mentah (ICP & Dated Brent)

OilPriceID 2026 adalah aplikasi analitik dan prediksi harga minyak mentah (Indonesian Crude Price / ICP dan Dated Brent) berbasis Linear Regression yang dibangun menggunakan Streamlit dan Plotly untuk memenuhi Tugas UAS Mata Kuliah Data Analytics — Universitas Tazkia.

1. Tujuan & Keputusan Nyata

Pengguna Sasaran: Staf keuangan sektor energi, analis perencanaan anggaran/APBN, serta pelaku usaha industri yang terdampak fluktuasi biaya energi.

Keputusan yang Didukung: Menyusun estimasi nowcasting (Desember 2026) dan simulasi skenario anggaran (scenario-based forecasting 2027+) ketika harga acuan resmi Kepmen ESDM belum dirilis.

Ketersediaan Informasi: Data rata-rata harga spot global dari U.S. EIA (EIA_Brent_Avg, EIA_WTI_Avg) umumnya tersedia lebih awal dibandingkan rilis bulanan Kepmen ESDM.

2. Fitur Utama Aplikasi (app.py)

Ringkasan & Grafik (Data & Eksplorasi):

Metadata dataset (unit observasi, periode, jumlah baris, missing values).

Statistik ringkasan (mean, median, min, max, std) dalam satuan USD/barel.

Grafik tren bulanan interaktif dan spread (ICP - Dated Brent) dengan filter variabel.

Evaluasi Model:

Perbandingan Linear Regression melawan pembanding sederhana (Naive Last-Value Baseline) pada data uji yang sama.

Metrik evaluasi: MAE, RMSE, R², dan MAPE.

Analisis contoh kesalahan prediksi (error) terbesar beserta dampaknya terhadap anggaran.

Simulasi Prediksi Interaktif (2026–2028):

Pemilihan Bulan & Tahun Target untuk nowcasting Desember 2026 maupun skenario 2027+.

Penyimpanan Riwayat Simulasi (st.session_state) untuk membandingkan beberapa skenario.

Ekspor hasil simulasi ke CSV (hasil_prediksi_2027.csv) dan Excel (.xlsx).

Upload File & Prediksi Massal:

Mendukung unggah file .csv dan .xlsx dengan validasi kolom otomatis dan tombol unduh template.

Prediksi massal otomatis untuk kolom Prediksi_Dated_Brent dan Prediksi_ICP beserta grafik perbandingan.

About & Nilai-Nilai Syariah:

Interpretasi temuan berbasis angka, nilai ekonomi Islam (Al-‘Adl, Ash-Shidq, mitigasi gharar/maysir, Hifz al-Mal), serta batasan penggunaan model.

3. Struktur File Proyek

├── app.py                   # Aplikasi utama Streamlit (UI, visualisasi, prediksi, upload)
├── train_and_evaluate.py    # Skrip pembersihan data, pelatihan model, dan evaluasi
├── data_minyak.csv          # Dataset resmi bulanan 2026 (Kepmen ESDM & U.S. EIA)
├── model_minyak_lr.joblib   # Artefak model Linear Regression yang telah dilatih
├── requirements.txt         # Daftar dependensi Python beserta versinya
├── README.md                # Dokumentasi proyek
└── Sistem_Prediksi.html     # (Opsional) Mockup antarmuka HTML interaktif untuk presentasi


4. Sumber & Skema Data

Sumber Data Resmi:

Keputusan Menteri ESDM Republik Indonesia (Dated_Brent dan ICP periode Januari–November 2026).

U.S. Energy Information Administration / EIA (EIA_Brent_Avg dan EIA_WTI_Avg tahun 2026).

Unit Observasi: 1 baris pada data_minyak.csv merepresentasikan 1 bulan kalender tahun 2026.

Skema Kolom (data_minyak.csv):

Nama Kolom

Satuan

Keterangan

Bulan

Teks

Nama bulan kalender (Januari–Desember 2026)

Dated_Brent

USD/barel

Harga rata-rata bulanan Dated Brent resmi Kepmen ESDM

ICP

USD/barel

Indonesian Crude Price resmi Kepmen ESDM

Selisih

USD/barel

Spread (ICP - Dated_Brent)

EIA_Brent_Avg

USD/barel

Rata-rata bulanan harga spot Brent dari EIA

EIA_WTI_Avg

USD/barel

Rata-rata bulanan harga spot WTI dari EIA

Penanganan Data Kosong (Missing Values): Bulan Desember 2026 belum memiliki nilai aktual Kepmen ESDM, sehingga dikecualikan dari pelatihan/evaluasi dan dijadikan kasus nowcasting.

5. Cara Pemasangan & Menjalankan Lokal (VS Code / PowerShell)

Clone repositori atau buka folder proyek di VS Code:

git clone https://github.com/hajar271204/prediksi-harga-minyak.git
cd prediksi-harga-minyak


Buat dan aktifkan virtual environment:

python -m venv .venv
.\.venv\Scripts\activate


Instal seluruh dependensi:

pip install -r requirements.txt


(Opsional) Latih ulang model untuk menghasilkan kembali model_minyak_lr.joblib:

python train_and_evaluate.py


Jalankan aplikasi Streamlit:

streamlit run app.py


Aplikasi akan terbuka otomatis di browser pada alamat http://localhost:8501.

6. Batasan Penggunaan & Risiko Model

Keterbatasan Data Historis: Dataset bulanan yang digunakan mencakup 11 bulan aktual (Januari–November 2026), sehingga belum dapat menangkap pola musiman multi-tahun.

Risiko Geopolitik & Eksternal: Model tidak secara eksplisit memasukkan variabel nilai tukar dolar (DXY), suku bunga global, maupun guncangan geopolitik mendadak.

Status Prediksi 2027+: Prediksi untuk tahun 2027 dan seterusnya bersifat scenario-based forecasting berdasarkan asumsi input harga acuan pengguna.

7. Nilai Syariah (Maslahah & Amanah)

Al-‘Adl & Ash-Shidq: Menyajikan data resmi dan galat (error) model secara transparan tanpa manipulasi.

Mitigasi Gharar & Maysir: Mendukung keputusan perencanaan berbasis data terukur untuk sektor riil, bukan spekulasi derivatif.

Hifz al-Mal: Membantu menjaga kehati-hatian fiskal dan efisiensi biaya energi.

8. Kontribusi Anggota Kelompok

Nama Anggota

NIM

Peran

Kontribusi Utama

[Muhammad Waqif Al-Ghifary]

[2410102012]

Penanggung Jawab Data

Pengumpulan data Kepmen ESDM & EIA, pembersihan, kamus data

[Ibnu Hajar]

[2410102013]

Penanggung Jawab Model

Pelatihan train_and_evaluate.py, perbandingan baseline, analisis galat

[Ibnu Hajar]

[2410102013]

Penanggung Jawab Aplikasi

Pengembangan app.py, visualisasi Plotly, fitur upload & deployment

[Muhammad Waqif Al-Ghifary]

[2410102012]

Penanggung Jawab Naskah

Penulisan artikel SINTA, kajian syariah, dan audit konsistensi angka