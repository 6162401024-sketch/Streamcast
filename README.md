# StreamCast: aplikasi peramalan dan simulasi jumlah streaming

Proyek mata kuliah **Analisis Deret Waktu**. StreamCast membantu perusahaan layanan konten digital memahami pola
jumlah streaming harian, membandingkan model deret waktu, meramalkan 7/14/30 hari ke depan, dan mensimulasikan
perubahan kondisi (tren, musiman, efek weekend, viral event, volatilitas termasuk GARCH).

Aplikasi terdiri dari tiga bagian yang saling terhubung:

| Bagian | Isi |
|---|---|
| **A. Analisis data perusahaan** | Pemeriksaan data, eksplorasi pola, Holt, Holt-Winters, ETS, ARIMA, SARIMA, evaluasi (AIC, BIC, MAE, RMSE), diagnostik residual (plot, ACF, Ljung-Box), rekomendasi model, peramalan |
| **B. Simulasi skenario** | Pembangkit deret `X_t = T_t + S_t + W_t + V_t + ε_t`, delapan skenario, semua parameter dapat diubah, GARCH(1,1), random seed |
| **C. Perbandingan** | Data aktual vs simulasi, antarskenario, pengaruh parameter, dan model pada data simulasi |

Dataset: `data/dataset_proyek.xlsx`, **hanya sheet `StreamCast`** (730 observasi harian, 1 Jan 2025 sampai 31 Des 2026).
File Excel asli tidak dimodifikasi; sheet lain pada workbook tidak dibaca.

## Struktur folder

```text
StreamCast/
├── app.py                    # titik masuk Streamlit (navigasi menu)
├── requirements.txt
├── README.md
├── .streamlit/config.toml    # tema tampilan
├── data/
│   └── dataset_proyek.xlsx   # data asli (tidak diubah)
├── modules/                  # logika perhitungan (tanpa Streamlit)
│   ├── config.py             # konstanta, palet warna, nilai bawaan simulator
│   ├── data_processing.py    # membaca sheet, 9 pemeriksaan data, ringkasan statistik, time series split
│   ├── exploratory_analysis.py   # tren, pola mingguan, weekday vs weekend, periode tinggi, fluktuasi, ADF
│   ├── forecasting_models.py     # Holt, Holt-Winters, ETS, ARIMA, SARIMA, diagnostik residual, peramalan
│   ├── model_evaluation.py       # tabel perbandingan, skor multi-kriteria, rekomendasi model
│   ├── simulation.py             # simulator, GARCH(1,1), validasi parameter, 8 skenario, kalibrasi
│   ├── comparison.py             # aktual vs simulasi, antarskenario, what-if, model pada data simulasi
│   ├── plotting.py               # seluruh grafik (matplotlib)
│   └── utils.py                  # format angka/tanggal Indonesia, ekspor CSV/Excel
├── views/                    # halaman antarmuka (satu berkas per menu)
├── scripts/run_analysis.py   # menjalankan seluruh analisis tanpa antarmuka, menyimpan hasil ke outputs/
├── tests/                    # pengujian otomatis (pytest)
└── outputs/                  # hasil run_analysis.py (tabel CSV, grafik PNG, ringkasan_hasil.md, JSON)
```

Pemisahan `modules/` (logika) dan `views/` (antarmuka) membuat seluruh perhitungan dapat diuji tanpa membuka aplikasi.

## Instalasi

Membutuhkan Python 3.10 atau lebih baru (diuji pada 3.12).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Menjalankan aplikasi

```bash
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Untuk menjalankan analisis tanpa antarmuka (menghasilkan seluruh tabel
dan grafik ke folder `outputs/`):

```bash
python scripts/run_analysis.py
```

## Cara menggunakan setiap menu

**1. Dashboard.** Kartu ringkasan (jumlah observasi, tanggal awal/akhir, minimum, maksimum, rata-rata, median,
simpangan baku), hasil pemeriksaan data (klik *Pemeriksaan data*), grafik deret waktu dengan slider rentang tanggal,
tabel data dengan pencarian tanggal, dan tombol unduh CSV.

**2. Analisis Data Aktual.** Enam tab: *Grafik deret waktu*, *Tren* (rata-rata bergulir + garis linear + uji Mann-Kendall),
*Pola mingguan* (rata-rata per hari, weekday vs weekend dengan rumus perubahan weekend), *Periode tinggi* (pilih metode
dan ambang), *Fluktuasi* (simpangan baku bergulir, uji Levene, ARCH-LM, GARCH opsional), serta *Autokorelasi dan
stasioneritas* (ACF/PACF dan uji ADF sebagai panduan memilih d, D, p, q, P, Q).

**3. Pemodelan dan Peramalan.** Urutan kerja dari atas ke bawah:
1. Atur proporsi training (bawaan 80%); pembagian berurutan, tidak diacak, dan tanggalnya ditampilkan.
2. Pilih model dan parameter pada lima tab (Holt, Holt-Winters, ETS, ARIMA, SARIMA). Orde `p, d, q, P, D, Q, s`
   harus bilangan bulat nonnegatif; pengaturan yang tidak sah langsung diberi peringatan.
3. Klik **Estimasi dan bandingkan model**. Hasilnya: tabel `Model | AIC | BIC | MAE | RMSE`, model yang gagal beserta
   alasannya, dan grafik MAE/RMSE.
4. Baca **Rekomendasi model terbaik** (alasan, keterbatasan, rincian skor; bobot kriteria dapat diubah tanpa estimasi ulang).
5. Pilih model pada **Diagnostik residual** untuk melihat plot residual, ACF residual, dan uji Ljung-Box.
6. Pada **Peramalan ke depan** pilih model, horizon (7, 14, 30, atau jumlah hari lain), basis data, lalu unduh CSV.

**4. Simulator.** Pilih skenario 1-8 atau *Kustom*, atur parameter pada enam tab, periksa **Ringkasan input**, lalu klik
**Generate Data**. Tombol *Isi parameter dari data aktual* mengestimasi parameter dari data Excel lewat regresi.

**5. Perbandingan Model dan Skenario.** *Data aktual vs simulasi* (tabel, grafik, interpretasi, eksperimen parameter),
*Antarskenario* (delapan skenario dengan parameter dasar dan seed yang sama), dan *Model pada data simulasi*.

**6. Tentang Aplikasi.** Rancangan, rumus, asumsi, keterbatasan, dan versi library yang terpasang.

Anda juga dapat memakai file Excel lain lewat *Sumber data* di sidebar (harus memiliki sheet `StreamCast` dengan kolom
`Tanggal` dan `Jumlah_Streaming`). Bila file bermasalah, aplikasi menampilkan pesan yang jelas dan menu Simulator tetap dapat dipakai.

## Cara membaca hasil analisis

- **AIC dan BIC** dihitung dari model yang diestimasi pada **data training**: makin kecil makin baik, dengan
  hukuman kompleksitas. **MAE dan RMSE** dihitung pada **data testing**: ukuran kesalahan peramalan. Keduanya menjawab
  pertanyaan berbeda, sehingga model ber-AIC terkecil tidak otomatis meramal terbaik.
- **AIC/BIC tidak sebanding antar-keluarga model** (pemulusan eksponensial menghitung AIC dari jumlah kuadrat galat, ETS dari
  likelihood ruang keadaan, ARIMA/SARIMA dari likelihood deret terdiferensiasi). Aplikasi hanya membandingkan AIC/BIC di dalam
  kelompok yang sama; perbandingan lintas keluarga bertumpu pada MAE/RMSE dan diagnostik residual.
- **Rekomendasi tidak memakai satu ukuran.** Enam kriteria diberi skor 0-1: akurasi testing (bobot 0,35), AIC/BIC dalam
  kelompok (0,15), Ljung-Box (0,20), kemampuan menangkap tren (0,10), pola musiman (0,10), dan kestabilan (0,10). Bila tidak
  ada model yang memenuhi semua kriteria, aplikasi menyebutnya sebagai performa *relatif* terbaik beserta keterbatasannya.
- **Uji Ljung-Box**: H0 residual tidak berautokorelasi, α = 0,05. p-value ≥ 0,05 berarti tidak cukup bukti menolak H0
  (bukan bukti pasti white noise); p-value < 0,05 berarti masih ada autokorelasi.
- **Interval prediksi 95%** hanya mencerminkan ketidakpastian galat model dan menjadi lebar pada horizon panjang.
- **Peramalan ke depan** secara bawaan mengestimasi ulang spesifikasi model terpilih pada seluruh data (training + testing),
  sehingga tanggalnya dimulai tepat sesudah observasi terakhir (1 Jan 2027). Pilihan *Hanya data training* memulai peramalan
  tepat sesudah training sehingga dapat dibandingkan dengan data testing.
- Jumlah streaming adalah data hitungan, sedangkan model menghasilkan desimal. Kolom *Hasil Peramalan* adalah nilai asli
  model; kolom *Dibulatkan* hanya untuk tampilan.

## Cara menjalankan simulasi

1. Buka menu **Simulator**.
2. Pilih skenario (atau *Kustom*). Pengaturan awal mengikuti contoh pada instruksi: n = 365, μ = 12000, tren naik β1 = 5,
   musiman s = 7 dengan A = 1500, σ = 300, efek weekend 20%, seed 123.
3. Ubah parameter pada tab *Tren*, *Musiman*, *Gangguan acak*, *Efek weekend*, *Viral event* (hingga tiga periode), dan
   *Volatilitas* (Konstan, Berubah, atau GARCH dengan ω, α, β).
4. Periksa **Ringkasan input**. Parameter yang tidak valid (mis. tren naik dengan slope negatif, atau GARCH dengan
   α + β ≥ 1) menampilkan pesan galat dan menonaktifkan tombol *Generate Data*.
5. Klik **Generate Data**. Hasil: grafik (viral event ditandai), komponen T, S, W, V, ε terpisah, tabel data, ringkasan
   statistik, serta parameter dan informasi volatilitas. Seed yang sama dengan parameter yang sama selalu menghasilkan deret yang sama
   (ditunjukkan oleh sidik jari MD5 data).

Catatan penting: komponen **musiman** dan **efek weekend** adalah dua mekanisme berbeda. Bila keduanya aktif dengan s = 7,
selisih weekend-weekday yang teramati adalah gabungan keduanya, bergantung pada fase sinus terhadap kalender. Tombol
*Sejajarkan puncak dengan Sabtu* pada tab *Musiman* membuat keduanya saling menguatkan.

## Cara mengunduh hasil

| Apa | Di mana |
|---|---|
| Data aktual (rentang tanggal terpilih) | Dashboard, tombol *Unduh data pada rentang ini (CSV)* |
| Tabel perbandingan model | Pemodelan, di bawah tabel perbandingan (CSV) |
| Hasil peramalan 7/14/30 hari | Pemodelan, bagian *Peramalan ke depan* (CSV) |
| Data simulasi lengkap dengan komponen | Simulator, tab *Tabel data* (CSV dan Excel; Excel memuat sheet Data dan Parameter) |
| Tabel aktual vs simulasi, skenario | Perbandingan (CSV) |
| Grafik | Tombol *Unduh grafik (PNG)* di bawah grafik utama |
| Seluruh hasil sekaligus | `python scripts/run_analysis.py` menulis `outputs/tabel/*.csv`, `outputs/grafik/*.png`, `outputs/ringkasan_hasil.md` |

## Pengujian

```bash
python -m pytest tests -q
```

Cakupan: pembacaan dan validasi data (termasuk file rusak), pembagian training/testing, **tidak adanya kebocoran data**
(mengubah data testing secara ekstrem tidak mengubah estimasi), kelima keluarga model, ketepatan MAE/RMSE (dibandingkan dengan
rumus manual dan scikit-learn), uji Ljung-Box (dibandingkan dengan perhitungan manual), peramalan 7/14/30 hari, delapan
skenario, reproduksi seed, kebenaran rekursi GARCH (varians kondisional dihitung ulang, momen teoretis, dan dipulihkan oleh paket
`arch`), validasi parameter, unduhan, kelengkapan judul/label grafik, serta uji antarmuka otomatis (tanpa browser) dan uji
browser opsional.

## Versi yang diuji

| | Kombinasi baru | Kombinasi lebih lama |
|---|---|---|
| Python | 3.12.3 | 3.12.3 |
| streamlit | 1.68.0 | 1.38.0 |
| pandas / numpy | 3.0.6 / 2.5.4 | 2.2.3 / 1.26.4 |
| scipy / statsmodels | 1.18.1 / 0.15.0 | 1.13.1 / 0.14.4 |
| matplotlib / scikit-learn | 3.11.2 / 1.9.1 | 3.9.2 / 1.5.2 |
| arch (opsional) | 9.0.0 | 7.2.0 |

Seluruh pengujian lolos pada kedua kombinasi (kecuali pengujian browser opsional yang dijalankan pada kombinasi baru).

## Asumsi dan keterbatasan

- Evaluasi memakai satu pembagian berurutan. Peramalan sepanjang seluruh periode testing (puluhan hari) didominasi ekstrapolasi
  tren, sehingga model dengan tren tak teredam dapat meleset bila laju tren berubah. Hasil rekomendasi dapat bergeser antar
  model musiman bila proporsi training diubah (lihat `outputs/tabel/sensitivitas_split.csv`).
- Pada data ini model non-musiman (Holt, ARIMA tanpa komponen musiman) jauh lebih buruk karena pola mingguan sangat kuat.
- p-value pada data harian bersifat indikatif karena autokorelasi. Pola yang terdeteksi bersifat statistik; penyebabnya tidak dapat
  disimpulkan dari data saja (tanggal tinggi belum tentu viral event).
- Kalibrasi simulator dari data aktual adalah pendekatan regresi, bukan klaim bahwa data aktual dibangkitkan oleh model simulasi.
- Pada Holt/Holt-Winters interval prediksi diperoleh lewat simulasi dari model terestimasi dengan seed tetap.

## Pemecahan masalah

- **`ImportError: pyarrow requires NumPy 2.0 or newer`**: versi `numpy` Anda terlalu lama untuk `pyarrow` terbaru.
  Jalankan `pip install -U numpy` (disarankan) atau `pip install "pyarrow<20"`.
- **Port 8501 sudah dipakai**: `streamlit run app.py --server.port 8502`.
- **Pesan "Data aktual tidak dapat diproses"**: buka *Pemeriksaan data* di Dashboard; setiap langkah yang gagal dijelaskan beserta
  cara memperbaikinya. Menu Simulator tetap dapat digunakan.
- **Estimasi SARIMA terasa lama** pada orde atau periode musiman yang besar; turunkan orde atau s. Estimasi ETS otomatis
  membandingkan 18 kombinasi sehingga membutuhkan beberapa detik.
- **Peringatan konvergensi dari statsmodels**: ditampilkan pada bagian *Parameter terestimasi dan catatan estimasi* dan
  menurunkan skor kestabilan model; tidak menghentikan aplikasi.
