# Ringkasan hasil StreamCast (dihasilkan otomatis oleh scripts/run_analysis.py)
## 1. Data aktual
| No | Pemeriksaan | Status | Keterangan |
|---|---|---|---|
| 1 | Membaca sheet StreamCast | Lolos | 730 baris dibaca dari sheet 'StreamCast' (7 sheet pada workbook; hanya StreamCast yang dipakai). |
| 2 | Kolom wajib | Lolos | Kolom Tanggal dan Jumlah_Streaming tersedia. |
| 3 | Tipe tanggal (datetime) | Lolos | Seluruh nilai pada kolom Tanggal berhasil diubah menjadi datetime. |
| 4 | Urutan tanggal | Lolos | Data sudah terurut dari tanggal terawal. |
| 5 | Frekuensi harian | Lolos | Data harian lengkap: 730 hari berurutan tanpa tanggal yang hilang. |
| 6 | Nilai kosong | Lolos | Tidak ada nilai kosong pada kedua kolom. |
| 7 | Tanggal duplikat | Lolos | Tidak ada tanggal duplikat. |
| 8 | Nilai streaming valid | Lolos | Seluruh nilai berupa bilangan bulat positif. |
| 9 | Jumlah observasi | Lolos | 730 observasi, sesuai instruksi proyek (1 Jan 2025 s.d. 31 Des 2026). |

Statistik: n = 730, periode 1 Jan 2025 s.d. 31 Des 2026, minimum 10.617 (20 Jan 2025), maksimum 18.945 (23 Mei 2026), rata-rata 14.451,71, median 14.382,0, simpangan baku 1.718,41.

## 2. Eksplorasi pola
**Tren:** Data menunjukkan kecenderungan **meningkat**: kedua uji (regresi linear dan Mann-Kendall pada rata-rata mingguan) signifikan pada α = 0,05.
- Garis tren linear memiliki slope **+4,99 streaming/hari** (≈ +3.641 streaming atau +28,8% selama 730 hari; p-value < 0,001; R² = 0,376). R² tidak mendekati 1 karena variasi mingguan ikut menyumbang ragam data.
- Uji Mann-Kendall pada 104 rata-rata mingguan: τ = 0,674, p-value < 0,001; kemiringan Theil-Sen ≈ +5,00 streaming/hari.
- Rata-rata tahunan: 2025 = 13.430, 2026 = 15.473 (+15,2%).
- Slope di dalam tiap tahun (2025 = +3,31, 2026 = +3,06 streaming/hari) berbeda dari slope keseluruhan (+4,99): sebagian kenaikan terjadi sebagai perpindahan level antar tahun, bukan hanya kenaikan bertahap, sehingga tren linear tunggal hanya ringkasan kasar.
- Kesimpulan di atas bertumpu pada seluruh observasi, bukan pada satu-dua titik data.

**Pola mingguan (rata-rata per hari)**
| Hari | Rata-rata | Median | Simpangan baku | N hari |
|---|---|---|---|---|
| Senin | 13.083,9 | 13.063,5 | 1.084,2 | 104 |
| Selasa | 13.311,1 | 13.205,0 | 1.139,0 | 104 |
| Rabu | 13.587,3 | 13.375,0 | 1.119,6 | 105 |
| Kamis | 13.957,4 | 13.883,0 | 1.245,1 | 105 |
| Jumat | 15.006,4 | 14.787,5 | 1.245,9 | 104 |
| Sabtu | 16.380,8 | 16.079,0 | 1.371,1 | 104 |
| Minggu | 15.848,1 | 15.578,0 | 1.383,2 | 104 |

**Weekday vs weekend**
- Rata-rata streaming weekday **13.789,2** (n = 522 hari) dan weekend **16.114,5** (n = 208 hari). Selisihnya +2.325,3 streaming, yaitu weekend lebih tinggi 16,86% dibanding weekday (perubahan weekend = +16,86%).
- Uji t Welch: t = 20,49, p-value < 0,001 -> perbedaan signifikan pada α = 0,05. (p-value bersifat indikatif karena data harian berautokorelasi.)
- Dengan tren dikendalikan (nilai dibagi rata-rata bergulir 7 hari), weekend berada pada 111,5% dan weekday pada 95,4% dari rata-rata mingguan, sehingga arah perbedaan tidak disebabkan oleh tren.
- Catatan: Jumat (weekday) termasuk tiga hari tertinggi sehingga aktivitas mulai meningkat menjelang akhir pekan.

**Periode tinggi (z-score residual >= 2,5)**
| Tanggal | Hari | Jumlah streaming | Skor |
|---|---|---|---|
| 23 Mei 2026 | Sabtu | 18.945 | 2,97 |

**Periode tinggi (MA-7 terhadap tren, z >= 2)**
| Mulai | Selesai | Durasi (hari) | Hari terdeteksi | Rata-rata streaming | Puncak | Tanggal puncak |
|---|---|---|---|---|---|---|
| 22 Mei 2026 | 24 Mei 2026 | 3 | 3 | 17.591 | 18.945 | 23 Mei 2026 |
| 26 Mei 2026 | 26 Mei 2026 | 1 | 1 | 15.130 | 15.130 | 26 Mei 2026 |

**Fluktuasi**
- Simpangan baku seluruh data 1.718,4 atau 11,9% dari rata-rata (koefisien variasi). Simpangan baku bergulir 28 hari pada data mentah berkisar 1.047 hingga 1.676.
- Pada residual (tren dan pola mingguan dikeluarkan), simpangan baku bergulir berkisar 323-590 (rasio maks/min = 1,82); fluktuasi acaknya **cukup bervariasi** menurut aturan praktis rasio < 1,5 stabil dan > 2,5 sangat bervariasi.
- Uji Levene paruh pertama vs kedua: p-value 0,3419 -> ragam residual tidak berbeda signifikan.
- Uji ARCH-LM (5 lag) pada residual: p-value 0,0029 -> ada indikasi pengelompokan volatilitas (efek ARCH/GARCH).

**Uji ADF**
| Transformasi | Statistik ADF | p-value | Kesimpulan (α = 0,05) |
|---|---|---|---|
| Level (tanpa diferensiasi) | -1,957 | 0,3058 | Belum stasioner (H0 akar unit tidak ditolak) |
| Diferensiasi biasa (d = 1) | -10,629 | < 0,001 | Stasioner (H0 akar unit ditolak) |
| Diferensiasi musiman (D = 1, lag 7) | -8,172 | < 0,001 | Stasioner (H0 akar unit ditolak) |
| d = 1 dan D = 1 (lag 7) | -10,312 | < 0,001 | Stasioner (H0 akar unit ditolak) |

## 3. Pemodelan
Training 1 Jan 2025 s.d. 7 Agu 2026 (584 hari); testing 8 Agu 2026 s.d. 31 Des 2026 (146 hari).

| Model | Status | AIC | BIC | MAE | RMSE | Kelompok AIC/BIC | Ljung-Box p | ACF residual lag 7 | MAE 7 hari | MAE 30 hari |
|---|---|---|---|---|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 8.349,1 | 8.366,6 | 1.291,9 | 1.475,8 | A: Pemulusan eksponensial (AIC berbasis SSE) | < 0,001 | 0,868 | 1.231,3 | 1.313,4 |
| Holt-Winters musiman aditif (s=7) | Sukses | 7.158,1 | 7.206,2 | 397,6 | 499,6 | A: Pemulusan eksponensial (AIC berbasis SSE) | 0,0158 | -0,056 | 257,9 | 388,1 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 7.120,5 | 7.168,5 | 397,7 | 493,0 | A: Pemulusan eksponensial (AIC berbasis SSE) | 0,0047 | -0,045 | 241,6 | 367,2 |
| ARIMA(1,1,1) | Sukses | 9.907,5 | 9.920,6 | 1.333,2 | 1.481,1 | C: ARIMA/SARIMA (d=1, D=0) | < 0,001 | 0,803 | 1.225,3 | 1.311,2 |
| SARIMA(1,1,1)(1,1,1)[7] | Sukses | 8.723,3 | 8.745,1 | 636,0 | 760,1 | C: ARIMA/SARIMA (d=1, D=1, s=7) | 0,0116 | -0,007 | 242,2 | 407,7 |
| ETS(A,N,M) | Sukses | 8.808,6 | 8.856,7 | 413,1 | 513,6 | B: ETS (likelihood ruang keadaan) | 0,0035 | -0,047 | 239,2 | 371,5 |

**Skor rekomendasi**
| Model | Akurasi testing (MAE, RMSE) | AIC/BIC (dalam kelompok sebanding) | Diagnostik residual (Ljung-Box) | Menangkap tren | Menangkap pola musiman | Kestabilan model | Skor gabungan |
|---|---|---|---|---|---|---|---|
| Holt-Winters musiman aditif (s=7) | 0,99 | 0,50 | 0,50 | 1,00 | 1,00 | 1,00 | 0,82 |
| Holt-Winters musiman multiplikatif (s=7) | 1,00 | 1,00 | 0,00 | 1,00 | 1,00 | 1,00 | 0,80 |
| ETS(A,N,M) | 0,96 | 0,50 | 0,00 | 1,00 | 1,00 | 1,00 | 0,71 |
| SARIMA(1,1,1)(1,1,1)[7] | 0,64 | 0,50 | 0,50 | 0,50 | 1,00 | 1,00 | 0,65 |
| ARIMA(1,1,1) | 0,32 | 0,50 | 0,00 | 1,00 | 0,00 | 1,00 | 0,39 |
| Holt (tren aditif) | 0,32 | 0,00 | 0,00 | 1,00 | 0,00 | 1,00 | 0,31 |

**Rekomendasi**

**Holt-Winters musiman aditif (s=7)** memiliki skor gabungan tertinggi (0,82 dari 1,00), tetapi belum memenuhi seluruh kriteria. Ini adalah model dengan performa **relatif** terbaik di antara yang dibandingkan, bukan pernyataan bahwa model sudah memadai.
- Kesalahan peramalan pada data testing: MAE 397,6 (peringkat 1 dari 6) dan RMSE 499,6 (peringkat 2 dari 6).
- AIC 7.158,1 dan BIC 7.206,2 berada pada peringkat 2 dan 2 dari 3 model dalam kelompok yang sebanding (Pemulusan eksponensial (AIC berbasis SSE)).
- Tidak ada tren yang tersisa pada residual training (p-value 0,7905), sehingga tren data tertangkap.
- Pola mingguan tertangkap: ACF residual pada lag 7 = -0,056, di dalam batas ±0,081.
- Estimasi stabil: konvergen tanpa peringatan dan hasil peramalan berada pada rentang wajar.
- Keterbatasan: Uji Ljung-Box (lag 14) memberi p-value 0,0158: residual masih menunjukkan autokorelasi, sehingga struktur data belum tertangkap sepenuhnya.
- Catatan: Model dengan RMSE testing terkecil adalah Holt-Winters musiman multiplikatif (s=7) (RMSE 493,0), tetapi Holt-Winters musiman aditif (s=7) unggul pada skor gabungan karena mempertimbangkan diagnostik residual, tren, pola musiman, dan kestabilan.

**ETS: perbandingan kombinasi (urut AICc)**
| Model | Status | AICc | AIC | BIC | MAE | RMSE |
|---|---|---|---|---|---|---|
| ETS(A,N,M) | Sukses | 8.809,0 | 8.808,6 | 8.856,7 | 413,1 | 513,6 |
| ETS(A,Ad,M) | Sukses | 8.809,3 | 8.808,6 | 8.869,7 | 411,5 | 511,6 |
| ETS(A,A,M) | Sukses | 8.822,2 | 8.821,6 | 8.878,4 | 384,6 | 482,0 |
| ETS(M,N,M) | Sukses | 8.828,8 | 8.828,4 | 8.876,4 | 414,2 | 514,5 |
| ETS(M,Ad,M) | Sukses | 8.829,6 | 8.828,8 | 8.890,0 | 414,4 | 514,8 |
| ETS(M,A,M) | Sukses | 8.835,1 | 8.834,4 | 8.891,2 | 396,7 | 494,8 |
| ETS(A,Ad,A) | Sukses | 8.885,7 | 8.884,9 | 8.946,1 | 424,2 | 533,2 |
| ETS(A,N,A) | Sukses | 8.886,2 | 8.885,7 | 8.933,8 | 430,6 | 540,0 |
| ETS(A,A,A) | Sukses | 8.889,9 | 8.889,2 | 8.946,0 | 407,6 | 513,8 |
| ETS(M,A,A) | Sukses | 8.916,0 | 8.915,4 | 8.972,2 | 762,9 | 895,8 |
| ETS(M,N,A) | Sukses | 8.918,7 | 8.918,3 | 8.966,3 | 432,7 | 543,0 |
| ETS(M,Ad,A) | Sukses | 8.919,8 | 8.919,1 | 8.980,3 | 431,0 | 541,3 |
| ETS(M,A,N) | Sukses | 9.992,0 | 9.991,9 | 10.013,7 | 1.286,4 | 1.501,4 |
| ETS(M,Ad,N) | Sukses | 9.994,1 | 9.994,0 | 10.020,2 | 1.288,6 | 1.468,0 |
| ETS(A,Ad,N) | Sukses | 9.997,6 | 9.997,5 | 10.023,7 | 1.287,7 | 1.468,5 |
| ETS(A,A,N) | Sukses | 10.001,2 | 10.001,1 | 10.023,0 | 1.285,6 | 1.563,7 |
| ETS(M,N,N) | Sukses | 10.012,8 | 10.012,8 | 10.025,9 | 1.331,6 | 1.480,0 |
| ETS(A,N,N) | Sukses | 10.017,6 | 10.017,5 | 10.030,7 | 1.331,8 | 1.480,2 |

**Ljung-Box ARIMA(1,1,1)** (lag 14, derajat kebebasan 12): Q = 1.346,850, p-value < 0,001. p-value < 0,001 < 0.05: H0 ditolak, residual masih memiliki autokorelasi yang signifikan; model belum menangkap seluruh struktur dependensi data.

**Ljung-Box SARIMA(1,1,1)(1,1,1)[7]** (lag 14, derajat kebebasan 10): Q = 22,768, p-value 0,0116. p-value 0,0116 < 0.05: H0 ditolak, residual masih memiliki autokorelasi yang signifikan; model belum menangkap seluruh struktur dependensi data.

**Sensitivitas terhadap proporsi training**
| Training (%) | N training | N testing | Rekomendasi | RMSE terkecil | RMSE |
|---|---|---|---|---|---|
| 70 | 511 | 219 | ETS(A,N,M) | ETS(A,N,M) | 536,8 |
| 80 | 584 | 146 | Holt-Winters musiman aditif (s=7) | Holt-Winters musiman multiplikatif (s=7) | 493,0 |
| 90 | 657 | 73 | ETS(A,Ad,M) | ETS(A,Ad,M) | 522,7 |

## 4. Peramalan ke depan (model rekomendasi, estimasi pada seluruh data)
| Tanggal | Hasil Peramalan | Dibulatkan | Batas bawah 95% | Batas atas 95% |
|---|---|---|---|---|
| 1 Jan 2027 | 16.352,04 | 16.352 | 15.373,9 | 17.196,1 |
| 2 Jan 2027 | 18.014,73 | 18.015 | 17.034,7 | 18.893,1 |
| 3 Jan 2027 | 17.398,30 | 17.398 | 16.517,4 | 18.337,8 |
| 4 Jan 2027 | 14.203,80 | 14.204 | 13.273,9 | 15.122,8 |
| 5 Jan 2027 | 14.579,46 | 14.579 | 13.642,7 | 15.549,0 |
| 6 Jan 2027 | 14.713,25 | 14.713 | 13.719,3 | 15.668,0 |
| 7 Jan 2027 | 15.154,50 | 15.154 | 14.093,0 | 16.177,0 |

Rata-rata peramalan: 7 hari = 15.773,7, 14 hari = 15.780,7, 30 hari = 15.890,9.

## 5. Simulasi (parameter dasar: n = 365, μ = 12000, β1 = 5, s = 7, A = 1500, σ = 300, weekend 20%, seed 123)
| Skenario | Nama | Rata-rata | Simpangan baku | Minimum | Maksimum | Slope tren (per hari) |
|---|---|---|---|---|---|---|
| 1 | Tanpa tren dan tanpa musiman | 12.014,47 | 294,48 | 11.144,59 | 12.788,68 | -0,11 |
| 2 | Dengan tren | 12.929,47 | 593,60 | 11.442,76 | 14.344,78 | 4,89 |
| 3 | Dengan musiman | 12.017,68 | 1.088,98 | 9.950,30 | 13.961,43 | -0,20 |
| 4 | Dengan tren dan musiman | 12.932,68 | 1.200,75 | 10.139,83 | 15.592,75 | 4,80 |
| 5 | Dengan efek weekend | 13.668,66 | 1.163,05 | 10.345,64 | 16.436,88 | 5,08 |
| 6 | Dengan viral event | 13.055,09 | 1.473,61 | 10.139,83 | 21.256,10 | 4,47 |
| 7 | Dengan volatilitas berubah | 12.931,00 | 1.261,14 | 9.769,36 | 16.593,80 | 4,76 |
| 8 | Dengan GARCH(1,1) | 12.931,90 | 1.197,39 | 10.244,68 | 15.647,32 | 4,83 |

| Skenario | Fluktuasi (SD setelah tren) | Weekend nominal (%) | Weekend vs weekday (%) | Dampak viral (total streaming) | σ_t maks / min | Klaster volatilitas (ACF ε²) |
|---|---|---|---|---|---|---|
| 1 | 295 | 0,0 | 0,6 | 0 | 1,00 | -0,007 |
| 2 | 295 | 0,0 | 0,6 | 0 | 1,00 | -0,007 |
| 3 | 1.090 | 0,0 | -11,3 | 0 | 1,00 | -0,007 |
| 4 | 1.090 | 0,0 | -10,6 | 0 | 1,00 | -0,007 |
| 5 | 1.033 | 20,0 | 8,8 | 0 | 1,00 | -0,007 |
| 6 | 1.398 | 0,0 | -10,6 | 44.678 | 1,00 | -0,007 |
| 7 | 1.158 | 0,0 | -10,2 | 0 | 3,00 | 0,285 |
| 8 | 1.085 | 0,0 | -10,5 | 0 | 2,29 | 0,135 |

**Interpretasi**
- **Rata-rata streaming tertinggi**: Skenario 5 (Dengan efek weekend) sebesar 13.669; terendah: Skenario 1 (Tanpa tren dan tanpa musiman) (12.014).
- **Fluktuasi terbesar** (simpangan baku setelah tren dikeluarkan): Skenario 6 (Dengan viral event) (1.398); terkecil: Skenario 1 (Tanpa tren dan tanpa musiman) (295).
- **Tren pertumbuhan terkuat** (slope regresi): Skenario 5 (Dengan efek weekend) (+5,08/hari). Skenario bertren memakai β1 yang sama, sehingga selisih slope antar skenario hanya 12,8%: perbedaan kecil berasal dari variasi acak serta komponen lain (weekend, viral) yang sedikit menggeser kemiringan.
- **Perbedaan weekday-weekend terbesar (teramati)**: Skenario 3 (Dengan musiman) (-11,3%). Skenario ini tidak mengaktifkan efek weekend; selisih tersebut berasal dari fase komponen musiman s = 7 terhadap kalender (puncak/lembah sinus tidak selalu jatuh pada hari kerja), bukan dari W_t.
- **Dampak viral event**: Skenario 6 (Dengan viral event) menambah +44.678 streaming (+0,94% dari total deret).
- **Dampak volatilitas**: Skenario 7 (Dengan volatilitas berubah) memiliki rasio σ_t maks/min 3,00; autokorelasi ε² lag-1 = 0,285 (nilai positif menandakan pengelompokan volatilitas).

**Pengaruh parameter pada skenario 6 dan 8**
- **Tren (β1 = 5,00)**: level bergeser +1.820 streaming selama 365 hari (+15,2% dari μ). Slope yang lebih besar menaikkan rata-rata dan memperbesar ragam total, tetapi tidak mengubah fluktuasi acak harian.
- **Musiman (A = 1.500, s = 7)**: selisih puncak ke lembah siklus = 2A = 3.000 streaming (25,0% dari μ). Rata-rata satu siklus = -0,000000 sehingga amplitudo menambah ragam, bukan rata-rata. Kontribusi ragamnya ≈ A²/2 = 1.125.000.
- **Noise (σ = 300)**: ≈ 2,5% dari μ. Makin besar σ, makin kuat fluktuasi acak dan makin sulit pola tren/musiman terlihat; simpangan baku noise sampel = 294,5.
- **Viral event**: 1 periode; tambahan streaming total +44.678 (+0,94% dari total deret), dengan lonjakan harian tertinggi +7.121. Event menaikkan nilai maksimum dan simpangan baku, serta dapat menggeser rata-rata keseluruhan.
- **GARCH(1,1) (ω = 4.500,0, α = 0,10, β = 0,85)**: σ_t berubah antara 200 dan 458 (σ tak bersyarat ≈ 300). Autokorelasi ε² lag-1 = 0,135 menunjukkan pengelompokan volatilitas: gangguan besar cenderung diikuti gangguan besar.

## 6. Data aktual vs simulasi terkalibrasi
Kalibrasi regresi: μ = 12.106,0, β1 = 5,014, A = 860,6, fase = 1,57 hari, weekend = 12,92%, σ = 652,8 (R² = 0,856).

| Ukuran | Aktual | Simulasi | Selisih | Selisih (%) |
|---|---|---|---|---|
| Jumlah observasi | 730 | 730 | 0 | - |
| Rata-rata | 14.451,7 | 14.450,8 | -0,9 | -0,0% |
| Median | 14.382,0 | 14.381,5 | -0,5 | -0,0% |
| Simpangan baku | 1.718,4 | 1.733,3 | 14,9 | +0,9% |
| Minimum | 10.617,0 | 9.921,4 | -695,6 | -6,6% |
| Maksimum | 18.945,0 | 18.837,0 | -108,0 | -0,6% |
| Tren: slope regresi (streaming/hari) | 4,99 | 5,04 | 0,04 | - |
| Tren: perubahan total selama periode (%) | 28,8 | 29,1 | 0,3 | - |
| Pola mingguan: ragam dijelaskan hari-dalam-minggu (0-1) | 0,791 | 0,768 | -0,023 | - |
| Pola mingguan: rentang rata-rata antar hari (%) | 22,8 | 23,7 | 0,9 | - |
| Fluktuasi: simpangan baku setelah tren dikeluarkan | 1.358,7 | 1.370,9 | 12,2 | +0,9% |
| Fluktuasi: SD residual (tren dan pola mingguan dikeluarkan) | 621,3 | 660,3 | 39,1 | +6,3% |
| Fluktuasi: rata-rata simpangan baku bergulir 30 hari | 1.298,4 | 1.386,9 | 88,5 | +6,8% |
| Rata-rata weekday | 13.789,2 | 13.791,8 | 2,7 | +0,0% |
| Rata-rata weekend | 16.114,5 | 16.104,6 | -9,9 | -0,1% |
| Perubahan weekend terhadap weekday (%) | 16,9 | 16,8 | -0,1 | - |

## 7. Model pada data simulasi

**Skenario 1 (Tanpa tren dan tanpa musiman)**: rekomendasi Holt (tren aditif)
| Model | Status | MAE | RMSE | RMSE vs sinyal sebenarnya | Ljung-Box p |
|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 251,8 | 308,2 | 43,5 | 0,5892 |
| Holt-Winters musiman aditif (s=7) | Sukses | 262,3 | 319,6 | 74,9 | 0,4612 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 262,2 | 319,5 | 74,6 | 0,4610 |
| ETS(A,A,A) | Sukses | 285,3 | 346,1 | 150,7 | 0,8856 |
| ARIMA(1,1,1) | Peringatan | 239,9 | 300,6 | 9,0 | 0,6269 |
| SARIMA(1,1,1)(1,1,1)[7] | Peringatan | 260,3 | 318,0 | 73,0 | 0,2582 |

**Skenario 4 (Dengan tren dan musiman)**: rekomendasi Holt-Winters musiman aditif (s=7)
| Model | Status | MAE | RMSE | RMSE vs sinyal sebenarnya | Ljung-Box p |
|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 1.436,4 | 1.788,4 | 1.744,0 | < 0,001 |
| Holt-Winters musiman aditif (s=7) | Sukses | 262,3 | 319,6 | 74,9 | 0,4612 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 269,6 | 327,1 | 97,6 | 0,3474 |
| ETS(A,A,A) | Sukses | 310,0 | 386,3 | 256,6 | < 0,001 |
| ARIMA(1,1,1) | Sukses | 1.271,1 | 1.626,0 | 1.580,4 | < 0,001 |
| SARIMA(1,1,1)(1,1,1)[7] | Peringatan | 260,3 | 318,1 | 73,5 | 0,2366 |

**Skenario 5 (Dengan efek weekend)**: rekomendasi Holt-Winters musiman multiplikatif (s=7)
| Model | Status | MAE | RMSE | RMSE vs sinyal sebenarnya | Ljung-Box p |
|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 919,3 | 1.097,1 | 1.009,1 | < 0,001 |
| Holt-Winters musiman aditif (s=7) | Sukses | 273,8 | 331,3 | 82,7 | 0,4361 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 268,5 | 326,3 | 94,9 | 0,3332 |
| ETS(A,A,A) | Sukses | 304,3 | 374,9 | 233,8 | 0,0024 |
| ARIMA(1,1,1) | Sukses | 1.021,6 | 1.163,9 | 1.072,7 | < 0,001 |
| SARIMA(1,1,1)(1,1,1)[7] | Peringatan | 265,1 | 321,4 | 69,5 | 0,3253 |

**Skenario 6 (Dengan viral event)**: rekomendasi Holt-Winters musiman aditif (s=7)
| Model | Status | MAE | RMSE | RMSE vs sinyal sebenarnya | Ljung-Box p |
|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 1.435,5 | 1.787,7 | 1.743,2 | < 0,001 |
| Holt-Winters musiman aditif (s=7) | Sukses | 275,3 | 350,4 | 189,3 | < 0,001 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 448,1 | 551,3 | 433,6 | < 0,001 |
| ETS(A,A,A) | Sukses | 555,6 | 668,8 | 578,9 | < 0,001 |
| ARIMA(1,1,1) | Sukses | 1.367,3 | 1.727,6 | 1.682,8 | < 0,001 |
| SARIMA(1,1,1)(1,1,1)[7] | Peringatan | 639,9 | 744,4 | 708,3 | 0,0467 |

**Skenario 8 (Dengan GARCH(1,1))**: rekomendasi Holt-Winters musiman aditif (s=7)
| Model | Status | MAE | RMSE | RMSE vs sinyal sebenarnya | Ljung-Box p |
|---|---|---|---|---|---|
| Holt (tren aditif) | Sukses | 1.502,4 | 1.848,9 | 1.805,6 | < 0,001 |
| Holt-Winters musiman aditif (s=7) | Sukses | 253,8 | 312,6 | 73,0 | 0,6897 |
| Holt-Winters musiman multiplikatif (s=7) | Sukses | 260,7 | 320,7 | 94,2 | 0,3777 |
| ETS(A,A,A) | Sukses | 292,2 | 368,6 | 231,6 | < 0,001 |
| ARIMA(1,1,1) | Sukses | 1.310,6 | 1.668,1 | 1.624,3 | < 0,001 |
| SARIMA(1,1,1)(1,1,1)[7] | Peringatan | 252,0 | 311,5 | 72,7 | 0,3946 |
