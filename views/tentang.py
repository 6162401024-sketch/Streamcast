"""Halaman Tentang Aplikasi: rancangan, metode, asumsi, dan keterbatasan."""
from __future__ import annotations

import platform

import pandas as pd
import streamlit as st

from modules import config as cfg
from modules import model_evaluation as me
from modules import simulation as sim

from . import common
from .common import AppContext, page_header


def _versions() -> pd.DataFrame:
    rows = [("Python", platform.python_version())]
    for name, mod in [("Streamlit", "streamlit"), ("pandas", "pandas"), ("numpy", "numpy"), ("scipy", "scipy"),
                      ("statsmodels", "statsmodels"), ("matplotlib", "matplotlib"), ("scikit-learn", "sklearn"),
                      ("arch (opsional)", "arch"), ("openpyxl", "openpyxl")]:
        try:
            m = __import__(mod)
            rows.append((name, getattr(m, "__version__", "?")))
        except Exception:
            rows.append((name, "tidak terpasang"))
    return pd.DataFrame(rows, columns=["Library", "Versi"])


def render(ctx: AppContext) -> None:
    page_header("Tentang aplikasi",
                "StreamCast membantu perusahaan layanan konten digital memahami pola jumlah streaming harian, "
                "membandingkan model deret waktu, meramalkan beberapa hari ke depan, dan mensimulasikan perubahan "
                "kondisi. Halaman ini merangkum rancangan, metode, asumsi, dan keterbatasannya.")

    st.markdown("## Alur kerja")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**A. Analisis data perusahaan**  \nBaca sheet StreamCast, periksa data, eksplorasi pola, bangun dan "
                "bandingkan model, pilih yang paling sesuai, lalu ramalkan.")
    c2.markdown("**B. Simulasi skenario**  \nBangkitkan deret dari komponen yang diatur pengguna untuk mempelajari "
                "pengaruh tren, musiman, weekend, viral event, dan volatilitas.")
    c3.markdown("**C. Perbandingan**  \nHubungkan keduanya: aktual vs simulasi, antarskenario, dan kinerja model pada "
                "data simulasi.")

    st.markdown("## Struktur menu")
    st.dataframe(pd.DataFrame({
        "Menu": common.MENU,
        "Fungsi": ["Ringkasan statistik, pemeriksaan data, grafik, dan tabel data aktual",
                   "Tren, pola mingguan, weekday vs weekend, periode tinggi, fluktuasi, ACF/PACF dan ADF",
                   "Split training/testing, lima keluarga model, evaluasi, rekomendasi, diagnostik residual, peramalan",
                   "Delapan skenario dan semua parameter simulasi, ringkasan input, Generate Data, unduhan",
                   "Aktual vs simulasi, antarskenario, pengaruh parameter, model pada data simulasi",
                   "Rancangan, metode, asumsi, dan keterbatasan"]}), hide_index=True)

    with st.expander("Pemeriksaan dan pengolahan data", expanded=False):
        st.markdown(
            "Hanya sheet **StreamCast** yang dibaca. Aplikasi memeriksa: keberadaan sheet dan kolom, tipe tanggal, "
            "urutan, frekuensi harian (tanpa tanggal hilang), nilai kosong, tanggal duplikat, nilai streaming tidak "
            "valid (negatif, bukan angka, nol, desimal), dan jumlah observasi. Nilai aktual tidak pernah diubah atau "
            "diisi otomatis; bila ada masalah, pesan yang jelas ditampilkan dan analisis dihentikan untuk data tersebut.")

    st.markdown("## Metode analisis dan model")
    with st.expander("Eksplorasi pola (Bagian A)"):
        st.markdown(
            "- **Tren:** regresi linear terhadap waktu dan uji Mann-Kendall pada rata-rata mingguan (menghilangkan pola "
            "mingguan), dengan rata-rata bergulir untuk visualisasi. Simpulan tidak diambil dari satu-dua titik data.\n"
            "- **Pola mingguan (s = 7):** rata-rata per hari dan uji Kruskal-Wallis pada data tanpa tren.\n"
            "- **Weekday vs weekend:** selisih rata-rata, perubahan persen, uji t Welch, dan ukuran yang mengendalikan tren.\n"
            "- **Periode tinggi:** z-score residual (tren dan pola mingguan dikeluarkan), MA-7 terhadap tren, z-score, IQR, "
            "atau persentil; hasilnya bukan bukti viral event.\n"
            "- **Fluktuasi:** simpangan baku bergulir, uji Levene, dan uji ARCH-LM.")
        st.latex(r"\text{Perubahan Weekend}=\frac{\bar X_{weekend}-\bar X_{weekday}}{\bar X_{weekday}}\times100\%")
    with st.expander("Model deret waktu"):
        st.markdown("**Holt** (level dan tren) dan **Holt-Winters** (ditambah musiman aditif atau multiplikatif):")
        st.latex(r"\ell_t=\alpha(y_t-s_{t-m})+(1-\alpha)(\ell_{t-1}+b_{t-1}),\quad "
                 r"b_t=\beta(\ell_t-\ell_{t-1})+(1-\beta)b_{t-1},\quad \hat y_{t+h}=\ell_t+h\,b_t+s_{t+h-m}")
        st.markdown("**ETS(Error, Trend, Seasonal)** adalah bentuk ruang keadaan dari keluarga pemulusan eksponensial; "
                    "kombinasi komponen aditif dan multiplikatif dibandingkan dengan AICc pada data training.")
        st.markdown("**ARIMA(p, d, q)** dan **SARIMA(p, d, q)(P, D, Q)s**:")
        st.latex(r"\phi(B)\,\Phi(B^s)\,(1-B)^d(1-B^s)^D\,y_t=\theta(B)\,\Theta(B^s)\,\varepsilon_t")
        st.markdown("Pada SARIMA, komponen musiman wajib aktif (P, D, atau Q > 0). Bila d + D ≥ 1, konstanta "
                    "tereliminasi oleh diferensiasi sehingga hanya drift (tren linear) yang dapat ditambahkan.")
    with st.expander("Pembagian data, evaluasi, dan pemilihan model"):
        st.markdown(
            "Data dibagi **berurutan** (80% training, 20% testing; dapat diubah). Estimasi hanya memakai data training, "
            "dan fungsi estimasi tidak menerima data testing sehingga kebocoran data tidak mungkin terjadi. Seluruh "
            "model dibandingkan pada periode testing yang sama.")
        st.latex(r"MAE=\frac1n\sum_{t=1}^{n}|X_t-\hat X_t|,\qquad RMSE=\sqrt{\frac1n\sum_{t=1}^{n}(X_t-\hat X_t)^2}")
        st.latex(r"AIC=-2\ell+2k,\qquad BIC=-2\ell+k\ln n,\qquad Q=n(n+2)\sum_{k=1}^{L}\frac{\hat\rho_k^2}{n-k}")
        st.markdown(
            "AIC/BIC (training) menilai kecocokan dengan hukuman kompleksitas; MAE/RMSE (testing) menilai galat "
            "peramalan. AIC/BIC antar-keluarga model tidak sebanding langsung karena cara hitung likelihood berbeda, "
            "sehingga dibandingkan hanya dalam kelompok yang sama. Uji Ljung-Box (H0: residual tidak berautokorelasi, "
            "α = 0,05) memeriksa sisa autokorelasi; satu uji tidak cukup untuk menyatakan white noise.")
        w = me.WEIGHTS_DEFAULT
        st.markdown("**Rekomendasi tidak memakai satu ukuran.** Enam kriteria diberi skor 0-1 lalu digabung "
                    "(bobot dapat diubah pada halaman Pemodelan):")
        st.dataframe(pd.DataFrame({"Kriteria": [me.WEIGHT_LABELS[k] for k in w], "Bobot bawaan": [w[k] for k in w]}),
                     hide_index=True)
    with st.expander("Metode simulasi (Bagian B)"):
        st.latex(r"X_t=T_t+S_t+W_t+V_t+\varepsilon_t")
        st.markdown(
            "- **Tren:** T_t = μ + β1·t (β0 = μ, t = 1..n); tren naik mewajibkan β1 > 0, turun mewajibkan β1 < 0.\n"
            "- **Musiman:** S_t = A·sin(2π(t − φ)/s); rata-rata satu siklus nol. Fase φ = 0 sesuai rumus; fase dapat "
            "digeser agar puncak jatuh pada Sabtu.\n"
            "- **Efek weekend:** W_t = (p/100)·T_t pada Sabtu/Minggu. Ini mekanisme berbeda dari musiman: musiman "
            "adalah siklus halus, efek weekend adalah perubahan khusus dua hari kalender.\n"
            "- **Viral event:** V_t = (q/100)·(T_t + S_t + W_t) selama periode kejadian (hingga tiga periode).\n"
            "- **Volatilitas:** konstan (σ_t = σ), berubah (σ_t = σ × pengali pada periode tertentu atau selama viral "
            "event), atau GARCH(1,1).\n"
            "- **Reproduksi:** seluruh skenario memakai aliran acak yang sama untuk seed yang sama (`numpy.random.default_rng`).")
        st.latex(r"\sigma_t^2=\omega+\alpha\,\varepsilon_{t-1}^2+\beta\,\sigma_{t-1}^2,\quad \omega>0,\ \alpha\ge0,\ \beta\ge0,\ \alpha+\beta<1")
        st.markdown("Varians awal GARCH adalah varians tak bersyarat ω/(1 − α − β). Parameter yang tidak memenuhi syarat "
                    "menghasilkan peringatan dan simulasi tidak dijalankan.")
        st.dataframe(pd.DataFrame({
            "Skenario": [f"{i}. {s['nama']}" for i, s in sim.SCENARIOS.items()],
            "Komponen aktif": [", ".join(x for x, on in [("tren", s["trend"]), ("musiman", s["seasonal"]),
                                                          ("weekend", s["weekend"]), ("viral", s["viral"])] if on)
                               or "tidak ada" for s in sim.SCENARIOS.values()],
            "Volatilitas": [{"constant": "konstan", "changing": "berubah", "garch": "GARCH(1,1)"}[s["volatility"]]
                            for s in sim.SCENARIOS.values()]}), hide_index=True)
    with st.expander("Metode perbandingan (Bagian C)"):
        st.markdown(
            "- **Aktual vs simulasi:** rata-rata, median, simpangan baku, minimum, maksimum, tren, pola mingguan, "
            "fluktuasi, dan selisih weekday-weekend. Parameter simulasi dapat dikalibrasi dari data aktual melalui "
            "regresi OLS (pendekatan, bukan klaim bahwa data aktual dibangkitkan oleh model simulasi).\n"
            "- **Antarskenario:** delapan skenario dengan parameter dasar dan seed yang sama; interpretasi dihitung "
            "dari hasil yang dijalankan.\n"
            "- **Model pada data simulasi:** prosedur yang sama dengan data aktual; karena sinyal sebenarnya diketahui, "
            "RMSE terhadap sinyal tanpa noise ikut dilaporkan.")

    st.markdown("## Asumsi dan keterbatasan")
    st.markdown(
        "- Evaluasi memakai satu pembagian berurutan; peramalan sepanjang seluruh periode testing (puluhan hari) "
        "didominasi ekstrapolasi tren, sehingga model dengan tren tak teredam dapat meleset bila laju tren berubah.\n"
        "- Interval prediksi hanya mencerminkan ketidakpastian galat model (untuk Holt/Holt-Winters melalui simulasi "
        "dengan seed tetap), bukan ketidakpastian pemilihan model, dan menjadi sangat lebar pada horizon panjang.\n"
        "- p-value pada data harian bersifat indikatif karena autokorelasi; keputusan tidak bertumpu pada satu uji.\n"
        "- Jumlah streaming adalah data hitungan, tetapi model menghasilkan nilai desimal; pembulatan hanya untuk tampilan.\n"
        "- Pola yang terdeteksi bersifat statistik; penyebabnya (kampanye, rilis konten) tidak dapat disimpulkan dari data saja.\n"
        "- Kalibrasi simulasi memisahkan efek weekend dari musiman sehingga angkanya dapat berbeda dari selisih mentah.")

    st.markdown("## Lingkungan")
    st.dataframe(_versions(), hide_index=True)
    st.caption(f"Sumber data aktif: {ctx.source_label}. Periode musiman bawaan s = {cfg.SEASONAL_PERIOD}; "
               f"tingkat signifikansi α = {cfg.ALPHA}.")
