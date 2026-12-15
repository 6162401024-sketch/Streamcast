"""Halaman Analisis Data Aktual (Bagian A: eksplorasi pola streaming)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config as cfg
from modules import data_processing as dp
from modules import exploratory_analysis as ea
from modules import plotting as pl
from modules import simulation as sim
from modules.utils import fmt_date, fmt_num, fmt_p, fmt_pct

from . import common
from .common import AppContext, page_header, show_fig, show_table
from .dashboard import date_range_slider


def render(ctx: AppContext) -> None:
    page_header("Analisis data aktual",
                "Eksplorasi karakteristik deret waktu StreamCast: tren, pola mingguan, perbedaan weekday dan weekend, "
                "periode streaming tinggi, serta fluktuasi. Semua angka dihitung dari data Excel yang dimuat.")
    if not common.require_data(ctx):
        return
    s = ctx.series
    tabs = st.tabs(["Grafik deret waktu", "Tren", "Pola mingguan", "Periode tinggi", "Fluktuasi",
                    "Autokorelasi dan stasioneritas"])
    with tabs[0]:
        _tab_grafik(s)
    with tabs[1]:
        _tab_tren(s)
    with tabs[2]:
        _tab_mingguan(s)
    with tabs[3]:
        _tab_tinggi(s)
    with tabs[4]:
        _tab_fluktuasi(s)
    with tabs[5]:
        _tab_autokorelasi(s)


# --------------------------------------------------------------------------- #
def _tab_grafik(s: pd.Series) -> None:
    st.markdown("Grafik di bawah menggambarkan data aktual dari Excel (bukan data simulasi). "
                "Geser slider untuk memilih rentang tanggal.")
    sub = date_range_slider("Rentang tanggal", "p_an_range", s)
    if len(sub) < 3:
        st.warning("Pilih rentang yang memuat minimal tiga tanggal.")
        return
    show_fig(pl.fig_series(sub), "an_grafik_deret")
    c1, c2 = st.columns([3, 2])
    with c1:
        show_fig(pl.fig_hist(sub))
    with c2:
        d = dp.describe_series(sub)
        st.markdown("**Statistik pada rentang terpilih**")
        stat = pd.DataFrame({"Ukuran": ["Observasi", "Minimum", "Maksimum", "Rata-rata", "Median",
                                        "Simpangan baku", "Kemencengan (skewness)"],
                             "Nilai": [fmt_num(d["n"]), fmt_num(d["min"]), fmt_num(d["max"]),
                                       fmt_num(d["mean"], 2), fmt_num(d["median"], 1), fmt_num(d["std"], 2),
                                       fmt_num(d["skew"], 3)]})
        st.dataframe(stat, hide_index=True)
        common.note("Kemencengan mendekati 0 menandakan distribusi relatif simetris.")


def _tab_tren(s: pd.Series) -> None:
    common.ss_default("p_an_trend_win", 28)
    c1, _ = st.columns([1, 2])
    with c1:
        win = st.selectbox("Jendela rata-rata bergulir (hari)", [7, 14, 28, 56, 91], key="p_an_trend_win",
                           help="Kelipatan 7 menghilangkan riak pola mingguan pada garis rata-rata bergulir.")
    ta = ea.trend_assessment(s)
    show_fig(pl.fig_trend(s, ea.rolling_mean(s, win), ta["linear"]["fitted"], win), "an_tren")
    st.markdown("### Kesimpulan tren")
    st.info(ta["verdict"])
    for line in ta["text"]:
        st.markdown(f"- {line}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ringkasan per tahun**")
        yr = ta["yearly"].reset_index()
        yr["Tahun"] = yr["Tahun"].astype(str)
        show_table(yr, decimals={"Rata-rata": 1, "Simpangan baku": 1, "Minimum": 0, "Maksimum": 0,
                                 "Slope (per hari)": 2}, int_cols=("N hari",))
    with c2:
        st.markdown("**Rata-rata bulanan**")
        mt = ea.monthly_table(s).reset_index()
        mt.columns = [str(c) for c in mt.columns]
        show_table(mt, decimals=0)


def _tab_mingguan(s: pd.Series) -> None:
    st.markdown("Karena data bersifat harian, pola musiman diperiksa dengan periode **s = 7**.")
    pat = ea.weekly_pattern(s)
    c1, c2 = st.columns([3, 2])
    with c1:
        show_fig(pl.fig_weekly_bar(pat, s.mean()), "an_mingguan")
    with c2:
        st.markdown("**Rata-rata per hari**")
        show_table(pat.reset_index()[["Hari", "Rata-rata", "Median", "Simpangan baku", "N hari"]],
                   decimals={"Rata-rata": 1, "Median": 1, "Simpangan baku": 1}, int_cols=("N hari",))
    for line in ea.weekly_interpretation(s):
        st.markdown(f"- {line}")

    st.markdown("### Weekday dan weekend")
    ww = ea.weekday_weekend(s)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rata-rata weekday", fmt_num(ww["mean_weekday"], 1))
    m2.metric("Rata-rata weekend", fmt_num(ww["mean_weekend"], 1))
    m3.metric("Selisih rata-rata", fmt_num(ww["diff"], 1))
    m4.metric("Perubahan weekend", fmt_pct(ww["pct"], 2, True))
    st.latex(r"\text{Perubahan Weekend}=\frac{\bar{X}_{weekend}-\bar{X}_{weekday}}{\bar{X}_{weekday}}\times 100\%")
    c1, c2 = st.columns([2, 3])
    with c1:
        show_fig(pl.fig_weekday_weekend(ww))
    with c2:
        for line in ww["text"]:
            st.markdown(f"- {line}")


def _tab_tinggi(s: pd.Series) -> None:
    st.markdown("Bagian ini menandai hari atau periode ketika streaming relatif tinggi dengan metode yang dapat "
                "dijelaskan. Tanggal yang terdeteksi **belum tentu viral event**.")
    common.ss_default("p_hp_method", "resid")
    c1, c2 = st.columns(2)
    with c1:
        method = st.selectbox("Metode deteksi", list(ea.HIGH_METHODS), key="p_hp_method",
                              format_func=lambda k: ea.HIGH_METHODS[k])
    lo, hi = ea.HIGH_RANGES[method]
    key = f"p_hp_thr_{method}"
    common.ss_default(key, float(ea.HIGH_DEFAULTS[method]))
    label = {"resid": "Ambang z-score residual", "ma7": "Ambang z-score MA-7", "zscore": "Ambang z-score",
             "iqr": "Pengali IQR (k)", "persentil": "Persentil (%)"}[method]
    with c2:
        thr = st.slider(label, min_value=float(lo), max_value=float(hi), step=0.1 if method != "persentil" else 0.5,
                        key=key)
    res = ea.detect_high_periods(s, method, thr)
    show_fig(pl.fig_high_periods(s, res), "an_periode_tinggi")
    for line in res["text"]:
        st.markdown(f"- {line}")
    if res["n_days"]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Periode terdeteksi**")
            show_table(res["periods"], decimals={"Rata-rata streaming": 0, "Puncak": 0},
                       int_cols=("Durasi (hari)", "Hari terdeteksi"))
        with c2:
            st.markdown("**Hari terdeteksi**")
            show_table(res["days"].sort_values("Jumlah streaming", ascending=False),
                       decimals={"Jumlah streaming": 0, "Skor": 2}, height=260)
        common.csv_button("Unduh daftar hari terdeteksi (CSV)", res["days"], "streamcast_periode_tinggi.csv",
                          "dl_hp_csv", index=False)
    with st.expander("Cara kerja metode"):
        st.markdown(
            "- **Z-score residual:** tren linear dan efek hari dalam minggu dikeluarkan lebih dulu (regresi), "
            "lalu residual dibakukan. Hanya lonjakan di luar kebiasaan tren dan akhir pekan yang terdeteksi.\n"
            "- **MA-7 terhadap tren:** rata-rata bergulir 7 hari (memuat semua hari dalam seminggu) dibandingkan "
            "dengan garis tren, sehingga cocok untuk lonjakan beberapa hari.\n"
            "- **Z-score, IQR, persentil pada data mentah:** sederhana, tetapi dipengaruhi tren dan akhir pekan.")


def _tab_fluktuasi(s: pd.Series) -> None:
    common.ss_default("p_vol_win", 28)
    c1, _ = st.columns([1, 2])
    with c1:
        win = st.selectbox("Jendela simpangan baku bergulir (hari)", [7, 14, 28, 56, 91], key="p_vol_win")
    v = ea.volatility_analysis(s, win)
    show_fig(pl.fig_rolling_std(v), "an_fluktuasi")
    for line in v["text"]:
        st.markdown(f"- {line}")
    st.markdown("**Simpangan baku residual per tahun**")
    yr = v["yearly_resid_sd"].reset_index()
    yr.columns = ["Tahun", "Simpangan baku residual"]
    yr["Tahun"] = yr["Tahun"].astype(str)
    show_table(yr, decimals=1)
    with st.expander("Estimasi GARCH(1,1) pada residual (opsional, paket arch)"):
        res = sim.fit_garch_to_residuals(v["resid"])
        if res is None:
            st.info("Paket `arch` tidak tersedia di lingkungan ini sehingga estimasi GARCH dilewati. "
                    "Fitur lain tidak terpengaruh.")
        else:
            tab = pd.DataFrame({"Parameter": ["ω (omega)", "α (alpha)", "β (beta)", "α + β (persistensi)"],
                                "Estimasi": [res["omega"], res["alpha"], res["beta"], res["persistence"]]})
            show_table(tab, decimals={"Estimasi": 4})
            st.markdown(
                f"GARCH(1,1) diestimasi pada residual (tren dan pola mingguan dikeluarkan) dengan paket `arch`. "
                f"Persistensi α + β = {fmt_num(res['persistence'], 3)} "
                + ("(memenuhi syarat stasioner < 1). " if res["valid"] else "(tidak memenuhi syarat stasioner). ")
                + "Nilai ini dapat dipakai sebagai titik awal parameter GARCH pada menu *Simulator* "
                  "(tombol *Isi dari data aktual*). Ini hanya bukti statistik pengelompokan volatilitas, "
                  "bukan penjelasan penyebabnya.")


def _tab_autokorelasi(s: pd.Series) -> None:
    st.markdown("ACF/PACF dan uji ADF membantu memilih orde diferensiasi (**d**, **D**) serta orde "
                "AR/MA (**p**, **q**, **P**, **Q**) pada ARIMA dan SARIMA.")
    options = {"Level (data asli)": s, "Diferensiasi biasa (d = 1)": s.diff().dropna(),
               "Diferensiasi musiman (D = 1, lag 7)": s.diff(7).dropna(),
               "d = 1 dan D = 1 (lag 7)": s.diff().diff(7).dropna()}
    common.ss_default("p_ac_transform", "Level (data asli)")
    common.ss_default("p_ac_lags", 40)
    c1, c2 = st.columns(2)
    with c1:
        name = st.selectbox("Transformasi deret", list(options), key="p_ac_transform")
    with c2:
        lags = st.slider("Jumlah lag", 21, 70, key="p_ac_lags")
    show_fig(pl.fig_acf_pacf(options[name], f"ACF dan PACF: {name}", lags=lags), "an_acf_pacf")
    st.markdown("**Uji ADF (H0: terdapat akar unit, deret tidak stasioner)**")
    try:
        adf = ea.adf_table(s)
        show_table(adf, decimals={"Statistik ADF": 3})
        sig = adf["p-value"] < cfg.ALPHA
        if not sig.iloc[0] and sig.iloc[1]:
            st.markdown("Deret asli **belum stasioner**, sedangkan setelah diferensiasi biasa (d = 1) hasil uji menolak "
                        "H0, sehingga d = 1 adalah titik awal yang masuk akal.")
        elif sig.iloc[0]:
            st.markdown("Deret asli sudah stasioner menurut ADF; diferensiasi tambahan belum tentu diperlukan.")
    except Exception as exc:
        st.warning(f"Uji ADF tidak dapat dijalankan: {type(exc).__name__}.")
    with st.expander("Cara membaca ACF dan PACF"):
        st.markdown(
            "- ACF yang meluruh sangat lambat menandakan deret belum stasioner (perlu diferensiasi).\n"
            "- Lonjakan pada lag 7, 14, 21, ... menandakan pola musiman mingguan; orde musiman **P**, **Q** dipilih "
            "dari pola lonjakan pada kelipatan 7.\n"
            "- Pola pada lag awal (1, 2, 3) membantu memilih **p** (dari PACF) dan **q** (dari ACF).\n"
            "- Batas pita biru adalah ±1,96/√n; titik di luar pita signifikan pada α = 0,05.\n"
            "- Ini panduan awal; keputusan akhir tetap dinilai lewat AIC/BIC, akurasi testing, dan diagnostik residual.")
