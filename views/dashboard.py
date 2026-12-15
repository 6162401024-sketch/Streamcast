"""Halaman Dashboard: ringkasan data aktual StreamCast."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from modules import config as cfg
from modules import data_processing as dp
from modules import exploratory_analysis as ea
from modules import plotting as pl
from modules.utils import fmt_date, fmt_num, fmt_pct, fmt_signed

from . import common
from .common import AppContext, page_header, show_fig


def date_range_slider(label: str, key: str, series: pd.Series):
    """Slider rentang tanggal; state yang di luar rentang data (mis. setelah ganti file) direset."""
    lo, hi = series.index.min().date(), series.index.max().date()
    cur = st.session_state.get(key)
    if (not isinstance(cur, tuple) or len(cur) != 2 or cur[0] < lo or cur[1] > hi or cur[0] > cur[1]):
        st.session_state[key] = (lo, hi)
    a, b = st.slider(label, min_value=lo, max_value=hi, key=key, format="DD/MM/YYYY")
    return series.loc[pd.Timestamp(a):pd.Timestamp(b)]


def _kpi(col, label: str, value: str, sub: str | None = None) -> None:
    with col:
        st.metric(label, value)
        if sub:
            common.note(sub)


def _go(menu: str) -> None:
    st.session_state["p_menu"] = menu


def render(ctx: AppContext) -> None:
    page_header("StreamCast",
                "Aplikasi peramalan dan simulasi jumlah streaming harian. Mulailah dengan melihat data aktual, "
                "lanjutkan ke model peramalan, lalu pelajari bagaimana tren, pola mingguan, dan lonjakan "
                "memengaruhi deret melalui simulator.")

    c1, c2, c3 = st.columns(3)
    c1.markdown("**A. Analisis data perusahaan**  \nPola data aktual, model Exponential Smoothing, ARIMA, "
                "dan SARIMA, evaluasi, serta peramalan.")
    c2.markdown("**B. Simulasi skenario**  \nBangkitkan deret dengan tren, musiman, efek weekend, viral event, "
                "dan volatilitas (termasuk GARCH).")
    c3.markdown("**C. Perbandingan**  \nBandingkan data aktual dengan simulasi, antarskenario, dan kinerja "
                "model pada data simulasi.")

    if not common.require_data(ctx):
        return
    series = ctx.series
    d = dp.describe_series(series)

    st.markdown("## Ringkasan data aktual")
    r1 = st.columns(4)
    _kpi(r1[0], "Jumlah observasi (hari)", fmt_num(d["n"]))
    _kpi(r1[1], "Tanggal awal", fmt_date(d["start"]))
    _kpi(r1[2], "Tanggal akhir", fmt_date(d["end"]))
    _kpi(r1[3], f"Minimum ({fmt_date(d['date_min'])})", fmt_num(d["min"]))
    r2 = st.columns(4)
    _kpi(r2[0], f"Maksimum ({fmt_date(d['date_max'])})", fmt_num(d["max"]))
    _kpi(r2[1], "Rata-rata", fmt_num(d["mean"], 2))
    _kpi(r2[2], "Median", fmt_num(d["median"], 1))
    _kpi(r2[3], "Simpangan baku (sampel)", fmt_num(d["std"], 2))

    n_warn = len(ctx.report.warnings)
    with st.expander(f"Pemeriksaan data ({len(ctx.report.checks)} langkah, "
                     f"{'semua lolos' if not n_warn else f'{n_warn} peringatan'})"):
        common.show_report(ctx.report)
        common.note("Nilai aktual tidak pernah diubah, diisi, atau dihapus oleh aplikasi. Bila ditemukan masalah, "
                    "masalah itu dilaporkan di sini.")

    st.markdown("## Grafik deret waktu")
    sub = date_range_slider("Rentang tanggal yang ditampilkan", "p_dash_range", series)
    if len(sub) < 2:
        st.warning("Pilih rentang yang memuat minimal dua tanggal.")
        return
    show_fig(pl.fig_series(sub, "Jumlah streaming harian (data aktual dari Excel)"), "grafik_deret_waktu")

    st.markdown("## Data aktual")
    left, right = st.columns([1, 2])
    with left:
        found = st.date_input("Cari tanggal tertentu", value=None, min_value=series.index.min().date(),
                              max_value=series.index.max().date(), key="dash_search", format="DD/MM/YYYY")
    table = pd.DataFrame({"Tanggal": sub.index, "Hari": [cfg.DAY_NAMES[i] for i in sub.index.dayofweek],
                          "Jumlah_Streaming": sub.to_numpy().astype(int)})
    with right:
        if found is not None:
            ts = pd.Timestamp(found)
            if ts in series.index:
                v = int(series.loc[ts])
                diff = v - series.mean()
                st.success(f"{fmt_date(ts)} ({cfg.DAY_NAMES[ts.dayofweek]}): **{fmt_num(v)}** streaming, "
                           f"{fmt_signed(diff, 0)} dari rata-rata keseluruhan.")
            else:
                st.warning("Tanggal tersebut tidak ada pada data.")
    st.dataframe(table, hide_index=True, height=300, column_config={
        "Tanggal": st.column_config.DateColumn("Tanggal", format="DD/MM/YYYY"),
        "Jumlah_Streaming": st.column_config.NumberColumn("Jumlah streaming", format="%d")})
    st.download_button("Unduh data pada rentang ini (CSV)",
                       data=table.assign(Tanggal=table["Tanggal"].dt.strftime("%Y-%m-%d")).to_csv(index=False).encode("utf-8"),
                       file_name="streamcast_data_aktual.csv", mime="text/csv", key="dl_dash_csv")

    st.markdown("## Temuan awal")
    ta = ea.trend_assessment(series)
    ww = ea.weekday_weekend(series)
    pat = ea.weekly_pattern(series)
    st.markdown(
        f"- **Tren:** {ta['label']} (slope {fmt_signed(ta['linear']['slope'], 2)} streaming/hari).\n"
        f"- **Pola mingguan:** hari tertinggi {pat['Rata-rata'].idxmax()}, terendah {pat['Rata-rata'].idxmin()}; "
        f"weekend {fmt_pct(ww['pct'], 1, True)} terhadap weekday.\n"
        f"- Rincian dan uji statistiknya ada pada menu *Analisis Data Aktual*.")
    st.button("Buka Analisis Data Aktual", on_click=_go, args=("Analisis Data Aktual",), key="btn_go_analisis")
