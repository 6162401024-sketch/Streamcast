"""Alat bantu antarmuka Streamlit yang dipakai seluruh halaman StreamCast."""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules import comparison as cp
from modules import config as cfg
from modules import data_processing as dp
from modules import forecasting_models as fm
from modules import model_evaluation as me
from modules import plotting as pl
from modules import simulation as sim
from modules.utils import fmt_date, fmt_num, fmt_p

MENU = ["Dashboard", "Analisis Data Aktual", "Pemodelan dan Peramalan", "Simulator",
        "Perbandingan Model dan Skenario", "Tentang Aplikasi"]


@dataclass
class AppContext:
    """Data yang dibagikan ke seluruh halaman."""
    series: pd.Series | None
    report: dp.DataReport
    source_label: str

    @property
    def ok(self) -> bool:
        return self.series is not None


# --------------------------------------------------------------------------- #
# Tampilan
# --------------------------------------------------------------------------- #
_CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px;}
h1 {font-size: 1.85rem !important; letter-spacing: -0.01em; margin-bottom: 0.15rem;}
h2 {font-size: 1.3rem !important; margin-top: 1.6rem;}
h3 {font-size: 1.08rem !important;}
[data-testid="stMetric"] {background: #F6F8FB; border: 1px solid #E3E8EF; border-radius: 8px; padding: 0.7rem 0.9rem;}
[data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #4A5568;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
section[data-testid="stSidebar"] {border-right: 1px solid #E3E8EF;}
section[data-testid="stSidebar"] h2 {margin-top: 0.2rem;}
.sc-lead {font-size: 1.02rem; color: #3B4558; margin-bottom: 1.1rem;}
.sc-note {font-size: 0.86rem; color: #5A6579;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, lead: str) -> None:
    st.markdown(f"# {title}")
    st.markdown(f'<div class="sc-lead">{lead}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="sc-note">{text}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# State widget
# --------------------------------------------------------------------------- #
def ss_default(key: str, value) -> None:
    """Beri nilai awal pada session state bila belum ada (widget dibuat tanpa parameter value)."""
    if key not in st.session_state:
        st.session_state[key] = value


def persist_state() -> None:
    """Streamlit membuang state widget yang tidak ditampilkan pada satu putaran skrip.

    Menetapkan ulang setiap kunci berawalan ``p_`` membuat parameter yang diisi pengguna tetap
    tersimpan ketika berpindah antar menu.
    """
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("p_"):
            st.session_state[key] = st.session_state[key]


# --------------------------------------------------------------------------- #
# Grafik dan tabel
# --------------------------------------------------------------------------- #
def show_fig(fig, download_name: str | None = None) -> None:
    st.pyplot(fig)
    if download_name:
        st.download_button("Unduh grafik (PNG)", data=pl.fig_to_png(fig), file_name=f"{download_name}.png",
                           mime="image/png", key=f"dl_png_{download_name}")
    plt.close(fig)


def _fmt_date_safe(v):
    return fmt_date(v) if pd.notna(v) else "-"


def style_table(df: pd.DataFrame, decimals: dict | int = 2, int_cols: tuple = ()):
    """Pemformatan angka gaya Indonesia (titik ribuan, koma desimal) tanpa mengubah nilai asli."""
    dec = decimals if isinstance(decimals, dict) else {}
    default_dec = decimals if isinstance(decimals, int) else 2
    fmts = {}
    for col in df.columns:
        name = str(col).lower()
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            fmts[col] = _fmt_date_safe
        elif "p-value" in name or name.endswith(" p") or name.endswith("(p)"):
            fmts[col] = fmt_p
        elif col in int_cols:
            fmts[col] = lambda v: fmt_num(v, 0)
        elif pd.api.types.is_float_dtype(series):
            d = dec.get(col, default_dec)
            fmts[col] = (lambda v, d=d: fmt_num(v, d))
        elif pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(series):
            fmts[col] = lambda v: fmt_num(v, 0)
    try:
        return df.style.format(fmts, na_rep="-")
    except Exception:
        return df


def show_table(df: pd.DataFrame, decimals: dict | int = 2, int_cols: tuple = (), height: int | None = None,
               wide_cols: tuple = ()) -> None:
    kwargs = {"hide_index": True}
    if wide_cols:
        kwargs["column_config"] = {c: st.column_config.TextColumn(c, width="large") for c in wide_cols}
    if height is None and len(df) <= 25:
        height = int(35 * (len(df) + 1) + 3)          # tampil penuh tanpa gulir internal
    if height:
        kwargs["height"] = height
    st.dataframe(style_table(df, decimals, int_cols), **kwargs)


def csv_button(label: str, df: pd.DataFrame, filename: str, key: str, index: bool = True) -> None:
    st.download_button(label, data=df.to_csv(index=index).encode("utf-8"), file_name=filename,
                       mime="text/csv", key=key)


# --------------------------------------------------------------------------- #
# Cache (kunci cache memuat seluruh parameter, termasuk seed, sehingga hasil selalu mengikuti input)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def cached_load(file_bytes: bytes | None, path: str, mtime: float):
    src = io.BytesIO(file_bytes) if file_bytes else path
    return dp.load_streamcast(src)


def load_context() -> AppContext:
    uploaded = st.session_state.get("up_file")
    if uploaded is not None:
        series, report = cached_load(uploaded.getvalue(), "", 0.0)
        return AppContext(series, report, f"{uploaded.name} (unggahan)")
    path = str(cfg.DEFAULT_DATA_PATH)
    mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
    series, report = cached_load(None, path, mtime)
    return AppContext(series, report, "dataset_proyek.xlsx (bawaan)")


@st.cache_data(show_spinner=False, max_entries=24)
def cached_suite(series: pd.Series, spec_keys: tuple, train_frac: float, ets_auto: bool, ets_s: int,
                 lb_lag: int, seed: int) -> dict:
    specs = [json.loads(k) for k in spec_keys]
    return me.run_model_suite(series, specs, train_frac=train_frac, ets_auto=ets_auto, s=ets_s,
                              lb_lag=lb_lag, seed=seed)


@st.cache_data(show_spinner=False, max_entries=48)
def cached_future(spec_key: str, series: pd.Series, horizon: int, seed: int):
    return fm.forecast_future(json.loads(spec_key), series, horizon, seed=seed)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_sim_suite(cfg_key: str, spec_keys: tuple | None, train_frac: float, lb_lag: int, ets_auto: bool):
    result = sim.generate(sim.config_from_dict(json.loads(cfg_key)))
    specs = [json.loads(k) for k in spec_keys] if spec_keys else None
    return cp.evaluate_models_on_simulation(result, specs, train_frac, lb_lag, ets_auto)


def require_data(ctx: AppContext) -> bool:
    """Tampilkan pesan jelas bila data aktual tidak dapat diproses. True bila data siap."""
    if ctx.ok:
        return True
    st.error("Data aktual tidak dapat diproses, sehingga halaman ini belum bisa digunakan.")
    for c in ctx.report.errors:
        st.markdown(f"- **{c.nama}:** {c.detail}")
    show_report(ctx.report)
    st.markdown("**Cara memperbaiki:** koreksi file Excel sesuai keterangan di atas, lalu unggah ulang "
                "melalui menu *Sumber data* di sidebar, atau kembalikan ke `data/dataset_proyek.xlsx` bawaan. "
                "Menu **Simulator** dan **Tentang Aplikasi** tetap dapat digunakan.")
    return False


def show_report(report: dp.DataReport) -> None:
    df = report.to_frame()
    sym = {"Lolos": "✅ Lolos", "Peringatan": "⚠️ Peringatan", "Gagal": "❌ Gagal"}
    df["Status"] = df["Status"].map(lambda s: sym.get(s, s))
    st.dataframe(df, hide_index=True)
