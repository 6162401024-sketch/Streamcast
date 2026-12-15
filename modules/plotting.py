"""Seluruh grafik aplikasi StreamCast (matplotlib).

Setiap fungsi mengembalikan ``matplotlib.figure.Figure`` (tidak memanggil ``plt.show``),
sehingga dapat ditampilkan di Streamlit maupun disimpan ke PNG. Semua grafik memiliki
judul, label sumbu, grid, serta format tanggal dan angka gaya Indonesia.
"""
from __future__ import annotations

import io
import math

import matplotlib

matplotlib.use("Agg")  # aman untuk server tanpa layar (Streamlit, pengujian)
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import config as cfg  # noqa: E402

C = cfg.COLORS
_STYLE_DONE = False


def setup_style() -> None:
    global _STYLE_DONE
    if _STYLE_DONE:
        return
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 160, "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.labelsize": 10, "axes.labelcolor": "#3B4558",
        "axes.edgecolor": "#C9D1DC", "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.8,
        "xtick.color": "#4A5568", "ytick.color": "#4A5568", "legend.frameon": False,
        "legend.fontsize": 9, "lines.solid_capstyle": "round",
    })
    _STYLE_DONE = True


# --------------------------------------------------------------------------- #
# Alat bantu format
# --------------------------------------------------------------------------- #
def _thousands(v, _pos=None) -> str:
    return f"{v:,.0f}".replace(",", ".")


def _fmt_y(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))


def _fmt_dates(ax, start, end) -> None:
    span = max((pd.Timestamp(end) - pd.Timestamp(start)).days, 1)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))

    def _lab(x, _pos=None):
        d = mdates.num2date(x)
        if span > 100:
            return f"{cfg.MONTH_ABBR[d.month - 1]} {d.year}"
        return f"{d.day} {cfg.MONTH_ABBR[d.month - 1]}"

    ax.xaxis.set_major_formatter(FuncFormatter(_lab))
    ax.margins(x=0.01)


def _new(figsize=(10.5, 3.8)):
    setup_style()
    return plt.subplots(figsize=figsize, constrained_layout=True)


def _label_bars(ax, bars, fmt=lambda v: f"{v:,.0f}".replace(",", "."), pad=0.01, inside=False):
    ymax = ax.get_ylim()[1]
    for b in bars:
        h = b.get_height()
        if not np.isfinite(h):
            continue
        if inside:
            ax.text(b.get_x() + b.get_width() / 2, h - ymax * pad, fmt(h), ha="center", va="top",
                    fontsize=9.5, color="white", fontweight="bold")
        else:
            ax.text(b.get_x() + b.get_width() / 2, h + ymax * pad, fmt(h), ha="center", va="bottom",
                    fontsize=9, color="#3B4558")


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Bagian A: data aktual
# --------------------------------------------------------------------------- #
def fig_series(series: pd.Series, title: str = "Jumlah streaming harian", color: str | None = None,
               ylabel: str = "Jumlah streaming", shade: list | None = None,
               shade_label: str = "Periode terdeteksi", figsize=(10.5, 3.8)):
    fig, ax = _new(figsize)
    ax.plot(series.index, series.values, color=color or C["ink"], lw=1.2)
    for i, (a, b) in enumerate(shade or []):
        ax.axvspan(a, b + pd.Timedelta(days=1), color=C["test"], alpha=0.25, lw=0,
                   label=shade_label if i == 0 else None)
    if shade:
        ax.legend(loc="upper left")
    ax.set_title(title)
    ax.set_xlabel("Tanggal")
    ax.set_ylabel(ylabel)
    _fmt_y(ax)
    _fmt_dates(ax, series.index[0], series.index[-1])
    return fig


def fig_trend(series: pd.Series, rolling: pd.Series, linear: pd.Series, window: int):
    fig, ax = _new()
    ax.plot(series.index, series.values, color=C["muted"], lw=0.8, alpha=0.6, label="Data harian")
    ax.plot(rolling.index, rolling.values, color=C["train"], lw=2.2, label=f"Rata-rata bergulir {window} hari")
    ax.plot(linear.index, linear.values, color=C["forecast"], lw=1.8, ls="--", label="Garis tren linear")
    ax.set_title("Jumlah streaming dengan garis tren")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming")
    ax.legend(loc="upper left", ncol=3)
    _fmt_y(ax)
    _fmt_dates(ax, series.index[0], series.index[-1])
    return fig


def fig_weekly_bar(pattern: pd.DataFrame, overall_mean: float):
    fig, ax = _new((8.5, 3.9))
    colors = [C["weekday"]] * 5 + [C["weekend"]] * 2
    bars = ax.bar(pattern.index, pattern["Rata-rata"], color=colors, width=0.62)
    ax.axhline(overall_mean, color=C["ink"], ls="--", lw=1.2, label=f"Rata-rata keseluruhan ({_thousands(overall_mean)})")
    ax.set_ylim(0, pattern["Rata-rata"].max() * 1.15)
    _label_bars(ax, bars, inside=True)
    ax.set_title("Rata-rata streaming menurut hari dalam seminggu")
    ax.set_xlabel("Hari (biru = weekday, oranye = weekend)")
    ax.set_ylabel("Rata-rata jumlah streaming")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    _fmt_y(ax)
    return fig


def fig_weekday_weekend(ww: dict):
    fig, ax = _new((5.6, 3.9))
    bars = ax.bar(["Weekday\n(Senin-Jumat)", "Weekend\n(Sabtu-Minggu)"], [ww["mean_weekday"], ww["mean_weekend"]],
                  color=[C["weekday"], C["weekend"]], width=0.5)
    ax.set_ylim(0, max(ww["mean_weekday"], ww["mean_weekend"]) * 1.2)
    _label_bars(ax, bars)
    sign = "+" if ww["pct"] > 0 else ""
    ax.annotate(f"{sign}{ww['pct']:.2f}%".replace(".", ","), xy=(1, ww["mean_weekend"]),
                xytext=(0.5, ww["mean_weekend"] * 1.09), ha="center", fontsize=11, fontweight="bold", color=C["ink"])
    ax.set_title("Weekday vs weekend")
    ax.set_xlabel("Kelompok hari")
    ax.set_ylabel("Rata-rata jumlah streaming")
    ax.grid(axis="x", visible=False)
    _fmt_y(ax)
    return fig


def fig_high_periods(series: pd.Series, result: dict):
    fig, ax = _new()
    ax.plot(series.index, series.values, color=C["ink"], lw=1.0, alpha=0.85, label="Data harian")
    periods = result["periods"]
    for i, row in periods.iterrows():
        ax.axvspan(row["Mulai"], row["Selesai"] + pd.Timedelta(days=1), color=C["test"], alpha=0.30, lw=0,
                   label="Periode terdeteksi" if i == 0 else None)
    flagged = series[result["flags"]]
    ax.scatter(flagged.index, flagged.values, s=22, color=C["forecast"], zorder=3, label="Hari terdeteksi tinggi")
    if result.get("cutoff") is not None:
        ax.axhline(result["cutoff"], color=C["forecast"], ls=":", lw=1.2, label="Batas deteksi")
    ax.set_title(f"Periode streaming relatif tinggi: {result['label']}")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming")
    ax.legend(loc="upper left", ncol=4)
    _fmt_y(ax)
    _fmt_dates(ax, series.index[0], series.index[-1])
    return fig


def fig_rolling_std(vol: dict):
    fig, ax = _new((10.5, 3.6))
    w = vol["window"]
    ax.plot(vol["rolling_std"].index, vol["rolling_std"].values, color=C["train"], lw=1.8,
            label=f"Data mentah (SD bergulir {w} hari)")
    ax.plot(vol["rolling_std_resid"].index, vol["rolling_std_resid"].values, color=C["forecast"], lw=1.8,
            label="Residual: tren dan pola mingguan dikeluarkan")
    ax.set_title("Fluktuasi data: simpangan baku bergulir")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Simpangan baku")
    ax.legend(loc="upper left")
    ax.set_ylim(bottom=0)
    _fmt_y(ax)
    idx = vol["rolling_std"].dropna().index
    _fmt_dates(ax, idx[0], idx[-1])
    return fig


def fig_hist(series: pd.Series, title: str = "Distribusi jumlah streaming harian", bins: int = 30,
             color: str | None = None):
    fig, ax = _new((7.2, 3.8))
    ax.hist(series.values, bins=bins, color=color or C["train"], alpha=0.85, edgecolor="white")
    ax.axvline(series.mean(), color=C["forecast"], ls="--", lw=1.6, label=f"Rata-rata ({_thousands(series.mean())})")
    ax.axvline(series.median(), color=C["test"], ls=":", lw=1.8, label=f"Median ({_thousands(series.median())})")
    ax.set_title(title)
    ax.set_xlabel("Jumlah streaming")
    ax.set_ylabel("Frekuensi (hari)")
    ax.legend()
    ax.grid(axis="x", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
    return fig


def fig_acf_pacf(values: pd.Series, title: str, lags: int = 40):
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    x = pd.Series(values).dropna().to_numpy()
    lags = int(min(lags, len(x) // 2 - 1))
    plot_acf(x, ax=axes[0], lags=lags, zero=False, alpha=0.05, title="ACF", color=C["train"],
             vlines_kwargs={"colors": C["train"]})
    plot_pacf(x, ax=axes[1], lags=lags, zero=False, alpha=0.05, method="ywm", title="PACF", color=C["train"],
              vlines_kwargs={"colors": C["train"]})
    from statsmodels.tsa.stattools import acf as _acf, pacf as _pacf
    m = max(abs(_acf(x, nlags=lags, fft=True)[1:]).max(), abs(_pacf(x, nlags=lags, method="ywm")[1:]).max())
    lim = max(0.25, min(1.0, 1.15 * m))
    for ax in axes:
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Lag (hari)")
        ax.set_ylabel("Korelasi")
        ax.set_xticks(range(0, lags + 1, 7))
        for k in range(7, lags + 1, 7):
            ax.axvline(k, color=C["test"], lw=0.8, ls=":", alpha=0.8)
    fig.suptitle(f"{title}  (garis oranye putus-putus: kelipatan lag musiman 7)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    return fig


# --------------------------------------------------------------------------- #
# Bagian A: pemodelan
# --------------------------------------------------------------------------- #
def fig_split(train: pd.Series, test: pd.Series):
    fig, ax = _new((10.5, 3.4))
    ax.plot(train.index, train.values, color=C["train"], lw=1.2, label=f"Training ({len(train)} hari)")
    ax.plot(test.index, test.values, color=C["test"], lw=1.2, label=f"Testing ({len(test)} hari)")
    ax.axvline(test.index[0], color=C["ink"], ls="--", lw=1.0)
    ax.set_title("Pembagian data: training (awal) dan testing (akhir)")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming")
    ax.legend(loc="upper left", ncol=2)
    _fmt_y(ax)
    _fmt_dates(ax, train.index[0], test.index[-1])
    return fig


def _ylim_from(ax, arrays, pad=0.08):
    vals = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    lo, hi = vals.min(), vals.max()
    span = (hi - lo) or 1.0
    ax.set_ylim(lo - pad * span, hi + pad * span)


def fig_test_forecast(train: pd.Series, test: pd.Series, forecast: pd.DataFrame, label: str,
                      tail_days: int = 60, signal: pd.Series | None = None):
    """Peramalan pada periode testing (dari model yang dilatih hanya pada training).

    ``signal`` (opsional, khusus data simulasi) menampilkan komponen deterministik sebenarnya tanpa noise.
    """
    fig, ax = _new()
    tr = train.iloc[-tail_days:]
    ax.plot(tr.index, tr.values, color=C["train"], lw=1.3, label=f"Training (ujung, {len(tr)} hari)")
    ax.plot(test.index, test.values, color=C["ink"], lw=1.3, label="Testing (aktual)")
    if signal is not None:
        sg = signal.reindex(test.index)
        ax.plot(sg.index, sg.values, color=C["sim"], lw=1.6, ls="-.", label="Sinyal sebenarnya (tanpa noise)")
    ax.plot(forecast.index, forecast["mean"], color=C["forecast"], lw=1.8, ls="--", label=f"Peramalan {label}")
    if forecast["lower"].notna().all():
        ax.fill_between(forecast.index, forecast["lower"], forecast["upper"], color=C["band"], alpha=0.10, lw=0,
                        label="Interval prediksi 95% (dapat melebihi batas sumbu)")
    ax.axvline(test.index[0], color=C["muted"], ls=":", lw=1.2)
    _ylim_from(ax, [tr.values, test.values, forecast["mean"].values])
    ax.set_title(f"Peramalan pada data testing: {label}")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    _fmt_y(ax)
    _fmt_dates(ax, tr.index[0], test.index[-1])
    return fig


def fig_residuals(resid: pd.Series, title: str):
    fig, ax = _new((10.5, 3.2))
    sd = float(resid.std(ddof=1))
    ax.plot(resid.index, resid.values, color=C["train"], lw=0.9, marker="o", ms=2.5, alpha=0.9)
    ax.axhline(0, color=C["ink"], lw=1.0)
    for k in (-1.96, 1.96):
        ax.axhline(k * sd, color=C["forecast"], ls="--", lw=1.0)
    ax.set_title(f"Plot residual: {title}")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Residual (aktual - fit)")
    ax.text(0.995, 0.94, "garis putus-putus: ±1,96 simpangan baku", transform=ax.transAxes, ha="right",
            va="top", fontsize=8.5, color=C["forecast"])
    _fmt_y(ax)
    _fmt_dates(ax, resid.index[0], resid.index[-1])
    return fig


def fig_acf_resid(diag: dict, title: str, max_lag: int = 30):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, ax = _new((10.5, 3.3))
    acf = np.asarray(diag["acf"])[1:max_lag + 1]
    lags = np.arange(1, len(acf) + 1)
    band = diag["acf_band"]
    ax.fill_between([0.3, len(acf) + 0.7], -band, band, color=C["train"], alpha=0.12, lw=0)
    colors = [C["forecast"] if (abs(v) > band and (l % cfg.SEASONAL_PERIOD == 0)) else
              (C["test"] if abs(v) > band else C["train"]) for l, v in zip(lags, acf)]
    ax.vlines(lags, 0, acf, colors=colors, lw=2)
    ax.scatter(lags, acf, color=colors, s=14, zorder=3)
    ax.axhline(0, color=C["ink"], lw=0.8)
    for k in range(cfg.SEASONAL_PERIOD, len(acf) + 1, cfg.SEASONAL_PERIOD):
        ax.axvline(k, color=C["muted"], ls=":", lw=0.8)
    lim = max(0.12, 1.25 * max(np.abs(acf).max(), band))
    ax.set_ylim(-lim, lim)
    ax.set_xlim(0.3, len(acf) + 0.7)
    ax.set_title(f"ACF residual: {title}")
    ax.set_xlabel("Lag (hari; garis titik-titik = kelipatan 7)")
    ax.set_ylabel("Autokorelasi")
    handles = [Patch(facecolor=C["train"], alpha=0.25, label=f"Batas 95% (±{band:.3f})"),
               Line2D([], [], marker="o", ls="", color=C["train"], label="Di dalam batas"),
               Line2D([], [], marker="o", ls="", color=C["test"], label="Melewati batas"),
               Line2D([], [], marker="o", ls="", color=C["forecast"], label="Melewati batas pada lag musiman")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, fontsize=8.5)
    return fig


def fig_forecast_full(train: pd.Series, test: pd.Series, test_fc: pd.DataFrame | None,
                      future: pd.DataFrame, label: str, zoom_days: int | None = 365,
                      basis: str = "seluruh data"):
    """Gabungan: data aktual (training dan testing), peramalan pada testing, peramalan ke depan + interval."""
    fig, ax = _new((10.8, 4.2))
    full_end = test.index[-1] if len(test) else train.index[-1]
    start = (pd.Timestamp(future.index[0]) - pd.Timedelta(days=zoom_days)) if zoom_days else train.index[0]
    tr = train[train.index >= start]
    te = test[test.index >= start]
    if len(tr):
        ax.plot(tr.index, tr.values, color=C["train"], lw=1.3, label="Data training")
    if len(te):
        ax.plot(te.index, te.values, color=C["test"], lw=1.3, label="Data testing")
    if test_fc is not None:
        tf = test_fc[test_fc.index >= start]
        if len(tf):
            ax.plot(tf.index, tf["mean"], color=C["forecast"], lw=1.1, ls=":", alpha=0.9,
                    label="Peramalan pada periode testing")
    ax.plot(future.index, future["mean"], color=C["forecast"], lw=2.2, marker="o", ms=3, label=f"Peramalan ke depan ({len(future)} hari)")
    if future["lower"].notna().all():
        ax.fill_between(future.index, future["lower"], future["upper"], color=C["band"], alpha=0.16, lw=0,
                        label="Interval prediksi 95%")
    if len(test):
        ax.axvline(test.index[0], color=C["muted"], ls=":", lw=1.2)
    ax.axvline(future.index[0], color=C["ink"], ls="--", lw=1.1)
    arrays = [tr.values, te.values, future["mean"].values, future["lower"].dropna().values, future["upper"].dropna().values]
    _ylim_from(ax, [a for a in arrays if len(a)], pad=0.06)
    ax.set_title(f"Peramalan {label} (estimasi pada {basis})")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    _fmt_y(ax)
    _fmt_dates(ax, start, future.index[-1])
    return fig


def fig_metric_bars(table: pd.DataFrame, title: str = "Kesalahan peramalan pada data testing"):
    df = table.dropna(subset=["RMSE"]).sort_values("RMSE", ascending=True)
    setup_style()
    fig, ax = plt.subplots(figsize=(9.5, max(2.6, 0.55 * len(df) + 1.4)), constrained_layout=True)
    y = np.arange(len(df))
    h = 0.38
    ax.barh(y - h / 2, df["MAE"], height=h, color=C["train"], label="MAE")
    ax.barh(y + h / 2, df["RMSE"], height=h, color=C["forecast"], label="RMSE")
    ax.set_yticks(y)
    ax.set_yticklabels(df["Model"])
    ax.invert_yaxis()
    for i, (m, r) in enumerate(zip(df["MAE"], df["RMSE"])):
        ax.text(m, i - h / 2, f" {_thousands(m)}", va="center", fontsize=8.5)
        ax.text(r, i + h / 2, f" {_thousands(r)}", va="center", fontsize=8.5)
    ax.set_title(title)
    ax.set_xlabel("Nilai kesalahan (jumlah streaming)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_xlim(0, float(df["RMSE"].max()) * 1.15)
    return fig


# --------------------------------------------------------------------------- #
# Bagian B: simulasi
# --------------------------------------------------------------------------- #
def fig_sim_series(result, title: str = "Deret simulasi"):
    d = result.data
    fig, ax = _new((10.8, 4.0))
    ax.plot(d.index, d["Jumlah_Streaming"], color=C["sim"], lw=1.2, label="Data simulasi")
    first = True
    for e in result.events:
        ax.axvspan(e["mulai"], e["selesai"] + pd.Timedelta(days=1), color=C["event"], alpha=0.20, lw=0,
                   label="Viral event" if first else None)
        ymax = ax.get_ylim()[1]
        ax.annotate(f"Viral {e['pct']:+.0f}%".replace(".", ","), xy=(e["mulai"], ymax), xytext=(3, -12),
                    textcoords="offset points", fontsize=8.5, color=C["event"], fontweight="bold")
        first = False
    first = True
    for w in result.vol_windows:
        ax.axvspan(w["mulai"], w["selesai"] + pd.Timedelta(days=1), color="#5B4B9A", alpha=0.10, lw=0,
                   label="Periode volatilitas berubah" if first else None)
        first = False
    if result.events or result.vol_windows:
        ax.legend(loc="upper left", ncol=3)
    ax.set_title(title)
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming (simulasi)")
    _fmt_y(ax)
    _fmt_dates(ax, d.index[0], d.index[-1])
    return fig


def fig_sim_components(result):
    """Komponen terpisah: T_t, S_t, W_t, V_t (bila dipakai), dan ε_t dengan pita ±2σ_t."""
    setup_style()
    d, c = result.data, result.config
    panels = [("Tren  T_t", d["Tren"], C["train"])]
    if c.seasonal:
        panels.append(("Musiman  S_t", d["Musiman"], C["test"]))
    if c.weekend:
        panels.append(("Efek weekend  W_t", d["Weekend"], C["weekend"]))
    if c.viral:
        panels.append(("Viral event  V_t", d["Viral"], C["event"]))
    n = len(panels) + 1
    fig, axes = plt.subplots(n, 1, figsize=(10.8, 1.9 * n + 0.8), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (name, ser, col) in zip(axes, panels):
        ax.plot(d.index, ser.values, color=col, lw=1.2)
        ax.set_ylabel(name, fontsize=9)
        _fmt_y(ax)
    ax = axes[-1]
    ax.plot(d.index, d["Noise"], color=C["muted"], lw=0.9, label="ε_t")
    ax.fill_between(d.index, -2 * d["Sigma_t"], 2 * d["Sigma_t"], color=C["sim"], alpha=0.15, lw=0, label="±2σ_t")
    ax.set_ylabel("Gangguan  ε_t", fontsize=9)
    ax.legend(loc="upper left", ncol=2)
    _fmt_y(ax)
    fig.suptitle("Komponen deret simulasi", x=0.01, ha="left", fontsize=12, fontweight="bold")
    axes[-1].set_xlabel("Tanggal")
    _fmt_dates(axes[-1], d.index[0], d.index[-1])
    return fig


# --------------------------------------------------------------------------- #
# Bagian C: perbandingan
# --------------------------------------------------------------------------- #
def fig_actual_vs_sim(actual: pd.Series, simulated: pd.Series):
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.0), constrained_layout=True)
    lo = min(actual.min(), simulated.min())
    hi = max(actual.max(), simulated.max())
    pad = (hi - lo) * 0.05
    for ax, s, name, col in ((axes[0], actual, "Data aktual (Excel)", C["ink"]),
                             (axes[1], simulated, "Data simulasi", C["sim"])):
        ax.plot(s.index, s.values, color=col, lw=1.1)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(name)
        ax.set_ylabel("Jumlah streaming")
        _fmt_y(ax)
        _fmt_dates(ax, s.index[0], s.index[-1])
    axes[1].set_xlabel("Tanggal")
    return fig


def fig_weekly_compare(profile: pd.DataFrame):
    fig, ax = _new((8.8, 3.8))
    x = np.arange(len(profile))
    w = 0.38
    ax.bar(x - w / 2, profile["Aktual"], width=w, color=C["ink"], label="Aktual")
    ax.bar(x + w / 2, profile["Simulasi"], width=w, color=C["sim"], label="Simulasi")
    ax.axhline(1.0, color=C["muted"], ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(profile.index)
    lo = min(profile.min().min(), 1.0)
    ax.set_ylim(max(0, lo - 0.1), profile.max().max() + 0.08)
    ax.set_title("Pola mingguan: indeks rata-rata hari terhadap rata-rata total")
    ax.set_ylabel("Indeks (1,0 = rata-rata total)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="upper left")
    return fig


def fig_hist_compare(actual: pd.Series, simulated: pd.Series):
    fig, ax = _new((7.8, 3.8))
    lo, hi = min(actual.min(), simulated.min()), max(actual.max(), simulated.max())
    bins = np.linspace(lo, hi, 31)
    ax.hist(actual.values, bins=bins, density=True, color=C["ink"], alpha=0.55, label="Aktual")
    ax.hist(simulated.values, bins=bins, density=True, color=C["sim"], alpha=0.55, label="Simulasi")
    ax.set_title("Distribusi nilai: aktual vs simulasi")
    ax.set_xlabel("Jumlah streaming")
    ax.set_ylabel("Kepadatan")
    ax.legend()
    ax.grid(axis="x", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
    return fig


def fig_scenarios(results: dict, ids: list | None = None):
    """Grafik deret antarskenario (panel kecil dengan sumbu-y bersama agar mudah dibandingkan)."""
    from .simulation import SCENARIOS
    setup_style()
    ids = list(ids or results.keys())
    ncols = 2
    nrows = math.ceil(len(ids) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.35 * nrows + 0.6), sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, sid in zip(axes, ids):
        r = results[sid]
        col = cfg.SCENARIO_COLORS[(sid - 1) % len(cfg.SCENARIO_COLORS)]
        ax.plot(r.data.index, r.data["Jumlah_Streaming"], color=col, lw=1.0)
        for e in r.events:
            ax.axvspan(e["mulai"], e["selesai"] + pd.Timedelta(days=1), color=C["event"], alpha=0.25, lw=0)
        ax.set_title(f"Skenario {sid}: {SCENARIOS[sid]['nama']}", fontsize=10)
        _fmt_y(ax)
        _fmt_dates(ax, r.data.index[0], r.data.index[-1])
    for ax in axes[len(ids):]:
        ax.axis("off")
    for ax in axes[:len(ids)]:
        ax.set_ylabel("")
    fig.supylabel("Jumlah streaming (simulasi)", fontsize=10)
    fig.supxlabel("Tanggal", fontsize=10)
    return fig


def fig_scenario_overlay(results: dict, ids: list | None = None):
    """Satu grafik dengan seluruh skenario terpilih (untuk melihat selisih level langsung)."""
    from .simulation import SCENARIOS
    fig, ax = _new((10.8, 4.2))
    for sid in (ids or results.keys()):
        r = results[sid]
        ax.plot(r.data.index, r.data["Jumlah_Streaming"], lw=1.0, alpha=0.9,
                color=cfg.SCENARIO_COLORS[(sid - 1) % len(cfg.SCENARIO_COLORS)], label=f"Skenario {sid}")
    ax.set_title("Perbandingan deret waktu antarskenario")
    ax.set_xlabel("Tanggal")
    ax.set_ylabel("Jumlah streaming (simulasi)")
    ax.legend(ncol=4, loc="upper left")
    _fmt_y(ax)
    first = next(iter(results.values()))
    _fmt_dates(ax, first.data.index[0], first.data.index[-1])
    return fig


def fig_scenario_metrics(table: pd.DataFrame):
    setup_style()
    metrics = [("Rata-rata", "Rata-rata streaming"), ("Fluktuasi (SD setelah tren)", "Fluktuasi (SD setelah tren)"),
               ("Weekend vs weekday (%)", "Weekend vs weekday (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    ids = list(table.index)
    cols = [cfg.SCENARIO_COLORS[(i - 1) % len(cfg.SCENARIO_COLORS)] for i in ids]
    for ax, (col, ttl) in zip(axes, metrics):
        bars = ax.bar([str(i) for i in ids], table[col], color=cols, width=0.7)
        ax.set_title(ttl, fontsize=10.5)
        ax.set_xlabel("Skenario")
        ax.grid(axis="x", visible=False)
        if col != "Weekend vs weekday (%)":
            _fmt_y(ax)
        ax.axhline(0, color=C["ink"], lw=0.6)
        if col == "Rata-rata":
            ax.set_ylim(table[col].min() * 0.9, table[col].max() * 1.04)
    return fig


def fig_sweep(df: pd.DataFrame):
    xcol = df.columns[0]
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), constrained_layout=True)
    for ax, (col, color) in zip(axes, (("Rata-rata", C["train"]), ("Simpangan baku", C["forecast"]))):
        ax.plot(df[xcol], df[col], marker="o", color=color, lw=2)
        ax.set_title(col, fontsize=10.5)
        ax.set_xlabel(xcol)
        _fmt_y(ax)
    return fig
