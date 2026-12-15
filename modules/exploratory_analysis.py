"""Eksplorasi pola deret waktu StreamCast (Bagian A, Bab 5 pada instruksi).

Setiap fungsi mengembalikan angka/tabel dan teks interpretasi yang dibangun dari
hasil perhitungan aktual (bukan teks tetap), sehingga kesimpulan selalu sesuai data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .utils import fmt_date, fmt_num, fmt_p, fmt_pct, fmt_signed

ALPHA = cfg.ALPHA


# --------------------------------------------------------------------------- #
# Alat bantu
# --------------------------------------------------------------------------- #
def trend_weekday_fit(series: pd.Series):
    """Regresi OLS: X_t = a + b*t + efek hari (dummy Selasa..Minggu).

    Dipakai untuk mengeluarkan tren dan pola mingguan sehingga tersisa komponen tak teratur.
    Mengembalikan (fitted, residual, koefisien).
    """
    y = series.to_numpy(dtype=float)
    n = y.size
    t = np.arange(n, dtype=float)
    dow = series.index.dayofweek.to_numpy()
    X = np.column_stack([np.ones(n), t] + [(dow == k).astype(float) for k in range(1, 7)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    return (pd.Series(fitted, index=series.index, name="fitted"),
            pd.Series(y - fitted, index=series.index, name="residual"), beta)


def _group_periods(flags: pd.Series, series: pd.Series, max_gap: int = 1) -> pd.DataFrame:
    """Gabungkan hari-hari terdeteksi yang berurutan (selisih <= max_gap hari) menjadi periode."""
    idx = np.flatnonzero(flags.to_numpy())
    cols = ["Mulai", "Selesai", "Durasi (hari)", "Hari terdeteksi", "Rata-rata streaming",
            "Puncak", "Tanggal puncak"]
    if idx.size == 0:
        return pd.DataFrame(columns=cols)
    groups, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))
    rows = []
    for a, b in groups:
        seg = series.iloc[a:b + 1]
        rows.append({
            "Mulai": seg.index[0], "Selesai": seg.index[-1], "Durasi (hari)": len(seg),
            "Hari terdeteksi": int(flags.iloc[a:b + 1].sum()),
            "Rata-rata streaming": float(seg.mean()), "Puncak": float(seg.max()),
            "Tanggal puncak": seg.idxmax(),
        })
    return pd.DataFrame(rows, columns=cols)


# --------------------------------------------------------------------------- #
# 5.1 Tren
# --------------------------------------------------------------------------- #
def linear_trend(series: pd.Series) -> dict:
    y = series.to_numpy(dtype=float)
    t = np.arange(y.size)
    lr = stats.linregress(t, y)
    total = lr.slope * (y.size - 1)
    return {
        "slope": float(lr.slope), "intercept": float(lr.intercept),
        "r2": float(lr.rvalue ** 2), "p_value": float(lr.pvalue), "stderr": float(lr.stderr),
        "fitted": pd.Series(lr.intercept + lr.slope * t, index=series.index, name="Tren linear"),
        "total_change": float(total),
        "total_change_pct": float(total / lr.intercept * 100) if lr.intercept else float("nan"),
    }


def rolling_mean(series: pd.Series, window: int = 30) -> pd.Series:
    """Rata-rata bergulir terpusat (tepi diberi NaN agar tidak bias)."""
    return series.rolling(int(window), center=True, min_periods=int(window)).mean()


def weekly_mean_trend_test(series: pd.Series, block: int = 7) -> dict:
    """Uji Mann-Kendall (via tau Kendall) + kemiringan Theil-Sen pada rata-rata mingguan.

    Rata-rata per blok 7 hari menghilangkan pola mingguan sehingga uji tren lebih adil.
    """
    nb = len(series) // block
    vals = series.iloc[: nb * block].to_numpy(dtype=float).reshape(nb, block).mean(axis=1)
    x = np.arange(nb)
    tau, p = stats.kendalltau(x, vals)
    sen = stats.theilslopes(vals, x)
    return {"tau": float(tau), "p_value": float(p), "n_blocks": int(nb),
            "sen_slope_per_day": float(sen[0] / block),
            "first_block_mean": float(vals[0]), "last_block_mean": float(vals[-1])}


def yearly_summary(series: pd.Series) -> pd.DataFrame:
    rows = []
    for yr, seg in series.groupby(series.index.year):
        t = np.arange(len(seg))
        slope = stats.linregress(t, seg.to_numpy(dtype=float)).slope if len(seg) > 2 else np.nan
        rows.append({"Tahun": int(yr), "N hari": len(seg), "Rata-rata": seg.mean(),
                     "Simpangan baku": seg.std(ddof=1), "Minimum": seg.min(),
                     "Maksimum": seg.max(), "Slope (per hari)": slope})
    return pd.DataFrame(rows).set_index("Tahun")


def monthly_table(series: pd.Series) -> pd.DataFrame:
    """Rata-rata bulanan: baris = bulan, kolom = tahun."""
    g = series.groupby([series.index.month, series.index.year]).mean().unstack()
    g.index = [cfg.MONTH_ABBR[m - 1] for m in g.index]
    g.index.name = "Bulan"
    return g


def trend_assessment(series: pd.Series) -> dict:
    """Simpulan tren berdasarkan seluruh observasi: regresi linear + Mann-Kendall."""
    lt = linear_trend(series)
    mk = weekly_mean_trend_test(series)
    yrs = yearly_summary(series)
    sig_lin, sig_mk = lt["p_value"] < ALPHA, mk["p_value"] < ALPHA
    up = lt["slope"] > 0
    if sig_lin and sig_mk:
        label = "meningkat" if up else "menurun"
        verdict = (f"Data menunjukkan kecenderungan **{label}**: kedua uji (regresi linear dan "
                   "Mann-Kendall pada rata-rata mingguan) signifikan pada α = 0,05.")
    elif sig_lin or sig_mk:
        label = "indikasi tren"
        verdict = ("Hanya salah satu uji yang signifikan, sehingga tren hanya **terindikasi** "
                   "dan perlu ditafsirkan dengan hati-hati.")
    else:
        label = "relatif stabil"
        verdict = ("Tidak ada bukti tren yang kuat: data **relatif stabil** secara umum "
                   "pada α = 0,05.")
    parts = [
        f"Garis tren linear memiliki slope **{fmt_signed(lt['slope'], 2)} streaming/hari** "
        f"(≈ {fmt_signed(lt['total_change'], 0)} streaming atau {fmt_pct(lt['total_change_pct'], 1, True)} "
        f"selama {len(series)} hari; p-value {fmt_p(lt['p_value'])}; R² = {fmt_num(lt['r2'], 3)}). "
        f"R² tidak mendekati 1 karena variasi mingguan ikut menyumbang ragam data.",
        f"Uji Mann-Kendall pada {mk['n_blocks']} rata-rata mingguan: τ = {fmt_num(mk['tau'], 3)}, "
        f"p-value {fmt_p(mk['p_value'])}; kemiringan Theil-Sen ≈ "
        f"{fmt_signed(mk['sen_slope_per_day'], 2)} streaming/hari.",
    ]
    if len(yrs) >= 2:
        first, last = yrs.iloc[0], yrs.iloc[-1]
        change = (last["Rata-rata"] - first["Rata-rata"]) / first["Rata-rata"] * 100
        parts.append(
            f"Rata-rata tahunan: {yrs.index[0]} = {fmt_num(first['Rata-rata'])}, "
            f"{yrs.index[-1]} = {fmt_num(last['Rata-rata'])} ({fmt_pct(change, 1, True)}).")
        slopes = yrs["Slope (per hari)"].dropna()
        if len(slopes) >= 2 and (slopes.min() < 0.5 * slopes.max() or slopes.min() <= 0):
            parts.append("Laju perubahan **tidak konstan** antar tahun (slope per tahun: "
                         + ", ".join(f"{i} = {fmt_signed(v, 2)}" for i, v in slopes.items())
                         + "), sehingga satu garis lurus hanya ringkasan kasar tren.")
        elif len(slopes) >= 2 and lt["slope"] != 0 and \
                abs(lt["slope"] - slopes.mean()) / abs(lt["slope"]) > 0.25:
            parts.append(
                "Slope di dalam tiap tahun ("
                + ", ".join(f"{i} = {fmt_signed(v, 2)}" for i, v in slopes.items())
                + f" streaming/hari) berbeda dari slope keseluruhan ({fmt_signed(lt['slope'], 2)}): sebagian "
                "kenaikan terjadi sebagai perpindahan level antar tahun, bukan hanya kenaikan bertahap, "
                "sehingga tren linear tunggal hanya ringkasan kasar.")
    parts.append("Kesimpulan di atas bertumpu pada seluruh observasi, bukan pada satu-dua titik data.")
    return {"label": label, "verdict": verdict, "linear": lt, "mann_kendall": mk,
            "yearly": yrs, "text": parts}


# --------------------------------------------------------------------------- #
# 5.2 Pola mingguan
# --------------------------------------------------------------------------- #
def weekly_pattern(series: pd.Series) -> pd.DataFrame:
    g = series.groupby(series.index.dayofweek)
    out = pd.DataFrame({
        "Rata-rata": g.mean(), "Median": g.median(), "Simpangan baku": g.std(ddof=1),
        "Minimum": g.min(), "Maksimum": g.max(), "N hari": g.size(),
    }).reindex(range(7))
    out.index = cfg.DAY_NAMES
    out.index.name = "Hari"
    out["Indeks (rata-rata hari / rata-rata total)"] = out["Rata-rata"] / series.mean()
    return out


def weekly_pattern_test(series: pd.Series) -> dict:
    """Uji apakah rata-rata antar hari berbeda (Kruskal-Wallis) pada data tanpa tren linear."""
    fitted_trend = linear_trend(series)["fitted"]
    detr = (series - fitted_trend).to_numpy()
    dow = series.index.dayofweek.to_numpy()
    groups = [detr[dow == k] for k in range(7)]
    h, p = stats.kruskal(*groups)
    grand = detr.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((detr - grand) ** 2).sum()
    eta2 = ss_between / ss_total if ss_total else float("nan")
    return {"h": float(h), "p_value": float(p), "eta2": float(eta2)}


def weekday_weekend(series: pd.Series) -> dict:
    """Perbandingan weekday (Senin-Jumat) dan weekend (Sabtu-Minggu)."""
    wd = series[series.index.dayofweek < 5]
    we = series[series.index.dayofweek >= 5]
    m_wd, m_we = float(wd.mean()), float(we.mean())
    diff = m_we - m_wd
    pct = diff / m_wd * 100                                   # rumus pada instruksi proyek
    t, p = stats.ttest_ind(we, wd, equal_var=False)           # Welch
    # kontrol tren: bagi dengan rata-rata bergulir 7 hari (memuat seluruh hari dalam seminggu)
    ma7 = series.rolling(7, center=True, min_periods=7).mean()
    rel = (series / ma7).dropna()
    rel_we = float(rel[rel.index.dayofweek >= 5].mean())
    rel_wd = float(rel[rel.index.dayofweek < 5].mean())
    pattern = weekly_pattern(series)
    top3 = pattern["Rata-rata"].sort_values(ascending=False).index[:3].tolist()
    weekday_in_top = [d for d in top3 if d in cfg.DAY_NAMES[:5]]
    arah = "lebih tinggi" if diff > 0 else "lebih rendah"
    text = [
        f"Rata-rata streaming weekday **{fmt_num(m_wd, 1)}** (n = {len(wd)} hari) dan weekend "
        f"**{fmt_num(m_we, 1)}** (n = {len(we)} hari). Selisihnya {fmt_signed(diff, 1)} streaming, "
        f"yaitu weekend {arah} {fmt_pct(abs(pct), 2)} dibanding weekday "
        f"(perubahan weekend = {fmt_pct(pct, 2, True)}).",
        f"Uji t Welch: t = {fmt_num(t, 2)}, p-value {fmt_p(p)} -> perbedaan "
        + ("signifikan" if p < ALPHA else "tidak signifikan") + " pada α = 0,05. "
        "(p-value bersifat indikatif karena data harian berautokorelasi.)",
        f"Dengan tren dikendalikan (nilai dibagi rata-rata bergulir 7 hari), weekend berada pada "
        f"{fmt_num(rel_we * 100, 1)}% dan weekday pada {fmt_num(rel_wd * 100, 1)}% dari rata-rata mingguan, "
        f"sehingga arah perbedaan tidak disebabkan oleh tren.",
    ]
    if weekday_in_top:
        text.append(f"Catatan: {', '.join(weekday_in_top)} (weekday) termasuk tiga hari tertinggi "
                    "sehingga aktivitas mulai meningkat menjelang akhir pekan.")
    return {"mean_weekday": m_wd, "mean_weekend": m_we, "diff": float(diff), "pct": float(pct),
            "n_weekday": int(len(wd)), "n_weekend": int(len(we)), "t": float(t), "p_value": float(p),
            "rel_weekend": rel_we, "rel_weekday": rel_wd,
            "pct_trend_controlled": float((rel_we / rel_wd - 1) * 100), "text": text}


def weekly_interpretation(series: pd.Series) -> list:
    pat, test = weekly_pattern(series), weekly_pattern_test(series)
    hi, lo = pat["Rata-rata"].idxmax(), pat["Rata-rata"].idxmin()
    spread = (pat["Rata-rata"].max() - pat["Rata-rata"].min()) / series.mean() * 100
    return [
        f"Hari tertinggi: **{hi}** ({fmt_num(pat.loc[hi, 'Rata-rata'], 1)}); hari terendah: "
        f"**{lo}** ({fmt_num(pat.loc[lo, 'Rata-rata'], 1)}). Rentang rata-rata antar hari "
        f"≈ {fmt_pct(spread, 1)} dari rata-rata keseluruhan.",
        f"Uji Kruskal-Wallis (tren dikeluarkan): H = {fmt_num(test['h'], 1)}, p-value {fmt_p(test['p_value'])} -> "
        + ("terdapat perbedaan signifikan antar hari (pola mingguan, s = 7, terkonfirmasi)."
           if test["p_value"] < ALPHA else "tidak ada bukti perbedaan antar hari.")
        + f" Hari dalam minggu menjelaskan sekitar {fmt_pct(test['eta2'] * 100, 1)} ragam data "
          "setelah tren linear dikeluarkan.",
    ]


# --------------------------------------------------------------------------- #
# 5.4 Periode streaming tinggi
# --------------------------------------------------------------------------- #
HIGH_METHODS = {
    "resid": "Z-score residual (tren dan pola mingguan dikeluarkan)",
    "ma7": "Rata-rata bergulir 7 hari terhadap tren (z-score)",
    "zscore": "Z-score data mentah",
    "iqr": "IQR (Q3 + k × IQR) data mentah",
    "persentil": "Persentil data mentah",
}
HIGH_DEFAULTS = {"resid": 2.5, "ma7": 2.0, "zscore": 2.0, "iqr": 1.5, "persentil": 95.0}
HIGH_RANGES = {"resid": (1.5, 4.0), "ma7": (1.0, 3.5), "zscore": (1.0, 4.0),
               "iqr": (0.5, 3.0), "persentil": (80.0, 99.5)}


def detect_high_periods(series: pd.Series, method: str = "resid",
                        threshold: float | None = None, max_gap: int = 1) -> dict:
    """Tandai hari berstreaming relatif tinggi dengan metode yang dapat dijelaskan."""
    if method not in HIGH_METHODS:
        raise ValueError(f"Metode tidak dikenal: {method}")
    k = HIGH_DEFAULTS[method] if threshold is None else float(threshold)
    s = series.astype(float)
    cutoff, desc = None, ""
    if method == "resid":
        _, resid, _ = trend_weekday_fit(s)
        score = (resid - resid.mean()) / resid.std(ddof=1)
        flags = score >= k
        desc = f"z-score residual ≥ {fmt_num(k, 2)}"
    elif method == "ma7":
        ma7 = s.rolling(7, center=True, min_periods=7).mean()
        dev = ma7 - linear_trend(s)["fitted"]
        score = (dev - dev.mean()) / dev.std(ddof=1)
        flags = (score >= k).fillna(False)
        desc = f"z-score MA-7 terhadap tren ≥ {fmt_num(k, 2)}"
    elif method == "zscore":
        score = (s - s.mean()) / s.std(ddof=1)
        flags = score >= k
        cutoff = s.mean() + k * s.std(ddof=1)
        desc = f"z-score ≥ {fmt_num(k, 2)} (nilai ≥ {fmt_num(cutoff)})"
    elif method == "iqr":
        q1, q3 = np.percentile(s, [25, 75])
        cutoff = q3 + k * (q3 - q1)
        score = (s - q3) / (q3 - q1)
        flags = s > cutoff
        desc = f"nilai > Q3 + {fmt_num(k, 2)}×IQR = {fmt_num(cutoff)}"
    else:  # persentil
        cutoff = np.percentile(s, k)
        score = s.rank(pct=True) * 100
        flags = s >= cutoff
        desc = f"nilai ≥ persentil ke-{fmt_num(k, 1)} = {fmt_num(cutoff)}"
    flags = flags.astype(bool)
    days = pd.DataFrame({
        "Tanggal": s.index[flags], "Hari": [cfg.DAY_NAMES[d] for d in s.index[flags].dayofweek],
        "Jumlah streaming": s[flags].to_numpy(), "Skor": score[flags].to_numpy(),
    }).reset_index(drop=True)
    periods = _group_periods(flags, s, max_gap=max_gap)
    n_days = int(flags.sum())
    share_we = float((s.index[flags].dayofweek >= 5).mean()) if n_days else float("nan")
    text = []
    if n_days == 0:
        text.append("Tidak ada hari yang memenuhi kriteria pada ambang saat ini.")
    else:
        text.append(f"Kriteria: {desc}. Terdeteksi **{n_days} hari** dalam **{len(periods)} periode**.")
        if method in ("zscore", "iqr", "persentil"):
            text.append("Metode berbasis data mentah dipengaruhi tren dan pola mingguan: "
                        f"{fmt_pct(share_we * 100, 0)} hari terdeteksi jatuh pada akhir pekan dan hari-hari "
                        "tinggi cenderung menumpuk pada periode akhir data. Gunakan metode residual atau "
                        "MA-7 untuk menyingkirkan kedua pengaruh itu.")
    text.append("Peringatan: hari terdeteksi tinggi **bukan bukti viral event**; tanpa informasi "
                "eksternal (kampanye, rilis konten) lonjakan hanya dapat disebut *periode relatif tinggi*.")
    return {"method": method, "label": HIGH_METHODS[method], "threshold": k, "criterion": desc,
            "cutoff": cutoff, "score": score, "flags": flags, "days": days, "periods": periods,
            "n_days": n_days, "n_periods": int(len(periods)), "share_weekend": share_we, "text": text}


# --------------------------------------------------------------------------- #
# 5.5 Fluktuasi
# --------------------------------------------------------------------------- #
def volatility_analysis(series: pd.Series, window: int = 30) -> dict:
    s = series.astype(float)
    _, resid, _ = trend_weekday_fit(s)
    rs_raw = s.rolling(window).std(ddof=1)
    rs_res = resid.rolling(window).std(ddof=1)
    cv = rs_raw / s.rolling(window).mean() * 100
    half = len(resid) // 2
    lev_stat, lev_p = stats.levene(resid.iloc[:half], resid.iloc[half:])
    arch_p = arch_stat = None
    try:
        from statsmodels.stats.diagnostic import het_arch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            out = het_arch(resid.to_numpy(), nlags=5)
        arch_stat, arch_p = float(out[0]), float(out[1])
    except Exception:
        pass
    ratio = float(rs_res.max() / rs_res.min())
    yearly_sd = resid.groupby(resid.index.year).std(ddof=1)
    kelas = ("relatif stabil" if ratio < 1.5 else "cukup bervariasi" if ratio < 2.5
             else "sangat bervariasi")
    text = [
        f"Simpangan baku seluruh data {fmt_num(s.std(ddof=1), 1)} atau {fmt_pct(s.std(ddof=1) / s.mean() * 100, 1)} "
        f"dari rata-rata (koefisien variasi). Simpangan baku bergulir {window} hari pada data mentah "
        f"berkisar {fmt_num(rs_raw.min(), 0)} hingga {fmt_num(rs_raw.max(), 0)}.",
        f"Pada residual (tren dan pola mingguan dikeluarkan), simpangan baku bergulir berkisar "
        f"{fmt_num(rs_res.min(), 0)}-{fmt_num(rs_res.max(), 0)} (rasio maks/min = {fmt_num(ratio, 2)}); "
        f"fluktuasi acaknya **{kelas}** menurut aturan praktis rasio < 1,5 stabil dan > 2,5 sangat bervariasi.",
        f"Uji Levene paruh pertama vs kedua: p-value {fmt_p(lev_p)} -> ragam residual "
        + ("berbeda signifikan antar paruh." if lev_p < ALPHA else "tidak berbeda signifikan."),
    ]
    if arch_p is not None:
        text.append(f"Uji ARCH-LM (5 lag) pada residual: p-value {fmt_p(arch_p)} -> "
                    + ("ada indikasi pengelompokan volatilitas (efek ARCH/GARCH)."
                       if arch_p < ALPHA else "tidak ada bukti pengelompokan volatilitas."))
    return {"window": window, "rolling_std": rs_raw, "rolling_std_resid": rs_res, "cv": cv,
            "resid": resid, "levene_p": float(lev_p), "arch_lm_p": arch_p, "arch_lm_stat": arch_stat,
            "ratio": ratio, "class": kelas, "yearly_resid_sd": yearly_sd, "text": text}


# --------------------------------------------------------------------------- #
# Stasioneritas (panduan memilih d dan D)
# --------------------------------------------------------------------------- #
def _adf_stat_p(values) -> tuple:
    """Statistik dan p-value ADF; tahan terhadap perubahan tipe return antar versi statsmodels."""
    from statsmodels.tsa.stattools import adfuller
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        out = adfuller(np.asarray(values, dtype=float), autolag="AIC")
    if hasattr(out, "pvalue"):               # ADFullerResult (statsmodels baru)
        return float(out.statistic), float(out.pvalue)
    return float(out[0]), float(out[1])      # tuple (statsmodels lama)


def adf_table(series: pd.Series, s: int = cfg.SEASONAL_PERIOD) -> pd.DataFrame:
    x = series.astype(float)
    variants = [
        ("Level (tanpa diferensiasi)", x),
        ("Diferensiasi biasa (d = 1)", x.diff().dropna()),
        (f"Diferensiasi musiman (D = 1, lag {s})", x.diff(s).dropna()),
        (f"d = 1 dan D = 1 (lag {s})", x.diff().diff(s).dropna()),
    ]
    rows = []
    for name, v in variants:
        stat, p = _adf_stat_p(v.to_numpy())
        rows.append({"Transformasi": name, "Statistik ADF": stat, "p-value": p,
                     "Kesimpulan (α = 0,05)": "Stasioner (H0 akar unit ditolak)" if p < ALPHA
                     else "Belum stasioner (H0 akar unit tidak ditolak)"})
    return pd.DataFrame(rows)


def data_traits(series: pd.Series) -> dict:
    """Ciri data (tren & musiman mingguan) dari data yang diberikan.

    Dipanggil hanya pada data TRAINING saat memilih model agar tidak ada kebocoran
    informasi dari data testing.
    """
    lt = linear_trend(series)
    mk = weekly_mean_trend_test(series)
    wk = weekly_pattern_test(series)
    return {
        "has_trend": bool(lt["p_value"] < ALPHA and mk["p_value"] < ALPHA),
        "has_weekly_seasonality": bool(wk["p_value"] < ALPHA and wk["eta2"] > 0.05),
        "slope": lt["slope"], "trend_p": lt["p_value"], "weekly_p": wk["p_value"],
        "weekly_eta2": wk["eta2"],
    }
