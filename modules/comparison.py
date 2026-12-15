"""Perbandingan (Bagian C pada instruksi).

* Data aktual vs data simulasi
* Antar skenario simulasi
* Pengaruh perubahan parameter (what-if) terhadap karakteristik deret
* Model deret waktu pada data simulasi

Semua interpretasi dibangun dari angka hasil perhitungan yang benar-benar dijalankan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from . import exploratory_analysis as ea
from . import simulation as sim
from .utils import fmt_num, fmt_pct, fmt_signed


# --------------------------------------------------------------------------- #
# Karakteristik deret
# --------------------------------------------------------------------------- #
def _eta2_by_position(detrended: np.ndarray, period: int) -> float:
    """Porsi ragam yang dijelaskan posisi dalam siklus (0-1) pada data tanpa tren."""
    n = detrended.size
    if period < 2 or n < 2 * period:
        return float("nan")
    pos = np.arange(n) % period
    grand = detrended.mean()
    ss_total = ((detrended - grand) ** 2).sum()
    if ss_total == 0:
        return float("nan")
    ss_between = sum(((detrended[pos == k] - grand).mean() ** 2) * (pos == k).sum() for k in range(period))
    return float(ss_between / ss_total)


def series_characteristics(series: pd.Series, period: int = cfg.SEASONAL_PERIOD) -> dict:
    """Ukuran ringkas karakteristik deret (dipakai membandingkan aktual vs simulasi vs skenario)."""
    y = series.astype(float)
    n = len(y)
    lt = ea.linear_trend(y)
    detr = (y - lt["fitted"]).to_numpy()
    out = {
        "n": n, "mean": float(y.mean()), "median": float(y.median()), "std": float(y.std(ddof=1)),
        "min": float(y.min()), "max": float(y.max()), "range": float(y.max() - y.min()),
        "slope": lt["slope"], "slope_p": lt["p_value"], "total_change_pct": lt["total_change_pct"],
        "std_detrended": float(np.std(detr, ddof=2)),
        "rolling_sd_30": float(y.rolling(30).std(ddof=1).mean()) if n >= 30 else float("nan"),
    }
    wd, we = y[y.index.dayofweek < 5], y[y.index.dayofweek >= 5]
    out["mean_weekday"] = float(wd.mean()) if len(wd) else float("nan")
    out["mean_weekend"] = float(we.mean()) if len(we) else float("nan")
    out["weekend_pct"] = float((out["mean_weekend"] - out["mean_weekday"]) / out["mean_weekday"] * 100) \
        if len(wd) and len(we) else float("nan")
    # pola mingguan (s = 7) berdasarkan hari kalender
    dow = y.index.dayofweek.to_numpy()
    if n >= 14:
        means = np.array([detr[dow == k].mean() if (dow == k).any() else np.nan for k in range(7)])
        grand = detr.mean()
        ss_t = ((detr - grand) ** 2).sum()
        ss_b = sum(((detr[dow == k].mean() - grand) ** 2) * (dow == k).sum() for k in range(7) if (dow == k).any())
        out["weekly_eta2"] = float(ss_b / ss_t) if ss_t else float("nan")
        day_means = y.groupby(dow).mean()
        out["weekly_spread_pct"] = float((day_means.max() - day_means.min()) / y.mean() * 100)
    else:
        out["weekly_eta2"] = out["weekly_spread_pct"] = float("nan")
    out["period_eta2"] = _eta2_by_position(detr, int(period))
    _, resid, _ = ea.trend_weekday_fit(y) if n >= 14 else (None, pd.Series(detr, index=y.index), None)
    out["std_resid"] = float(resid.std(ddof=1))
    return out


# --------------------------------------------------------------------------- #
# Data aktual vs data simulasi
# --------------------------------------------------------------------------- #
_MEASURES = [
    ("n", "Jumlah observasi", False), ("mean", "Rata-rata", True), ("median", "Median", True),
    ("std", "Simpangan baku", True), ("min", "Minimum", True), ("max", "Maksimum", True),
    ("slope", "Tren: slope regresi (streaming/hari)", False),
    ("total_change_pct", "Tren: perubahan total selama periode (%)", False),
    ("weekly_eta2", "Pola mingguan: ragam dijelaskan hari-dalam-minggu (0-1)", False),
    ("weekly_spread_pct", "Pola mingguan: rentang rata-rata antar hari (%)", False),
    ("std_detrended", "Fluktuasi: simpangan baku setelah tren dikeluarkan", True),
    ("std_resid", "Fluktuasi: SD residual (tren dan pola mingguan dikeluarkan)", True),
    ("rolling_sd_30", "Fluktuasi: rata-rata simpangan baku bergulir 30 hari", True),
    ("mean_weekday", "Rata-rata weekday", True), ("mean_weekend", "Rata-rata weekend", True),
    ("weekend_pct", "Perubahan weekend terhadap weekday (%)", False),
]


def compare_actual_vs_sim(actual: pd.Series, simulated: pd.Series,
                          sim_period: int = cfg.SEASONAL_PERIOD) -> pd.DataFrame:
    a = series_characteristics(actual)
    s = series_characteristics(simulated, sim_period)
    rows = []
    for key, label, relative in _MEASURES:
        va, vs = a[key], s[key]
        diff = vs - va if np.isfinite(va) and np.isfinite(vs) else float("nan")
        rel = diff / abs(va) * 100 if relative and np.isfinite(diff) and va != 0 else float("nan")
        rows.append({"Ukuran": label, "Aktual": va, "Simulasi": vs, "Selisih": diff, "Selisih (%)": rel})
    return pd.DataFrame(rows)


_DEC = {"Jumlah observasi": 0, "Tren: slope regresi (streaming/hari)": 2,
        "Pola mingguan: ragam dijelaskan hari-dalam-minggu (0-1)": 3}


def format_compare_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format tabel aktual vs simulasi menjadi teks gaya Indonesia dengan jumlah desimal per baris."""
    out = df.copy()
    for col in ("Aktual", "Simulasi", "Selisih"):
        out[col] = [fmt_num(v, _DEC.get(m, 1)) for m, v in zip(df["Ukuran"], df[col])]
    out["Selisih (%)"] = [fmt_pct(v, 1, True) if np.isfinite(v) else "-" for v in df["Selisih (%)"]]
    return out


def weekly_profile_compare(actual: pd.Series, simulated: pd.Series) -> pd.DataFrame:
    """Indeks rata-rata per hari (rata-rata hari / rata-rata total) untuk aktual dan simulasi."""
    out = pd.DataFrame(index=cfg.DAY_NAMES)
    for name, s in (("Aktual", actual), ("Simulasi", simulated)):
        m = s.groupby(s.index.dayofweek).mean().reindex(range(7))
        out[name] = (m / s.mean()).to_numpy()
    out.index.name = "Hari"
    return out


def compare_interpretation(table: pd.DataFrame) -> list:
    """Teks interpretasi perbandingan aktual vs simulasi (dari angka tabel)."""
    t = table.set_index("Ukuran")
    g = lambda label, col: float(t.loc[label, col])
    lv = {k: g(lab, "Selisih (%)") for k, lab in
          (("mean", "Rata-rata"), ("std", "Simpangan baku"))}
    lines = [
        f"Rata-rata simulasi {fmt_num(g('Rata-rata', 'Simulasi'))} vs aktual {fmt_num(g('Rata-rata', 'Aktual'))} "
        f"(selisih {fmt_pct(lv['mean'], 1, True)}); simpangan baku simulasi {fmt_num(g('Simpangan baku', 'Simulasi'))} "
        f"vs aktual {fmt_num(g('Simpangan baku', 'Aktual'))} ({fmt_pct(lv['std'], 1, True)}).",
        f"Tren: slope simulasi {fmt_signed(g('Tren: slope regresi (streaming/hari)', 'Simulasi'), 2)} vs aktual "
        f"{fmt_signed(g('Tren: slope regresi (streaming/hari)', 'Aktual'), 2)} streaming/hari.",
        f"Pola mingguan: hari-dalam-minggu menjelaskan "
        f"{fmt_pct(g('Pola mingguan: ragam dijelaskan hari-dalam-minggu (0-1)', 'Simulasi') * 100, 1)} ragam pada simulasi "
        f"dan {fmt_pct(g('Pola mingguan: ragam dijelaskan hari-dalam-minggu (0-1)', 'Aktual') * 100, 1)} pada data aktual.",
        f"Perubahan weekend: simulasi {fmt_pct(g('Perubahan weekend terhadap weekday (%)', 'Simulasi'), 1, True)} vs aktual "
        f"{fmt_pct(g('Perubahan weekend terhadap weekday (%)', 'Aktual'), 1, True)}.",
        "Data simulasi dibangkitkan dari asumsi dan parameter yang ditentukan pengguna; ia **tidak identik** dengan "
        "data aktual dan hanya dipakai untuk memahami perilaku deret waktu di bawah asumsi tersebut.",
    ]
    return lines


# --------------------------------------------------------------------------- #
# Penjelasan pengaruh parameter (dari komponen simulasi yang dibangkitkan)
# --------------------------------------------------------------------------- #
def parameter_effect_notes(result: sim.SimResult) -> list:
    """Penjelasan singkat dan kuantitatif pengaruh tiap parameter pada deret yang dibangkitkan."""
    c, d = result.config, result.data
    n = len(d)
    x = d[sim.SIM_COL]
    notes = []
    if c.trend != "none":
        total = c.effective_slope * (n - 1)
        notes.append(
            f"**Tren (β1 = {fmt_num(c.effective_slope, 2)})**: level bergeser {fmt_signed(total, 0)} streaming selama {n} hari "
            f"({fmt_pct(total / c.mu * 100, 1, True)} dari μ). Slope yang lebih besar menaikkan rata-rata dan memperbesar "
            "ragam total, tetapi tidak mengubah fluktuasi acak harian.")
    else:
        notes.append("**Tren**: tidak ada (β1 = 0) sehingga level deret berfluktuasi di sekitar μ.")
    if c.seasonal:
        notes.append(
            f"**Musiman (A = {fmt_num(c.amplitude)}, s = {c.period})**: selisih puncak ke lembah siklus = 2A = {fmt_num(2 * c.amplitude)} "
            f"streaming ({fmt_pct(2 * c.amplitude / c.mu * 100, 1)} dari μ). Rata-rata satu siklus = "
            f"{fmt_num(result.info['seasonal_cycle_mean'], 6)} sehingga amplitudo menambah ragam, bukan rata-rata. "
            f"Kontribusi ragamnya ≈ A²/2 = {fmt_num(c.amplitude ** 2 / 2)}.")
    if c.volatility == "constant":
        notes.append(f"**Noise (σ = {fmt_num(c.noise_sd)})**: ≈ {fmt_pct(c.noise_sd / c.mu * 100, 1)} dari μ. "
                     "Makin besar σ, makin kuat fluktuasi acak dan makin sulit pola tren/musiman terlihat; "
                     f"simpangan baku noise sampel = {fmt_num(result.info['noise_sd_sample'], 1)}.")
    if c.weekend:
        we = d["Akhir_pekan"]
        observed = float((x[we].mean() - x[~we].mean()) / x[~we].mean() * 100)
        extra = ""
        if c.seasonal and c.period == 7 and abs(observed - c.weekend_pct) > 3:
            if observed < c.weekend_pct:
                extra = (f" Selisih teramati ({fmt_pct(observed, 1, True)}) lebih kecil dari efek nominal "
                         f"({fmt_pct(c.weekend_pct, 1, True)}) karena komponen musiman s = 7 melemahkan Sabtu-Minggu menurut "
                         "fasenya terhadap kalender; sejajarkan puncak siklus dengan Sabtu (pergeseran fase) bila ingin keduanya "
                         "saling menguatkan.")
            else:
                extra = (f" Selisih teramati ({fmt_pct(observed, 1, True)}) lebih besar dari efek nominal "
                         f"({fmt_pct(c.weekend_pct, 1, True)}) karena puncak komponen musiman s = 7 jatuh dekat Sabtu-Minggu "
                         "sehingga memperkuat efek weekend.")
        notes.append(
            f"**Efek weekend ({fmt_signed(c.weekend_pct, 1)}%)**: W_t menambah rata-rata {fmt_num(d.loc[we, 'Weekend'].mean(), 0)} "
            f"streaming pada Sabtu-Minggu. Selisih rata-rata weekend vs weekday pada data simulasi = "
            f"{fmt_pct(observed, 1, True)}. Efek ini berbeda dari komponen musiman: musiman adalah siklus halus berperiode s, "
            "sedangkan efek weekend adalah lompatan khusus dua hari." + extra)
    if c.viral and result.events:
        extra = float(d["Viral"].sum())
        peak = float(d.loc[d["Viral_aktif"], "Viral"].max())
        notes.append(
            f"**Viral event**: {len(result.events)} periode; tambahan streaming total {fmt_signed(extra, 0)} "
            f"({fmt_pct(extra / x.sum() * 100, 2, True)} dari total deret), dengan lonjakan harian tertinggi {fmt_signed(peak, 0)}. "
            "Event menaikkan nilai maksimum dan simpangan baku, serta dapat menggeser rata-rata keseluruhan.")
    if c.volatility == "changing":
        lo, hi = result.info["sigma_range"]
        notes.append(f"**Volatilitas berubah**: σ_t berkisar {fmt_num(lo, 0)}-{fmt_num(hi, 0)}. Fluktuasi acak membesar hanya "
                     "pada periode yang ditentukan; di luar periode itu deret tetap tenang.")
    if c.volatility == "garch":
        lo, hi = result.info["sigma_range"]
        e2 = d["Noise"].to_numpy() ** 2
        r1 = float(np.corrcoef(e2[1:], e2[:-1])[0, 1])
        notes.append(f"**GARCH(1,1) (ω = {fmt_num(c.garch_omega, 1)}, α = {fmt_num(c.garch_alpha, 2)}, β = {fmt_num(c.garch_beta, 2)})**: "
                     f"σ_t berubah antara {fmt_num(lo, 0)} dan {fmt_num(hi, 0)} (σ tak bersyarat ≈ "
                     f"{fmt_num(result.info['garch_unconditional_sd'], 0)}). Autokorelasi ε² lag-1 = {fmt_num(r1, 3)} "
                     "menunjukkan pengelompokan volatilitas: gangguan besar cenderung diikuti gangguan besar.")
    return notes


# --------------------------------------------------------------------------- #
# Perbandingan antarskenario
# --------------------------------------------------------------------------- #
def _volatility_clustering(eps: np.ndarray) -> float:
    e2 = eps ** 2
    if e2.std() == 0:
        return float("nan")
    return float(np.corrcoef(e2[1:], e2[:-1])[0, 1])


def scenario_table(results: dict) -> pd.DataFrame:
    """Tabel perbandingan skenario (satu baris per skenario)."""
    rows = []
    for sid, r in results.items():
        d, c = r.data, r.config
        x = d[sim.SIM_COL]
        ch = series_characteristics(x, c.period if c.seasonal else cfg.SEASONAL_PERIOD)
        event_days = d["Viral_aktif"]
        viral_total = float(d["Viral"].sum())
        rows.append({
            "Skenario": sid, "Nama": sim.SCENARIOS[sid]["nama"],
            "Rata-rata": ch["mean"], "Simpangan baku": ch["std"], "Minimum": ch["min"], "Maksimum": ch["max"],
            "Rentang": ch["range"], "Slope tren (per hari)": ch["slope"],
            "Fluktuasi (SD setelah tren)": ch["std_detrended"], "SD bergulir 30 hari": ch["rolling_sd_30"],
            "Weekend nominal (%)": float(c.weekend_pct) if c.weekend else 0.0,
            "Weekend vs weekday (%)": ch["weekend_pct"],
            "Dampak viral (total streaming)": viral_total,
            "Dampak viral (% dari total)": viral_total / x.sum() * 100 if viral_total else 0.0,
            "σ_t maks / min": float(d["Sigma_t"].max() / d["Sigma_t"].min()) if d["Sigma_t"].min() > 0 else float("nan"),
            "Klaster volatilitas (ACF ε²)": _volatility_clustering(d["Noise"].to_numpy()),
        })
    return pd.DataFrame(rows).set_index("Skenario")


def scenario_interpretation(table: pd.DataFrame) -> list:
    """Interpretasi skenario dengan rata-rata tertinggi, fluktuasi terbesar, tren terkuat, dll."""
    t = table
    if t.empty:
        return []
    label = lambda sid: f"Skenario {sid} ({t.loc[sid, 'Nama']})"
    lines = []
    sid = t["Rata-rata"].idxmax()
    lines.append(f"**Rata-rata streaming tertinggi**: {label(sid)} sebesar {fmt_num(t.loc[sid, 'Rata-rata'])}; "
                 f"terendah: {label(t['Rata-rata'].idxmin())} ({fmt_num(t['Rata-rata'].min())}).")
    sid = t["Fluktuasi (SD setelah tren)"].idxmax()
    lines.append(f"**Fluktuasi terbesar** (simpangan baku setelah tren dikeluarkan): {label(sid)} "
                 f"({fmt_num(t.loc[sid, 'Fluktuasi (SD setelah tren)'])}); terkecil: "
                 f"{label(t['Fluktuasi (SD setelah tren)'].idxmin())} ({fmt_num(t['Fluktuasi (SD setelah tren)'].min())}).")
    sl = t["Slope tren (per hari)"]
    sid = sl.idxmax()
    trend_sc = [i for i in t.index if abs(sl[i]) > 1.0]
    if len(trend_sc) >= 2:
        spread = (sl[trend_sc].max() - sl[trend_sc].min()) / abs(sl[trend_sc].mean()) * 100
        lines.append(f"**Tren pertumbuhan terkuat** (slope regresi): {label(sid)} ({fmt_signed(sl[sid], 2)}/hari). "
                     f"Skenario bertren memakai β1 yang sama, sehingga selisih slope antar skenario hanya {fmt_pct(spread, 1)}: "
                     "perbedaan kecil berasal dari variasi acak serta komponen lain (weekend, viral) yang sedikit menggeser kemiringan.")
    else:
        lines.append(f"**Tren pertumbuhan terkuat** (slope regresi): {label(sid)} ({fmt_signed(sl[sid], 2)}/hari).")
    wk = t["Weekend vs weekday (%)"]
    sid = wk.abs().idxmax()
    nominal = float(t.loc[sid, "Weekend nominal (%)"])
    if nominal == 0:
        lines.append(f"**Perbedaan weekday-weekend terbesar (teramati)**: {label(sid)} ({fmt_pct(wk[sid], 1, True)}). "
                     "Skenario ini tidak mengaktifkan efek weekend; selisih tersebut berasal dari fase komponen musiman "
                     "s = 7 terhadap kalender (puncak/lembah sinus tidak selalu jatuh pada hari kerja), bukan dari W_t.")
    else:
        lines.append(f"**Perbedaan weekday-weekend terbesar (teramati)**: {label(sid)} ({fmt_pct(wk[sid], 1, True)}) "
                     f"dengan efek weekend nominal {fmt_pct(nominal, 1, True)}. Selisih teramati dapat berbeda dari nominal "
                     "karena komponen musiman s = 7 dan noise ikut memengaruhi rata-rata Sabtu-Minggu.")
    if (t["Dampak viral (total streaming)"] != 0).any():
        sid = t["Dampak viral (total streaming)"].abs().idxmax()
        lines.append(f"**Dampak viral event**: {label(sid)} menambah {fmt_signed(t.loc[sid, 'Dampak viral (total streaming)'], 0)} streaming "
                     f"({fmt_pct(t.loc[sid, 'Dampak viral (% dari total)'], 2, True)} dari total deret).")
    vol = t["σ_t maks / min"]
    if (vol > 1.001).any():
        sid = vol.idxmax()
        lines.append(f"**Dampak volatilitas**: {label(sid)} memiliki rasio σ_t maks/min {fmt_num(vol[sid], 2)}; "
                     f"autokorelasi ε² lag-1 = {fmt_num(t.loc[sid, 'Klaster volatilitas (ACF ε²)'], 3)} "
                     "(nilai positif menandakan pengelompokan volatilitas).")
    return lines


# --------------------------------------------------------------------------- #
# What-if: pengaruh satu parameter terhadap karakteristik deret
# --------------------------------------------------------------------------- #
SWEEP_PARAMS = {
    "slope": "Slope tren (β1)", "amplitude": "Amplitudo musiman (A)", "noise_sd": "Simpangan baku noise (σ)",
    "weekend_pct": "Efek weekend (%)", "viral_pct": "Lonjakan viral event (%)",
}


def parameter_sweep(base: sim.SimConfig, param: str, values: list) -> pd.DataFrame:
    """Bangkitkan ulang deret (seed sama) untuk beberapa nilai satu parameter dan bandingkan hasilnya."""
    rows = []
    for v in values:
        c = sim.config_from_dict(base.to_dict())
        if param == "slope":
            c.slope = float(v)
            c.trend = "none" if v == 0 else ("up" if v > 0 else "down")
        elif param == "amplitude":
            c.amplitude, c.seasonal = float(v), v > 0
        elif param == "noise_sd":
            c.noise_sd = float(v)
            c.volatility = "constant"
        elif param == "weekend_pct":
            c.weekend_pct, c.weekend = float(v), v != 0
        elif param == "viral_pct":
            c.viral = v != 0
            c.viral_events = [{**(c.viral_events[0] if c.viral_events else sim.default_events(c.n_obs)[0]), "pct": float(v)}]
        else:
            raise ValueError(f"Parameter tidak dikenal: {param}")
        r = sim.generate(c)
        ch = series_characteristics(r.data[sim.SIM_COL], c.period if c.seasonal else cfg.SEASONAL_PERIOD)
        rows.append({SWEEP_PARAMS[param]: v, "Rata-rata": ch["mean"], "Simpangan baku": ch["std"],
                     "Maksimum": ch["max"], "Slope regresi": ch["slope"],
                     "Weekend vs weekday (%)": ch["weekend_pct"], "SD setelah tren": ch["std_detrended"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Model deret waktu pada data simulasi
# --------------------------------------------------------------------------- #
def default_model_specs(period: int = cfg.SEASONAL_PERIOD, positive: bool = True) -> list:
    """Satu spesifikasi wakil tiap keluarga model untuk dibandingkan pada data simulasi."""
    from . import forecasting_models as fm
    specs = [
        fm.make_spec("holt"),
        fm.make_spec("holt_winters", seasonal="add", s=period),
        fm.make_spec("ets", error="add", trend="add", seasonal="add", s=period),
        fm.make_spec("arima", p=1, d=1, q=1),
        fm.make_spec("sarima", p=1, d=1, q=1, P=1, D=1, Q=1, s=period),
    ]
    if positive:
        specs.insert(2, fm.make_spec("holt_winters", seasonal="mul", s=period))
    return specs


def evaluate_models_on_simulation(result: sim.SimResult, specs: list | None = None,
                                  train_frac: float = cfg.TRAIN_FRACTION,
                                  lb_lag: int = cfg.LJUNG_BOX_LAG, ets_auto: bool = False) -> dict:
    """Terapkan model pada deret simulasi dan bandingkan dengan sinyal sebenarnya (diketahui dari komponen)."""
    from . import model_evaluation as me
    x = result.data[sim.SIM_COL].astype(float)
    x.index = pd.DatetimeIndex(x.index, freq="D")
    period = result.config.period if result.config.seasonal else cfg.SEASONAL_PERIOD
    if specs is None:
        specs = default_model_specs(period, positive=bool((x > 0).all()))
    suite = me.run_model_suite(x, specs, train_frac=train_frac, ets_auto=ets_auto, s=period,
                               lb_lag=lb_lag, seed=result.config.seed)
    signal = result.data["Sinyal"]
    test_idx = suite["split"].test.index
    rows = []
    for o in suite["outcomes"]:
        row = {"Model": o.label, "Status": o.status.capitalize(),
               "AIC": o.aic if o.ok else np.nan, "BIC": o.bic if o.ok else np.nan,
               "MAE": o.metrics.get("mae", np.nan) if o.ok else np.nan,
               "RMSE": o.metrics.get("rmse", np.nan) if o.ok else np.nan}
        if o.ok:
            f = o.forecast["mean"].reindex(test_idx)
            row["RMSE vs sinyal sebenarnya"] = float(np.sqrt(np.mean((f.to_numpy() - signal.reindex(test_idx).to_numpy()) ** 2)))
            row["Ljung-Box p"] = o.diagnostics["lb_p"]
            row["Autokorelasi residual?"] = "Ya" if o.diagnostics["autocorrelated"] else "Tidak"
            row["Pola musiman tertangkap?"] = (
                "-" if not suite["traits"]["has_weekly_seasonality"] else
                ("Ya" if abs(o.diagnostics["rho_seasonal"].get(cfg.SEASONAL_PERIOD, np.nan)) <= o.diagnostics["acf_band"] else "Tidak"))
        else:
            row["RMSE vs sinyal sebenarnya"] = np.nan
            row["Ljung-Box p"] = np.nan
            row["Autokorelasi residual?"] = "-"
            row["Pola musiman tertangkap?"] = "-"
        row["Keterangan"] = "" if o.status == "sukses" else o.message
        rows.append(row)
    table = pd.DataFrame(rows)
    suite["table"] = table
    suite["series"] = x
    return suite
