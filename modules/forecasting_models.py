"""Model deret waktu StreamCast: Holt, Holt-Winters, ETS, ARIMA, dan SARIMA.

Rancangan anti-kebocoran data (data leakage):
* ``estimate_model`` hanya menerima data TRAINING dan jumlah langkah peramalan.
  Data testing tidak pernah masuk ke fungsi estimasi.
* Metrik pada data testing dihitung terpisah (``attach_test_metrics``) setelah
  model selesai diestimasi.
* AIC/BIC berasal dari model yang diestimasi pada data training.

Setiap model dijalankan terisolasi: kegagalan satu model menghasilkan ``ModelOutcome``
berstatus "gagal" beserta alasannya, bukan menghentikan aplikasi.
"""
from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import config as cfg
from .utils import fmt_num, fmt_p, is_int_like

try:  # scikit-learn dipakai untuk metrik evaluasi; bila tidak ada, rumus numpy yang setara dipakai
    from sklearn.metrics import mean_absolute_error as _sk_mae
    from sklearn.metrics import mean_squared_error as _sk_mse
    HAS_SKLEARN = True
except Exception:  # pragma: no cover
    HAS_SKLEARN = False

try:  # statsmodels diperlukan untuk seluruh model; kegagalan impor ditangani dengan pesan jelas
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.stattools import acf as _acf
    HAS_STATSMODELS = True
    STATSMODELS_ERROR = ""
except Exception as _exc:  # pragma: no cover
    HAS_STATSMODELS = False
    STATSMODELS_ERROR = str(_exc)

FAMILIES = {"holt": "Holt", "holt_winters": "Holt-Winters", "ets": "ETS",
            "arima": "ARIMA", "sarima": "SARIMA"}

# Batas orde agar estimasi tetap cepat dan stabil
LIMITS = {"p": 12, "d": 2, "q": 12, "P": 3, "D": 1, "Q": 3, "s": 60}


# --------------------------------------------------------------------------- #
# Spesifikasi model (dict sederhana agar mudah di-cache dan diserialisasi)
# --------------------------------------------------------------------------- #
_DEFAULTS = {
    "holt": {"trend": "add", "damped": False, "alpha": None, "beta": None, "phi": None},
    "holt_winters": {"trend": "add", "damped": False, "seasonal": "add", "s": cfg.SEASONAL_PERIOD,
                     "alpha": None, "beta": None, "gamma": None, "phi": None},
    "ets": {"error": "add", "trend": "add", "damped": False, "seasonal": "add",
            "s": cfg.SEASONAL_PERIOD},
    "arima": {"p": 1, "d": 1, "q": 1, "trend": None},
    "sarima": {"p": 1, "d": 1, "q": 1, "P": 1, "D": 1, "Q": 1, "s": cfg.SEASONAL_PERIOD,
               "trend": None},
}


def make_spec(family: str, **params) -> dict:
    """Buat spesifikasi model lengkap (parameter yang tidak diisi memakai nilai bawaan)."""
    if family not in _DEFAULTS:
        raise ValueError(f"Keluarga model tidak dikenal: {family}")
    spec = {"family": family, **_DEFAULTS[family]}
    spec.update(params)
    if spec.get("trend") in ("none", "None", ""):
        spec["trend"] = None
    if spec.get("seasonal") in ("none", "None", ""):
        spec["seasonal"] = None
    return spec


def spec_key(spec: dict) -> str:
    """Kunci teks stabil untuk caching."""
    return json.dumps(spec, sort_keys=True, default=str)


_TREND_ID = {None: "tanpa tren", "add": "tren aditif", "mul": "tren multiplikatif"}
_SEAS_ID = {None: "tanpa musiman", "add": "musiman aditif", "mul": "musiman multiplikatif"}


def spec_label(spec: dict) -> str:
    f = spec["family"]
    if f == "holt":
        tr = "multiplikatif" if spec.get("trend") == "mul" else "aditif"
        return f"Holt (tren {tr}{', teredam' if spec.get('damped') else ''})"
    if f == "holt_winters":
        se = "multiplikatif" if spec.get("seasonal") == "mul" else "aditif"
        extra = ""
        if spec.get("trend") is None:
            extra = ", tanpa tren"
        elif spec.get("trend") == "mul":
            extra = ", tren multiplikatif"
        if spec.get("damped") and spec.get("trend"):
            extra += ", teredam"
        return f"Holt-Winters musiman {se} (s={spec['s']}{extra})"
    if f == "ets":
        e = {"add": "A", "mul": "M"}[spec["error"]]
        t = {None: "N", "add": "A", "mul": "M"}[spec.get("trend")]
        if spec.get("trend") and spec.get("damped"):
            t += "d"
        sz = {None: "N", "add": "A", "mul": "M"}[spec.get("seasonal")]
        return f"ETS({e},{t},{sz})"
    drift = {None: "", "n": "", "c": " + konstanta", "t": " + drift", "ct": " + konstanta & drift"}
    if f == "arima":
        return f"ARIMA({spec['p']},{spec['d']},{spec['q']}){drift.get(spec.get('trend'), '')}"
    if f == "sarima":
        return (f"SARIMA({spec['p']},{spec['d']},{spec['q']})"
                f"({spec['P']},{spec['D']},{spec['Q']})[{spec['s']}]{drift.get(spec.get('trend'), '')}")
    return f


def spec_description(spec: dict) -> str:
    """Penjelasan konfigurasi model dalam bahasa Indonesia."""
    f = spec["family"]
    if f == "holt":
        return ("Pemulusan eksponensial ganda: komponen level dan tren "
                f"({'multiplikatif' if spec.get('trend') == 'mul' else 'aditif'}"
                f"{', teredam' if spec.get('damped') else ''}) tanpa komponen musiman.")
    if f == "holt_winters":
        return (f"Pemulusan eksponensial tiga komponen: level, {_TREND_ID[spec.get('trend')]}"
                f"{' teredam' if spec.get('damped') and spec.get('trend') else ''}, dan "
                f"{_SEAS_ID[spec.get('seasonal')]} dengan periode s = {spec['s']} hari.")
    if f == "ets":
        err = "aditif" if spec["error"] == "add" else "multiplikatif"
        return (f"Model ruang keadaan ETS: error {err}, {_TREND_ID[spec.get('trend')]}"
                f"{' teredam' if spec.get('trend') and spec.get('damped') else ''}, "
                f"{_SEAS_ID[spec.get('seasonal')]}"
                f"{' (s = ' + str(spec['s']) + ')' if spec.get('seasonal') else ''}.")
    if f == "arima":
        return (f"ARIMA: AR({spec['p']}), diferensiasi {spec['d']}×, MA({spec['q']}). "
                f"Komponen deterministik: {_arima_trend_id(spec.get('trend'))}.")
    if f == "sarima":
        return (f"SARIMA: bagian non-musiman AR({spec['p']}), diferensiasi {spec['d']}×, MA({spec['q']}); "
                f"bagian musiman SAR({spec['P']}), diferensiasi musiman {spec['D']}× (lag {spec['s']}), "
                f"SMA({spec['Q']}). Komponen deterministik: {_arima_trend_id(spec.get('trend'))}.")
    return ""


def _arima_trend_id(trend) -> str:
    return {None: "otomatis (konstanta bila tanpa diferensiasi)", "n": "tanpa konstanta/drift",
            "c": "konstanta", "t": "drift (tren linear)", "ct": "konstanta dan drift"}.get(trend, str(trend))


def allowed_arima_trends(d: int, D: int = 0) -> list:
    """Opsi komponen deterministik yang sah (pada model terdiferensiasi, konstanta tereliminasi)."""
    order = int(d) + int(D)
    if order == 0:
        return ["n", "c", "t", "ct"]
    if order == 1:
        return ["n", "t"]
    return ["n"]


def has_trend_component(spec: dict) -> bool:
    f = spec["family"]
    if f == "holt":
        return True
    if f in ("holt_winters", "ets"):
        return spec.get("trend") is not None
    return int(spec.get("d", 0)) + int(spec.get("D", 0)) >= 1 or spec.get("trend") in ("t", "ct")


def has_seasonal_component(spec: dict) -> bool:
    f = spec["family"]
    if f in ("holt_winters", "ets"):
        return spec.get("seasonal") is not None
    if f == "sarima":
        return (int(spec["P"]) + int(spec["D"]) + int(spec["Q"])) > 0
    return False


def ic_group(spec: dict) -> str:
    """Kelompok model yang AIC/BIC-nya sebanding (cara hitung likelihood dan diferensiasi sama)."""
    f = spec["family"]
    if f in ("holt", "holt_winters"):
        return "A: Pemulusan eksponensial (AIC berbasis SSE)"
    if f == "ets":
        return "B: ETS (likelihood ruang keadaan)"
    d, D = int(spec["d"]), int(spec.get("D", 0)) if f == "sarima" else 0
    tail = f", s={spec['s']}" if D > 0 else ""
    return f"C: ARIMA/SARIMA (d={d}, D={D}{tail})"


# --------------------------------------------------------------------------- #
# Validasi spesifikasi
# --------------------------------------------------------------------------- #
def validate_spec(spec: dict, train: pd.Series) -> list:
    """Kembalikan daftar pesan kesalahan (kosong bila spesifikasi layak dijalankan)."""
    errs = []
    f = spec.get("family")
    if f not in FAMILIES:
        return [f"Keluarga model tidak dikenal: {f}"]
    n = len(train)
    positive = bool((train > 0).all())

    def _int_param(name, lo=0, hi=None):
        v = spec.get(name)
        if not is_int_like(v) or v < lo:
            batas = "nonnegatif" if lo == 0 else f"≥ {lo}"
            errs.append(f"Parameter {name} harus bilangan bulat {batas} (nilai: {v}).")
        elif hi is not None and v > hi:
            errs.append(f"Parameter {name} maksimum {hi} agar estimasi tetap stabil (nilai: {v}).")

    if f in ("arima", "sarima"):
        for name in ("p", "d", "q"):
            _int_param(name, 0, LIMITS[name])
        if f == "sarima":
            for name in ("P", "D", "Q"):
                _int_param(name, 0, LIMITS[name])
            _int_param("s", 2, LIMITS["s"])
            if not errs and spec["P"] + spec["D"] + spec["Q"] == 0:
                errs.append("Komponen musiman kosong (P = D = Q = 0): model ini setara ARIMA biasa. "
                            "Atur sedikitnya satu dari P, D, atau Q lebih dari 0 agar SARIMA benar-benar musiman.")
        if not errs:
            D = spec.get("D", 0) if f == "sarima" else 0
            tr = spec.get("trend")
            if tr is not None and tr not in allowed_arima_trends(spec["d"], D):
                errs.append(f"Komponen deterministik '{tr}' tidak sah untuk d + D = {spec['d'] + D}: "
                            f"konstanta hilang akibat diferensiasi. Pilihan sah: "
                            f"{', '.join(allowed_arima_trends(spec['d'], D))}.")
            s_eff = spec["s"] if f == "sarima" else 1
            need = spec["d"] + D * s_eff + spec["p"] + spec["q"] + s_eff * (
                spec.get("P", 0) + spec.get("Q", 0)) + 10
            if n < need:
                errs.append(f"Data training ({n}) terlalu pendek untuk orde ini (butuh ≥ {need}).")
    else:
        tr, se = spec.get("trend"), spec.get("seasonal")
        if f == "holt" and tr not in ("add", "mul"):
            errs.append("Model Holt memerlukan komponen tren (aditif atau multiplikatif).")
        if tr not in (None, "add", "mul"):
            errs.append(f"Jenis tren tidak dikenal: {tr}")
        if se not in (None, "add", "mul"):
            errs.append(f"Jenis musiman tidak dikenal: {se}")
        if f == "holt_winters" and se is None:
            errs.append("Holt-Winters memerlukan komponen musiman (aditif atau multiplikatif).")
        if f == "ets" and spec.get("error") not in ("add", "mul"):
            errs.append("Jenis error ETS harus 'add' atau 'mul'.")
        if spec.get("damped") and tr is None:
            errs.append("Tren teredam memerlukan komponen tren.")
        if se is not None:
            if not is_int_like(spec.get("s")) or spec["s"] < 2 or spec["s"] > LIMITS["s"]:
                errs.append(f"Periode musiman s harus bilangan bulat 2-{LIMITS['s']}.")
            elif n < 2 * spec["s"] + 2:
                errs.append(f"Data training ({n}) harus memuat minimal dua siklus musiman penuh "
                            f"(2 × {spec['s']}).")
        mult = "mul" in (tr, se, spec.get("error"))
        if mult and not positive:
            errs.append("Komponen multiplikatif hanya dapat dipakai bila seluruh nilai data positif "
                        "(> 0); data ini memuat nilai nol atau negatif.")
        for name in ("alpha", "beta", "gamma", "phi"):
            v = spec.get(name)
            if v is not None and not (0 <= float(v) <= 1):
                errs.append(f"Parameter pemulusan {name} harus berada di antara 0 dan 1.")
    return errs


# --------------------------------------------------------------------------- #
# Hasil model
# --------------------------------------------------------------------------- #
@dataclass
class ModelOutcome:
    spec: dict
    label: str
    family: str
    status: str = "gagal"                  # sukses | peringatan | gagal
    message: str = ""
    warnings: list = field(default_factory=list)
    n_obs_fit: int = 0
    n_params: int | None = None
    aic: float | None = None
    bic: float | None = None
    aicc: float | None = None
    loglik: float | None = None
    ic_group: str = ""
    fitted: pd.Series | None = None
    resid: pd.Series | None = None
    burn_in: int = 0
    forecast: pd.DataFrame | None = None   # langkah ke depan dari akhir training: mean/lower/upper
    metrics: dict = field(default_factory=dict)
    param_table: pd.DataFrame | None = None
    diagnostics: dict = field(default_factory=dict)
    stability: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status in ("sukses", "peringatan") and self.forecast is not None


# --------------------------------------------------------------------------- #
# Estimasi dan peramalan "mentah" (sesuai API statsmodels)
# --------------------------------------------------------------------------- #
def _fit_native(spec: dict, y: pd.Series):
    """Estimasi model pada deret y. Mengembalikan (hasil_statsmodels, jenis, peringatan_terekam)."""
    f = spec["family"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if f in ("holt", "holt_winters"):
            seasonal = spec.get("seasonal") if f == "holt_winters" else None
            model = ExponentialSmoothing(
                y, trend=spec.get("trend"), damped_trend=bool(spec.get("damped")),
                seasonal=seasonal, seasonal_periods=spec["s"] if seasonal else None,
                initialization_method="estimated")
            fixed = {}
            for key, arg in (("alpha", "smoothing_level"), ("beta", "smoothing_trend"),
                             ("gamma", "smoothing_seasonal"), ("phi", "damping_trend")):
                if spec.get(key) is not None:
                    fixed[arg] = float(spec[key])
            res = model.fit(optimized=True, **fixed)
            kind = "hw"
        elif f == "ets":
            model = ETSModel(
                y, error=spec["error"], trend=spec.get("trend"),
                damped_trend=bool(spec.get("damped")) and spec.get("trend") is not None,
                seasonal=spec.get("seasonal"),
                seasonal_periods=spec["s"] if spec.get("seasonal") else None,
                initialization_method="estimated")
            res = model.fit(disp=False, maxiter=2000)
            kind = "ets"
        else:
            order = (int(spec["p"]), int(spec["d"]), int(spec["q"]))
            sorder = ((int(spec["P"]), int(spec["D"]), int(spec["Q"]), int(spec["s"]))
                      if f == "sarima" else (0, 0, 0, 0))
            trend = spec.get("trend")
            model = ARIMA(y, order=order, seasonal_order=sorder, trend=trend)
            res = model.fit(method_kwargs={"maxiter": 200})
            kind = "arima"
    return res, kind, caught


def _seeded(func, seed: int, *args, **kwargs):
    """Panggil fungsi simulasi statsmodels dengan seed yang kompatibel antar versi."""
    for kw in ({"rng": np.random.default_rng(seed)}, {"random_state": seed}, {}):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return func(*args, **kwargs, **kw)
        except TypeError:
            continue
    raise TypeError("Tidak dapat memanggil fungsi simulasi")


def _forecast_native(res, kind: str, spec: dict, y: pd.Series, steps: int,
                     alpha: float, seed: int) -> pd.DataFrame:
    """Peramalan `steps` hari setelah akhir y: kolom mean, lower, upper."""
    idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=steps, freq="D")
    n = len(y)
    if kind == "arima":
        sf = res.get_forecast(steps).summary_frame(alpha=alpha)
        mean, lo, hi = sf["mean"], sf["mean_ci_lower"], sf["mean_ci_upper"]
    elif kind == "ets":
        pr = _seeded(res.get_prediction, seed, start=n, end=n + steps - 1)
        sf = pr.summary_frame(alpha=alpha)
        mean, lo, hi = sf["mean"], sf["pi_lower"], sf["pi_upper"]
    else:  # Holt / Holt-Winters: interval prediksi lewat simulasi dari model terestimasi
        mean = res.forecast(steps)
        lo = hi = pd.Series(np.nan, index=range(steps))
        err = "mul" if "mul" in (spec.get("trend"), spec.get("seasonal")) else "add"
        try:
            sims = _seeded(res.simulate, seed, steps, anchor="end", repetitions=1000, error=err)
            arr = np.asarray(sims, dtype=float)
            lo = pd.Series(np.quantile(arr, alpha / 2, axis=1))
            hi = pd.Series(np.quantile(arr, 1 - alpha / 2, axis=1))
        except Exception:
            pass          # interval tidak tersedia -> NaN (grafik tanpa pita)
    out = pd.DataFrame({"mean": np.asarray(mean, dtype=float),
                        "lower": np.asarray(lo, dtype=float),
                        "upper": np.asarray(hi, dtype=float)}, index=idx)
    out.index.name = cfg.DATE_COL
    return out


def _fitted_and_resid(res, kind: str, spec: dict, y: pd.Series):
    """Nilai fit dan residual in-sample (residual awal ARIMA yang belum bermakna dibuang)."""
    if kind == "arima":
        burn = int(spec["d"]) + (int(spec["D"]) * int(spec["s"]) if spec["family"] == "sarima" else 0)
        resid = pd.Series(np.asarray(res.resid, dtype=float), index=y.index)
        fitted = pd.Series(np.asarray(res.fittedvalues, dtype=float), index=y.index)
    else:
        burn = 0
        fitted = pd.Series(np.asarray(res.fittedvalues, dtype=float), index=y.index)
        resid = y.astype(float) - fitted
    if burn:
        resid = resid.iloc[burn:]
        fitted = fitted.copy()
        fitted.iloc[:burn] = np.nan
    return fitted, resid, burn


def _param_table(res, kind: str) -> pd.DataFrame:
    try:
        if kind == "arima":
            tab = pd.DataFrame({"Koefisien": res.params, "Std. error": res.bse,
                                "z": res.tvalues, "p-value": res.pvalues})
            tab.index.name = "Parameter"
            return tab
        params = pd.Series(dict(res.params)) if isinstance(res.params, dict) else pd.Series(res.params)
        keep = [k for k in params.index
                if not str(k).startswith("initial_seasonal") and not str(k).startswith("initial_season")]
        tab = pd.DataFrame({"Nilai": params[keep].astype(float)})
        tab.index.name = "Parameter"
        return tab
    except Exception:
        return pd.DataFrame()


def _n_params(res, kind: str):
    try:
        if kind == "hw":
            return int(getattr(res, "k", None) or len(res.params))
        return int(len(res.params))
    except Exception:
        return None


def _model_df(spec: dict) -> int:
    """Derajat kebebasan yang 'terpakai' parameter ARMA (koreksi uji Ljung-Box)."""
    if spec["family"] == "arima":
        return int(spec["p"]) + int(spec["q"])
    if spec["family"] == "sarima":
        return int(spec["p"]) + int(spec["q"]) + int(spec["P"]) + int(spec["Q"])
    return 0


# --------------------------------------------------------------------------- #
# Diagnostik residual
# --------------------------------------------------------------------------- #
def residual_diagnostics(resid: pd.Series, model_df: int = 0, lag: int = cfg.LJUNG_BOX_LAG,
                         s: int = cfg.SEASONAL_PERIOD, alpha: float = cfg.ALPHA) -> dict:
    """Uji Ljung-Box, ACF residual, serta pemeriksaan sisa tren dan pola musiman."""
    r = pd.Series(resid).dropna()
    n = len(r)
    out = {"n": int(n), "mean": float(r.mean()), "std": float(r.std(ddof=1)), "model_df": int(model_df)}
    max_lag = min(40, n // 2 - 1)
    acf_vals = _acf(r.to_numpy(), nlags=max_lag, fft=True)
    band = 1.96 / np.sqrt(n)
    out.update({"acf": acf_vals, "acf_band": float(band)})

    main_lag = max(int(lag), int(model_df) + 1)
    lags = sorted({l for l in (7, 14, 21, 28, main_lag) if model_df < l <= max_lag})
    if main_lag not in lags and main_lag <= max_lag:
        lags.append(main_lag)
        lags.sort()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(r.to_numpy(), lags=lags, model_df=model_df, return_df=True)
    lb.index.name = "Lag"
    table = pd.DataFrame({"Statistik Q": lb["lb_stat"], "p-value": lb["lb_pvalue"]})
    table["Keputusan (α = 0,05)"] = np.where(table["p-value"] < alpha, "Tolak H0", "Gagal tolak H0")
    out["ljung_table"] = table
    row = table.loc[main_lag] if main_lag in table.index else table.iloc[-1]
    out["lb_lag"] = int(main_lag if main_lag in table.index else table.index[-1])
    out["lb_stat"] = float(row["Statistik Q"])
    out["lb_p"] = float(row["p-value"])
    out["lb_df"] = int(out["lb_lag"] - model_df)
    out["autocorrelated"] = bool(out["lb_p"] < alpha)
    out["lb_conclusion"] = (
        f"p-value {fmt_p(out['lb_p'])} < {alpha}: H0 ditolak, residual masih memiliki autokorelasi "
        "yang signifikan; model belum menangkap seluruh struktur dependensi data."
        if out["autocorrelated"] else
        f"p-value {fmt_p(out['lb_p'])} ≥ {alpha}: tidak terdapat cukup bukti untuk menolak H0, sehingga "
        "belum ada autokorelasi residual yang signifikan pada lag ini. Ini bukan bukti pasti bahwa residual "
        "white noise, karena hanya satu jenis uji pada satu kelompok lag.")

    # sisa pola musiman: ACF residual pada lag s dan 2s
    rho = {}
    for mult in (1, 2):
        L = s * mult
        rho[L] = float(acf_vals[L]) if L < len(acf_vals) else float("nan")
    out["rho_seasonal"] = rho
    # sisa tren linear pada residual
    t = np.arange(n)
    lr = stats.linregress(t, r.to_numpy())
    out["resid_trend_p"] = float(lr.pvalue)
    out["resid_trend_slope"] = float(lr.slope)
    out["resid_trend_drift"] = float(lr.slope * (n - 1))
    return out


# --------------------------------------------------------------------------- #
# Metrik peramalan
# --------------------------------------------------------------------------- #
def mae(actual, pred) -> float:
    """MAE = (1/n) * sum |X_t - Xhat_t|  (scikit-learn; cadangan numpy dengan rumus yang sama)."""
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    return float(_sk_mae(a, p)) if HAS_SKLEARN else float(np.mean(np.abs(a - p)))


def rmse(actual, pred) -> float:
    """RMSE = sqrt((1/n) * sum (X_t - Xhat_t)^2)  (scikit-learn; cadangan numpy dengan rumus yang sama)."""
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    return float(np.sqrt(_sk_mse(a, p))) if HAS_SKLEARN else float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual, pred) -> float:
    a, p = np.asarray(actual, dtype=float), np.asarray(pred, dtype=float)
    return float(np.mean(np.abs((a - p) / a)) * 100)


def forecast_metrics(actual: pd.Series, pred: pd.Series) -> dict:
    """MAE, RMSE (dan MAPE) pada seluruh testing serta pada 7/14/30 hari pertama."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    out = {"mae": mae(a, p), "rmse": rmse(a, p), "mape": mape(a, p), "n_test": int(len(a))}
    for h in cfg.HORIZONS:
        if len(a) >= h:
            out[f"mae_{h}"] = mae(a[:h], p[:h])
            out[f"rmse_{h}"] = rmse(a[:h], p[:h])
    return out


def attach_test_metrics(outcome: ModelOutcome, test: pd.Series) -> ModelOutcome:
    """Hitung metrik pada data testing SETELAH model diestimasi (tidak memengaruhi estimasi)."""
    if outcome.forecast is None:
        return outcome
    pred = outcome.forecast["mean"].reindex(test.index)
    if pred.isna().any():
        outcome.status, outcome.message = "gagal", "Peramalan tidak sejajar dengan tanggal testing."
        outcome.forecast = None
        return outcome
    outcome.metrics = forecast_metrics(test, pred)
    return outcome


# --------------------------------------------------------------------------- #
# Fungsi utama: estimasi -> peramalan -> diagnostik
# --------------------------------------------------------------------------- #
def estimate_model(spec: dict, train: pd.Series, horizon: int, alpha: float = cfg.ALPHA,
                   seed: int = cfg.RANDOM_SEED, lb_lag: int = cfg.LJUNG_BOX_LAG) -> ModelOutcome:
    """Estimasi model HANYA pada data training lalu ramalkan `horizon` langkah ke depan.

    Fungsi ini tidak menerima data testing sehingga kebocoran data tidak mungkin terjadi.
    """
    spec = make_spec(spec["family"], **{k: v for k, v in spec.items() if k != "family"})
    out = ModelOutcome(spec=spec, label=spec_label(spec), family=spec["family"],
                       n_obs_fit=len(train), ic_group=ic_group(spec) if _spec_ok(spec) else "")
    if not HAS_STATSMODELS:
        out.message = f"Library statsmodels tidak tersedia: {STATSMODELS_ERROR}"
        return out
    errs = validate_spec(spec, train)
    if errs:
        out.message = " ".join(errs)
        return out

    t0 = time.time()
    try:
        res, kind, caught = _fit_native(spec, train)
    except Exception as exc:
        out.message = f"Estimasi gagal: {type(exc).__name__}: {str(exc)[:300]}"
        out.seconds = time.time() - t0
        return out

    msgs, conv_problem = [], False
    for w in caught:
        text = f"{w.category.__name__}: {str(w.message)[:220]}"
        if text not in msgs:
            msgs.append(text)
        if w.category.__name__ == "ConvergenceWarning" or "converge" in str(w.message).lower():
            conv_problem = True
    out.warnings = msgs

    try:
        out.aic, out.bic = float(res.aic), float(res.bic)
        out.aicc = float(getattr(res, "aicc", np.nan))
        out.loglik = float(getattr(res, "llf", np.nan)) if kind != "hw" else float("nan")
        out.n_params = _n_params(res, kind)
        out.fitted, out.resid, out.burn_in = _fitted_and_resid(res, kind, spec, train)
        out.param_table = _param_table(res, kind)
        out.forecast = _forecast_native(res, kind, spec, train, horizon, alpha, seed)
        out.diagnostics = residual_diagnostics(out.resid, model_df=_model_df(spec), lag=lb_lag,
                                               s=cfg.SEASONAL_PERIOD, alpha=alpha)
        out.diagnostics["train_mean"] = float(train.mean())
    except Exception as exc:
        out.status = "gagal"
        out.message = f"Model terestimasi tetapi hasil tidak dapat diolah: {type(exc).__name__}: {str(exc)[:300]}"
        out.forecast = None
        out.seconds = time.time() - t0
        return out

    # kestabilan model
    fc = out.forecast["mean"].to_numpy()
    finite = bool(np.isfinite(fc).all() and np.isfinite(out.aic))
    plausible = bool(finite and fc.min() >= 0 and fc.max() <= 3 * float(train.max()))
    near_unit = False
    if kind == "arima":
        try:
            roots = np.concatenate([np.asarray(res.arroots), np.asarray(res.maroots)])
            near_unit = bool(roots.size and np.min(np.abs(roots)) < 1.01)
        except Exception:
            pass
    notes = []
    if conv_problem:
        notes.append("optimasi memberi peringatan konvergensi")
    if near_unit:
        notes.append("akar polinomial AR/MA mendekati lingkaran satuan")
    if not finite:
        notes.append("terdapat nilai tak hingga/NaN pada hasil")
    elif not plausible:
        notes.append("hasil peramalan di luar rentang wajar (negatif atau > 3× nilai maksimum training)")
    out.stability = {"converged": not conv_problem, "finite": finite, "plausible": plausible,
                     "near_unit_root": near_unit, "notes": notes}
    out.status = "sukses" if (not conv_problem and finite and not near_unit) else "peringatan"
    if not finite:
        out.status, out.message, out.forecast = "gagal", "Hasil mengandung nilai tak hingga/NaN.", None
    elif out.status == "peringatan":
        out.message = "Model terestimasi dengan catatan: " + "; ".join(notes) + "."
    else:
        out.message = "Model berhasil diestimasi."
    out.seconds = time.time() - t0
    return out


def _spec_ok(spec: dict) -> bool:
    try:
        ic_group(spec)
        return True
    except Exception:
        return False


def run_model(spec: dict, train: pd.Series, test: pd.Series, alpha: float = cfg.ALPHA,
              seed: int = cfg.RANDOM_SEED, lb_lag: int = cfg.LJUNG_BOX_LAG) -> ModelOutcome:
    """Estimasi pada training, ramalkan sepanjang testing, lalu hitung MAE/RMSE pada testing."""
    outcome = estimate_model(spec, train, len(test), alpha=alpha, seed=seed, lb_lag=lb_lag)
    return attach_test_metrics(outcome, test)


def forecast_future(spec: dict, series: pd.Series, horizon: int, alpha: float = cfg.ALPHA,
                    seed: int = cfg.RANDOM_SEED) -> tuple:
    """Estimasi ulang spesifikasi yang sama pada `series`, lalu ramalkan `horizon` hari berikutnya.

    Tanggal peramalan dimulai tepat sesudah tanggal terakhir `series`.
    Mengembalikan (DataFrame mean/lower/upper, pesan kesalahan atau None).
    """
    spec = make_spec(spec["family"], **{k: v for k, v in spec.items() if k != "family"})
    if not HAS_STATSMODELS:
        return None, f"Library statsmodels tidak tersedia: {STATSMODELS_ERROR}"
    errs = validate_spec(spec, series)
    if errs:
        return None, " ".join(errs)
    try:
        res, kind, _ = _fit_native(spec, series)
        return _forecast_native(res, kind, spec, series, int(horizon), alpha, seed), None
    except Exception as exc:
        return None, f"Peramalan gagal: {type(exc).__name__}: {str(exc)[:300]}"


# --------------------------------------------------------------------------- #
# ETS: perbandingan kombinasi komponen Error/Trend/Seasonal
# --------------------------------------------------------------------------- #
def ets_candidate_specs(train: pd.Series, s: int = cfg.SEASONAL_PERIOD) -> list:
    """Kombinasi ETS: error {A, M} × tren {N, A, Ad} × musiman {N, A, M}.

    Komponen multiplikatif hanya dibangkitkan bila seluruh data training positif.
    """
    positive = bool((train > 0).all())
    errors = ["add", "mul"] if positive else ["add"]
    seasonals = [None, "add", "mul"] if positive else [None, "add"]
    trends = [(None, False), ("add", False), ("add", True)]
    specs = []
    for e in errors:
        for tr, damped in trends:
            for se in seasonals:
                specs.append(make_spec("ets", error=e, trend=tr, damped=damped, seasonal=se, s=s))
    return specs


def run_ets_grid(train: pd.Series, test: pd.Series, s: int = cfg.SEASONAL_PERIOD,
                 alpha: float = cfg.ALPHA, seed: int = cfg.RANDOM_SEED,
                 lb_lag: int = cfg.LJUNG_BOX_LAG) -> list:
    return [run_model(sp, train, test, alpha=alpha, seed=seed, lb_lag=lb_lag)
            for sp in ets_candidate_specs(train, s)]


def best_ets_by_aicc(outcomes: list):
    """Pilih ETS dengan AICc terkecil pada data training (kriteria baku seleksi ETS)."""
    ok = [o for o in outcomes if o.ok and o.aicc is not None and np.isfinite(o.aicc)]
    return min(ok, key=lambda o: o.aicc) if ok else None
