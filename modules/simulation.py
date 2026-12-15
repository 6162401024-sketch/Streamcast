"""Simulator deret waktu StreamCast (Bagian B pada instruksi).

Model umum (t = 1, ..., n):

    X_t = T_t + S_t + W_t + V_t + e_t

* T_t = mu + beta1 * t                    tren linear (beta0 = mu)
* S_t = A * sin(2*pi*(t - fase)/s)        musiman sinusoidal; rata-rata satu siklus = 0
* W_t = (p/100) * T_t * 1[Sabtu/Minggu]   efek khusus akhir pekan
* V_t = (q/100) * (T_t + S_t + W_t) * 1[t dalam viral event]
* e_t = sigma_t * z_t,  z_t ~ N(0, 1)     volatilitas konstan | berubah | GARCH(1,1)

Seluruh skenario memakai aliran z_t yang sama untuk seed yang sama (common random
numbers), sehingga perbedaan antar skenario berasal dari parameter, bukan keberuntungan acak.
Data simulasi dibuat terpisah; dataset aktual tidak pernah diubah.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .utils import fmt_date, fmt_num

SIM_COL = "Jumlah_Streaming"


class SimulationConfigError(ValueError):
    """Konfigurasi simulasi tidak valid (pesan sudah siap ditampilkan ke pengguna)."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    n_obs: int = cfg.SIM_DEFAULTS["n_obs"]
    start_date: str = cfg.SIM_DEFAULTS["start_date"]
    mu: float = cfg.SIM_DEFAULTS["mu"]
    trend: str = "none"                       # none | up | down
    slope: float = 0.0
    seasonal: bool = False
    period: int = cfg.SIM_DEFAULTS["period"]
    amplitude: float = 0.0
    phase: float = 0.0                        # pergeseran fase (hari)
    noise_sd: float = cfg.SIM_DEFAULTS["noise_sd"]
    weekend: bool = False
    weekend_pct: float = 0.0
    viral: bool = False
    viral_events: list = field(default_factory=list)   # [{"start", "duration", "pct"}]
    volatility: str = "constant"              # constant | changing | garch
    vol_periods: list = field(default_factory=list)    # [{"start", "duration", "multiplier"}]
    vol_viral_multiplier: float = 1.0
    garch_omega: float = cfg.SIM_DEFAULTS["garch_omega"]
    garch_alpha: float = cfg.SIM_DEFAULTS["garch_alpha"]
    garch_beta: float = cfg.SIM_DEFAULTS["garch_beta"]
    seed: int = cfg.SIM_DEFAULTS["seed"]
    clip_zero: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def key(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @property
    def effective_slope(self) -> float:
        return 0.0 if self.trend == "none" else float(self.slope)


def config_from_dict(d: dict) -> SimConfig:
    allowed = SimConfig.__dataclass_fields__.keys()
    return SimConfig(**{k: copy.deepcopy(v) for k, v in d.items() if k in allowed})


def default_events(n: int) -> list:
    """Viral event bawaan, diskalakan terhadap panjang deret (n = 365 -> hari ke-150)."""
    start = max(1, int(round(0.41 * n)))
    return [{"start": start, "duration": 7, "pct": cfg.SIM_DEFAULTS["viral_pct"]}]


def default_vol_periods(n: int) -> list:
    start = max(1, int(round(0.55 * n)))
    return [{"start": start, "duration": max(5, int(round(60 / 365 * n))),
             "multiplier": cfg.SIM_DEFAULTS["vol_multiplier"]}]


# --------------------------------------------------------------------------- #
# Skenario
# --------------------------------------------------------------------------- #
SCENARIOS = {
    1: {"nama": "Tanpa tren dan tanpa musiman",
        "latex": r"X_t=\mu+\varepsilon_t",
        "trend": False, "seasonal": False, "weekend": False, "viral": False, "volatility": "constant",
        "deskripsi": "Deret berfluktuasi acak di sekitar nilai dasar. Tidak ada tren, tidak ada pola musiman, "
                     "dan ragam gangguan konstan."},
    2: {"nama": "Dengan tren",
        "latex": r"X_t=\mu+\beta_1 t+\varepsilon_t",
        "trend": True, "seasonal": False, "weekend": False, "viral": False, "volatility": "constant",
        "deskripsi": "Level naik atau turun secara linear mengikuti slope β1; tidak ada komponen musiman."},
    3: {"nama": "Dengan musiman",
        "latex": r"X_t=\mu+S_t+\varepsilon_t",
        "trend": False, "seasonal": True, "weekend": False, "viral": False, "volatility": "constant",
        "deskripsi": "Tidak ada tren, tetapi ada siklus berulang berperiode s dengan amplitudo A."},
    4: {"nama": "Dengan tren dan musiman",
        "latex": r"X_t=\mu+\beta_1 t+S_t+\varepsilon_t",
        "trend": True, "seasonal": True, "weekend": False, "viral": False, "volatility": "constant",
        "deskripsi": "Gabungan tren linear dan siklus musiman."},
    5: {"nama": "Dengan efek weekend",
        "latex": r"X_t=\mu+\beta_1 t+S_t+W_t+\varepsilon_t",
        "trend": True, "seasonal": True, "weekend": True, "viral": False, "volatility": "constant",
        "deskripsi": "Pada Sabtu dan Minggu streaming berubah p% terhadap tingkat tren hari itu (W_t). "
                     "Efek ini berbeda dari komponen musiman: musiman adalah siklus halus, sedangkan efek "
                     "weekend adalah lompatan khusus pada dua hari tertentu."},
    6: {"nama": "Dengan viral event",
        "latex": r"X_t=\mu+\beta_1 t+S_t+V_t+\varepsilon_t",
        "trend": True, "seasonal": True, "weekend": False, "viral": True, "volatility": "constant",
        "deskripsi": "Selama periode viral event, nilai deterministik (tren + musiman) naik q%. "
                     "Lonjakan berlangsung beberapa hari lalu kembali normal."},
    7: {"nama": "Dengan volatilitas berubah",
        "latex": r"X_t=\mu+\beta_1 t+S_t+\varepsilon_t,\quad \varepsilon_t=\sigma_t z_t",
        "trend": True, "seasonal": True, "weekend": False, "viral": False, "volatility": "changing",
        "deskripsi": "Ragam gangguan berubah menurut jadwal: σ_t = σ × pengali pada periode tertentu "
                     "(dan opsional selama viral event)."},
    8: {"nama": "Dengan GARCH(1,1)",
        "latex": r"X_t=\mu+\beta_1 t+S_t+\varepsilon_t,\quad \sigma_t^2=\omega+\alpha\varepsilon_{t-1}^2+\beta\sigma_{t-1}^2",
        "trend": True, "seasonal": True, "weekend": False, "viral": False, "volatility": "garch",
        "deskripsi": "Volatilitas bersifat kondisional: gangguan besar diikuti periode gangguan besar "
                     "(pengelompokan volatilitas)."},
}


def scenario_label(sid: int) -> str:
    return f"Skenario {sid}: {SCENARIOS[sid]['nama']}"


def apply_scenario(base: SimConfig, sid: int) -> SimConfig:
    """Terapkan skenario ke konfigurasi dasar: hanya komponen yang dipakai yang diaktifkan."""
    sc = SCENARIOS[sid]
    c = copy.deepcopy(base)
    if sc["trend"]:
        slope = base.slope if base.slope != 0 else cfg.SIM_DEFAULTS["slope"]
        c.trend, c.slope = ("up" if slope > 0 else "down"), float(slope)
    else:
        c.trend, c.slope = "none", 0.0
    c.seasonal = bool(sc["seasonal"])
    if c.seasonal and c.amplitude <= 0:
        c.amplitude = cfg.SIM_DEFAULTS["amplitude"]
    c.weekend = bool(sc["weekend"])
    if c.weekend and c.weekend_pct == 0:
        c.weekend_pct = cfg.SIM_DEFAULTS["weekend_pct"]
    c.viral = bool(sc["viral"])
    if c.viral and not c.viral_events:
        c.viral_events = default_events(c.n_obs)
    c.volatility = sc["volatility"]
    if c.volatility == "changing" and not c.vol_periods:
        c.vol_periods = default_vol_periods(c.n_obs)
    return c


# --------------------------------------------------------------------------- #
# Validasi
# --------------------------------------------------------------------------- #
def validate_garch(omega, alpha, beta) -> list:
    """Kondisi GARCH(1,1) stasioner dalam varians: omega > 0, alpha >= 0, beta >= 0, alpha + beta < 1."""
    errs = []
    if not omega > 0:
        errs.append(f"GARCH: ω harus > 0 (nilai saat ini {fmt_num(omega, 4)}).")
    if alpha < 0:
        errs.append(f"GARCH: α harus ≥ 0 (nilai saat ini {fmt_num(alpha, 4)}).")
    if beta < 0:
        errs.append(f"GARCH: β harus ≥ 0 (nilai saat ini {fmt_num(beta, 4)}).")
    if alpha + beta >= 1:
        errs.append(f"GARCH: α + β harus < 1 agar varians stasioner (nilai saat ini "
                    f"{fmt_num(alpha + beta, 4)}). Simulasi GARCH tidak dijalankan.")
    return errs


def validate_config(c: SimConfig) -> tuple:
    """Kembalikan (daftar_error, daftar_peringatan). Error menghalangi simulasi."""
    errs, warns = [], []
    n = c.n_obs
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 10 or n > cfg.SIM_MAX_OBS:
        errs.append(f"Jumlah observasi harus bilangan bulat antara 10 dan {cfg.SIM_MAX_OBS}.")
        n = 0
    if not (c.mu > 0):
        errs.append("Nilai dasar streaming (μ) harus > 0.")
    try:
        pd.Timestamp(c.start_date)
    except Exception:
        errs.append("Tanggal mulai simulasi tidak valid.")
    if c.trend not in ("none", "up", "down"):
        errs.append("Pilihan tren harus: tidak ada, naik, atau turun.")
    elif c.trend == "up" and not c.slope > 0:
        errs.append("Tren naik membutuhkan slope β1 positif (> 0).")
    elif c.trend == "down" and not c.slope < 0:
        errs.append("Tren turun membutuhkan slope β1 negatif (< 0).")
    if c.seasonal:
        if not (isinstance(c.period, (int, np.integer)) and c.period >= 2):
            errs.append("Periode musiman s harus bilangan bulat ≥ 2.")
        elif n and c.period > n / 2:
            errs.append(f"Periode musiman s = {c.period} terlalu besar; minimal dua siklus penuh "
                        f"(n ≥ {2 * c.period}) diperlukan.")
        if c.amplitude < 0:
            errs.append("Amplitudo musiman harus ≥ 0.")
    if c.noise_sd < 0:
        errs.append("Simpangan baku noise (σ) harus ≥ 0.")
    if c.weekend:
        if not c.weekend_pct > -100:
            errs.append("Perubahan weekend harus lebih besar dari -100%.")
        elif abs(c.weekend_pct) > 200:
            warns.append("Efek weekend lebih dari ±200% sangat ekstrem untuk data streaming.")
    if not (isinstance(c.seed, (int, np.integer)) and c.seed >= 0):
        errs.append("Random seed harus bilangan bulat ≥ 0.")
    if c.viral:
        if not c.viral_events:
            errs.append("Viral event dipilih tetapi belum ada periode kejadian.")
        for i, e in enumerate(c.viral_events, 1):
            if not (1 <= e["start"] <= max(n, 1)):
                errs.append(f"Viral event {i}: hari mulai harus di antara 1 dan {n}.")
            elif e["duration"] < 1:
                errs.append(f"Viral event {i}: durasi minimal 1 hari.")
            elif e["start"] + e["duration"] - 1 > n:
                warns.append(f"Viral event {i}: periode melewati akhir deret dan dipotong pada hari ke-{n}.")
            if not e["pct"] > -100:
                errs.append(f"Viral event {i}: lonjakan harus lebih besar dari -100%.")
    if c.volatility not in ("constant", "changing", "garch"):
        errs.append("Pilihan volatilitas harus: konstan, berubah, atau GARCH.")
    if c.volatility == "changing":
        if not c.vol_periods and c.vol_viral_multiplier == 1.0:
            errs.append("Volatilitas berubah dipilih tetapi belum ada periode perubahan "
                        "(atau pengali selama viral event).")
        for i, p in enumerate(c.vol_periods, 1):
            if not (1 <= p["start"] <= max(n, 1)) or p["duration"] < 1:
                errs.append(f"Periode volatilitas {i}: hari mulai harus di antara 1 dan {n} dan durasi ≥ 1.")
            if not p["multiplier"] > 0:
                errs.append(f"Periode volatilitas {i}: pengali σ harus > 0.")
        if not c.vol_viral_multiplier > 0:
            errs.append("Pengali volatilitas selama viral event harus > 0.")
    if c.volatility == "garch":
        errs.extend(validate_garch(c.garch_omega, c.garch_alpha, c.garch_beta))
        if not errs and c.garch_alpha + c.garch_beta > 0.99:
            warns.append("α + β sangat dekat dengan 1: volatilitas sangat persisten dan varians tak bersyarat besar.")
    if not errs and c.trend != "none" and n:
        t_min = c.mu + min(c.slope * 1, c.slope * n)
        if t_min <= 0:
            warns.append("Tren turun membuat komponen tren mencapai nilai ≤ 0: streaming simulasi dapat negatif.")
    return errs, warns


# --------------------------------------------------------------------------- #
# Ringkasan input (ditampilkan sebelum Generate Data)
# --------------------------------------------------------------------------- #
def config_summary(c: SimConfig) -> pd.DataFrame:
    rows = [
        ("Jumlah observasi", f"{c.n_obs}"),
        ("Tanggal mulai", fmt_date(c.start_date)),
        ("Streaming dasar (μ)", fmt_num(c.mu)),
        ("Tren", {"none": "Tidak ada", "up": "Naik", "down": "Turun"}.get(c.trend, c.trend)),
        ("Slope tren (β1)", fmt_num(c.effective_slope, 3)),
        ("Musiman", "Ada" if c.seasonal else "Tidak ada"),
        ("Periode musiman (s)", f"{c.period}" if c.seasonal else "-"),
        ("Amplitudo musiman (A)", fmt_num(c.amplitude) if c.seasonal else "-"),
        ("Pergeseran fase musiman", f"{fmt_num(c.phase, 2)} hari" if c.seasonal else "-"),
        ("Noise (σ)", fmt_num(c.noise_sd) if c.volatility != "garch" else
         f"ditentukan GARCH (σ tak bersyarat ≈ {fmt_num(garch_unconditional_sd(c), 1)})"),
        ("Efek weekend", f"{fmt_num(c.weekend_pct, 1)}%" if c.weekend else "Tidak ada"),
    ]
    if c.viral and c.viral_events:
        rows.append(("Viral event", "; ".join(
            f"hari ke-{e['start']}, {e['duration']} hari, {fmt_num(e['pct'], 1)}%" for e in c.viral_events)))
    else:
        rows.append(("Viral event", "Tidak"))
    vol = {"constant": "Konstan", "changing": "Berubah", "garch": "GARCH(1,1)"}[c.volatility]
    rows.append(("Volatilitas", vol))
    if c.volatility == "changing":
        txt = "; ".join(f"hari ke-{p['start']}, {p['duration']} hari, σ × {fmt_num(p['multiplier'], 2)}"
                        for p in c.vol_periods)
        if c.vol_viral_multiplier != 1.0:
            txt += ("; " if txt else "") + f"selama viral event σ × {fmt_num(c.vol_viral_multiplier, 2)}"
        rows.append(("Periode volatilitas", txt))
    if c.volatility == "garch":
        rows.append(("Parameter GARCH", f"ω = {fmt_num(c.garch_omega, 2)}, α = {fmt_num(c.garch_alpha, 3)}, "
                                        f"β = {fmt_num(c.garch_beta, 3)}"))
    rows.append(("Random seed", f"{c.seed}"))
    return pd.DataFrame(rows, columns=["Parameter", "Nilai"])


def phase_for_saturday_peak(start_date, period: int = 7) -> float:
    """Pergeseran fase (hari) agar puncak sinus S_t jatuh pada hari Sabtu (khusus s = 7).

    S_t = A sin(2*pi*(t - fase)/s) mencapai puncak saat t - fase = s/4. Bila Sabtu pertama jatuh
    pada hari ke-t_sabtu, maka fase = t_sabtu - s/4.
    """
    dow = pd.Timestamp(start_date).dayofweek            # Senin = 0 ... Sabtu = 5
    t_sat = ((5 - dow) % 7) + 1
    return float((t_sat - period / 4.0) % period)


def garch_unconditional_sd(c: SimConfig) -> float:
    denom = 1 - c.garch_alpha - c.garch_beta
    return float(np.sqrt(c.garch_omega / denom)) if denom > 0 and c.garch_omega > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Pembangkitan data
# --------------------------------------------------------------------------- #
@dataclass
class SimResult:
    data: pd.DataFrame
    config: SimConfig
    events: list
    vol_windows: list
    info: dict


def _garch_path(z: np.ndarray, omega: float, alpha: float, beta: float):
    """Simulasi GARCH(1,1): sigma2_t = omega + alpha*eps_{t-1}^2 + beta*sigma2_{t-1}.

    Varians awal = varians tak bersyarat omega/(1-alpha-beta). Varians kondisional benar-benar
    berubah dari waktu ke waktu karena bergantung pada kuadrat gangguan sebelumnya.
    """
    n = z.size
    sig2 = np.empty(n)
    eps = np.empty(n)
    sig2[0] = omega / (1.0 - alpha - beta)
    eps[0] = np.sqrt(sig2[0]) * z[0]
    for t in range(1, n):
        sig2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sig2[t - 1]
        eps[t] = np.sqrt(sig2[t]) * z[t]
    return eps, np.sqrt(sig2)


def generate(c: SimConfig) -> SimResult:
    """Bangkitkan deret simulasi. Melempar SimulationConfigError bila konfigurasi tidak valid."""
    errs, warns = validate_config(c)
    if errs:
        raise SimulationConfigError(errs)
    n = int(c.n_obs)
    rng = np.random.default_rng(int(c.seed))
    z = rng.standard_normal(n)                       # aliran acak yang sama untuk seluruh skenario
    t = np.arange(1, n + 1, dtype=float)
    dates = pd.date_range(pd.Timestamp(c.start_date), periods=n, freq="D", name=cfg.DATE_COL)
    is_weekend = dates.dayofweek.to_numpy() >= 5

    T = c.mu + c.effective_slope * t                                       # beta0 = mu
    S = (c.amplitude * np.sin(2 * np.pi * (t - c.phase) / c.period)) if c.seasonal else np.zeros(n)
    W = (c.weekend_pct / 100.0) * T * is_weekend if c.weekend else np.zeros(n)
    base = T + S + W

    V = np.zeros(n)
    in_event = np.zeros(n, dtype=bool)
    events = []
    if c.viral:
        for e in c.viral_events:
            a = int(e["start"]) - 1
            b = min(n, a + int(e["duration"]))
            V[a:b] += (e["pct"] / 100.0) * base[a:b]
            in_event[a:b] = True
            events.append({"mulai": dates[a], "selesai": dates[b - 1], "hari_mulai": a + 1,
                           "hari_selesai": b, "pct": float(e["pct"])})

    vol_windows = []
    if c.volatility == "constant":
        sigma = np.full(n, float(c.noise_sd))
        eps = sigma * z
    elif c.volatility == "changing":
        mult = np.ones(n)
        for p in c.vol_periods:
            a = int(p["start"]) - 1
            b = min(n, a + int(p["duration"]))
            mult[a:b] *= float(p["multiplier"])
            vol_windows.append({"mulai": dates[a], "selesai": dates[b - 1], "pengali": float(p["multiplier"])})
        if c.vol_viral_multiplier != 1.0:
            mult[in_event] *= float(c.vol_viral_multiplier)
        sigma = c.noise_sd * mult
        eps = sigma * z
    else:
        eps, sigma = _garch_path(z, c.garch_omega, c.garch_alpha, c.garch_beta)

    X = base + V + eps
    n_neg = int((X < 0).sum())
    if c.clip_zero:
        X = np.maximum(X, 0.0)

    df = pd.DataFrame({
        "t": t.astype(int), SIM_COL: X, "Tren": T, "Musiman": S, "Weekend": W, "Viral": V,
        "Noise": eps, "Sigma_t": sigma, "Sinyal": base + V,
        "Hari": [cfg.DAY_NAMES[d] for d in dates.dayofweek],
        "Akhir_pekan": is_weekend, "Viral_aktif": in_event,
    }, index=dates)
    info = {"warnings": warns, "n_negative": n_neg,
            "noise_sd_sample": float(np.std(eps, ddof=1)),
            "sigma_range": (float(sigma.min()), float(sigma.max())),
            "garch_unconditional_sd": garch_unconditional_sd(c) if c.volatility == "garch" else None,
            "seasonal_cycle_mean": float(np.mean(S[: int(c.period)])) if c.seasonal else 0.0}
    return SimResult(data=df, config=c, events=events, vol_windows=vol_windows, info=info)


def run_all_scenarios(base: SimConfig, ids=None) -> dict:
    """Jalankan skenario 1-8 (atau subset) dengan parameter dasar dan seed yang sama."""
    out = {}
    for sid in (ids or SCENARIOS.keys()):
        out[sid] = generate(apply_scenario(base, sid))
    return out


# --------------------------------------------------------------------------- #
# Kalibrasi dari data aktual (menghubungkan Bagian A dengan Bagian B)
# --------------------------------------------------------------------------- #
def calibrate_from_actual(series: pd.Series, period: int = cfg.SEASONAL_PERIOD) -> dict:
    """Estimasi parameter simulator dari data aktual lewat regresi OLS.

    X_t = a + b*t + g*[akhir pekan] + c1*sin(2*pi*t/s) + c2*cos(2*pi*t/s) + e_t

    Hasil dipetakan ke parameter simulator: mu = a, beta1 = b, efek weekend = g / T_rata-rata,
    amplitudo & fase dari c1, c2, dan sigma = simpangan baku residual.
    Ini adalah pendekatan terhadap data aktual, bukan klaim bahwa data aktual dibangkitkan oleh model ini.
    """
    y = series.to_numpy(dtype=float)
    n = y.size
    t = np.arange(1, n + 1, dtype=float)
    wk = (series.index.dayofweek.to_numpy() >= 5).astype(float)
    ang = 2 * np.pi * t / period
    X = np.column_stack([np.ones(n), t, wk, np.sin(ang), np.cos(ang)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b, g, c1, c2 = beta
    resid = y - X @ beta
    sigma = float(resid.std(ddof=X.shape[1]))
    mean_level = a + b * t.mean()
    amp = float(np.hypot(c1, c2))
    theta = np.arctan2(-c2, c1)                     # c1 = A cos(theta), c2 = -A sin(theta)
    phase = float((theta * period / (2 * np.pi)) % period)
    return {"mu": float(a), "slope": float(b), "weekend_pct": float(g / mean_level * 100),
            "amplitude": amp, "phase": phase, "period": int(period), "noise_sd": sigma,
            "n_obs": int(n), "start_date": str(series.index[0].date()), "resid": pd.Series(resid, index=series.index),
            "r2": float(1 - resid.var() / y.var())}


def fit_garch_to_residuals(resid: pd.Series) -> dict | None:
    """Estimasi GARCH(1,1) pada residual dengan paket `arch` (opsional). None bila tidak tersedia."""
    try:
        from arch import arch_model
    except Exception:
        return None
    try:
        scale = float(resid.std(ddof=1))
        am = arch_model(resid.to_numpy() / scale, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
        res = am.fit(disp="off", show_warning=False)
        om, al, be = (float(res.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
        return {"omega": om * scale ** 2, "alpha": al, "beta": be, "persistence": al + be,
                "valid": bool(om > 0 and al >= 0 and be >= 0 and al + be < 1)}
    except Exception:
        return None
