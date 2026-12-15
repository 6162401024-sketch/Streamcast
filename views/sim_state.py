"""State dan konversi konfigurasi simulator (dipakai halaman Simulator dan Perbandingan)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from modules import config as cfg
from modules import simulation as sim
from .common import ss_default

CUSTOM = "Kustom (atur sendiri)"
SCENARIO_OPTIONS = [CUSTOM] + [sim.scenario_label(i) for i in sim.SCENARIOS]

_D = cfg.SIM_DEFAULTS
DEFAULT_STATE = {
    "p_sim_scenario": CUSTOM,
    "p_sim_nsel": "365", "p_sim_ncustom": 365, "p_sim_start": date(2025, 1, 1),
    "p_sim_mu": float(_D["mu"]), "p_sim_seed": int(_D["seed"]),
    "p_sim_trend": "Naik", "p_sim_slope": float(_D["slope"]),
    "p_sim_seasonal": "Ada", "p_sim_period": int(_D["period"]), "p_sim_amp": float(_D["amplitude"]),
    "p_sim_phase": 0.0,
    "p_sim_noise": float(_D["noise_sd"]),
    "p_sim_weekend": "Ada", "p_sim_wpct": float(_D["weekend_pct"]),
    "p_sim_viral": "Tidak ada",
    "p_sim_ev1_on": True, "p_sim_ev1_start": int(_D["viral_start"]), "p_sim_ev1_dur": int(_D["viral_duration"]),
    "p_sim_ev1_pct": float(_D["viral_pct"]),
    "p_sim_ev2_on": False, "p_sim_ev2_start": 250, "p_sim_ev2_dur": 5, "p_sim_ev2_pct": 30.0,
    "p_sim_ev3_on": False, "p_sim_ev3_start": 320, "p_sim_ev3_dur": 3, "p_sim_ev3_pct": 80.0,
    "p_sim_vol": "Konstan",
    "p_sim_vp1_on": True, "p_sim_vp1_start": int(_D["vol_start"]), "p_sim_vp1_dur": int(_D["vol_duration"]),
    "p_sim_vp1_mult": float(_D["vol_multiplier"]),
    "p_sim_vp2_on": False, "p_sim_vp2_start": 300, "p_sim_vp2_dur": 20, "p_sim_vp2_mult": 2.0,
    "p_sim_vviral": 1.0,
    "p_sim_g_omega": float(_D["garch_omega"]), "p_sim_g_alpha": float(_D["garch_alpha"]),
    "p_sim_g_beta": float(_D["garch_beta"]),
    "p_sim_clip": False,
}
N_CHOICES = [str(n) for n in cfg.SIM_OBS_CHOICES] + ["Lainnya"]


def init_sim_state() -> None:
    for k, v in DEFAULT_STATE.items():
        ss_default(k, v)


def n_from_state() -> int:
    ss = st.session_state
    return int(ss["p_sim_ncustom"]) if ss["p_sim_nsel"] == "Lainnya" else int(ss["p_sim_nsel"])


def config_from_state() -> sim.SimConfig:
    """Bentuk SimConfig dari nilai-nilai widget pada session state."""
    ss = st.session_state
    trend = {"Tidak ada": "none", "Naik": "up", "Turun": "down"}[ss["p_sim_trend"]]
    start = ss["p_sim_start"]
    events, vol_periods = [], []
    if ss["p_sim_viral"] == "Ada":
        for i in (1, 2, 3):
            if ss[f"p_sim_ev{i}_on"]:
                events.append({"start": int(ss[f"p_sim_ev{i}_start"]), "duration": int(ss[f"p_sim_ev{i}_dur"]),
                               "pct": float(ss[f"p_sim_ev{i}_pct"])})
    vol = {"Konstan": "constant", "Berubah": "changing", "GARCH": "garch"}[ss["p_sim_vol"]]
    if vol == "changing":
        for i in (1, 2):
            if ss[f"p_sim_vp{i}_on"]:
                vol_periods.append({"start": int(ss[f"p_sim_vp{i}_start"]), "duration": int(ss[f"p_sim_vp{i}_dur"]),
                                    "multiplier": float(ss[f"p_sim_vp{i}_mult"])})
    return sim.SimConfig(
        n_obs=n_from_state(), start_date=str(pd.Timestamp(start).date()), mu=float(ss["p_sim_mu"]),
        trend=trend, slope=float(ss["p_sim_slope"]),
        seasonal=ss["p_sim_seasonal"] == "Ada", period=int(ss["p_sim_period"]),
        amplitude=float(ss["p_sim_amp"]), phase=float(ss["p_sim_phase"]),
        noise_sd=float(ss["p_sim_noise"]),
        weekend=ss["p_sim_weekend"] == "Ada", weekend_pct=float(ss["p_sim_wpct"]),
        viral=ss["p_sim_viral"] == "Ada", viral_events=events,
        volatility=vol, vol_periods=vol_periods, vol_viral_multiplier=float(ss["p_sim_vviral"]),
        garch_omega=float(ss["p_sim_g_omega"]), garch_alpha=float(ss["p_sim_g_alpha"]),
        garch_beta=float(ss["p_sim_g_beta"]), seed=int(ss["p_sim_seed"]), clip_zero=bool(ss["p_sim_clip"]),
    )


def scenario_id_from_label(label: str) -> int | None:
    if label == CUSTOM:
        return None
    return int(label.split(":")[0].split()[1])


def on_scenario_change() -> None:
    """Terapkan komponen yang aktif pada skenario terpilih ke widget (parameter tetap dapat diubah)."""
    ss = st.session_state
    sid = scenario_id_from_label(ss["p_sim_scenario"])
    if sid is None:
        return
    sc = sim.SCENARIOS[sid]
    if sc["trend"]:
        slope = float(ss["p_sim_slope"]) or float(_D["slope"])
        ss["p_sim_trend"] = "Naik" if slope > 0 else "Turun"
        ss["p_sim_slope"] = slope
    else:
        ss["p_sim_trend"] = "Tidak ada"
    ss["p_sim_seasonal"] = "Ada" if sc["seasonal"] else "Tidak ada"
    ss["p_sim_weekend"] = "Ada" if sc["weekend"] else "Tidak ada"
    ss["p_sim_viral"] = "Ada" if sc["viral"] else "Tidak ada"
    if sc["viral"] and not any(ss[f"p_sim_ev{i}_on"] for i in (1, 2, 3)):
        ss["p_sim_ev1_on"] = True
    ss["p_sim_vol"] = {"constant": "Konstan", "changing": "Berubah", "garch": "GARCH"}[sc["volatility"]]
    if sc["volatility"] == "changing" and not any(ss[f"p_sim_vp{i}_on"] for i in (1, 2)):
        ss["p_sim_vp1_on"] = True


def on_trend_change() -> None:
    ss = st.session_state
    slope = float(ss["p_sim_slope"])
    if ss["p_sim_trend"] == "Naik" and slope <= 0:
        ss["p_sim_slope"] = abs(slope) or float(_D["slope"])
    elif ss["p_sim_trend"] == "Turun" and slope >= 0:
        ss["p_sim_slope"] = -(abs(slope) or float(_D["slope"]))


def align_phase_to_saturday() -> None:
    ss = st.session_state
    ss["p_sim_phase"] = round(sim.phase_for_saturday_peak(ss["p_sim_start"], int(ss["p_sim_period"])), 2)


def reset_phase() -> None:
    st.session_state["p_sim_phase"] = 0.0


def apply_calibration(cal: dict, garch: dict | None = None) -> None:
    """Isi widget simulator dari hasil kalibrasi data aktual (tanpa mengubah dataset aktual)."""
    ss = st.session_state
    ss["p_sim_scenario"] = CUSTOM
    ss["p_sim_nsel"] = "730" if cal["n_obs"] == 730 else "Lainnya"
    ss["p_sim_ncustom"] = int(min(max(cal["n_obs"], 10), cfg.SIM_MAX_OBS_UI))
    ss["p_sim_start"] = pd.Timestamp(cal["start_date"]).date()
    ss["p_sim_mu"] = float(round(cal["mu"], 1))
    ss["p_sim_trend"] = "Naik" if cal["slope"] > 0 else "Turun"
    ss["p_sim_slope"] = float(round(cal["slope"], 3))
    ss["p_sim_seasonal"] = "Ada"
    ss["p_sim_period"] = int(cal["period"])
    ss["p_sim_amp"] = float(round(cal["amplitude"], 1))
    ss["p_sim_phase"] = float(round(cal["phase"], 2))
    ss["p_sim_noise"] = float(round(cal["noise_sd"], 1))
    ss["p_sim_weekend"] = "Ada"
    ss["p_sim_wpct"] = float(round(cal["weekend_pct"], 2))
    ss["p_sim_viral"] = "Tidak ada"
    ss["p_sim_vol"] = "Konstan"
    if garch and garch.get("valid"):
        ss["p_sim_g_omega"] = float(round(garch["omega"], 1))
        ss["p_sim_g_alpha"] = float(round(garch["alpha"], 4))
        ss["p_sim_g_beta"] = float(round(garch["beta"], 4))
    ss["sim_calibrated_note"] = True


def matching_scenarios(c: sim.SimConfig) -> list:
    """Skenario (1-8) yang komponen aktifnya sama dengan konfigurasi saat ini."""
    out = []
    for sid, sc in sim.SCENARIOS.items():
        if ((c.trend != "none") == sc["trend"] and c.seasonal == sc["seasonal"] and c.weekend == sc["weekend"]
                and (c.viral and bool(c.viral_events)) == sc["viral"] and c.volatility == sc["volatility"]):
            out.append(sid)
    return out


def calibrate_from_series(series: pd.Series) -> None:
    """Callback tombol: isi widget simulator dari regresi pada data aktual (dataset tidak diubah)."""
    cal = sim.calibrate_from_actual(series)
    garch = sim.fit_garch_to_residuals(cal["resid"])
    apply_calibration(cal, garch)
    st.session_state["sim_calibration"] = {
        "mu": cal["mu"], "slope": cal["slope"], "amplitude": cal["amplitude"], "phase": cal["phase"],
        "noise_sd": cal["noise_sd"], "weekend_pct": cal["weekend_pct"], "r2": cal["r2"], "garch": garch}
