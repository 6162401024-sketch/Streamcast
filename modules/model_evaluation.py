"""Evaluasi, perbandingan, dan rekomendasi model (Bagian A, Bab 8-9 pada instruksi).

Rekomendasi TIDAK didasarkan pada satu ukuran. Setiap model yang berhasil diestimasi
diberi skor 0-1 pada enam kriteria sesuai instruksi proyek:

1. Kriteria informasi (AIC/BIC)        -> dibandingkan hanya dalam kelompok yang sebanding
2. Akurasi peramalan (MAE, RMSE)       -> pada data testing
3. Diagnostik residual (Ljung-Box)     -> pada data training
4. Kemampuan menangkap tren            -> ada/tidaknya sisa tren pada residual training
5. Kemampuan menangkap pola musiman    -> ACF residual pada lag mingguan (s = 7)
6. Kestabilan model                    -> konvergensi, akar polinomial, kewajaran hasil

Kriteria 4 dan 5 hanya dinilai bila data TRAINING memang memiliki tren/pola mingguan,
dan ciri data itu dihitung dari data training saja (tanpa data testing).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from . import config as cfg
from .utils import fmt_num, fmt_p

WEIGHTS_DEFAULT = {"akurasi": 0.35, "ic": 0.15, "residual": 0.20,
                   "tren": 0.10, "musiman": 0.10, "stabil": 0.10}
WEIGHT_LABELS = {"akurasi": "Akurasi testing (MAE, RMSE)", "ic": "AIC/BIC (dalam kelompok sebanding)",
                 "residual": "Diagnostik residual (Ljung-Box)", "tren": "Menangkap tren",
                 "musiman": "Menangkap pola musiman", "stabil": "Kestabilan model"}


# --------------------------------------------------------------------------- #
# Tabel perbandingan
# --------------------------------------------------------------------------- #
def comparison_table(outcomes: list, extended: bool = False) -> pd.DataFrame:
    """Tabel Model | AIC | BIC | MAE | RMSE (+ status). Model gagal tetap ditampilkan."""
    rows = []
    for o in outcomes:
        row = {"Model": o.label, "Status": o.status.capitalize(),
               "AIC": o.aic if o.ok else np.nan, "BIC": o.bic if o.ok else np.nan,
               "MAE": o.metrics.get("mae", np.nan) if o.ok else np.nan,
               "RMSE": o.metrics.get("rmse", np.nan) if o.ok else np.nan}
        if extended:
            d = o.diagnostics if o.ok else {}
            row.update({
                "Kelompok AIC/BIC": o.ic_group,
                "Ljung-Box p": d.get("lb_p", np.nan),
                "ACF residual lag 7": d.get("rho_seasonal", {}).get(7, np.nan) if d else np.nan,
                "MAE 7 hari": o.metrics.get("mae_7", np.nan) if o.ok else np.nan,
                "MAE 30 hari": o.metrics.get("mae_30", np.nan) if o.ok else np.nan,
                "MAPE (%)": o.metrics.get("mape", np.nan) if o.ok else np.nan,
            })
        row["Keterangan"] = "" if (o.ok and o.status == "sukses") else o.message
        rows.append(row)
    return pd.DataFrame(rows)


def failed_models_table(outcomes: list) -> pd.DataFrame:
    rows = [{"Model": o.label, "Status": o.status.capitalize(), "Alasan": o.message}
            for o in outcomes if not o.ok]
    return pd.DataFrame(rows, columns=["Model", "Status", "Alasan"])


# --------------------------------------------------------------------------- #
# Skor kriteria (0-1)
# --------------------------------------------------------------------------- #
def _score_accuracy(ok: list) -> dict:
    mae_best = min(o.metrics["mae"] for o in ok)
    rmse_best = min(o.metrics["rmse"] for o in ok)
    return {id(o): 0.5 * mae_best / o.metrics["mae"] + 0.5 * rmse_best / o.metrics["rmse"] for o in ok}


def _score_ic(ok: list) -> dict:
    """Peringkat AIC dan BIC hanya di dalam kelompok model yang likelihood-nya sebanding.

    Model yang sendirian dalam kelompoknya tidak dapat dibandingkan -> nilai netral 0,5.
    """
    groups = defaultdict(list)
    for o in ok:
        groups[o.ic_group].append(o)
    scores = {}
    for members in groups.values():
        m = len(members)
        if m == 1:
            scores[id(members[0])] = 0.5
            continue
        rank_aic = {id(o): r for r, o in enumerate(sorted(members, key=lambda x: x.aic))}
        rank_bic = {id(o): r for r, o in enumerate(sorted(members, key=lambda x: x.bic))}
        for o in members:
            avg_rank = (rank_aic[id(o)] + rank_bic[id(o)]) / 2
            scores[id(o)] = 1 - avg_rank / (m - 1)
    return scores


def _score_residual(o, alpha: float = cfg.ALPHA) -> float:
    p = o.diagnostics.get("lb_p", np.nan)
    if not np.isfinite(p):
        return 0.0
    return 1.0 if p >= alpha else (0.5 if p >= 0.01 else 0.0)


def _score_trend(o, traits: dict, alpha: float = cfg.ALPHA) -> float:
    if not traits.get("has_trend", False):
        return 1.0
    d = o.diagnostics
    if d.get("resid_trend_p", 0.0) >= alpha:
        return 1.0
    drift = abs(d.get("resid_trend_drift", 0.0)) / max(d.get("train_mean", 1.0), 1.0)
    return 0.5 if drift < 0.02 else 0.0


def _score_seasonal(o, traits: dict) -> float:
    if not traits.get("has_weekly_seasonality", False):
        return 1.0
    d = o.diagnostics
    rho = abs(d.get("rho_seasonal", {}).get(cfg.SEASONAL_PERIOD, np.nan))
    band = d.get("acf_band", np.nan)
    if not np.isfinite(rho) or not np.isfinite(band):
        return 0.0
    return 1.0 if rho <= band else (0.5 if rho <= 2 * band else 0.0)


def _score_stability(o) -> float:
    st = o.stability
    if not st.get("finite", False) or not st.get("plausible", False):
        return 0.0
    return 1.0 if (st.get("converged", False) and not st.get("near_unit_root", False)) else 0.5


def score_models(outcomes: list, traits: dict, weights: dict | None = None) -> pd.DataFrame:
    """Skor setiap kriteria dan skor gabungan; diurutkan dari yang tertinggi."""
    w = dict(WEIGHTS_DEFAULT if weights is None else weights)
    total_w = sum(w.values()) or 1.0
    w = {k: v / total_w for k, v in w.items()}
    ok = [o for o in outcomes if o.ok and o.metrics]
    if not ok:
        return pd.DataFrame()
    acc, ic = _score_accuracy(ok), _score_ic(ok)
    rows = []
    for o in ok:
        comp = {"akurasi": acc[id(o)], "ic": ic[id(o)], "residual": _score_residual(o),
                "tren": _score_trend(o, traits), "musiman": _score_seasonal(o, traits),
                "stabil": _score_stability(o)}
        total = sum(w[k] * comp[k] for k in comp)
        rows.append({"Model": o.label, **{WEIGHT_LABELS[k]: v for k, v in comp.items()},
                     "Skor gabungan": total, "RMSE": o.metrics["rmse"]})
    df = pd.DataFrame(rows).sort_values(["Skor gabungan", "RMSE"], ascending=[False, True])
    return df.reset_index(drop=True).drop(columns="RMSE")


# --------------------------------------------------------------------------- #
# Catatan AIC/BIC vs akurasi
# --------------------------------------------------------------------------- #
def ic_vs_accuracy_notes(outcomes: list) -> list:
    """Contoh nyata (dari hasil) bahwa AIC terkecil belum tentu meramal terbaik."""
    ok = [o for o in outcomes if o.ok and o.metrics]
    groups = defaultdict(list)
    for o in ok:
        groups[o.ic_group].append(o)
    notes = []
    for g, members in groups.items():
        if len(members) < 2:
            continue
        best_aic = min(members, key=lambda x: x.aic)
        best_rmse = min(members, key=lambda x: x.metrics["rmse"])
        if best_aic is not best_rmse:
            notes.append(
                f"Pada kelompok {g.split(':')[0]} ({g.split(': ', 1)[1]}), model ber-AIC terkecil adalah "
                f"{best_aic.label} (AIC {fmt_num(best_aic.aic, 1)}, RMSE testing {fmt_num(best_aic.metrics['rmse'], 1)}), "
                f"sedangkan RMSE testing terkecil dimiliki {best_rmse.label} "
                f"(RMSE {fmt_num(best_rmse.metrics['rmse'], 1)}, AIC {fmt_num(best_rmse.aic, 1)}). "
                "AIC terkecil tidak otomatis berarti peramalan terbaik.")
    return notes


# --------------------------------------------------------------------------- #
# Rekomendasi
# --------------------------------------------------------------------------- #
def recommend(outcomes: list, traits: dict, weights: dict | None = None,
              lb_lag: int = cfg.LJUNG_BOX_LAG) -> dict:
    """Pilih model terbaik berdasarkan skor gabungan dan susun alasannya dari angka aktual."""
    scores = score_models(outcomes, traits, weights)
    ok = [o for o in outcomes if o.ok and o.metrics]
    if scores.empty:
        return {"best": None, "scores": scores, "headline": "Tidak ada model yang berhasil diestimasi.",
                "reasons": [], "limitations": ["Periksa pesan kegagalan pada tabel model."],
                "notes": [], "all_criteria_met": False}
    by_label = {o.label: o for o in ok}
    best = by_label[scores.iloc[0]["Model"]]
    row = scores.iloc[0]
    d = best.diagnostics
    n_ok = len(ok)
    rank_rmse = 1 + sum(o.metrics["rmse"] < best.metrics["rmse"] for o in ok)
    rank_mae = 1 + sum(o.metrics["mae"] < best.metrics["mae"] for o in ok)
    reasons, limits = [], []

    # akurasi
    reasons.append(
        f"Kesalahan peramalan pada data testing: MAE {fmt_num(best.metrics['mae'], 1)} (peringkat {rank_mae} dari {n_ok}) "
        f"dan RMSE {fmt_num(best.metrics['rmse'], 1)} (peringkat {rank_rmse} dari {n_ok}).")
    # AIC/BIC
    same_group = [o for o in ok if o.ic_group == best.ic_group]
    if len(same_group) > 1:
        aic_rank = 1 + sum(o.aic < best.aic for o in same_group)
        bic_rank = 1 + sum(o.bic < best.bic for o in same_group)
        reasons.append(f"AIC {fmt_num(best.aic, 1)} dan BIC {fmt_num(best.bic, 1)} berada pada peringkat "
                       f"{aic_rank} dan {bic_rank} dari {len(same_group)} model dalam kelompok yang sebanding "
                       f"({best.ic_group.split(': ', 1)[1]}).")
    else:
        reasons.append(f"AIC {fmt_num(best.aic, 1)} dan BIC {fmt_num(best.bic, 1)} tidak dapat diadu langsung dengan "
                       "model lain karena likelihood-nya dihitung dengan cara berbeda, sehingga tidak dipakai "
                       "sebagai pembeda utama.")
    # residual
    if row[WEIGHT_LABELS["residual"]] >= 1:
        reasons.append(f"Uji Ljung-Box (lag {d['lb_lag']}) memberi p-value {fmt_p(d['lb_p'])} ≥ 0,05: tidak terdapat "
                       "cukup bukti autokorelasi residual (bukan bukti pasti white noise).")
    else:
        limits.append(f"Uji Ljung-Box (lag {d['lb_lag']}) memberi p-value {fmt_p(d['lb_p'])}: residual masih "
                      "menunjukkan autokorelasi, sehingga struktur data belum tertangkap sepenuhnya.")
    # tren
    if traits.get("has_trend"):
        if row[WEIGHT_LABELS["tren"]] >= 1:
            reasons.append(f"Tidak ada tren yang tersisa pada residual training (p-value {fmt_p(d['resid_trend_p'])}), "
                           "sehingga tren data tertangkap.")
        else:
            limits.append(f"Residual training masih memuat tren (p-value {fmt_p(d['resid_trend_p'])}).")
    # musiman
    rho7 = d["rho_seasonal"].get(cfg.SEASONAL_PERIOD, float("nan"))
    if traits.get("has_weekly_seasonality"):
        if row[WEIGHT_LABELS["musiman"]] >= 1:
            reasons.append(f"Pola mingguan tertangkap: ACF residual pada lag 7 = {fmt_num(rho7, 3)}, "
                           f"di dalam batas ±{fmt_num(d['acf_band'], 3)}.")
        else:
            limits.append(f"ACF residual pada lag 7 = {fmt_num(rho7, 3)} melampaui batas ±{fmt_num(d['acf_band'], 3)}; "
                          "pola mingguan belum tertangkap sepenuhnya.")
    # stabilitas
    if row[WEIGHT_LABELS["stabil"]] >= 1:
        reasons.append("Estimasi stabil: konvergen tanpa peringatan dan hasil peramalan berada pada rentang wajar.")
    else:
        limits.append("Kestabilan: " + ("; ".join(best.stability.get("notes", [])) or "ada catatan estimasi") + ".")

    all_met = not limits
    if all_met:
        headline = (f"**{best.label}** direkomendasikan: kesalahan peramalannya relatif rendah pada data testing, "
                    f"tren dan pola mingguan tertangkap, residualnya tidak menunjukkan autokorelasi signifikan "
                    f"(Ljung-Box), dan estimasinya stabil. Skor gabungan {fmt_num(row['Skor gabungan'], 2)} dari 1,00.")
    else:
        headline = (f"**{best.label}** memiliki skor gabungan tertinggi ({fmt_num(row['Skor gabungan'], 2)} dari 1,00), "
                    "tetapi belum memenuhi seluruh kriteria. Ini adalah model dengan performa **relatif** terbaik "
                    "di antara yang dibandingkan, bukan pernyataan bahwa model sudah memadai.")
    notes = ic_vs_accuracy_notes(outcomes)
    best_rmse = min(ok, key=lambda o: o.metrics["rmse"])
    if best_rmse is not best:
        notes.append(f"Model dengan RMSE testing terkecil adalah {best_rmse.label} "
                     f"(RMSE {fmt_num(best_rmse.metrics['rmse'], 1)}), tetapi {best.label} unggul pada skor gabungan "
                     "karena mempertimbangkan diagnostik residual, tren, pola musiman, dan kestabilan.")
    return {"best": best, "scores": scores, "headline": headline, "reasons": reasons,
            "limitations": limits, "notes": notes, "all_criteria_met": all_met}


# --------------------------------------------------------------------------- #
# Jalur terpadu: dipakai halaman Pemodelan (data aktual) dan Perbandingan (data simulasi)
# --------------------------------------------------------------------------- #
def run_model_suite(series: pd.Series, specs: list, train_frac: float = cfg.TRAIN_FRACTION,
                    ets_auto: bool = False, s: int = cfg.SEASONAL_PERIOD, alpha: float = cfg.ALPHA,
                    seed: int = cfg.RANDOM_SEED, lb_lag: int = cfg.LJUNG_BOX_LAG,
                    weights: dict | None = None) -> dict:
    """Bagi data (berurutan), estimasi seluruh model pada training, evaluasi pada testing, lalu rekomendasikan.

    * Ciri data (tren, musiman) untuk penilaian kriteria dihitung dari data TRAINING saja.
    * Bila ``ets_auto``, kombinasi ETS (error × tren × musiman) dibandingkan dengan AICc pada training
      dan kombinasi terbaik ikut masuk ke tabel perbandingan.
    """
    from . import exploratory_analysis as ea
    from . import forecasting_models as fm
    from .data_processing import time_series_split

    split = time_series_split(series, train_frac)
    outcomes = [fm.run_model(sp, split.train, split.test, alpha=alpha, seed=seed, lb_lag=lb_lag)
                for sp in specs]
    ets_grid, ets_best = None, None
    if ets_auto:
        ets_grid = fm.run_ets_grid(split.train, split.test, s=s, alpha=alpha, seed=seed, lb_lag=lb_lag)
        ets_best = fm.best_ets_by_aicc(ets_grid)
        if ets_best is not None:
            outcomes.append(ets_best)
    traits = ea.data_traits(split.train)
    rec = recommend(outcomes, traits, weights=weights, lb_lag=lb_lag)
    return {"split": split, "outcomes": outcomes, "ets_grid": ets_grid, "ets_best": ets_best,
            "traits": traits, "recommendation": rec}
