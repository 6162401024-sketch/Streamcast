"""Jalankan seluruh analisis StreamCast tanpa antarmuka dan simpan hasilnya ke folder outputs/.

Pemakaian (dari folder proyek):
    python scripts/run_analysis.py                 # memakai data/dataset_proyek.xlsx
    python scripts/run_analysis.py --data lain.xlsx --out hasil_saya

Keluaran:
    outputs/ringkasan_hasil.md      ringkasan angka utama (tabel markdown)
    outputs/hasil_analisis.json     angka utama dalam format mesin
    outputs/tabel/*.csv             seluruh tabel hasil
    outputs/grafik/*.png            grafik utama
Konfigurasi model sama persis dengan pengaturan awal menu "Pemodelan dan Peramalan".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from modules import comparison as cp  # noqa: E402
from modules import config as cfg  # noqa: E402
from modules import data_processing as dp  # noqa: E402
from modules import exploratory_analysis as ea  # noqa: E402
from modules import forecasting_models as fm  # noqa: E402
from modules import model_evaluation as me  # noqa: E402
from modules import plotting as pl  # noqa: E402
from modules import simulation as sim  # noqa: E402
from modules.utils import fmt_date, fmt_num, fmt_p, fmt_pct  # noqa: E402


def md_table(df: pd.DataFrame, decimals: int | dict = 2, index: bool = False) -> str:
    """Tabel markdown dengan format angka Indonesia."""
    d = df.reset_index() if index else df
    dec = decimals if isinstance(decimals, dict) else {}
    head = "| " + " | ".join(str(c) for c in d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    cols = [d[c].tolist() for c in d.columns]                  # per kolom: tipe asli (int/float) terjaga
    rows = []
    for vals in zip(*cols):
        cells = []
        for c, v in zip(d.columns, vals):
            if isinstance(v, pd.Timestamp):
                cells.append(fmt_date(v))
            elif isinstance(v, (float, np.floating)):
                cells.append(fmt_p(v) if "p-value" in str(c).lower() or str(c).endswith(" p")
                             else fmt_num(v, dec.get(c, decimals if isinstance(decimals, int) else 2)))
            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                cells.append(str(v) if "Skenario" == str(c) or "No" == str(c) or "Tahun" in str(c) else fmt_num(v, 0))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(cfg.DEFAULT_DATA_PATH), help="file Excel (sheet StreamCast)")
    ap.add_argument("--out", default=str(cfg.OUTPUT_DIR), help="folder keluaran")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "tabel").mkdir(parents=True, exist_ok=True)
    (out / "grafik").mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    R: dict = {}                       # hasil mesin
    md: list = ["# Ringkasan hasil StreamCast (dihasilkan otomatis oleh scripts/run_analysis.py)\n"]

    # ------------------------------------------------------------------ data
    series, report = dp.load_streamcast(args.data)
    if series is None:
        print("DATA TIDAK DAPAT DIPROSES:")
        for c in report.errors:
            print(f" - {c.nama}: {c.detail}")
        sys.exit(1)
    report.to_frame().to_csv(out / "tabel" / "pemeriksaan_data.csv", index=False)
    d = dp.describe_series(series)
    R["data"] = {k: (str(v.date()) if hasattr(v, "date") else v) for k, v in d.items()}
    md += ["## 1. Data aktual\n", md_table(report.to_frame()[["No", "Pemeriksaan", "Status", "Keterangan"]]),
           f"\nStatistik: n = {d['n']}, periode {fmt_date(d['start'])} s.d. {fmt_date(d['end'])}, minimum "
           f"{fmt_num(d['min'])} ({fmt_date(d['date_min'])}), maksimum {fmt_num(d['max'])} ({fmt_date(d['date_max'])}), "
           f"rata-rata {fmt_num(d['mean'], 2)}, median {fmt_num(d['median'], 1)}, simpangan baku {fmt_num(d['std'], 2)}.\n"]
    print(f"[1] data: n={d['n']} mean={d['mean']:.2f} sd={d['std']:.2f}")

    # ------------------------------------------------------------ eksplorasi
    ta = ea.trend_assessment(series)
    pat = ea.weekly_pattern(series)
    ww = ea.weekday_weekend(series)
    wk = ea.weekly_pattern_test(series)
    vol = ea.volatility_analysis(series, 28)
    adf = ea.adf_table(series)
    high = {m: ea.detect_high_periods(series, m) for m in ("resid", "ma7", "zscore", "iqr", "persentil")}
    pat.to_csv(out / "tabel" / "pola_mingguan.csv")
    ta["yearly"].to_csv(out / "tabel" / "ringkasan_tahunan.csv")
    ea.monthly_table(series).to_csv(out / "tabel" / "rata_rata_bulanan.csv")
    adf.to_csv(out / "tabel" / "uji_adf.csv", index=False)
    high["resid"]["periods"].to_csv(out / "tabel" / "periode_tinggi_residual.csv", index=False)
    high["ma7"]["periods"].to_csv(out / "tabel" / "periode_tinggi_ma7.csv", index=False)
    R["eksplorasi"] = {
        "tren_label": ta["label"], "slope": ta["linear"]["slope"], "slope_p": ta["linear"]["p_value"],
        "r2": ta["linear"]["r2"], "mk_tau": ta["mann_kendall"]["tau"], "mk_p": ta["mann_kendall"]["p_value"],
        "sen_slope": ta["mann_kendall"]["sen_slope_per_day"],
        "weekday": ww["mean_weekday"], "weekend": ww["mean_weekend"], "selisih": ww["diff"], "pct_weekend": ww["pct"],
        "pct_weekend_kontrol_tren": ww["pct_trend_controlled"], "welch_p": ww["p_value"],
        "kruskal_p": wk["p_value"], "eta2_hari": wk["eta2"],
        "rolling_sd_resid_ratio": vol["ratio"], "levene_p": vol["levene_p"], "arch_lm_p": vol["arch_lm_p"],
        "periode_tinggi": {m: {"hari": h["n_days"], "periode": h["n_periods"]} for m, h in high.items()},
    }
    md += ["\n## 2. Eksplorasi pola\n", "**Tren:** " + ta["verdict"] + "\n"]
    md += [f"- {t}\n" for t in ta["text"]]
    md += ["\n**Pola mingguan (rata-rata per hari)**\n", md_table(pat.reset_index()[["Hari", "Rata-rata", "Median", "Simpangan baku", "N hari"]], 1)]
    md += ["\n**Weekday vs weekend**\n"] + [f"- {t}\n" for t in ww["text"]]
    md += ["\n**Periode tinggi (z-score residual >= 2,5)**\n", md_table(high["resid"]["days"], {"Jumlah streaming": 0, "Skor": 2}),
           "\n**Periode tinggi (MA-7 terhadap tren, z >= 2)**\n", md_table(high["ma7"]["periods"], 0)]
    md += ["\n**Fluktuasi**\n"] + [f"- {t}\n" for t in vol["text"]]
    md += ["\n**Uji ADF**\n", md_table(adf, {"Statistik ADF": 3})]
    save_fig(pl.fig_series(series), out / "grafik" / "01_deret_waktu.png")
    save_fig(pl.fig_trend(series, ea.rolling_mean(series, 28), ta["linear"]["fitted"], 28), out / "grafik" / "02_tren.png")
    save_fig(pl.fig_weekly_bar(pat, series.mean()), out / "grafik" / "03_pola_mingguan.png")
    save_fig(pl.fig_weekday_weekend(ww), out / "grafik" / "04_weekday_weekend.png")
    save_fig(pl.fig_high_periods(series, high["ma7"]), out / "grafik" / "05_periode_tinggi.png")
    save_fig(pl.fig_rolling_std(vol), out / "grafik" / "06_fluktuasi.png")
    save_fig(pl.fig_acf_pacf(series.diff().diff(7).dropna(), "ACF dan PACF (d = 1, D = 1, s = 7)"), out / "grafik" / "07_acf_pacf.png")
    print(f"[2] eksplorasi: tren={ta['label']} slope={ta['linear']['slope']:.3f}/hari weekend={ww['pct']:.2f}%")

    # ---------------------------------------------------------- pemodelan
    specs = [fm.make_spec("holt"), fm.make_spec("holt_winters", seasonal="add"),
             fm.make_spec("holt_winters", seasonal="mul"), fm.make_spec("arima", p=1, d=1, q=1),
             fm.make_spec("sarima", p=1, d=1, q=1, P=1, D=1, Q=1, s=7)]
    t0 = time.time()
    suite = me.run_model_suite(series, specs, 0.8, ets_auto=True)
    split, outs, rec = suite["split"], suite["outcomes"], suite["recommendation"]
    cmp_ext = me.comparison_table(outs, extended=True)
    cmp_ext.to_csv(out / "tabel" / "perbandingan_model.csv", index=False)
    rec["scores"].to_csv(out / "tabel" / "skor_rekomendasi.csv", index=False)
    ets_tab = me.comparison_table(suite["ets_grid"], extended=True)
    ets_tab["AICc"] = [g.aicc if g.ok else np.nan for g in suite["ets_grid"]]
    ets_tab.sort_values("AICc").to_csv(out / "tabel" / "ets_grid.csv", index=False)
    best = rec["best"]
    R["pemodelan"] = {
        "train": [str(split.train.index[0].date()), str(split.train.index[-1].date()), split.n_train],
        "test": [str(split.test.index[0].date()), str(split.test.index[-1].date()), split.n_test],
        "traits": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in suite["traits"].items()},
        "model": {o.label: {"status": o.status, "aic": o.aic, "bic": o.bic, "mae": o.metrics.get("mae"),
                            "rmse": o.metrics.get("rmse"), "lb_p": o.diagnostics.get("lb_p"),
                            "grup_ic": o.ic_group} for o in outs},
        "rekomendasi": best.label if best else None, "semua_kriteria_terpenuhi": rec["all_criteria_met"],
        "ets_terbaik_aicc": suite["ets_best"].label if suite["ets_best"] else None,
    }
    md += ["\n## 3. Pemodelan\n",
           f"Training {fmt_date(split.train.index[0])} s.d. {fmt_date(split.train.index[-1])} ({split.n_train} hari); "
           f"testing {fmt_date(split.test.index[0])} s.d. {fmt_date(split.test.index[-1])} ({split.n_test} hari).\n\n",
           md_table(cmp_ext[["Model", "Status", "AIC", "BIC", "MAE", "RMSE", "Kelompok AIC/BIC", "Ljung-Box p",
                             "ACF residual lag 7", "MAE 7 hari", "MAE 30 hari"]], {"AIC": 1, "BIC": 1, "MAE": 1, "RMSE": 1, "ACF residual lag 7": 3,
                                                                                    "MAE 7 hari": 1, "MAE 30 hari": 1}),
           "\n**Skor rekomendasi**\n", md_table(rec["scores"], 2), "\n**Rekomendasi**\n\n" + rec["headline"] + "\n"]
    md += [f"- {r}\n" for r in rec["reasons"]] + [f"- Keterbatasan: {r}\n" for r in rec["limitations"]] + [f"- Catatan: {r}\n" for r in rec["notes"]]
    md += ["\n**ETS: perbandingan kombinasi (urut AICc)**\n",
           md_table(ets_tab.sort_values("AICc")[["Model", "Status", "AICc", "AIC", "BIC", "MAE", "RMSE"]], 1)]
    for o in outs:
        if o.family in ("arima", "sarima"):
            dg = o.diagnostics
            md += [f"\n**Ljung-Box {o.label}** (lag {dg['lb_lag']}, derajat kebebasan {dg['lb_df']}): Q = {fmt_num(dg['lb_stat'], 3)}, "
                   f"p-value {fmt_p(dg['lb_p'])}. {dg['lb_conclusion']}\n"]
    save_fig(pl.fig_split(split.train, split.test), out / "grafik" / "08_split.png")
    save_fig(pl.fig_metric_bars(me.comparison_table(outs)), out / "grafik" / "09_mae_rmse.png")
    save_fig(pl.fig_test_forecast(split.train, split.test, best.forecast, best.label), out / "grafik" / "10_peramalan_testing.png")
    save_fig(pl.fig_residuals(best.resid, best.label), out / "grafik" / "11_residual.png")
    save_fig(pl.fig_acf_resid(best.diagnostics, best.label), out / "grafik" / "12_acf_residual.png")
    sar = next(o for o in outs if o.family == "sarima")
    save_fig(pl.fig_residuals(sar.resid, sar.label), out / "grafik" / "13_residual_sarima.png")
    save_fig(pl.fig_acf_resid(sar.diagnostics, sar.label), out / "grafik" / "14_acf_residual_sarima.png")
    print(f"[3] pemodelan ({time.time()-t0:.1f}s): rekomendasi = {best.label} | semua kriteria terpenuhi: {rec['all_criteria_met']}")
    for o in outs:
        print(f"    {o.label:42s} {o.status:10s} AIC={o.aic:9.1f} MAE={o.metrics['mae']:7.1f} RMSE={o.metrics['rmse']:7.1f} LBp={o.diagnostics['lb_p']:.4f}")

    # sensitivitas proporsi training (hanya informasi robustnes)
    sens = []
    for frac in (0.7, 0.8, 0.9):
        su = me.run_model_suite(series, specs, frac, ets_auto=True)
        r2 = su["recommendation"]
        okm = [o for o in su["outcomes"] if o.ok]
        top = min(okm, key=lambda o: o.metrics["rmse"])
        sens.append({"Training (%)": int(frac * 100), "N training": su["split"].n_train, "N testing": su["split"].n_test,
                     "Rekomendasi": r2["best"].label if r2["best"] else "-", "RMSE terkecil": top.label,
                     "RMSE": top.metrics["rmse"]})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(out / "tabel" / "sensitivitas_split.csv", index=False)
    R["sensitivitas_split"] = sens
    md += ["\n**Sensitivitas terhadap proporsi training**\n", md_table(sens_df, {"RMSE": 1})]

    # peramalan 7/14/30
    fc_all = {}
    md += ["\n## 4. Peramalan ke depan (model rekomendasi, estimasi pada seluruh data)\n"]
    for h in cfg.HORIZONS:
        f, err = fm.forecast_future(best.spec, series, h)
        assert err is None, err
        tab = pd.DataFrame({"Tanggal": f.index, "Hasil Peramalan": f["mean"].to_numpy(),
                            "Dibulatkan": np.round(f["mean"].to_numpy()).astype(int),
                            "Batas bawah 95%": f["lower"].to_numpy(), "Batas atas 95%": f["upper"].to_numpy()})
        tab.assign(Tanggal=tab["Tanggal"].dt.strftime("%Y-%m-%d")).to_csv(out / "tabel" / f"peramalan_{h}_hari.csv", index=False)
        fc_all[h] = tab
    R["peramalan"] = {str(h): {"mulai": str(t["Tanggal"].iloc[0].date()), "akhir": str(t["Tanggal"].iloc[-1].date()),
                                "rata_rata": float(t["Hasil Peramalan"].mean())} for h, t in fc_all.items()}
    md += [md_table(fc_all[7], {"Hasil Peramalan": 2, "Batas bawah 95%": 1, "Batas atas 95%": 1}),
           f"\nRata-rata peramalan: 7 hari = {fmt_num(fc_all[7]['Hasil Peramalan'].mean(), 1)}, 14 hari = "
           f"{fmt_num(fc_all[14]['Hasil Peramalan'].mean(), 1)}, 30 hari = {fmt_num(fc_all[30]['Hasil Peramalan'].mean(), 1)}.\n"]
    fut30, _ = fm.forecast_future(best.spec, series, 30)
    save_fig(pl.fig_forecast_full(split.train, split.test, best.forecast, fut30, best.label, 365), out / "grafik" / "15_peramalan_30_hari.png")
    print(f"[4] peramalan: 7/14/30 hari mulai {fc_all[7]['Tanggal'].iloc[0].date()} | rata-rata 7h={fc_all[7]['Hasil Peramalan'].mean():.0f}")

    # ---------------------------------------------------------- simulasi
    base = sim.SimConfig(n_obs=365, mu=12000, slope=5, amplitude=1500, noise_sd=300, weekend_pct=20, seed=123)
    res = sim.run_all_scenarios(base)
    stab = cp.scenario_table(res)
    stab.to_csv(out / "tabel" / "perbandingan_skenario.csv")
    interp = cp.scenario_interpretation(stab)
    for sid, r in res.items():
        r.data.to_csv(out / "tabel" / f"simulasi_skenario_{sid}.csv")
    R["simulasi"] = {"parameter_dasar": base.to_dict(), "tabel": json.loads(stab.reset_index().to_json(orient="records")),
                     "interpretasi": interp}
    md += ["\n## 5. Simulasi (parameter dasar: n = 365, μ = 12000, β1 = 5, s = 7, A = 1500, σ = 300, weekend 20%, seed 123)\n",
           md_table(stab.reset_index()[["Skenario", "Nama", "Rata-rata", "Simpangan baku", "Minimum", "Maksimum", "Slope tren (per hari)"]], {"Slope tren (per hari)": 2}),
           "\n", md_table(stab.reset_index()[["Skenario", "Fluktuasi (SD setelah tren)", "Weekend nominal (%)", "Weekend vs weekday (%)",
                                             "Dampak viral (total streaming)", "σ_t maks / min", "Klaster volatilitas (ACF ε²)"]],
                          {"Fluktuasi (SD setelah tren)": 0, "Weekend nominal (%)": 1, "Weekend vs weekday (%)": 1,
                           "Dampak viral (total streaming)": 0, "σ_t maks / min": 2, "Klaster volatilitas (ACF ε²)": 3}),
           "\n**Interpretasi**\n"] + [f"- {t}\n" for t in interp]
    md += ["\n**Pengaruh parameter pada skenario 6 dan 8**\n"] + [f"- {t}\n" for t in cp.parameter_effect_notes(res[6])]
    md += [f"- {t}\n" for t in cp.parameter_effect_notes(res[8]) if "GARCH" in t]
    save_fig(pl.fig_scenarios(res), out / "grafik" / "16_skenario.png")
    save_fig(pl.fig_sim_series(res[6], "Skenario 6: dengan viral event"), out / "grafik" / "17_simulasi_viral.png")
    save_fig(pl.fig_sim_components(res[8]), out / "grafik" / "18_komponen_garch.png")
    save_fig(pl.fig_scenario_metrics(stab), out / "grafik" / "19_metrik_skenario.png")
    print(f"[5] simulasi: 8 skenario; terbesar rata-rata = skenario {stab['Rata-rata'].idxmax()}")

    # reproduksi seed
    a = sim.generate(base).data["Jumlah_Streaming"].to_numpy()
    b = sim.generate(base).data["Jumlah_Streaming"].to_numpy()
    c = sim.generate(sim.config_from_dict({**base.to_dict(), "seed": 124})).data["Jumlah_Streaming"].to_numpy()
    R["reproduksi_seed"] = {"seed123_dua_kali_identik": bool(np.array_equal(a, b)), "seed124_berbeda": bool(not np.allclose(a, c))}

    # ----------------------------------------------- aktual vs simulasi
    cal = sim.calibrate_from_actual(series)
    cres = sim.generate(sim.SimConfig(n_obs=len(series), start_date=str(series.index[0].date()), mu=cal["mu"], trend="up",
                                      slope=cal["slope"], seasonal=True, amplitude=cal["amplitude"], phase=cal["phase"],
                                      weekend=True, weekend_pct=cal["weekend_pct"], noise_sd=cal["noise_sd"], seed=123))
    avs = cp.compare_actual_vs_sim(series, cres.data["Jumlah_Streaming"])
    avs.to_csv(out / "tabel" / "aktual_vs_simulasi.csv", index=False)
    R["kalibrasi"] = {k: v for k, v in cal.items() if isinstance(v, (int, float, str))}
    md += ["\n## 6. Data aktual vs simulasi terkalibrasi\n",
           f"Kalibrasi regresi: μ = {fmt_num(cal['mu'], 1)}, β1 = {fmt_num(cal['slope'], 3)}, A = {fmt_num(cal['amplitude'], 1)}, "
           f"fase = {fmt_num(cal['phase'], 2)} hari, weekend = {fmt_num(cal['weekend_pct'], 2)}%, σ = {fmt_num(cal['noise_sd'], 1)} "
           f"(R² = {fmt_num(cal['r2'], 3)}).\n\n", md_table(cp.format_compare_table(avs))]
    save_fig(pl.fig_actual_vs_sim(series, cres.data["Jumlah_Streaming"]), out / "grafik" / "20_aktual_vs_simulasi.png")

    # ------------------------------------------- model pada data simulasi
    md += ["\n## 7. Model pada data simulasi\n"]
    msim = {}
    for sid in (1, 4, 5, 6, 8):
        su = cp.evaluate_models_on_simulation(res[sid])
        su["table"].drop(columns=["Keterangan"]).to_csv(out / "tabel" / f"model_pada_simulasi_skenario_{sid}.csv", index=False)
        b = su["recommendation"]["best"]
        msim[sid] = {"rekomendasi": b.label if b else None,
                     "rmse_terkecil_vs_sinyal": su["table"].loc[su["table"]["RMSE vs sinyal sebenarnya"].idxmin(), "Model"]}
        md += [f"\n**Skenario {sid} ({sim.SCENARIOS[sid]['nama']})**: rekomendasi {b.label if b else '-'}\n",
               md_table(su["table"][["Model", "Status", "MAE", "RMSE", "RMSE vs sinyal sebenarnya", "Ljung-Box p"]], {"MAE": 1, "RMSE": 1, "RMSE vs sinyal sebenarnya": 1})]
        print(f"[7] skenario {sid}: terbaik = {msim[sid]['rekomendasi']}")
    R["model_pada_simulasi"] = msim

    R["lingkungan"] = {"detik_total": round(time.time() - t_start, 1)}
    (out / "hasil_analisis.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "ringkasan_hasil.md").write_text("".join(md), encoding="utf-8")
    print(f"\nSelesai dalam {time.time()-t_start:.1f} detik. Keluaran: {out}")


if __name__ == "__main__":
    main()
