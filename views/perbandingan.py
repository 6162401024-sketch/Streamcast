"""Halaman Perbandingan Model dan Skenario (Bagian C)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from modules import comparison as cp
from modules import config as cfg
from modules import forecasting_models as fm
from modules import model_evaluation as me
from modules import plotting as pl
from modules import simulation as sim
from modules.utils import fmt_date, fmt_num, fmt_p, fmt_pct

from . import common, sim_state
from .common import AppContext, page_header, show_fig, show_table, ss_default

SRC_LAST = "Hasil Generate terakhir di Simulator"
SRC_CAL = "Simulasi mirip data aktual (kalibrasi regresi)"
SRC_SCEN = "Skenario baku dengan parameter dasar dari Simulator"


def render(ctx: AppContext) -> None:
    page_header("Perbandingan model dan skenario",
                "Hubungkan data aktual, simulasi, dan model: bandingkan karakteristik data aktual dengan data simulasi, "
                "bandingkan antarskenario, lalu uji apakah model yang cocok untuk data aktual juga cocok untuk "
                "skenario simulasi.")
    tabs = st.tabs(["Data aktual vs simulasi", "Antarskenario", "Model pada data simulasi"])
    with tabs[0]:
        _tab_actual_vs_sim(ctx)
    with tabs[1]:
        _tab_scenarios()
    with tabs[2]:
        _tab_models(ctx)


# --------------------------------------------------------------------------- #
# Alat bantu
# --------------------------------------------------------------------------- #
def _calibrated_result(actual: pd.Series, seed: int) -> sim.SimResult:
    cal = sim.calibrate_from_actual(actual)
    c = sim.SimConfig(n_obs=len(actual), start_date=str(actual.index[0].date()), mu=cal["mu"],
                      trend="up" if cal["slope"] > 0 else "down", slope=cal["slope"], seasonal=True,
                      period=cal["period"], amplitude=cal["amplitude"], phase=cal["phase"],
                      weekend=True, weekend_pct=cal["weekend_pct"], noise_sd=cal["noise_sd"], seed=int(seed))
    return sim.generate(c)


def _base_config():
    """Parameter dasar dari widget Simulator; kembalikan (config, daftar_error)."""
    c = sim_state.config_from_state()
    errs, _ = sim.validate_config(c)
    return c, errs


# --------------------------------------------------------------------------- #
# 1. Aktual vs simulasi
# --------------------------------------------------------------------------- #
def _tab_actual_vs_sim(ctx: AppContext) -> None:
    st.markdown("Bandingkan karakteristik data aktual dengan satu deret simulasi. Data simulasi dibangkitkan dari "
                "asumsi dan parameter yang ditentukan, sehingga **tidak identik** dengan data aktual.")
    if not ctx.ok:
        st.info("Tab ini membutuhkan data aktual yang valid.")
        common.show_report(ctx.report)
        return
    actual = ctx.series
    ss_default("p_cmp_source", SRC_CAL)
    src = st.radio("Sumber deret simulasi", [SRC_LAST, SRC_CAL], key="p_cmp_source", horizontal=True,
                   help="Kalibrasi mengestimasi parameter dari data aktual lewat regresi (μ, β1, musiman, weekend, σ) "
                        "lalu membangkitkan deret dengan seed dari menu Simulator.")
    if src == SRC_LAST:
        res = st.session_state.get("sim_result")
        if res is None:
            st.info("Belum ada hasil Generate di menu Simulator. Buka Simulator lalu klik Generate Data, atau pilih "
                    "sumber kalibrasi.")
            return
        st.caption(f"Menggunakan deret simulasi terakhir ({len(res.data)} observasi, seed {res.config.seed}).")
    else:
        res = _calibrated_result(actual, int(st.session_state["p_sim_seed"]))
        st.caption(f"Deret simulasi dibangkitkan dari parameter hasil kalibrasi (seed {res.config.seed}).")
    x = res.data[sim.SIM_COL]
    period = res.config.period if res.config.seasonal else cfg.SEASONAL_PERIOD
    table = cp.compare_actual_vs_sim(actual, x, period)
    st.markdown("### Tabel perbandingan")
    show_table(cp.format_compare_table(table), wide_cols=("Ukuran",))
    common.csv_button("Unduh tabel perbandingan (CSV)", table, "streamcast_aktual_vs_simulasi.csv", "dl_av_csv",
                      index=False)
    st.markdown("### Interpretasi")
    for line in cp.compare_interpretation(table):
        st.markdown(f"- {line}")
    st.markdown("### Grafik")
    show_fig(pl.fig_actual_vs_sim(actual, x), "aktual_vs_simulasi")
    c1, c2 = st.columns(2)
    with c1:
        show_fig(pl.fig_weekly_compare(cp.weekly_profile_compare(actual, x)))
    with c2:
        show_fig(pl.fig_hist_compare(actual, x))

    with st.expander("Bagaimana parameter simulasi memengaruhi karakteristik deret ini"):
        for line in cp.parameter_effect_notes(res):
            st.markdown(f"- {line}")
    _sweep_ui(res)


def _sweep_ui(res: sim.SimResult) -> None:
    with st.expander("Eksperimen parameter: ubah satu parameter, lihat dampaknya (seed tetap sama)"):
        names = {"slope": "Slope tren (β1)", "amplitude": "Amplitudo musiman (A)",
                 "noise_sd": "Simpangan baku noise (σ)", "weekend_pct": "Efek weekend (%)",
                 "viral_pct": "Lonjakan viral event (%)"}
        ss_default("p_sweep_param", "amplitude")
        ss_default("p_sweep_mult", [0.0, 0.5, 1.0, 2.0])
        c1, c2 = st.columns(2)
        with c1:
            param = st.selectbox("Parameter yang diubah", list(names), key="p_sweep_param",
                                 format_func=lambda k: names[k])
        with c2:
            mult = st.multiselect("Pengali terhadap nilai saat ini", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
                                  key="p_sweep_mult")
        c = res.config
        base_val = {"slope": c.slope if c.slope else cfg.SIM_DEFAULTS["slope"],
                    "amplitude": c.amplitude if c.amplitude else cfg.SIM_DEFAULTS["amplitude"],
                    "noise_sd": c.noise_sd,
                    "weekend_pct": c.weekend_pct if c.weekend_pct else cfg.SIM_DEFAULTS["weekend_pct"],
                    "viral_pct": (c.viral_events[0]["pct"] if c.viral_events
                                  else cfg.SIM_DEFAULTS["viral_pct"])}[param]
        if not mult:
            st.info("Pilih sedikitnya satu pengali.")
            return
        values = [round(base_val * m, 4) for m in sorted(mult)]
        try:
            sw = cp.parameter_sweep(c, param, values)
        except sim.SimulationConfigError as exc:
            st.warning("Eksperimen tidak dapat dijalankan: " + "; ".join(exc.errors))
            return
        st.caption(f"Nilai dasar {names[param]} = {fmt_num(base_val, 2)}. Seluruh deret memakai seed yang sama "
                   "sehingga perbedaan murni berasal dari parameter.")
        if param == "amplitude" and c.weekend and c.seasonal and c.period == 7:
            st.info("Efek weekend dan musiman s = 7 aktif bersamaan. Menurut fasenya terhadap kalender, komponen musiman "
                    "dapat memperkuat atau melemahkan efek weekend, sehingga simpangan baku tidak selalu naik "
                    "monoton saat amplitudo membesar. Atur pergeseran fase di menu Simulator untuk melihat kedua kasus.")
        show_table(sw, decimals={sw.columns[0]: 2, "Rata-rata": 1, "Simpangan baku": 1, "Maksimum": 1,
                                 "Slope regresi": 2, "Weekend vs weekday (%)": 1, "SD setelah tren": 1})
        show_fig(pl.fig_sweep(sw))


# --------------------------------------------------------------------------- #
# 2. Antarskenario
# --------------------------------------------------------------------------- #
def _tab_scenarios() -> None:
    st.markdown("Skenario 1-8 dijalankan dengan **parameter dasar dan seed yang sama** dari menu Simulator "
                "(hanya komponen yang aktif pada tiap skenario yang berbeda), sehingga perbedaan hasil berasal "
                "dari komponen, bukan keberuntungan acak.")
    base, errs = _base_config()
    if errs:
        st.error("Parameter dasar di menu Simulator belum valid, sehingga perbandingan belum dapat dijalankan: "
                 + " ".join(errs))
        return
    ss_default("p_cmp_scen", list(sim.SCENARIOS))
    ss_default("p_cmp_view", "Panel per skenario")
    chosen = st.multiselect("Skenario yang dibandingkan", list(sim.SCENARIOS), key="p_cmp_scen",
                            format_func=lambda i: sim.scenario_label(i))
    if len(chosen) < 2:
        st.info("Pilih sedikitnya dua skenario.")
        return
    results, failed = {}, {}
    for sid in sorted(chosen):
        try:
            results[sid] = sim.generate(sim.apply_scenario(base, sid))
        except sim.SimulationConfigError as exc:
            failed[sid] = "; ".join(exc.errors)
    for sid, msg in failed.items():
        st.warning(f"{sim.scenario_label(sid)} tidak dijalankan: {msg}")
    if len(results) < 2:
        return
    slope_show = base.slope if base.slope else cfg.SIM_DEFAULTS["slope"]
    amp_show = base.amplitude if base.amplitude else cfg.SIM_DEFAULTS["amplitude"]
    wk_show = base.weekend_pct if base.weekend_pct else cfg.SIM_DEFAULTS["weekend_pct"]
    st.caption(f"Parameter dasar: n = {base.n_obs}, μ = {fmt_num(base.mu)}, β1 = {fmt_num(slope_show, 2)}, "
               f"A = {fmt_num(amp_show)}, σ = {fmt_num(base.noise_sd)}, weekend {fmt_num(wk_show, 1)}%, "
               f"seed {base.seed}.")
    view = st.radio("Tampilan grafik", ["Panel per skenario", "Satu grafik (tumpang tindih)"], key="p_cmp_view",
                    horizontal=True)
    if view.startswith("Panel"):
        show_fig(pl.fig_scenarios(results, list(results)), "antarskenario_panel")
    else:
        show_fig(pl.fig_scenario_overlay(results, list(results)), "antarskenario_overlay")
    table = cp.scenario_table(results)
    st.markdown("### Tabel perbandingan skenario")
    flat = table.reset_index()
    st.markdown("**Distribusi nilai dan tren**")
    show_table(flat[["Skenario", "Nama", "Rata-rata", "Simpangan baku", "Minimum", "Maksimum", "Rentang",
                     "Slope tren (per hari)"]],
               decimals={"Rata-rata": 0, "Simpangan baku": 0, "Minimum": 0, "Maksimum": 0, "Rentang": 0,
                         "Slope tren (per hari)": 2}, int_cols=("Skenario",))
    st.markdown("**Fluktuasi, weekend, viral event, dan volatilitas**")
    show_table(flat[["Skenario", "Fluktuasi (SD setelah tren)", "SD bergulir 30 hari", "Weekend nominal (%)",
                     "Weekend vs weekday (%)", "Dampak viral (total streaming)", "Dampak viral (% dari total)",
                     "σ_t maks / min", "Klaster volatilitas (ACF ε²)"]],
               decimals={"Fluktuasi (SD setelah tren)": 0, "SD bergulir 30 hari": 0, "Weekend nominal (%)": 1,
                         "Weekend vs weekday (%)": 1, "Dampak viral (total streaming)": 0,
                         "Dampak viral (% dari total)": 2, "σ_t maks / min": 2,
                         "Klaster volatilitas (ACF ε²)": 3}, int_cols=("Skenario",))
    common.csv_button("Unduh tabel skenario (CSV)", table, "streamcast_perbandingan_skenario.csv", "dl_scen_csv")
    show_fig(pl.fig_scenario_metrics(table))
    st.markdown("### Interpretasi")
    for line in cp.scenario_interpretation(table):
        st.markdown(f"- {line}")
    st.caption("Seluruh interpretasi dihitung dari deret yang baru saja dibangkitkan; mengubah parameter dasar atau "
               "seed di menu Simulator akan mengubah angka di atas.")


# --------------------------------------------------------------------------- #
# 3. Model pada data simulasi
# --------------------------------------------------------------------------- #
def _family_rank(outcomes: list) -> dict:
    """Peringkat keluarga model berdasarkan RMSE terbaik di tiap keluarga (1 = terbaik)."""
    best = {}
    for o in outcomes:
        if o.ok and o.metrics:
            best[o.family] = min(best.get(o.family, np.inf), o.metrics["rmse"])
    order = sorted(best, key=best.get)
    return {f: i + 1 for i, f in enumerate(order)}


def _tab_models(ctx: AppContext) -> None:
    st.markdown("Terapkan Holt, Holt-Winters, ETS, ARIMA, dan SARIMA pada deret simulasi dengan prosedur yang sama "
                "seperti pada data aktual (pembagian berurutan, estimasi hanya pada training). Karena komponen "
                "sebenarnya diketahui, kualitas model juga dapat diukur terhadap **sinyal sebenarnya** tanpa noise.")
    ss_default("p_cmp_msrc", SRC_LAST)
    ss_default("p_cmp_mscen", 5)
    ss_default("p_cmp_mpct", int(cfg.TRAIN_FRACTION * 100))
    ss_default("p_cmp_mets", False)
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        src = st.radio("Deret simulasi", [SRC_LAST, SRC_SCEN], key="p_cmp_msrc")
    with c2:
        if src == SRC_SCEN:
            sid = st.selectbox("Skenario", list(sim.SCENARIOS), key="p_cmp_mscen",
                               format_func=lambda i: sim.scenario_label(i))
        else:
            sid = None
            st.caption("Memakai deret dari menu Simulator.")
    with c3:
        pct = st.slider("Training (%)", 50, 95, key="p_cmp_mpct")
    st.checkbox("Sertakan pencarian ETS otomatis (lebih lama)", key="p_cmp_mets")

    if src == SRC_LAST:
        res = st.session_state.get("sim_result")
        if res is None:
            st.info("Belum ada hasil Generate di menu Simulator. Generate data atau pilih skenario baku.")
            return
        cfg_run, label = res.config, f"Hasil Generate terakhir ({st.session_state.get('sim_result_label', 'Kustom')})"
    else:
        base, errs = _base_config()
        if errs:
            st.error("Parameter dasar di menu Simulator belum valid: " + " ".join(errs))
            return
        cfg_run = sim.apply_scenario(base, int(sid))
        errs2, _ = sim.validate_config(cfg_run)
        if errs2:
            st.error(f"{sim.scenario_label(int(sid))} tidak dapat dijalankan: {'; '.join(errs2)}")
            return
        label = sim.scenario_label(int(sid))
    if cfg_run.n_obs < 80:
        st.warning("Deret simulasi terlalu pendek untuk membagi training/testing dan mengestimasi model musiman; "
                   "gunakan n ≥ 100.")
        return

    key = cfg_run.key() + f"|{pct}|{int(st.session_state['p_cmp_mets'])}"
    run = st.button("Jalankan model pada data simulasi", type="primary", key="btn_run_sim_models")
    if run:
        with st.spinner("Mengestimasi model pada data simulasi..."):
            suite = common.cached_sim_suite(cfg_run.key(), None, pct / 100, int(cfg.LJUNG_BOX_LAG),
                                            bool(st.session_state["p_cmp_mets"]))
        st.session_state["sim_suite"] = {"suite": suite, "key": key, "label": label, "config": cfg_run}
    stash = st.session_state.get("sim_suite")
    if not stash:
        st.info("Klik tombol untuk menjalankan model.")
        return
    if stash["key"] != key:
        st.warning("Pengaturan berubah sejak estimasi terakhir; klik tombol untuk memperbarui hasil.")
    _show_sim_models(stash)


def _show_sim_models(stash: dict) -> None:
    suite, label, rc = stash["suite"], stash["label"], stash["config"]
    split, table = suite["split"], suite["table"]
    st.markdown(f"### Hasil pada {label}")
    st.caption(f"Training {fmt_date(split.train_range[0])} s.d. {fmt_date(split.train_range[1])} "
               f"({split.n_train} hari); testing {fmt_date(split.test_range[0])} s.d. {fmt_date(split.test_range[1])} "
               f"({split.n_test} hari). Ciri data training: tren "
               f"{'ada' if suite['traits']['has_trend'] else 'tidak ada'}, pola mingguan "
               f"{'ada' if suite['traits']['has_weekly_seasonality'] else 'tidak ada'}.")
    show_table(table.drop(columns=["Keterangan"]), decimals={"AIC": 1, "BIC": 1, "MAE": 1, "RMSE": 1,
                                                              "RMSE vs sinyal sebenarnya": 1})
    common.note("<i>RMSE vs sinyal sebenarnya</i> membandingkan peramalan dengan komponen deterministik tanpa noise "
                "(hanya mungkin pada simulasi). Nilai ini tidak dapat dihitung pada data aktual.")
    failed = me.failed_models_table(suite["outcomes"])
    if len(failed):
        st.markdown("**Model yang gagal atau tidak valid**")
        show_table(failed)
    rec = suite["recommendation"]
    if rec["best"] is not None:
        (st.success if rec["all_criteria_met"] else st.warning)(rec["headline"])
        with st.expander("Alasan dan keterbatasan"):
            for r in rec["reasons"]:
                st.markdown(f"- {r}")
            for r in rec["limitations"]:
                st.markdown(f"- *Keterbatasan:* {r}")
            for r in rec["notes"]:
                st.markdown(f"- *Catatan:* {r}")
        ok = [o for o in suite["outcomes"] if o.ok]
        labels = [o.label for o in ok]
        ss_default("p_cmp_mdetail", rec["best"].label)
        if st.session_state["p_cmp_mdetail"] not in labels:
            st.session_state["p_cmp_mdetail"] = rec["best"].label
        choice = st.selectbox("Lihat peramalan dan residual model", labels, key="p_cmp_mdetail")
        o = next(x for x in ok if x.label == choice)
        try:   # sinyal sebenarnya: komponen deterministik dari konfigurasi (seed sama -> identik)
            signal = sim.generate(rc).data["Sinyal"]
        except Exception:
            signal = None
        show_fig(pl.fig_test_forecast(split.train, split.test, o.forecast, o.label, signal=signal))
        dg = o.diagnostics
        st.markdown(f"Ljung-Box (lag {dg['lb_lag']}): p-value {fmt_p(dg['lb_p'])}, sehingga "
                    + ("residual masih berautokorelasi." if dg["autocorrelated"]
                       else "belum ada bukti autokorelasi residual."))
        c1, c2 = st.columns(2)
        with c1:
            show_fig(pl.fig_residuals(o.resid, o.label))
        with c2:
            show_fig(pl.fig_acf_resid(dg, o.label))
    st.markdown("### Apakah model terbaik pada data aktual juga terbaik di sini?")
    actual_stash = st.session_state.get("suite")
    rank_sim = _family_rank(suite["outcomes"])
    if actual_stash:
        rank_act = _family_rank(actual_stash["suite"]["outcomes"])
        rows = [{"Keluarga model": name, "Peringkat RMSE: data aktual": rank_act.get(fam, np.nan),
                 "Peringkat RMSE: data simulasi": rank_sim.get(fam, np.nan)}
                for fam, name in fm.FAMILIES.items()]
        show_table(pd.DataFrame(rows), decimals=0)
        ra, rs = actual_stash["suite"]["recommendation"].get("best"), rec.get("best")
        if ra is not None and rs is not None:
            if ra.label != rs.label:
                st.markdown(f"Model yang direkomendasikan pada data aktual (**{ra.label}**) berbeda dari yang "
                            f"direkomendasikan pada deret simulasi ini (**{rs.label}**). Model terbaik pada data aktual "
                            "tidak otomatis menjadi model terbaik pada setiap skenario.")
            else:
                st.markdown(f"Pada kasus ini model yang sama (**{ra.label}**) direkomendasikan pada data aktual dan "
                            "simulasi, tetapi kesamaan ini tidak dijamin untuk skenario lain; coba skenario berbeda.")
    else:
        st.info("Jalankan estimasi pada menu *Pemodelan dan Peramalan* untuk membandingkan peringkat model pada data "
                "aktual dengan hasil di sini.")
        show_table(pd.DataFrame({"Keluarga model": [fm.FAMILIES[f] for f in rank_sim],
                                 "Peringkat RMSE: data simulasi": list(rank_sim.values())}), decimals=0)
    st.caption("Peringkat memakai RMSE terbaik dari konfigurasi wakil tiap keluarga. Perbedaan jenis data (tren, "
               "musiman, volatilitas, viral event) menyebabkan model yang unggul dapat berubah.")
