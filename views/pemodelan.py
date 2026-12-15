"""Halaman Pemodelan dan Peramalan (Bagian A, Bab 6-10)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from modules import config as cfg
from modules import data_processing as dp
from modules import forecasting_models as fm
from modules import model_evaluation as me
from modules import plotting as pl
from modules.utils import fmt_date, fmt_date_range, fmt_num, fmt_p

from . import common
from .common import AppContext, page_header, show_fig, show_table, ss_default

TREND_LABEL = {"n": "Tanpa konstanta/drift", "c": "Konstanta", "t": "Drift (tren linear)",
               "ct": "Konstanta dan drift"}
AUTO = "Otomatis (bawaan statsmodels)"
ZOOM = {"12 bulan terakhir": 365, "6 bulan terakhir": 183, "3 bulan terakhir": 92, "Seluruh data": None}
LB_LAGS = [7, 10, 14, 21, 28]


# --------------------------------------------------------------------------- #
def render(ctx: AppContext) -> None:
    page_header("Pemodelan dan peramalan",
                "Bangun model Exponential Smoothing, ARIMA, dan SARIMA pada data training, bandingkan kinerjanya "
                "pada data testing, lihat diagnostik residual, lalu ramalkan 7, 14, atau 30 hari ke depan.")
    if not common.require_data(ctx):
        return
    series = ctx.series
    if not fm.HAS_STATSMODELS:
        st.error(f"Library statsmodels tidak tersedia ({fm.STATSMODELS_ERROR}). "
                 "Pasang dengan `pip install statsmodels` lalu jalankan ulang aplikasi.")
        return

    split = _section_split(series)
    specs, ets_auto, ets_s = _section_config(series, split)
    suite = _section_run(series, specs, ets_auto, ets_s)
    if suite is None:
        return
    rec = _section_compare_and_recommend(suite)
    _section_detail(suite, rec)
    _section_forecast(series, suite, rec)


# --------------------------------------------------------------------------- #
# 1. Pembagian data
# --------------------------------------------------------------------------- #
def _section_split(series: pd.Series) -> dp.SplitInfo:
    st.markdown("## 1. Pembagian data training dan testing")
    ss_default("p_train_pct", int(cfg.TRAIN_FRACTION * 100))
    c1, c2 = st.columns([1, 2])
    with c1:
        pct = st.slider("Proporsi data training (%)", 50, 95, key="p_train_pct",
                        help="Data dibagi menurut urutan waktu (tidak diacak). Sisanya menjadi data testing.")
    split = dp.time_series_split(series, pct / 100)
    with c2:
        m1, m2 = st.columns(2)
        m1.metric(f"Training ({fmt_num(split.n_train)} hari, {fmt_num(split.train_frac_effective * 100, 1)}%)",
                  fmt_date_range(*split.train_range))
        m2.metric(f"Testing ({fmt_num(split.n_test)} hari)", fmt_date_range(*split.test_range))
    for n in split.notes:
        st.warning(n)
    show_fig(pl.fig_split(split.train, split.test))
    common.note("Model diestimasi hanya pada data training; data testing dipakai khusus untuk menguji kemampuan "
                "peramalan. Seluruh tanggal testing berada setelah tanggal training terakhir, dan semua model "
                "dibandingkan pada periode testing yang sama. Mengubah proporsi di atas otomatis mengubah pembagian.")
    return split


# --------------------------------------------------------------------------- #
# 2. Konfigurasi model
# --------------------------------------------------------------------------- #
def _trend_select(key: str, d: int, D: int) -> str | None:
    """Pilihan komponen deterministik yang sah untuk orde diferensiasi saat ini."""
    allowed = fm.allowed_arima_trends(d, D)
    labels = [AUTO] + [TREND_LABEL[t] for t in allowed]
    ss_default(key, labels[0])
    if st.session_state[key] not in labels:
        st.session_state[key] = labels[0]
    choice = st.selectbox("Komponen deterministik", labels, key=key,
                          help="Pada model terdiferensiasi, konstanta hilang akibat diferensiasi; hanya drift "
                               "(tren linear) yang sah bila d + D = 1.")
    inv = {v: k for k, v in TREND_LABEL.items()}
    return None if choice == AUTO else inv[choice]


def _validation(spec: dict, train: pd.Series) -> None:
    for e in fm.validate_spec(spec, train):
        st.warning(e)


def _manual_smoothing(prefix: str, names: list) -> dict:
    """Parameter pemulusan manual (opsional); None = dioptimalkan otomatis."""
    out = {n: None for n in names}
    ss_default(f"p_{prefix}_manual", False)
    st.checkbox("Tentukan parameter pemulusan secara manual (bawaan: dioptimalkan otomatis)",
                key=f"p_{prefix}_manual")
    if st.session_state[f"p_{prefix}_manual"]:
        cols = st.columns(len(names))
        defaults = {"alpha": 0.3, "beta": 0.1, "gamma": 0.2, "phi": 0.95}
        symbols = {"alpha": "α (level)", "beta": "β (tren)", "gamma": "γ (musiman)", "phi": "φ (redaman)"}
        for col, n in zip(cols, names):
            ss_default(f"p_{prefix}_{n}", defaults[n])
            with col:
                out[n] = float(st.slider(symbols[n], 0.01, 0.99, step=0.01, key=f"p_{prefix}_{n}"))
    return out


def _section_config(series: pd.Series, split: dp.SplitInfo):
    st.markdown("## 2. Pilih model dan atur parameter")
    st.markdown("Centang model yang ingin dibandingkan dan atur parameternya. Setiap model diestimasi terpisah, "
                "sehingga kegagalan satu model tidak menghentikan yang lain.")
    train = split.train
    positive = bool((train > 0).all())
    if not positive:
        st.warning("Data training memuat nilai ≤ 0, sehingga komponen multiplikatif tidak dapat dipakai.")
    for k in ("p_holt_on", "p_hw_on", "p_ets_on", "p_ar_on", "p_sar_on"):
        ss_default(k, True)
    tabs = st.tabs(["Holt", "Holt-Winters", "ETS", "ARIMA", "SARIMA"])
    specs: list = []
    ets_auto, ets_s = False, cfg.SEASONAL_PERIOD

    # --- Holt ---
    with tabs[0]:
        st.checkbox("Sertakan model Holt", key="p_holt_on")
        st.caption("Pemulusan eksponensial ganda: level dan tren, tanpa komponen musiman.")
        c1, c2 = st.columns(2)
        ss_default("p_holt_trend", "Aditif")
        ss_default("p_holt_damped", False)
        with c1:
            trend = st.selectbox("Jenis tren", ["Aditif", "Multiplikatif"] if positive else ["Aditif"],
                                 key="p_holt_trend")
        with c2:
            damped = st.checkbox("Tren teredam (damped)", key="p_holt_damped")
        man = _manual_smoothing("holt", ["alpha", "beta"] + (["phi"] if damped else []))
        spec = fm.make_spec("holt", trend="mul" if trend == "Multiplikatif" else "add", damped=damped,
                            alpha=man.get("alpha"), beta=man.get("beta"), phi=man.get("phi"))
        _validation(spec, train)
        if st.session_state["p_holt_on"]:
            specs.append(spec)

    # --- Holt-Winters ---
    with tabs[1]:
        st.checkbox("Sertakan model Holt-Winters", key="p_hw_on")
        st.caption("Pemulusan eksponensial tiga komponen: level, tren, dan musiman (data harian: s = 7).")
        ss_default("p_hw_season", "Aditif")
        ss_default("p_hw_both", True)
        ss_default("p_hw_trend", "Aditif")
        ss_default("p_hw_damped", False)
        ss_default("p_hw_s", cfg.SEASONAL_PERIOD)
        c1, c2, c3 = st.columns(3)
        with c1:
            season = st.radio("Musiman", ["Aditif", "Multiplikatif"] if positive else ["Aditif"],
                              key="p_hw_season", horizontal=True)
            both = st.checkbox("Bandingkan juga jenis musiman lainnya", key="p_hw_both", disabled=not positive)
        with c2:
            hw_trend = st.selectbox("Jenis tren", ["Aditif", "Multiplikatif", "Tanpa tren"] if positive else
                                    ["Aditif", "Tanpa tren"], key="p_hw_trend")
            hw_damped = st.checkbox("Tren teredam (damped)", key="p_hw_damped", disabled=hw_trend == "Tanpa tren")
        with c3:
            hw_s = int(st.number_input("Periode musiman s (hari)", 2, fm.LIMITS["s"], step=1, key="p_hw_s"))
        names = ["alpha", "beta", "gamma"] + (["phi"] if hw_damped and hw_trend != "Tanpa tren" else [])
        man = _manual_smoothing("hw", names)
        tr = {"Aditif": "add", "Multiplikatif": "mul", "Tanpa tren": None}[hw_trend]
        seasons = [{"Aditif": "add", "Multiplikatif": "mul"}[season]]
        if both and positive:
            seasons.append("mul" if seasons[0] == "add" else "add")
        for se in seasons:
            spec = fm.make_spec("holt_winters", trend=tr, damped=bool(hw_damped and tr), seasonal=se, s=hw_s,
                                alpha=man.get("alpha"), beta=man.get("beta") if tr else None,
                                gamma=man.get("gamma"), phi=man.get("phi") if tr else None)
            _validation(spec, train)
            if st.session_state["p_hw_on"]:
                specs.append(spec)

    # --- ETS ---
    with tabs[2]:
        st.checkbox("Sertakan model ETS", key="p_ets_on")
        st.caption("Model ruang keadaan ETS(Error, Trend, Seasonal). Mode otomatis membandingkan seluruh kombinasi "
                   "komponen aditif dan multiplikatif dengan AICc pada data training.")
        ss_default("p_ets_mode", "Otomatis")
        ss_default("p_ets_s", cfg.SEASONAL_PERIOD)
        c1, c2 = st.columns(2)
        with c1:
            mode = st.radio("Mode pemilihan", ["Otomatis", "Manual"], key="p_ets_mode", horizontal=True,
                            help="Otomatis: 18 kombinasi (error A/M × tren N/A/Ad × musiman N/A/M); "
                                 "dipilih yang ber-AICc terkecil, lalu seluruh kombinasi ditampilkan.")
        with c2:
            ets_s = int(st.number_input("Periode musiman s (hari)", 2, fm.LIMITS["s"], step=1, key="p_ets_s"))
        if mode == "Manual":
            ss_default("p_ets_err", "Aditif")
            ss_default("p_ets_trend", "Aditif")
            ss_default("p_ets_seas", "Aditif")
            c1, c2, c3 = st.columns(3)
            mul_ok = ["Aditif", "Multiplikatif"] if positive else ["Aditif"]
            with c1:
                e = st.selectbox("Error", mul_ok, key="p_ets_err")
            with c2:
                t = st.selectbox("Tren", ["Tanpa tren", "Aditif", "Aditif teredam"] +
                                 (["Multiplikatif", "Multiplikatif teredam"] if positive else []), key="p_ets_trend")
            with c3:
                se = st.selectbox("Musiman", ["Tanpa musiman"] + mul_ok, key="p_ets_seas")
            tr = {"Tanpa tren": None, "Aditif": "add", "Aditif teredam": "add", "Multiplikatif": "mul",
                  "Multiplikatif teredam": "mul"}[t]
            spec = fm.make_spec("ets", error="add" if e == "Aditif" else "mul", trend=tr, damped="teredam" in t,
                                seasonal={"Tanpa musiman": None, "Aditif": "add", "Multiplikatif": "mul"}[se],
                                s=ets_s)
            _validation(spec, train)
            st.markdown(f"**Konfigurasi:** {fm.spec_label(spec)}. {fm.spec_description(spec)}")
            if st.session_state["p_ets_on"]:
                specs.append(spec)
        else:
            st.markdown("Komponen yang dibandingkan: error ∈ {Aditif, Multiplikatif}, tren ∈ {Tanpa, Aditif, Aditif "
                        "teredam}, musiman ∈ {Tanpa, Aditif, Multiplikatif}. Kombinasi dengan AICc terkecil masuk "
                        "ke tabel perbandingan utama.")
            ets_auto = bool(st.session_state["p_ets_on"])

    # --- ARIMA ---
    with tabs[3]:
        st.checkbox("Sertakan model ARIMA", key="p_ar_on")
        st.caption("ARIMA(p, d, q) tanpa komponen musiman. Orde berupa bilangan bulat nonnegatif.")
        for k in ("p_ar_p", "p_ar_d", "p_ar_q"):
            ss_default(k, 1)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            p = int(st.number_input("p (orde AR)", 0, fm.LIMITS["p"], step=1, key="p_ar_p"))
        with c2:
            d = int(st.number_input("d (diferensiasi)", 0, fm.LIMITS["d"], step=1, key="p_ar_d"))
        with c3:
            q = int(st.number_input("q (orde MA)", 0, fm.LIMITS["q"], step=1, key="p_ar_q"))
        with c4:
            tr = _trend_select("p_ar_trend", d, 0)
        spec = fm.make_spec("arima", p=p, d=d, q=q, trend=tr)
        _validation(spec, train)
        st.markdown(f"**Konfigurasi:** {fm.spec_label(spec)}. {fm.spec_description(spec)}")
        if st.session_state["p_ar_on"]:
            specs.append(spec)

    # --- SARIMA ---
    with tabs[4]:
        st.checkbox("Sertakan model SARIMA", key="p_sar_on")
        st.caption("SARIMA(p, d, q)(P, D, Q)s. Konfigurasi awal memakai s = 7 (pola mingguan) dan dapat diubah.")
        for k, v in {"p_sar_p": 1, "p_sar_d": 1, "p_sar_q": 1, "p_sar_P": 1, "p_sar_D": 1, "p_sar_Q": 1,
                     "p_sar_s": cfg.SEASONAL_PERIOD}.items():
            ss_default(k, v)
        cols = st.columns(7)
        vals = {}
        for col, name in zip(cols, ["p", "d", "q", "P", "D", "Q", "s"]):
            with col:
                vals[name] = int(st.number_input(name, 2 if name == "s" else 0, fm.LIMITS[name], step=1,
                                                 key=f"p_sar_{name}"))
        tr = _trend_select("p_sar_trend", vals["d"], vals["D"])
        spec = fm.make_spec("sarima", p=vals["p"], d=vals["d"], q=vals["q"], P=vals["P"], D=vals["D"],
                            Q=vals["Q"], s=vals["s"], trend=tr)
        _validation(spec, train)
        st.markdown(f"**Konfigurasi:** {fm.spec_label(spec)}. {fm.spec_description(spec)}")
        if st.session_state["p_sar_on"]:
            specs.append(spec)

    with st.expander("Pengaturan evaluasi lanjutan"):
        ss_default("p_lb_lag", cfg.LJUNG_BOX_LAG)
        ss_default("p_seed_fc", cfg.RANDOM_SEED)
        c1, c2 = st.columns(2)
        with c1:
            st.selectbox("Lag uji Ljung-Box", LB_LAGS, key="p_lb_lag",
                         help="Bawaan 14 = 2 × periode musiman. Lag otomatis dinaikkan bila ≤ jumlah parameter ARMA.")
        with c2:
            st.number_input("Random seed (interval prediksi berbasis simulasi)", 0, 10 ** 6, step=1, key="p_seed_fc")
    return specs, ets_auto, ets_s


# --------------------------------------------------------------------------- #
# 3. Tombol estimasi
# --------------------------------------------------------------------------- #
def _signature(series, specs, ets_auto, ets_s) -> str:
    s_ = st.session_state
    return json.dumps({"specs": [fm.spec_key(x) for x in specs], "pct": s_["p_train_pct"], "ets_auto": ets_auto,
                       "ets_s": ets_s, "lb": s_["p_lb_lag"], "seed": s_["p_seed_fc"],
                       "data": int(pd.util.hash_pandas_object(series).sum()) % (10 ** 12)}, sort_keys=True)


def _section_run(series, specs, ets_auto, ets_s):
    st.markdown("## 3. Estimasi dan perbandingan")
    n_models = len(specs) + (1 if ets_auto else 0)
    if n_models == 0:
        st.info("Pilih sedikitnya satu model pada bagian 2.")
        return None
    sig = _signature(series, specs, ets_auto, ets_s)
    run = st.button(f"Estimasi dan bandingkan {n_models} model", type="primary", key="btn_run_models")
    if run:
        with st.spinner("Mengestimasi model pada data training dan mengevaluasi pada data testing..."):
            suite = common.cached_suite(series, tuple(fm.spec_key(x) for x in specs),
                                        st.session_state["p_train_pct"] / 100, ets_auto, ets_s,
                                        int(st.session_state["p_lb_lag"]), int(st.session_state["p_seed_fc"]))
        st.session_state["suite"] = {"suite": suite, "sig": sig}
    stash = st.session_state.get("suite")
    if not stash:
        st.info("Atur model di atas, lalu klik tombol untuk memulai estimasi.")
        return None
    if stash["sig"] != sig:
        st.warning("Pengaturan model atau pembagian data berubah sejak estimasi terakhir. "
                   "Tabel di bawah masih menampilkan hasil sebelumnya; klik tombol untuk memperbarui.")
    return stash["suite"]


# --------------------------------------------------------------------------- #
# 3b/4. Tabel perbandingan dan rekomendasi
# --------------------------------------------------------------------------- #
def _weights_ui() -> dict:
    with st.expander("Atur bobot kriteria rekomendasi"):
        st.caption("Bobot dinormalkan otomatis sehingga jumlahnya 1. Mengubah bobot tidak memerlukan estimasi ulang.")
        w = {}
        cols = st.columns(3)
        for i, (k, label) in enumerate(me.WEIGHT_LABELS.items()):
            ss_default(f"p_w_{k}", float(me.WEIGHTS_DEFAULT[k]))
            with cols[i % 3]:
                w[k] = float(st.slider(label, 0.0, 1.0, step=0.05, key=f"p_w_{k}"))
        if sum(w.values()) <= 0:
            st.warning("Seluruh bobot nol; bobot bawaan dipakai.")
            return dict(me.WEIGHTS_DEFAULT)
    return w


def _section_compare_and_recommend(suite: dict) -> dict:
    outcomes = suite["outcomes"]
    st.markdown("### Tabel perbandingan model")
    tab = me.comparison_table(outcomes)
    show_table(tab.drop(columns=["Keterangan"]), decimals={"AIC": 1, "BIC": 1, "MAE": 1, "RMSE": 1})
    common.csv_button("Unduh tabel perbandingan (CSV)", me.comparison_table(outcomes, extended=True),
                      "streamcast_perbandingan_model.csv", "dl_cmp_csv", index=False)
    common.note("AIC dan BIC berasal dari model yang diestimasi pada <b>data training</b> dan menilai kecocokan "
                "(likelihood) dengan hukuman kompleksitas. MAE dan RMSE dihitung pada <b>data testing</b> dan "
                "menilai kesalahan peramalan. Keduanya menjawab pertanyaan yang berbeda: model ber-AIC terkecil "
                "tidak otomatis meramal terbaik.")
    if len({o.ic_group for o in outcomes if o.ok}) > 1:
        st.info("**AIC/BIC antar-keluarga tidak sebanding secara langsung.** Pemulusan eksponensial (Holt, "
                "Holt-Winters) menghitung AIC dari jumlah kuadrat galat, ETS dari likelihood ruang keadaan, dan "
                "ARIMA/SARIMA dari likelihood deret terdiferensiasi. Karena itu AIC/BIC hanya dibandingkan di dalam "
                "kelompok yang sama pada skor rekomendasi (lihat kolom *Kelompok AIC/BIC* di tabel lengkap).")
    failed = me.failed_models_table(outcomes)
    if len(failed):
        st.markdown("**Model yang gagal atau tidak valid**")
        show_table(failed)
    with st.expander("Tabel lengkap (kelompok AIC/BIC, Ljung-Box, MAE per horizon, MAPE)"):
        ext = me.comparison_table(outcomes, extended=True).drop(columns=["Keterangan"])
        show_table(ext, decimals={"AIC": 1, "BIC": 1, "MAE": 1, "RMSE": 1, "ACF residual lag 7": 3,
                                  "MAE 7 hari": 1, "MAE 30 hari": 1, "MAPE (%)": 2})
    ok_tab = tab[tab["Status"].isin(["Sukses", "Peringatan"])]
    if len(ok_tab):
        show_fig(pl.fig_metric_bars(ok_tab), "perbandingan_mae_rmse")

    st.markdown("## 4. Rekomendasi model terbaik")
    weights = _weights_ui()
    rec = me.recommend(outcomes, suite["traits"], weights, int(st.session_state["p_lb_lag"]))
    if rec["best"] is None:
        st.error(rec["headline"])
        return rec
    (st.success if rec["all_criteria_met"] else st.warning)(rec["headline"])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Alasan**")
        for r in rec["reasons"]:
            st.markdown(f"- {r}")
    with c2:
        if rec["limitations"]:
            st.markdown("**Keterbatasan**")
            for r in rec["limitations"]:
                st.markdown(f"- {r}")
        for r in rec["notes"]:
            st.markdown(f"- *Catatan:* {r}")
    tr = suite["traits"]
    with st.expander("Rincian skor tiap kriteria"):
        show_table(rec["scores"], decimals=2)
        st.markdown(
            "Skor 0-1 per kriteria: akurasi = rata-rata (MAE terbaik / MAE) dan (RMSE terbaik / RMSE); AIC/BIC = "
            "peringkat dalam kelompok sebanding (0,5 bila model sendirian); Ljung-Box = 1 bila p ≥ 0,05, 0,5 bila "
            "0,01 ≤ p < 0,05, 0 bila lebih kecil; tren dan musiman dinilai dari residual training (hanya bila data "
            "training memang bertren/berpola mingguan); kestabilan = konvergensi, akar polinomial, dan kewajaran hasil.")
        st.markdown(f"Ciri data training: tren {'ada' if tr['has_trend'] else 'tidak ada'} "
                    f"(p = {fmt_p(tr['trend_p'])}), pola mingguan "
                    f"{'ada' if tr['has_weekly_seasonality'] else 'tidak ada'} "
                    f"(η² = {fmt_num(tr['weekly_eta2'], 3)}). Ciri ini dihitung dari data training saja.")
    return rec


# --------------------------------------------------------------------------- #
# 5. Diagnostik dan detail model
# --------------------------------------------------------------------------- #
def _section_detail(suite: dict, rec: dict) -> None:
    ok = [o for o in suite["outcomes"] if o.ok]
    st.markdown("## 5. Diagnostik residual dan detail model")
    if not ok:
        st.info("Belum ada model yang berhasil diestimasi.")
        return
    labels = [o.label for o in ok]
    default = rec["best"].label if rec.get("best") is not None else labels[0]
    ss_default("p_diag_model", default)
    if st.session_state["p_diag_model"] not in labels:
        st.session_state["p_diag_model"] = default
    choice = st.selectbox("Pilih model", labels, key="p_diag_model")
    o = next(x for x in ok if x.label == choice)
    split = suite["split"]
    st.markdown(f"**{o.label}**: {fm.spec_description(o.spec)}")
    if o.status == "peringatan":
        st.warning(o.message)
    m = st.columns(4)
    m[0].metric("AIC (training)", fmt_num(o.aic, 1))
    m[1].metric("BIC (training)", fmt_num(o.bic, 1))
    m[2].metric("MAE (testing)", fmt_num(o.metrics["mae"], 1))
    m[3].metric("RMSE (testing)", fmt_num(o.metrics["rmse"], 1))
    show_fig(pl.fig_test_forecast(split.train, split.test, o.forecast, o.label), "peramalan_testing")
    common.note("Pita merah muda adalah interval prediksi 95%; pada horizon testing yang panjang pita ini sangat "
                "melebar sehingga sumbu dipotong pada rentang data.")

    req = o.family in ("arima", "sarima")
    st.markdown("### Diagnostik residual" + ("" if req else " (informasi tambahan)"))
    if not req:
        common.note("Diagnostik residual wajib untuk ARIMA dan SARIMA; untuk model pemulusan eksponensial/ETS "
                    "ditampilkan sebagai informasi tambahan dan masuk dalam skor rekomendasi.")
    dg = o.diagnostics
    if o.burn_in:
        common.note(f"{o.burn_in} residual awal dibuang karena belum bermakna akibat diferensiasi "
                    f"(d + D × s = {o.burn_in}).")
    c1, c2 = st.columns(2)
    with c1:
        show_fig(pl.fig_residuals(o.resid, o.label))
    with c2:
        show_fig(pl.fig_acf_resid(dg, o.label))
    st.markdown("**Uji Ljung-Box**")
    st.latex(r"H_0:\ \text{residual tidak memiliki autokorelasi}\qquad H_1:\ \text{residual memiliki autokorelasi}"
             r"\qquad \alpha=0{,}05")
    k = st.columns(4)
    k[0].metric(f"Statistik Q (lag {dg['lb_lag']})", fmt_num(dg["lb_stat"], 3))
    k[1].metric("p-value", fmt_p(dg["lb_p"]))
    k[2].metric("Derajat kebebasan", fmt_num(dg["lb_df"], 0))
    k[3].metric("Keputusan", "Tolak H0" if dg["autocorrelated"] else "Gagal tolak H0")
    (st.warning if dg["autocorrelated"] else st.info)(dg["lb_conclusion"])
    show_table(dg["ljung_table"].reset_index(), decimals={"Statistik Q": 3})
    common.note("Derajat kebebasan = lag - (p + q + P + Q) untuk ARIMA/SARIMA. Satu uji pada satu kelompok lag tidak "
                "cukup untuk menyimpulkan white noise; periksa juga ACF residual di atas.")

    with st.expander("Parameter terestimasi dan catatan estimasi"):
        if o.param_table is not None and len(o.param_table):
            show_table(o.param_table.reset_index(), decimals=4)
        if o.warnings:
            st.markdown("**Peringatan dari proses estimasi:**")
            for w in o.warnings[:6]:
                st.markdown(f"- {w}")
        st.markdown(f"Waktu estimasi: {fmt_num(o.seconds, 2)} detik; jumlah observasi training: {o.n_obs_fit}.")

    grid = suite.get("ets_grid")
    if grid:
        with st.expander("ETS: perbandingan kombinasi Error/Trend/Seasonal"):
            tab = me.comparison_table(grid, extended=True)
            tab["AICc"] = [g.aicc if g.ok else np.nan for g in grid]
            tab = tab.sort_values("AICc")
            show_table(tab[["Model", "Status", "AICc", "AIC", "BIC", "MAE", "RMSE"]],
                       decimals={"AICc": 1, "AIC": 1, "BIC": 1, "MAE": 1, "RMSE": 1})
            best = suite.get("ets_best")
            if best is not None:
                st.markdown(f"Kombinasi terpilih menurut AICc (data training): **{best.label}**. "
                            "Pemilihan memakai data training saja; kolom MAE/RMSE hanya untuk perbandingan.")


# --------------------------------------------------------------------------- #
# 6. Peramalan
# --------------------------------------------------------------------------- #
def _section_forecast(series: pd.Series, suite: dict, rec: dict) -> None:
    st.markdown("## 6. Peramalan ke depan")
    ok = [o for o in suite["outcomes"] if o.ok]
    if not ok:
        return
    split = suite["split"]
    labels = [o.label for o in ok]
    default = rec["best"].label if rec.get("best") is not None else labels[0]
    ss_default("p_fc_model", default)
    ss_default("p_fc_h", 7)
    ss_default("p_fc_hcustom", 21)
    ss_default("p_fc_basis", "Seluruh data (training + testing)")
    ss_default("p_fc_zoom", "12 bulan terakhir")
    if st.session_state["p_fc_model"] not in labels:
        st.session_state["p_fc_model"] = default
    c1, c2 = st.columns(2)
    with c1:
        choice = st.selectbox("Model untuk peramalan (bawaan: model rekomendasi)", labels, key="p_fc_model")
        hsel = st.radio("Horizon peramalan (hari)", [7, 14, 30, "Lainnya"], key="p_fc_h", horizontal=True)
        if hsel == "Lainnya":
            h = int(st.number_input("Jumlah hari", 1, cfg.MAX_CUSTOM_HORIZON, step=1, key="p_fc_hcustom"))
        else:
            h = int(hsel)
    with c2:
        basis = st.radio("Data untuk mengestimasi model peramalan",
                         ["Seluruh data (training + testing)", "Hanya data training"], key="p_fc_basis",
                         help="Setelah model dipilih, praktik umum adalah mengestimasi ulang spesifikasi yang sama "
                              "pada seluruh data agar peramalan benar-benar ke masa depan. Pilihan kedua "
                              "memulai peramalan tepat setelah training, sehingga dapat dibandingkan dengan testing.")
        zoom = st.selectbox("Rentang tampilan grafik", list(ZOOM), key="p_fc_zoom")
    o = next(x for x in ok if x.label == choice)
    full = basis.startswith("Seluruh")
    base = series if full else split.train
    fut_all, err = common.cached_future(fm.spec_key(o.spec), base, cfg.MAX_CUSTOM_HORIZON,
                                        int(st.session_state["p_seed_fc"]))
    if err or fut_all is None:
        st.error(f"Peramalan tidak dapat dihitung: {err}")
        return
    fut = fut_all.iloc[:h].copy()
    st.markdown(f"Peramalan **{h} hari** dengan **{o.label}**, diestimasi pada "
                f"{'seluruh data' if full else 'data training'} (observasi terakhir {fmt_date(base.index[-1])}). "
                f"Tanggal peramalan dimulai {fmt_date(fut.index[0])}, tepat setelah tanggal terakhir data yang "
                f"dipakai untuk membangun model.")
    show_fig(pl.fig_forecast_full(split.train, split.test, o.forecast, fut, o.label, ZOOM[zoom],
                                  "seluruh data" if full else "data training"), f"peramalan_{h}_hari")
    out = pd.DataFrame({
        "Tanggal": fut.index, "Hari": [cfg.DAY_NAMES[i] for i in fut.index.dayofweek],
        "Hasil Peramalan": fut["mean"].to_numpy(),
        "Dibulatkan": np.maximum(np.round(fut["mean"].to_numpy()), 0).astype(int),
        "Batas bawah 95%": fut["lower"].to_numpy(), "Batas atas 95%": fut["upper"].to_numpy()})
    show_table(out, decimals={"Hasil Peramalan": 2, "Batas bawah 95%": 1, "Batas atas 95%": 1},
               int_cols=("Dibulatkan",))
    common.note("Jumlah streaming adalah data hitungan, tetapi model menghasilkan nilai desimal. Kolom <i>Hasil "
                "Peramalan</i> adalah nilai asli model; kolom <i>Dibulatkan</i> hanya untuk tampilan jumlah streaming. "
                "Interval prediksi 95% mengukur ketidakpastian galat model dan tidak memuat ketidakpastian "
                "pemilihan model.")
    if fut["lower"].isna().any():
        st.info("Interval prediksi tidak tersedia untuk konfigurasi ini.")
    csv = out.assign(Tanggal=out["Tanggal"].dt.strftime("%Y-%m-%d"))
    st.download_button("Unduh hasil peramalan (CSV)", data=csv.to_csv(index=False).encode("utf-8"),
                       file_name=f"streamcast_peramalan_{h}_hari.csv", mime="text/csv", key="dl_fc_csv")
