"""Halaman Simulator (Bagian B): bangkitkan deret waktu dari parameter yang ditentukan pengguna."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from modules import comparison as cp
from modules import config as cfg
from modules import plotting as pl
from modules import simulation as sim
from modules.utils import df_to_excel_bytes, fmt_date, fmt_num, fmt_pct

from . import common, sim_state
from .common import AppContext, page_header, show_fig, show_table


def render(ctx: AppContext) -> None:
    page_header("Simulator skenario",
                "Pelajari bagaimana jumlah streaming berubah ketika karakteristik deret diubah. Data simulasi "
                "dibangkitkan terpisah dari data aktual; dataset Excel tidak pernah dimodifikasi.")
    st.latex(r"X_t = T_t + S_t + W_t + V_t + \varepsilon_t,\qquad "
             r"T_t=\beta_0+\beta_1 t\ (\beta_0=\mu),\quad S_t=A\sin\!\Big(\tfrac{2\pi (t-\phi)}{s}\Big),\quad "
             r"\varepsilon_t=\sigma_t z_t,\ z_t\sim N(0,1)")
    common.note("T tren, S musiman, W efek weekend, V viral event, ε gangguan acak. Komponen yang tidak dipilih bernilai "
                "nol. Seed yang sama dengan parameter yang sama selalu menghasilkan deret yang sama.")

    _section_scenario(ctx)
    c = _section_params()
    errs, warns = _section_summary(c)
    _section_generate(c, errs)
    _section_results(c)


# --------------------------------------------------------------------------- #
# 1. Skenario
# --------------------------------------------------------------------------- #
def _section_scenario(ctx: AppContext) -> None:
    st.markdown("## 1. Pilih skenario")
    c1, c2 = st.columns([2, 3])
    with c1:
        st.selectbox("Skenario siap pakai", sim_state.SCENARIO_OPTIONS, key="p_sim_scenario",
                     on_change=sim_state.on_scenario_change,
                     help="Memilih skenario mengaktifkan komponen yang sesuai; seluruh parameter tetap dapat diubah "
                          "pada bagian berikutnya.")
        st.button("Isi parameter dari data aktual", key="btn_calibrate", disabled=not ctx.ok,
                  on_click=sim_state.calibrate_from_series, args=(ctx.series,) if ctx.ok else (None,),
                  help="Mengestimasi μ, β1, amplitudo, efek weekend, dan σ dari regresi pada data aktual, lalu "
                       "mengisi widget di bawah. Dataset aktual tidak diubah.")
    with c2:
        sid = sim_state.scenario_id_from_label(st.session_state["p_sim_scenario"])
        if sid is None:
            st.markdown("**Kustom.** Atur komponen sendiri. Pengaturan awal mengikuti contoh pada instruksi proyek "
                        "(n = 365, μ = 12000, tren naik β1 = 5, musiman s = 7 dengan A = 1500, σ = 300, weekend 20%, "
                        "seed 123).")
        else:
            sc = sim.SCENARIOS[sid]
            st.markdown(f"**{sim.scenario_label(sid)}**")
            st.latex(sc["latex"])
            st.markdown(sc["deskripsi"])
    cal = st.session_state.get("sim_calibration")
    if cal and st.session_state.pop("sim_calibrated_note", False):
        g = cal.get("garch")
        extra = (f"; GARCH(1,1) pada residual: ω = {fmt_num(g['omega'], 1)}, α = {fmt_num(g['alpha'], 3)}, "
                 f"β = {fmt_num(g['beta'], 3)} (parameter GARCH terisi; aktifkan lewat tab Volatilitas)") if g else ""
        st.success(f"Parameter diisi dari data aktual: μ = {fmt_num(cal['mu'], 0)}, β1 = {fmt_num(cal['slope'], 2)}, "
                   f"A = {fmt_num(cal['amplitude'], 0)}, σ = {fmt_num(cal['noise_sd'], 0)}, weekend = "
                   f"{fmt_num(cal['weekend_pct'], 1)}% (R² regresi {fmt_num(cal['r2'], 3)}){extra}. "
                   "Ini pendekatan regresi, bukan klaim bahwa data aktual dibangkitkan oleh model ini; efek weekend "
                   "terpisah dari komponen musiman sehingga angkanya dapat berbeda dari selisih mentah weekend-weekday.")


# --------------------------------------------------------------------------- #
# 2. Parameter
# --------------------------------------------------------------------------- #
def _section_params() -> sim.SimConfig:
    st.markdown("## 2. Atur parameter")
    ss = st.session_state
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.selectbox("Jumlah observasi", sim_state.N_CHOICES, key="p_sim_nsel")
        if ss["p_sim_nsel"] == "Lainnya":
            st.number_input("Jumlah observasi lainnya", 10, cfg.SIM_MAX_OBS_UI, step=1, key="p_sim_ncustom")
    with c2:
        st.date_input("Tanggal mulai simulasi", key="p_sim_start", format="DD/MM/YYYY",
                      help="Menentukan hari kalender setiap observasi (dipakai oleh efek weekend).")
    with c3:
        st.number_input("Nilai dasar streaming (μ)", min_value=1.0, step=100.0, format="%.1f", key="p_sim_mu")
    with c4:
        st.number_input("Random seed", min_value=0, max_value=10 ** 9, step=1, key="p_sim_seed")

    tabs = st.tabs(["Tren", "Musiman", "Gangguan acak", "Efek weekend", "Viral event", "Volatilitas"])
    with tabs[0]:
        _tab_trend()
    with tabs[1]:
        _tab_seasonal()
    with tabs[2]:
        _tab_noise()
    with tabs[3]:
        _tab_weekend()
    with tabs[4]:
        _tab_viral()
    with tabs[5]:
        _tab_volatility()
    return sim_state.config_from_state()


def _tab_trend() -> None:
    ss = st.session_state
    c1, c2 = st.columns(2)
    with c1:
        st.radio("Tren", ["Tidak ada", "Naik", "Turun"], key="p_sim_trend", horizontal=True,
                 on_change=sim_state.on_trend_change)
    with c2:
        st.number_input("Slope tren (β1)", step=0.5, format="%.3f", key="p_sim_slope",
                        disabled=ss["p_sim_trend"] == "Tidak ada",
                        help="Tren naik membutuhkan slope positif; tren turun membutuhkan slope negatif.")
    st.latex(r"T_t=\beta_0+\beta_1 t,\qquad \beta_0=\mu")
    st.markdown("β1 = 0: tidak ada tren; β1 > 0: streaming meningkat; β1 < 0: streaming menurun.")


def _tab_seasonal() -> None:
    ss = st.session_state
    st.radio("Musiman", ["Tidak ada", "Ada"], key="p_sim_seasonal", horizontal=True)
    off = ss["p_sim_seasonal"] == "Tidak ada"
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Periode musiman (s)", 2, 365, step=1, key="p_sim_period", disabled=off,
                        help="Pola mingguan pada data harian: s = 7.")
    with c2:
        st.number_input("Amplitudo musiman (A)", 0.0, step=50.0, format="%.1f", key="p_sim_amp", disabled=off)
    with c3:
        st.number_input("Pergeseran fase (hari)", step=0.25, format="%.2f", key="p_sim_phase", disabled=off,
                        help="0 = sesuai rumus S_t = A sin(2πt/s). Fase menggeser posisi puncak siklus terhadap kalender.")
    b1, b2, _ = st.columns([2, 2, 3])
    with b1:
        st.button("Sejajarkan puncak dengan Sabtu", key="btn_phase_sat", on_click=sim_state.align_phase_to_saturday,
                  disabled=off or int(ss["p_sim_period"]) != 7)
    with b2:
        st.button("Fase 0 (sesuai rumus)", key="btn_phase_0", on_click=sim_state.reset_phase, disabled=off)
    st.latex(r"S_t=A\sin\!\Big(\frac{2\pi (t-\phi)}{s}\Big)")
    st.markdown("Rata-rata S_t dalam satu siklus penuh sama dengan nol, sehingga musiman menambah ragam deret "
                "tetapi tidak menggeser rata-ratanya. Semakin besar A, semakin besar selisih puncak dan lembah.")


def _tab_noise() -> None:
    st.number_input("Simpangan baku noise (σ)", 0.0, step=10.0, format="%.1f", key="p_sim_noise")
    st.latex(r"\varepsilon_t\sim N(0,\sigma^2)")
    st.markdown("Semakin besar σ, semakin besar fluktuasi acak. Pada mode volatilitas GARCH, σ ini tidak dipakai "
                "karena ragam ditentukan oleh ω, α, dan β.")
    st.checkbox("Batasi nilai minimum 0 (hindari streaming negatif)", key="p_sim_clip")


def _tab_weekend() -> None:
    ss = st.session_state
    c1, c2 = st.columns(2)
    with c1:
        st.radio("Efek weekend", ["Tidak ada", "Ada"], key="p_sim_weekend", horizontal=True)
    with c2:
        st.number_input("Perubahan weekend (%)", -99.0, 300.0, step=5.0, format="%.1f", key="p_sim_wpct",
                        disabled=ss["p_sim_weekend"] == "Tidak ada")
    st.latex(r"W_t=\frac{p}{100}\,T_t\,\mathbf{1}[\text{Sabtu atau Minggu}]")
    st.markdown("Streaming pada Sabtu dan Minggu berubah p% terhadap tingkat tren hari itu; nilai negatif "
                "menurunkan aktivitas akhir pekan. **Komponen musiman dan efek weekend adalah dua mekanisme "
                "berbeda:** musiman adalah siklus halus berperiode s, sedangkan efek weekend adalah perubahan khusus "
                "pada dua hari kalender. Bila keduanya aktif dengan s = 7, selisih weekend-weekday yang teramati "
                "merupakan gabungan keduanya (lihat penjelasan pada hasil simulasi).")


def _event_rows(prefix: str, count: int, fields, disabled: bool, n: int, start_date) -> None:
    for i in range(1, count + 1):
        cols = st.columns([1, 2, 2, 2, 3])
        with cols[0]:
            st.checkbox(f"#{i}", key=f"p_sim_{prefix}{i}_on", disabled=disabled)
        row_off = disabled or not st.session_state[f"p_sim_{prefix}{i}_on"]
        for col, (suffix, label, kind) in zip(cols[1:4], fields):
            with col:
                if kind == "int":
                    st.number_input(label, 1, 5000, step=1, key=f"p_sim_{prefix}{i}_{suffix}", disabled=row_off)
                else:
                    st.number_input(label, step=5.0 if suffix == "pct" else 0.1, format="%.1f" if suffix == "pct" else "%.2f",
                                    key=f"p_sim_{prefix}{i}_{suffix}", disabled=row_off)
        with cols[4]:
            if not row_off:
                a = int(st.session_state[f"p_sim_{prefix}{i}_start"])
                b = a + int(st.session_state[f"p_sim_{prefix}{i}_dur"]) - 1
                d0 = pd.Timestamp(start_date) + pd.Timedelta(days=a - 1)
                d1 = pd.Timestamp(start_date) + pd.Timedelta(days=min(b, n) - 1)
                common.note(f"≈ {fmt_date(d0)} s.d. {fmt_date(d1)}" if a <= n else "di luar panjang deret")


def _tab_viral() -> None:
    st.radio("Viral event", ["Tidak ada", "Ada"], key="p_sim_viral", horizontal=True)
    disabled = st.session_state["p_sim_viral"] == "Tidak ada"
    st.markdown("Tentukan hari mulai (hari ke-t), durasi, dan besarnya lonjakan. Hingga tiga periode dapat dipakai; "
                "seluruhnya ditandai pada grafik.")
    _event_rows("ev", 3, [("start", "Hari mulai", "int"), ("dur", "Durasi (hari)", "int"),
                          ("pct", "Lonjakan (%)", "float")], disabled, sim_state.n_from_state(),
                st.session_state["p_sim_start"])
    st.latex(r"V_t=\frac{q}{100}\,(T_t+S_t+W_t)\,\mathbf{1}[t\in\text{viral event}]")
    st.markdown("Selama periode kejadian, nilai deterministik naik q% lalu kembali normal.")


def _tab_volatility() -> None:
    ss = st.session_state
    st.radio("Volatilitas", ["Konstan", "Berubah", "GARCH"], key="p_sim_vol", horizontal=True)
    mode = ss["p_sim_vol"]
    if mode == "Konstan":
        st.latex(r"\sigma_t^2=\sigma^2")
        st.markdown("Gangguan acak memiliki ragam tetap sepanjang periode simulasi.")
    elif mode == "Berubah":
        st.markdown("Ragam gangguan berubah terhadap waktu: σ_t = σ × pengali pada periode yang ditentukan "
                    "(hingga dua periode), dan opsional selama viral event.")
        _event_rows("vp", 2, [("start", "Hari mulai", "int"), ("dur", "Durasi (hari)", "int"),
                              ("mult", "Pengali σ", "float")], False, sim_state.n_from_state(), ss["p_sim_start"])
        st.number_input("Pengali σ selama viral event (1 = tidak berubah)", 0.1, 20.0, step=0.1, format="%.2f",
                        key="p_sim_vviral")
    else:
        st.latex(r"\sigma_t^2=\omega+\alpha\,\varepsilon_{t-1}^2+\beta\,\sigma_{t-1}^2")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("ω (omega)", min_value=0.0, step=100.0, format="%.2f", key="p_sim_g_omega")
        with c2:
            st.number_input("α (alpha)", 0.0, 2.0, step=0.01, format="%.3f", key="p_sim_g_alpha")
        with c3:
            st.number_input("β (beta)", 0.0, 2.0, step=0.01, format="%.3f", key="p_sim_g_beta")
        errs = sim.validate_garch(ss["p_sim_g_omega"], ss["p_sim_g_alpha"], ss["p_sim_g_beta"])
        if errs:
            st.warning("Parameter GARCH belum valid (rincian ada pada Ringkasan input di bawah). Syarat GARCH(1,1) "
                       "stasioner dalam varians: ω > 0, α ≥ 0, β ≥ 0, dan α + β < 1. Simulasi GARCH tidak "
                       "dijalankan sebelum parameter valid.")
        else:
            usd = float(np.sqrt(ss["p_sim_g_omega"] / (1 - ss["p_sim_g_alpha"] - ss["p_sim_g_beta"])))
            st.success(f"Parameter valid. α + β = {fmt_num(ss['p_sim_g_alpha'] + ss['p_sim_g_beta'], 3)}; "
                       f"simpangan baku tak bersyarat = √(ω/(1-α-β)) ≈ {fmt_num(usd, 1)}.")


# --------------------------------------------------------------------------- #
# 3. Ringkasan input
# --------------------------------------------------------------------------- #
def _section_summary(c: sim.SimConfig):
    st.markdown("## 3. Ringkasan input")
    errs, warns = sim.validate_config(c)
    left, right = st.columns([3, 2])
    with left:
        show_table(sim.config_summary(c))
    with right:
        match = sim_state.matching_scenarios(c)
        if match:
            st.markdown("Komponen aktif setara " + ", ".join(f"**Skenario {i}**" for i in match) + ".")
        else:
            st.markdown("Kombinasi komponen ini **kustom** (tidak setara satu pun dari 8 skenario baku).")
        for e in errs:
            st.error(e)
        for w in warns:
            st.warning(w)
        if not errs:
            st.success("Parameter valid. Klik Generate Data untuk membangkitkan deret.")
    return errs, warns


# --------------------------------------------------------------------------- #
# 4. Generate dan hasil
# --------------------------------------------------------------------------- #
def _section_generate(c: sim.SimConfig, errs: list) -> None:
    gen = st.button("Generate Data", type="primary", disabled=bool(errs), key="btn_generate")
    if gen:
        try:
            result = sim.generate(c)
        except sim.SimulationConfigError as exc:
            st.error("Simulasi tidak dijalankan: " + "; ".join(exc.errors))
            return
        st.session_state["sim_result"] = result
        st.session_state["sim_result_key"] = c.key()
        st.session_state["sim_result_label"] = (st.session_state["p_sim_scenario"]
                                                if st.session_state["p_sim_scenario"] != sim_state.CUSTOM
                                                else "Kustom")


def _fingerprint(res: sim.SimResult) -> str:
    return hashlib.md5(res.data[sim.SIM_COL].to_numpy().tobytes()).hexdigest()[:12]


def _section_results(c: sim.SimConfig) -> None:
    res = st.session_state.get("sim_result")
    if res is None:
        st.info("Belum ada data simulasi. Atur parameter lalu klik Generate Data.")
        return
    if st.session_state.get("sim_result_key") != c.key():
        st.warning("Parameter berubah sejak Generate terakhir. Hasil di bawah masih menampilkan parameter "
                   "sebelumnya; klik Generate Data untuk memperbarui.")
    d, rc = res.data, res.config
    st.markdown("## 4. Hasil simulasi")
    st.markdown(f"**{st.session_state.get('sim_result_label', 'Kustom')}** · {len(d)} observasi · "
                f"{fmt_date(d.index[0])} s.d. {fmt_date(d.index[-1])} · seed {rc.seed} · "
                f"sidik jari data (MD5) `{_fingerprint(res)}`")
    tabs = st.tabs(["Grafik", "Komponen", "Tabel data", "Ringkasan statistik", "Parameter dan informasi"])
    x = d[sim.SIM_COL]

    with tabs[0]:
        show_fig(pl.fig_sim_series(res, "Deret simulasi jumlah streaming"), "simulasi_deret")
        if res.events:
            st.markdown("**Viral event:** " + "; ".join(
                f"hari ke-{e['hari_mulai']}-{e['hari_selesai']} ({fmt_date(e['mulai'])} s.d. {fmt_date(e['selesai'])}, "
                f"{fmt_pct(e['pct'], 0, True)})" for e in res.events))
        if res.vol_windows:
            st.markdown("**Periode volatilitas berubah:** " + "; ".join(
                f"{fmt_date(w['mulai'])} s.d. {fmt_date(w['selesai'])} (σ × {fmt_num(w['pengali'], 2)})"
                for w in res.vol_windows))
        if res.info["n_negative"]:
            st.warning(f"{res.info['n_negative']} observasi bernilai negatif"
                       + (" dan dibatasi ke 0." if rc.clip_zero else ". Aktifkan pembatasan minimum 0 bila diperlukan."))

    with tabs[1]:
        show_fig(pl.fig_sim_components(res), "simulasi_komponen")
        st.markdown("**Pengaruh parameter pada deret ini**")
        for line in cp.parameter_effect_notes(res):
            st.markdown(f"- {line}")

    with tabs[2]:
        table = d.reset_index()
        st.dataframe(table, hide_index=True, height=360, column_config={
            "Tanggal": st.column_config.DateColumn("Tanggal", format="DD/MM/YYYY"),
            sim.SIM_COL: st.column_config.NumberColumn("Jumlah streaming", format="%.1f"),
            "Tren": st.column_config.NumberColumn("T_t", format="%.1f"),
            "Musiman": st.column_config.NumberColumn("S_t", format="%.1f"),
            "Weekend": st.column_config.NumberColumn("W_t", format="%.1f"),
            "Viral": st.column_config.NumberColumn("V_t", format="%.1f"),
            "Noise": st.column_config.NumberColumn("ε_t", format="%.1f"),
            "Sigma_t": st.column_config.NumberColumn("σ_t", format="%.1f"),
            "Sinyal": st.column_config.NumberColumn("T+S+W+V", format="%.1f")})
        csv_df = d.copy()
        csv_df.index = csv_df.index.strftime("%Y-%m-%d")
        csv_df.index.name = "Tanggal"
        b1, b2 = st.columns(2)
        with b1:
            st.download_button("Unduh data simulasi (CSV)", data=csv_df.to_csv().encode("utf-8"),
                               file_name="streamcast_simulasi.csv", mime="text/csv", key="dl_sim_csv")
        with b2:
            st.download_button("Unduh data simulasi (Excel)",
                               data=df_to_excel_bytes({"Data": csv_df, "Parameter": sim.config_summary(rc).set_index("Parameter")}),
                               file_name="streamcast_simulasi.xlsx", key="dl_sim_xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with tabs[3]:
        ch = cp.series_characteristics(x, rc.period if rc.seasonal else cfg.SEASONAL_PERIOD)
        stat = pd.DataFrame({
            "Ukuran": ["Jumlah observasi", "Rata-rata", "Median", "Simpangan baku (sampel)", "Minimum", "Maksimum",
                       "Rentang", "Slope regresi (per hari)", "Perubahan weekend terhadap weekday (%)",
                       "Simpangan baku setelah tren dikeluarkan"],
            "Nilai": [fmt_num(ch["n"]), fmt_num(ch["mean"], 2), fmt_num(ch["median"], 1), fmt_num(ch["std"], 2),
                      fmt_num(ch["min"], 1), fmt_num(ch["max"], 1), fmt_num(ch["range"], 1),
                      fmt_num(ch["slope"], 3), fmt_num(ch["weekend_pct"], 2), fmt_num(ch["std_detrended"], 1)]})
        c1, c2 = st.columns([2, 3])
        with c1:
            st.dataframe(stat, hide_index=True)
        with c2:
            show_fig(pl.fig_hist(x, "Distribusi nilai simulasi", color=cfg.COLORS["sim"]))
        comp = pd.DataFrame({
            "Komponen": ["T_t (tren)", "S_t (musiman)", "W_t (weekend)", "V_t (viral)", "ε_t (gangguan)"],
            "Rata-rata": [d["Tren"].mean(), d["Musiman"].mean(), d["Weekend"].mean(), d["Viral"].mean(), d["Noise"].mean()],
            "Simpangan baku": [d["Tren"].std(), d["Musiman"].std(), d["Weekend"].std(), d["Viral"].std(), d["Noise"].std()],
            "Minimum": [d["Tren"].min(), d["Musiman"].min(), d["Weekend"].min(), d["Viral"].min(), d["Noise"].min()],
            "Maksimum": [d["Tren"].max(), d["Musiman"].max(), d["Weekend"].max(), d["Viral"].max(), d["Noise"].max()]})
        st.markdown("**Ringkasan tiap komponen**")
        show_table(comp, decimals=2)

    with tabs[4]:
        st.markdown("**Parameter yang digunakan**")
        show_table(sim.config_summary(rc))
        info = res.info
        lines = [f"Simpangan baku sampel gangguan ε_t = {fmt_num(info['noise_sd_sample'], 1)}; "
                 f"σ_t berkisar {fmt_num(info['sigma_range'][0], 1)} hingga {fmt_num(info['sigma_range'][1], 1)}."]
        if rc.volatility == "garch":
            e2 = d["Noise"].to_numpy() ** 2
            lines.append(f"GARCH(1,1): simpangan baku tak bersyarat teoretis = {fmt_num(info['garch_unconditional_sd'], 1)}; "
                         f"autokorelasi ε² lag-1 = {fmt_num(float(np.corrcoef(e2[1:], e2[:-1])[0, 1]), 3)} "
                         "(positif = pengelompokan volatilitas); varians kondisional berubah setiap hari.")
        if rc.seasonal:
            lines.append(f"Rata-rata komponen musiman dalam satu siklus = {fmt_num(info['seasonal_cycle_mean'], 8)} (≈ 0).")
        for w in info["warnings"]:
            lines.append(f"Peringatan: {w}")
        for ln in lines:
            st.markdown(f"- {ln}")
        with st.expander("Konfigurasi lengkap (JSON) untuk mereproduksi hasil"):
            st.json(rc.to_dict())
