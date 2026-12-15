"""Pengujian antarmuka Streamlit (streamlit.testing.v1.AppTest) tanpa browser.

Setiap tes menjalankan app.py apa adanya, mengubah widget seperti pengguna, lalu memeriksa bahwa
tidak ada exception dan hasilnya sesuai harapan.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from modules import simulation as sim  # noqa: E402

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")
MENUS = ["Dashboard", "Analisis Data Aktual", "Pemodelan dan Peramalan", "Simulator",
         "Perbandingan Model dan Skenario", "Tentang Aplikasi"]


def new(menu: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["p_menu"] = menu
    return at


def errors(at: AppTest) -> list:
    return [e.value[:300] for e in at.exception]


def df_of(el) -> pd.DataFrame:
    v = el.value
    return v.data if hasattr(v, "data") and not isinstance(v, pd.DataFrame) else v


@pytest.mark.parametrize("menu", MENUS)
def test_setiap_halaman_dibuka_tanpa_exception(menu):
    at = new(menu)
    at.run()
    assert not errors(at), errors(at)


def test_dashboard_menampilkan_statistik_yang_benar():
    at = new("Dashboard")
    at.run()
    nilai = {m.label: m.value for m in at.metric}
    teks = " ".join(f"{k}={v}" for k, v in nilai.items())
    assert len(at.metric) == 8
    for harapan in ["730", "1 Jan 2025", "31 Des 2026", "10.617", "18.945", "14.451,71", "14.382,0", "1.718,41"]:
        assert harapan in teks, (harapan, teks)


def test_pemodelan_estimasi_perbandingan_dan_peramalan():
    at = new("Pemodelan dan Peramalan")
    at.run()
    assert at.button(key="btn_run_models") is not None
    at.button(key="btn_run_models").click().run()
    assert not errors(at), errors(at)
    suite = at.session_state["suite"]["suite"]
    outs = suite["outcomes"]
    assert len(outs) == 6 and all(o.ok for o in outs)                  # Holt, HW×2, ARIMA, SARIMA, ETS terbaik
    assert suite["split"].n_train == 584 and suite["split"].n_test == 146
    for h in (7, 14, 30):
        at.radio(key="p_fc_h").set_value(h).run()
        assert not errors(at)
        tab = df_of(at.dataframe[-1])
        assert len(tab) == h and tab["Tanggal"].iloc[0] == pd.Timestamp("2027-01-01")
    at.radio(key="p_fc_basis").set_value("Hanya data training").run()
    assert df_of(at.dataframe[-1])["Tanggal"].iloc[0] == pd.Timestamp("2026-08-08")
    for o in outs:                                                     # setiap model dapat dipilih tanpa galat
        at.selectbox(key="p_diag_model").set_value(o.label).run()
        assert not errors(at), o.label


def test_pemodelan_model_gagal_tidak_menghentikan_aplikasi():
    at = new("Pemodelan dan Peramalan")
    at.run()
    for k in ("p_sar_P", "p_sar_D", "p_sar_Q"):
        at.number_input(key=k).set_value(0)
    at.run()
    assert any("musiman kosong" in w.value for w in at.warning)        # peringatan validasi sebelum estimasi
    at.button(key="btn_run_models").click().run()
    assert not errors(at)
    outs = at.session_state["suite"]["suite"]["outcomes"]
    gagal = [o for o in outs if not o.ok]
    assert len(gagal) == 1 and gagal[0].family == "sarima"
    assert sum(o.ok for o in outs) == len(outs) - 1


def test_pemodelan_proporsi_training_dan_opsi_trend_sah():
    at = new("Pemodelan dan Peramalan")
    at.run()
    at.slider(key="p_train_pct").set_value(70).run()
    assert not errors(at) and "70" in at.metric[0].label or "511" in at.metric[0].label
    at.number_input(key="p_ar_d").set_value(0).run()
    assert "Konstanta" in at.selectbox(key="p_ar_trend").options
    at.number_input(key="p_ar_d").set_value(2).run()
    assert at.selectbox(key="p_ar_trend").options == ["Otomatis (bawaan statsmodels)", "Tanpa konstanta/drift"]


@pytest.mark.parametrize("sid", list(sim.SCENARIOS))
def test_simulator_setiap_skenario_dapat_dijalankan(sid):
    at = new("Simulator")
    at.run()
    at.selectbox(key="p_sim_scenario").set_value(sim.scenario_label(sid)).run()
    at.button(key="btn_generate").click().run()
    assert not errors(at), errors(at)
    r = at.session_state["sim_result"]
    assert len(r.data) == 365 and r.config.volatility == sim.SCENARIOS[sid]["volatility"]


def test_simulator_seed_dan_reproduksi():
    def gen(seed):
        at = new("Simulator")
        at.run()
        at.number_input(key="p_sim_seed").set_value(seed)
        at.run()
        at.button(key="btn_generate").click().run()
        assert not errors(at)
        return at.session_state["sim_result"].data["Jumlah_Streaming"].to_numpy()
    a, b, c = gen(123), gen(123), gen(321)
    assert np.array_equal(a, b) and not np.allclose(a, c)


def test_simulator_garch_tidak_valid_menonaktifkan_generate():
    at = new("Simulator")
    at.run()
    at.radio(key="p_sim_vol").set_value("GARCH").run()
    assert not at.button(key="btn_generate").disabled
    at.number_input(key="p_sim_g_alpha").set_value(0.6)
    at.number_input(key="p_sim_g_beta").set_value(0.5)
    at.run()
    assert not errors(at) and at.button(key="btn_generate").disabled
    assert any("α + β" in e.value for e in at.error)
    at.number_input(key="p_sim_g_alpha").set_value(0.1)
    at.number_input(key="p_sim_g_beta").set_value(0.85)
    at.run()
    at.button(key="btn_generate").click().run()
    r = at.session_state["sim_result"]
    assert not errors(at) and r.data["Sigma_t"].std() > 1               # varians kondisional benar-benar berubah


def test_simulator_validasi_tanda_slope_dan_viral():
    at = new("Simulator")
    at.run()
    at.radio(key="p_sim_trend").set_value("Turun").run()
    assert at.number_input(key="p_sim_slope").value < 0                 # slope otomatis negatif
    at.number_input(key="p_sim_slope").set_value(3.0).run()
    assert at.button(key="btn_generate").disabled and any("negatif" in e.value for e in at.error)
    at = new("Simulator")
    at.run()
    at.radio(key="p_sim_viral").set_value("Ada").run()
    at.checkbox(key="p_sim_ev2_on").set_value(True).run()
    at.button(key="btn_generate").click().run()
    assert len(at.session_state["sim_result"].events) == 2              # beberapa viral event
    at.number_input(key="p_sim_ev1_start").set_value(400).run()
    assert at.button(key="btn_generate").disabled


def test_simulator_kalibrasi_dari_data_aktual():
    at = new("Simulator")
    at.run()
    at.button(key="btn_calibrate").click().run()
    assert not errors(at)
    assert at.selectbox(key="p_sim_nsel").value == "730"
    assert 4.5 < at.number_input(key="p_sim_slope").value < 5.5
    at.button(key="btn_generate").click().run()
    mean = at.session_state["sim_result"].data["Jumlah_Streaming"].mean()
    assert abs(mean / 14451.71 - 1) < 0.03


def test_perbandingan_tiga_tab_dan_model_pada_simulasi():
    at = new("Perbandingan Model dan Skenario")
    at.run()
    assert not errors(at) and len(at.tabs) == 3
    at.multiselect(key="p_cmp_scen").set_value([1, 4, 6, 8]).run()
    assert not errors(at)
    at.radio(key="p_cmp_msrc").set_value("Skenario baku dengan parameter dasar dari Simulator").run()
    at.selectbox(key="p_cmp_mscen").set_value(4).run()
    at.button(key="btn_run_sim_models").click().run()
    assert not errors(at)
    tab = at.session_state["sim_suite"]["suite"]["table"]
    assert len(tab) >= 5 and "RMSE vs sinyal sebenarnya" in tab.columns
    for prm in ("slope", "noise_sd", "weekend_pct", "viral_pct", "amplitude"):
        at.selectbox(key="p_sweep_param").set_value(prm).run()
        assert not errors(at), prm


def test_parameter_dasar_skenario_garch_tidak_valid_tidak_menggagalkan_halaman():
    at = new("Perbandingan Model dan Skenario")
    at.session_state["p_sim_g_alpha"] = 0.7
    at.session_state["p_sim_g_beta"] = 0.6
    at.run()
    assert not errors(at)
    assert any("Skenario 8" in w.value and "tidak dijalankan" in w.value for w in at.warning)
