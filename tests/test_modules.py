"""Pengujian modul perhitungan StreamCast (tanpa antarmuka).

Memetakan daftar pengujian pada instruksi proyek (Bab 20). Setiap pengujian memakai pembanding
independen bila memungkinkan (pembacaan Excel langsung, rumus manual, scikit-learn, paket arch).
"""
import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from modules import comparison as cp
from modules import config as cfg
from modules import data_processing as dp
from modules import exploratory_analysis as ea
from modules import forecasting_models as fm
from modules import model_evaluation as me
from modules import plotting as pl
from modules import simulation as sim
from modules.utils import df_to_csv_bytes, df_to_excel_bytes


# --------------------------------------------------------------------------- #
# Fixture
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def loaded():
    series, report = dp.load_streamcast()
    assert series is not None, report.to_frame()
    return series, report


@pytest.fixture(scope="module")
def series(loaded):
    return loaded[0]


@pytest.fixture(scope="module")
def split(series):
    return dp.time_series_split(series, 0.8)


def _excel_bytes(df, sheet="StreamCast"):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name=sheet, index=False)
    return buf.getvalue()


@pytest.fixture(scope="module")
def raw_df():
    return pd.read_excel(cfg.DEFAULT_DATA_PATH, sheet_name=cfg.SHEET_NAME)


# --------------------------------------------------------------------------- #
# 1. Dataset dan statistik
# --------------------------------------------------------------------------- #
def test_dataset_terbaca_dan_lolos_semua_pemeriksaan(loaded):
    series, report = loaded
    assert report.ok and not report.warnings
    assert len(series) == 730
    assert series.index[0] == pd.Timestamp("2025-01-01") and series.index[-1] == pd.Timestamp("2026-12-31")
    assert series.index.freq == "D" and series.index.is_monotonic_increasing and series.index.is_unique
    assert [c.step for c in report.checks] == list(range(1, 10))     # sembilan langkah berurutan


def test_nilai_sama_persis_dengan_excel_dibaca_langsung():
    """Pembanding independen: baca Excel dengan openpyxl (bukan lewat modul aplikasi)."""
    wb = load_workbook(cfg.DEFAULT_DATA_PATH, read_only=True, data_only=True)
    rows = list(wb["StreamCast"].iter_rows(min_row=2, values_only=True))
    wb.close()
    series, _ = dp.load_streamcast()
    assert len(rows) == len(series)
    np.testing.assert_array_equal(series.to_numpy(), np.array([r[1] for r in rows], dtype=float))
    assert [pd.Timestamp(r[0]) for r in rows] == list(series.index)


def test_statistik_deskriptif_sesuai_data(series):
    wb = load_workbook(cfg.DEFAULT_DATA_PATH, read_only=True, data_only=True)
    vals = np.array([r[1] for r in wb["StreamCast"].iter_rows(min_row=2, values_only=True)], dtype=float)
    wb.close()
    d = dp.describe_series(series)
    assert d["n"] == vals.size == 730
    assert d["min"] == vals.min() and d["max"] == vals.max()
    assert d["mean"] == pytest.approx(vals.mean()) and d["median"] == pytest.approx(np.median(vals))
    assert d["std"] == pytest.approx(vals.std(ddof=1))                # simpangan baku sampel


def test_hanya_sheet_streamcast_dipakai(raw_df):
    xl = pd.ExcelFile(cfg.DEFAULT_DATA_PATH)
    assert "StreamCast" in xl.sheet_names and len(xl.sheet_names) > 1
    assert list(raw_df.columns) == ["Tanggal", "Jumlah_Streaming"]


# --------------------------------------------------------------------------- #
# 2. Data tidak valid ditangani dengan pesan jelas
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mutasi, langkah, status", [
    (lambda d: d.drop(index=[10, 11]).reset_index(drop=True), "Frekuensi harian", "gagal"),
    (lambda d: pd.concat([d, d.iloc[[3]]], ignore_index=True), "Tanggal duplikat", "gagal"),
    (lambda d: d.assign(Jumlah_Streaming=d["Jumlah_Streaming"].where(d.index != 4, -5)), "Nilai streaming valid", "gagal"),
    (lambda d: d.assign(Jumlah_Streaming=d["Jumlah_Streaming"].where(d.index != 4, np.nan)), "Nilai kosong", "gagal"),
    (lambda d: d.sample(frac=1, random_state=3).reset_index(drop=True), "Urutan tanggal", "peringatan"),
])
def test_data_rusak_dilaporkan(raw_df, mutasi, langkah, status):
    series, report = dp.load_streamcast(_excel_bytes(mutasi(raw_df.copy())))
    item = next(c for c in report.checks if c.nama == langkah)
    assert item.status == status and item.detail
    assert (series is None) == (status == "gagal")


def test_file_dan_sheet_bermasalah_tidak_crash(raw_df):
    assert dp.load_streamcast(b"bukan excel")[0] is None
    s, rep = dp.load_streamcast(_excel_bytes(raw_df, sheet="Lain"))
    assert s is None and "tidak ditemukan" in rep.errors[0].detail
    s, rep = dp.load_streamcast(_excel_bytes(raw_df.rename(columns={"Jumlah_Streaming": "X"})))
    assert s is None and "Kolom" in rep.errors[0].detail
    assert dp.load_streamcast("/path/tidak/ada.xlsx")[0] is None


def test_urutan_diperbaiki_tanpa_mengubah_nilai(series, raw_df):
    acak = raw_df.sample(frac=1, random_state=11).reset_index(drop=True)
    s2, rep = dp.load_streamcast(_excel_bytes(acak))
    assert rep.ok and s2.equals(series)


# --------------------------------------------------------------------------- #
# 3. Pembagian training/testing
# --------------------------------------------------------------------------- #
def test_split_berurutan_tanpa_acak_dan_tanpa_tumpang_tindih(series, split):
    assert (split.n_train, split.n_test) == (584, 146)
    assert split.train.index.max() < split.test.index.min()
    assert split.test.index[0] - split.train.index[-1] == pd.Timedelta(days=1)
    assert split.train.index[0] == series.index[0] and split.test.index[-1] == series.index[-1]
    np.testing.assert_array_equal(np.r_[split.train.to_numpy(), split.test.to_numpy()], series.to_numpy())
    assert split.train.index.is_monotonic_increasing and split.test.index.is_monotonic_increasing


@pytest.mark.parametrize("frac", [0.5, 0.6, 0.7, 0.9, 0.95])
def test_split_menyesuaikan_proporsi(series, frac):
    sp = dp.time_series_split(series, frac)
    assert sp.n_train == round(730 * frac) and sp.n_train + sp.n_test == 730
    assert sp.train.index.max() < sp.test.index.min()


def test_split_proporsi_ekstrem_disesuaikan_dan_dicatat(series):
    sp = dp.time_series_split(series, 0.999)
    assert sp.n_test >= 7 and sp.notes
    with pytest.raises(ValueError):
        dp.time_series_split(series, 1.2)


# --------------------------------------------------------------------------- #
# 4. Model dapat dijalankan
# --------------------------------------------------------------------------- #
SPECS = {
    "holt": fm.make_spec("holt"),
    "holt_damped": fm.make_spec("holt", damped=True),
    "hw_add": fm.make_spec("holt_winters", seasonal="add"),
    "hw_mul": fm.make_spec("holt_winters", seasonal="mul"),
    "ets_aaa": fm.make_spec("ets", error="add", trend="add", seasonal="add"),
    "ets_mam": fm.make_spec("ets", error="mul", trend="add", damped=True, seasonal="mul"),
    "arima": fm.make_spec("arima", p=1, d=1, q=1),
    "arima_drift": fm.make_spec("arima", p=1, d=1, q=1, trend="t"),
    "sarima": fm.make_spec("sarima", p=1, d=1, q=1, P=1, D=1, Q=1, s=7),
}


@pytest.fixture(scope="module")
def outcomes(split):
    return {k: fm.run_model(sp, split.train, split.test) for k, sp in SPECS.items()}


@pytest.mark.parametrize("key", list(SPECS))
def test_setiap_model_berjalan(outcomes, split, key):
    o = outcomes[key]
    assert o.ok, o.message
    assert o.status in ("sukses", "peringatan")
    assert np.isfinite([o.aic, o.bic, o.metrics["mae"], o.metrics["rmse"]]).all()
    assert len(o.forecast) == len(split.test)
    assert list(o.forecast.index) == list(split.test.index)
    assert o.n_obs_fit == len(split.train)                 # AIC/BIC dari estimasi pada training


def test_sarima_benar_benar_musiman(split, outcomes):
    o = outcomes["sarima"]
    names = " ".join(map(str, o.param_table.index))
    assert "ar.S.L7" in names and "ma.S.L7" in names       # koefisien musiman ada
    a = outcomes["arima"]
    assert not np.allclose(o.forecast["mean"].to_numpy()[:14], a.forecast["mean"].to_numpy()[:14])
    assert o.metrics["rmse"] < a.metrics["rmse"]           # musiman menangkap pola mingguan
    bad = fm.run_model(fm.make_spec("sarima", P=0, D=0, Q=0), split.train, split.test)
    assert bad.status == "gagal" and "musiman kosong" in bad.message


@pytest.mark.parametrize("spec, fragmen", [
    (fm.make_spec("arima", p=1.5), "bilangan bulat"),
    (fm.make_spec("arima", p=-1), "nonnegatif"),
    (fm.make_spec("arima", p=1, d=1, q=1, trend="c"), "tidak sah"),
    (fm.make_spec("sarima", s=1), "s"),
    (fm.make_spec("holt_winters", seasonal=None), "musiman"),
])
def test_spesifikasi_tidak_valid_gagal_dengan_pesan_jelas(split, spec, fragmen):
    o = fm.run_model(spec, split.train, split.test)
    assert o.status == "gagal" and fragmen in o.message


def test_multiplikatif_ditolak_bila_data_tidak_positif(split):
    neg = split.train.copy()
    neg.iloc[3] = -1.0
    for sp in (fm.make_spec("holt_winters", seasonal="mul"), fm.make_spec("ets", error="mul")):
        o = fm.run_model(sp, neg, split.test)
        assert o.status == "gagal" and "positif" in o.message
    assert not fm.ets_candidate_specs(neg) or all(s["error"] == "add" and s["seasonal"] != "mul"
                                                   for s in fm.ets_candidate_specs(neg))


def test_kegagalan_satu_model_tidak_menghentikan_yang_lain(split):
    suite = me.run_model_suite(split.train.append(split.test) if hasattr(split.train, "append") else
                               pd.concat([split.train, split.test]),
                               [fm.make_spec("sarima", P=0, D=0, Q=0), fm.make_spec("holt_winters")], 0.8)
    st_ = [o.status for o in suite["outcomes"]]
    assert st_[0] == "gagal" and st_[1] in ("sukses", "peringatan")
    assert suite["recommendation"]["best"].family == "holt_winters"


# --------------------------------------------------------------------------- #
# 5. Tidak ada kebocoran data
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ["hw_add", "ets_aaa", "arima", "sarima"])
def test_data_testing_tidak_memengaruhi_estimasi(split, outcomes, key):
    rusak = split.test * 9 + 12345                                  # ubah testing secara ekstrem
    b = fm.run_model(SPECS[key], split.train, rusak)
    a = outcomes[key]
    assert a.aic == b.aic and a.bic == b.bic
    np.testing.assert_allclose(a.forecast["mean"], b.forecast["mean"])
    np.testing.assert_allclose(a.resid, b.resid)
    assert a.metrics["mae"] != b.metrics["mae"]                     # hanya metrik yang berubah


def test_fungsi_estimasi_tidak_menerima_data_testing():
    import inspect
    params = inspect.signature(fm.estimate_model).parameters
    assert "test" not in params and "train" in params


def test_traits_untuk_rekomendasi_dihitung_dari_training_saja(split):
    t1 = ea.data_traits(split.train)
    t2 = ea.data_traits(pd.concat([split.train, split.test * 0 + 1]).iloc[: len(split.train)])
    assert t1 == t2


# --------------------------------------------------------------------------- #
# 6. Metrik evaluasi benar
# --------------------------------------------------------------------------- #
def test_mae_rmse_rumus_manual_dan_sklearn(outcomes, split):
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    a = np.array([3.0, -0.5, 2.0, 7.0]); p = np.array([2.5, 0.0, 2.0, 8.0])
    assert fm.mae(a, p) == pytest.approx(0.5) and fm.rmse(a, p) == pytest.approx(np.sqrt(0.375))
    o = outcomes["hw_add"]
    pred = o.forecast["mean"].reindex(split.test.index)
    assert o.metrics["mae"] == pytest.approx(mean_absolute_error(split.test, pred))
    assert o.metrics["rmse"] == pytest.approx(np.sqrt(mean_squared_error(split.test, pred)))
    assert o.metrics["mae"] == pytest.approx(np.mean(np.abs(split.test.to_numpy() - pred.to_numpy())))
    assert o.metrics["mae_7"] == pytest.approx(np.mean(np.abs(split.test.to_numpy()[:7] - pred.to_numpy()[:7])))


def test_metrik_jalur_numpy_cadangan_sama_dengan_sklearn(monkeypatch):
    rng = np.random.default_rng(0)
    a, p = rng.normal(100, 10, 200), rng.normal(100, 12, 200)
    with_sk = (fm.mae(a, p), fm.rmse(a, p))
    monkeypatch.setattr(fm, "HAS_SKLEARN", False)                      # paksa jalur numpy
    no_sk = (fm.mae(a, p), fm.rmse(a, p))
    assert with_sk == pytest.approx(no_sk, rel=1e-12)
    assert no_sk[0] == pytest.approx(np.mean(np.abs(a - p))) and no_sk[1] == pytest.approx(np.sqrt(np.mean((a - p) ** 2)))


# --------------------------------------------------------------------------- #
# 7. Diagnostik residual
# --------------------------------------------------------------------------- #
def test_ljung_box_cocok_dengan_rumus_manual(outcomes):
    o = outcomes["hw_add"]                                          # model_df = 0
    r = o.resid.dropna().to_numpy()
    n = r.size
    m = r.mean()
    den = ((r - m) ** 2).sum()
    rho = np.array([((r[:-k] - m) * (r[k:] - m)).sum() / den for k in range(1, 15)])
    q_manual = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, 15)))
    from scipy import stats
    assert o.diagnostics["lb_lag"] == 14
    assert o.diagnostics["lb_stat"] == pytest.approx(q_manual, rel=1e-6)
    assert o.diagnostics["lb_p"] == pytest.approx(stats.chi2.sf(q_manual, 14), rel=1e-6)


def test_diagnostik_arima_sarima_lengkap(outcomes):
    for key in ("arima", "sarima"):
        d = outcomes[key].diagnostics
        assert {"acf", "acf_band", "ljung_table", "lb_stat", "lb_p", "lb_conclusion", "lb_df"} <= set(d)
        assert outcomes[key].resid is not None and len(outcomes[key].resid) > 100
        assert d["lb_df"] == d["lb_lag"] - d["model_df"]
    assert outcomes["sarima"].diagnostics["model_df"] == 4 and outcomes["arima"].diagnostics["model_df"] == 2


def test_residual_awal_diferensiasi_dibuang(outcomes, split):
    assert outcomes["sarima"].burn_in == 8 and len(outcomes["sarima"].resid) == len(split.train) - 8
    assert outcomes["arima"].burn_in == 1
    assert np.nanmax(np.abs(outcomes["sarima"].resid)) < 5000      # residual awal 11 ribu tidak ikut


def test_interpretasi_ljung_box_sesuai_p_value(outcomes):
    for o in outcomes.values():
        d = o.diagnostics
        assert d["autocorrelated"] == (d["lb_p"] < 0.05)
        assert ("H0 ditolak" in d["lb_conclusion"]) == d["autocorrelated"]


# --------------------------------------------------------------------------- #
# 8. Peramalan 7/14/30
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ["hw_add", "ets_aaa", "sarima", "arima"])
def test_peramalan_7_14_30_dimulai_setelah_data_terakhir(series, key):
    last = series.index[-1]
    f30, err = fm.forecast_future(SPECS[key], series, 30)
    assert err is None and len(f30) == 30
    assert f30.index[0] == last + pd.Timedelta(days=1)
    assert f30.index.is_monotonic_increasing and np.isfinite(f30["mean"]).all()
    for h in (7, 14, 30):
        fh, _ = fm.forecast_future(SPECS[key], series, h)
        assert len(fh) == h
        np.testing.assert_allclose(fh["mean"], f30["mean"].iloc[:h], rtol=1e-8)   # horizon pendek konsisten


def test_interval_prediksi_mengapit_nilai_ramalan(series):
    for key in ("arima", "sarima", "ets_aaa", "hw_add"):
        f, _ = fm.forecast_future(SPECS[key], series, 14)
        assert (f["lower"] < f["mean"]).all() and (f["mean"] < f["upper"]).all()


def test_peramalan_basis_training_mulai_setelah_training(split):
    f, err = fm.forecast_future(SPECS["hw_add"], split.train, 7)
    assert err is None and f.index[0] == split.train.index[-1] + pd.Timedelta(days=1)


def test_interval_holt_winters_reproduksi_dengan_seed_sama(split):
    a = fm.run_model(SPECS["hw_add"], split.train, split.test, seed=5).forecast
    b = fm.run_model(SPECS["hw_add"], split.train, split.test, seed=5).forecast
    c = fm.run_model(SPECS["hw_add"], split.train, split.test, seed=6).forecast
    np.testing.assert_allclose(a["lower"], b["lower"])
    assert not np.allclose(a["lower"], c["lower"])


# --------------------------------------------------------------------------- #
# 9. Rekomendasi model
# --------------------------------------------------------------------------- #
def test_rekomendasi_multikriteria_dan_alasan_dari_angka(split, series):
    suite = me.run_model_suite(series, [SPECS["holt"], SPECS["hw_add"], SPECS["hw_mul"], SPECS["arima"],
                                        SPECS["sarima"]], 0.8, ets_auto=True)
    rec = suite["recommendation"]
    assert rec["best"] is not None and rec["reasons"]
    sc = rec["scores"]
    assert (sc[list(me.WEIGHT_LABELS.values())] >= 0).all().all() and (sc["Skor gabungan"] <= 1.0 + 1e-9).all()
    assert abs(sum(me.WEIGHTS_DEFAULT.values()) - 1) < 1e-12
    assert rec["best"].label in rec["headline"]
    ok = [o for o in suite["outcomes"] if o.ok]
    assert rec["best"].metrics["rmse"] < 2 * min(o.metrics["rmse"] for o in ok)     # bukan model yang buruk
    tab = me.comparison_table(suite["outcomes"])
    assert list(tab.columns[:6]) == ["Model", "Status", "AIC", "BIC", "MAE", "RMSE"]
    assert suite["ets_best"] is not None and len(suite["ets_grid"]) == 18


def test_aic_bic_tidak_dibandingkan_lintas_keluarga(series):
    suite = me.run_model_suite(series, [SPECS["hw_add"], SPECS["arima"], SPECS["sarima"]], 0.8, ets_auto=True)
    groups = {o.ic_group for o in suite["outcomes"] if o.ok}
    assert len(groups) >= 3                                          # SSE, ETS, ARIMA(d,D) terpisah
    one = me.recommend([suite["outcomes"][0]], suite["traits"])
    assert one["best"] is not None                                   # satu model saja tetap menghasilkan rekomendasi
    none = me.recommend([fm.run_model(fm.make_spec("sarima", P=0, D=0, Q=0), series.iloc[:584], series.iloc[584:])],
                        suite["traits"])
    assert none["best"] is None and "Tidak ada model" in none["headline"]


# --------------------------------------------------------------------------- #
# 10. Eksplorasi data aktual
# --------------------------------------------------------------------------- #
def test_eksplorasi_sesuai_perhitungan_independen(series):
    ww = ea.weekday_weekend(series)
    wd = series[series.index.dayofweek < 5].mean()
    we = series[series.index.dayofweek >= 5].mean()
    assert ww["pct"] == pytest.approx((we - wd) / wd * 100)
    pat = ea.weekly_pattern(series)
    for i, hari in enumerate(cfg.DAY_NAMES):
        assert pat.loc[hari, "Rata-rata"] == pytest.approx(series[series.index.dayofweek == i].mean())
    lt = ea.linear_trend(series)
    assert lt["slope"] == pytest.approx(np.polyfit(np.arange(730), series.to_numpy(), 1)[0])
    assert ea.trend_assessment(series)["label"] == "meningkat"
    assert ww["pct"] > 0                                            # weekend lebih tinggi pada data ini


@pytest.mark.parametrize("method", list(ea.HIGH_METHODS))
def test_deteksi_periode_tinggi_semua_metode(series, method):
    r = ea.detect_high_periods(series, method)
    assert r["flags"].dtype == bool and len(r["flags"]) == 730
    assert r["n_days"] == int(r["flags"].sum())
    assert (r["periods"]["Hari terdeteksi"].sum() == r["n_days"]) if r["n_days"] else r["periods"].empty
    assert any("bukan bukti viral event" in t for t in r["text"])


def test_fluktuasi_dan_stasioneritas(series):
    v = ea.volatility_analysis(series, 28)
    assert v["rolling_std"].dropna().min() > 0 and v["ratio"] >= 1
    adf = ea.adf_table(series)
    assert adf.loc[0, "p-value"] > 0.05 and (adf.loc[1:, "p-value"] < 0.05).all()


# --------------------------------------------------------------------------- #
# 11. Simulasi
# --------------------------------------------------------------------------- #
BASE = sim.SimConfig(n_obs=365, mu=12000, slope=5, amplitude=1500, noise_sd=300, weekend_pct=20, seed=123)


@pytest.mark.parametrize("sid", list(sim.SCENARIOS))
def test_semua_skenario_berjalan(sid):
    r = sim.generate(sim.apply_scenario(BASE, sid))
    d, c = r.data, r.config
    assert len(d) == 365 and np.isfinite(d["Jumlah_Streaming"]).all()
    np.testing.assert_allclose(d["Jumlah_Streaming"], d["Sinyal"] + d["Noise"])
    np.testing.assert_allclose(d["Sinyal"], d["Tren"] + d["Musiman"] + d["Weekend"] + d["Viral"])
    sc = sim.SCENARIOS[sid]
    assert (c.trend != "none") == sc["trend"] and c.seasonal == sc["seasonal"]
    assert c.weekend == sc["weekend"] and bool(r.events) == sc["viral"] and c.volatility == sc["volatility"]
    assert (d["Musiman"].abs().sum() > 0) == sc["seasonal"]
    assert (d["Weekend"].abs().sum() > 0) == sc["weekend"]
    assert (d["Viral"].abs().sum() > 0) == sc["viral"]


def test_parameter_pengguna_dipakai():
    d = sim.generate(sim.SimConfig(n_obs=200, mu=5000, trend="up", slope=7.5, seasonal=True, period=7,
                                   amplitude=400, noise_sd=0, seed=1)).data
    t = np.arange(1, 201)
    np.testing.assert_allclose(d["Tren"], 5000 + 7.5 * t)
    np.testing.assert_allclose(d["Musiman"], 400 * np.sin(2 * np.pi * t / 7), atol=1e-9)
    np.testing.assert_allclose(d["Jumlah_Streaming"], d["Tren"] + d["Musiman"])        # tanpa noise
    assert abs(d["Musiman"].iloc[:7].mean()) < 1e-9                                      # rata-rata siklus nol


def test_seed_menghasilkan_simulasi_yang_dapat_direproduksi():
    a, b = sim.generate(BASE).data, sim.generate(BASE).data
    c = sim.generate(sim.config_from_dict({**BASE.to_dict(), "seed": 124})).data
    assert a.equals(b) and not np.allclose(a["Jumlah_Streaming"], c["Jumlah_Streaming"])
    s1, s2 = sim.run_all_scenarios(BASE), sim.run_all_scenarios(BASE)
    assert all(s1[i].data.equals(s2[i].data) for i in s1)
    np.testing.assert_allclose(s1[1].data["Noise"], s1[2].data["Noise"])     # aliran acak sama antar skenario


def test_efek_weekend_dan_viral_sesuai_definisi():
    r = sim.generate(sim.SimConfig(n_obs=100, mu=10000, trend="up", slope=10, weekend=True, weekend_pct=20,
                                   viral=True, viral_events=[{"start": 20, "duration": 5, "pct": 50}],
                                   noise_sd=0, seed=1))
    d = r.data
    we = d["Akhir_pekan"]
    assert set(d.loc[we, "Hari"]) == {"Sabtu", "Minggu"} and (d.loc[~we, "Weekend"] == 0).all()
    np.testing.assert_allclose(d.loc[we, "Weekend"], 0.2 * d.loc[we, "Tren"])
    assert d["Viral_aktif"].sum() == 5 and d["Viral_aktif"].iloc[19:24].all()
    np.testing.assert_allclose(d["Viral"].iloc[19:24], 0.5 * (d["Tren"] + d["Weekend"]).iloc[19:24])
    assert (d["Viral"][~d["Viral_aktif"]] == 0).all()
    neg = sim.generate(sim.SimConfig(n_obs=60, mu=1000, weekend=True, weekend_pct=-30, noise_sd=0)).data
    assert (neg["Weekend"][neg["Akhir_pekan"]] < 0).all()


def test_volatilitas_berubah_mengikuti_periode():
    r = sim.generate(sim.SimConfig(n_obs=20000, mu=1000, noise_sd=100, volatility="changing",
                                   vol_periods=[{"start": 5001, "duration": 5000, "multiplier": 3.0}], seed=3))
    n = r.data["Noise"]
    assert n.iloc[5000:10000].std() / n.iloc[:5000].std() == pytest.approx(3, rel=0.08)
    assert (r.data["Sigma_t"].iloc[5000:10000] == 300).all() and (r.data["Sigma_t"].iloc[:5000] == 100).all()


def test_garch_menghasilkan_varians_kondisional_yang_berubah():
    om, al, be = 4500.0, 0.10, 0.85
    r = sim.generate(sim.SimConfig(n_obs=60000, mu=1000, volatility="garch", garch_omega=om, garch_alpha=al,
                                   garch_beta=be, seed=5))
    e, s = r.data["Noise"].to_numpy(), r.data["Sigma_t"].to_numpy()
    s2 = np.empty_like(e)
    s2[0] = om / (1 - al - be)
    for i in range(1, e.size):                                       # rekursi GARCH(1,1) dihitung ulang
        s2[i] = om + al * e[i - 1] ** 2 + be * s2[i - 1]
    np.testing.assert_allclose(s ** 2, s2)
    assert s.max() > 2 * s.min()                                     # bukan noise konstan bernama GARCH
    assert e.var() == pytest.approx(om / (1 - al - be), rel=0.08)    # varians tak bersyarat teoretis
    e2 = e ** 2
    rho1 = np.corrcoef(e2[1:], e2[:-1])[0, 1]
    assert rho1 == pytest.approx(al * (1 - al * be - be ** 2) / (1 - 2 * al * be - be ** 2), abs=0.05)
    const = sim.generate(sim.SimConfig(n_obs=60000, mu=1000, noise_sd=300, seed=5)).data["Noise"].to_numpy() ** 2
    assert abs(np.corrcoef(const[1:], const[:-1])[0, 1]) < 0.03     # noise konstan: tidak ada pengelompokan


def test_garch_dipulihkan_oleh_paket_arch():
    arch = pytest.importorskip("arch")
    r = sim.generate(sim.SimConfig(n_obs=40000, mu=1000, volatility="garch", garch_omega=4500, garch_alpha=0.10,
                                   garch_beta=0.85, seed=9))
    fit = arch.arch_model(r.data["Noise"].to_numpy() / 100, mean="Zero", vol="GARCH", p=1, q=1).fit(
        disp="off", show_warning=False)
    assert fit.params["alpha[1]"] == pytest.approx(0.10, abs=0.02)
    assert fit.params["beta[1]"] == pytest.approx(0.85, abs=0.03)


@pytest.mark.parametrize("kw", [dict(garch_alpha=0.6, garch_beta=0.5), dict(garch_alpha=0.5, garch_beta=0.5),
                                dict(garch_omega=0.0), dict(garch_omega=-5.0), dict(garch_alpha=-0.1),
                                dict(garch_beta=-0.2)])
def test_parameter_garch_tidak_valid_ditolak_dengan_peringatan(kw):
    c = sim.SimConfig(volatility="garch", **kw)
    errs, _ = sim.validate_config(c)
    assert errs and any("GARCH" in e for e in errs)
    with pytest.raises(sim.SimulationConfigError):
        sim.generate(c)
    assert sim.validate_garch(4500, 0.1, 0.85) == []


@pytest.mark.parametrize("kw, fragmen", [
    (dict(trend="up", slope=-3), "positif"), (dict(trend="down", slope=3), "negatif"),
    (dict(n_obs=5), "observasi"), (dict(mu=-1), "μ"), (dict(seasonal=True, period=1), "Periode"),
    (dict(noise_sd=-1), "σ"), (dict(seed=-3), "seed"), (dict(weekend=True, weekend_pct=-150), "-100"),
    (dict(viral=True, viral_events=[{"start": 999, "duration": 3, "pct": 10}]), "hari mulai"),
    (dict(viral=True, viral_events=[]), "periode kejadian"),
])
def test_validasi_input_simulator(kw, fragmen):
    errs, _ = sim.validate_config(sim.SimConfig(**kw))
    assert any(fragmen in e for e in errs)


def test_data_aktual_tidak_berubah_saat_simulasi(series):
    before = series.copy()
    sim.run_all_scenarios(BASE)
    cal = sim.calibrate_from_actual(series)
    sim.generate(sim.SimConfig(n_obs=730, mu=cal["mu"], seed=1))
    assert series.equals(before)


def test_kalibrasi_dari_data_aktual_masuk_akal(series):
    cal = sim.calibrate_from_actual(series)
    assert cal["slope"] == pytest.approx(5.0, abs=0.3) and 12000 < cal["mu"] < 13000 and cal["r2"] > 0.7
    c = sim.SimConfig(n_obs=730, mu=cal["mu"], trend="up", slope=cal["slope"], seasonal=True,
                      amplitude=cal["amplitude"], phase=cal["phase"], weekend=True, weekend_pct=cal["weekend_pct"],
                      noise_sd=cal["noise_sd"], seed=123)
    x = sim.generate(c).data["Jumlah_Streaming"]
    assert x.mean() == pytest.approx(series.mean(), rel=0.02)


def test_fase_sabtu_menyelaraskan_puncak():
    ph = sim.phase_for_saturday_peak("2025-01-01")
    d = sim.generate(sim.SimConfig(n_obs=70, seasonal=True, amplitude=100, phase=ph, noise_sd=0, seed=1)).data
    assert set(d.loc[d["Musiman"] > 99.0, "Hari"]) == {"Sabtu"}


# --------------------------------------------------------------------------- #
# 12. Perbandingan
# --------------------------------------------------------------------------- #
def test_perbandingan_skenario_berfungsi():
    res = sim.run_all_scenarios(BASE)
    t = cp.scenario_table(res)
    assert list(t.index) == list(range(1, 9)) and t["Rata-rata"].notna().all()
    assert t.loc[1, "Slope tren (per hari)"] == pytest.approx(0, abs=0.5)
    assert t.loc[2, "Slope tren (per hari)"] == pytest.approx(5, abs=0.6)
    assert t.loc[6, "Dampak viral (total streaming)"] > 0 and t.loc[1, "Dampak viral (total streaming)"] == 0
    assert t.loc[8, "σ_t maks / min"] > 1 and t.loc[1, "σ_t maks / min"] == pytest.approx(1)
    assert t["Maksimum"].idxmax() == 6                               # viral event memberi puncak tertinggi
    lines = cp.scenario_interpretation(t)
    assert len(lines) >= 5 and any("Skenario 6" in ln for ln in lines)
    # skenario terbesar menurut kalimat = skenario terbesar menurut tabel
    assert f"Skenario {t['Rata-rata'].idxmax()} " in lines[0]


def test_aktual_vs_simulasi_dan_pengaruh_parameter(series):
    r = sim.generate(sim.apply_scenario(BASE, 5))
    tab = cp.compare_actual_vs_sim(series, r.data["Jumlah_Streaming"])
    assert {"Aktual", "Simulasi", "Selisih"} <= set(tab.columns) and len(tab) == 16
    assert tab.loc[tab["Ukuran"] == "Jumlah observasi", "Aktual"].iloc[0] == 730
    assert any("tidak identik" in ln for ln in cp.compare_interpretation(tab))
    r4 = sim.generate(sim.apply_scenario(BASE, 4))                  # tren + musiman (tanpa efek weekend)
    sw = cp.parameter_sweep(r4.config, "amplitude", [0, 750, 1500, 3000])
    assert sw["Simpangan baku"].is_monotonic_increasing              # amplitudo membesar -> ragam membesar
    sw2 = cp.parameter_sweep(r.config, "noise_sd", [0, 300, 900])
    assert sw2["SD setelah tren"].is_monotonic_increasing
    # interaksi musiman x weekend: dengan fase 0 sinus melemahkan efek weekend, sehingga SD dapat turun dulu
    sw5 = cp.parameter_sweep(r.config, "amplitude", [0, 750])
    assert sw5["Simpangan baku"].iloc[1] < sw5["Simpangan baku"].iloc[0]
    assert cp.parameter_effect_notes(r)


def test_model_pada_data_simulasi():
    r = sim.generate(sim.apply_scenario(BASE, 4))
    suite = cp.evaluate_models_on_simulation(r)
    tab = suite["table"]
    assert len(tab) >= 5 and tab["Status"].isin(["Sukses", "Peringatan", "Gagal"]).all()
    assert (tab["RMSE vs sinyal sebenarnya"].dropna() >= 0).all()
    hw = tab[tab["Model"].str.contains("Holt-Winters musiman aditif")].iloc[0]
    holt = tab[tab["Model"].str.startswith("Holt (")].iloc[0]
    assert hw["RMSE"] < holt["RMSE"] / 2                             # model musiman menangkap musiman simulasi


# --------------------------------------------------------------------------- #
# 13. Pengunduhan dan grafik
# --------------------------------------------------------------------------- #
def test_unduhan_csv_dan_excel_dapat_dibaca_ulang():
    d = sim.generate(BASE).data
    csv = df_to_csv_bytes(d)
    back = pd.read_csv(io.BytesIO(csv), index_col=0, parse_dates=True)
    np.testing.assert_allclose(back["Jumlah_Streaming"], d["Jumlah_Streaming"])
    assert back.index.name == "Tanggal"
    xlsx = df_to_excel_bytes({"Data": d, "Parameter": sim.config_summary(BASE).set_index("Parameter")})
    wb = pd.ExcelFile(io.BytesIO(xlsx))
    assert wb.sheet_names == ["Data", "Parameter"]
    assert len(wb.parse("Data")) == 365 and len(wb.parse("Parameter")) >= 10


def test_ringkasan_input_memuat_parameter_wajib():
    tab = sim.config_summary(BASE)
    names = set(tab["Parameter"])
    assert {"Jumlah observasi", "Streaming dasar (μ)", "Tren", "Slope tren (β1)", "Musiman", "Periode musiman (s)",
            "Amplitudo musiman (A)", "Noise (σ)", "Efek weekend", "Viral event", "Volatilitas", "Random seed"} <= names


def test_semua_grafik_memiliki_judul_dan_label(series, split, outcomes):
    import matplotlib.pyplot as plt
    ta = ea.trend_assessment(series)
    sim_res = sim.generate(sim.apply_scenario(BASE, 6))
    fut, _ = fm.forecast_future(SPECS["hw_add"], series, 7)
    o = outcomes["hw_add"]
    figs = {
        "series": pl.fig_series(series), "trend": pl.fig_trend(series, ea.rolling_mean(series, 28), ta["linear"]["fitted"], 28),
        "weekly": pl.fig_weekly_bar(ea.weekly_pattern(series), series.mean()), "wdwe": pl.fig_weekday_weekend(ea.weekday_weekend(series)),
        "high": pl.fig_high_periods(series, ea.detect_high_periods(series, "ma7")), "roll": pl.fig_rolling_std(ea.volatility_analysis(series, 28)),
        "hist": pl.fig_hist(series), "acf": pl.fig_acf_pacf(series.diff().dropna(), "ACF"), "split": pl.fig_split(split.train, split.test),
        "testfc": pl.fig_test_forecast(split.train, split.test, o.forecast, o.label), "resid": pl.fig_residuals(o.resid, o.label),
        "acfres": pl.fig_acf_resid(o.diagnostics, o.label), "fc": pl.fig_forecast_full(split.train, split.test, o.forecast, fut, o.label),
        "simser": pl.fig_sim_series(sim_res), "simcomp": pl.fig_sim_components(sim_res),
        "avs": pl.fig_actual_vs_sim(series, sim_res.data["Jumlah_Streaming"]),
        "scen": pl.fig_scenarios(sim.run_all_scenarios(BASE)),
    }
    for name, fig in figs.items():
        axes = [a for a in fig.axes if a.get_visible() and a.axison]
        assert axes, name
        has_title = bool(fig._suptitle) or all(a.get_title() or a.get_title(loc="left") for a in axes)
        assert has_title, f"{name}: judul tidak ada"
        assert any(a.get_xlabel() for a in axes) or fig._supxlabel is not None, f"{name}: label sumbu-x tidak ada"
        assert any(a.get_ylabel() for a in axes) or fig._supylabel is not None, f"{name}: label sumbu-y tidak ada"
        plt.close(fig)


# --------------------------------------------------------------------------- #
# 14. Ketahanan terhadap paket opsional
# --------------------------------------------------------------------------- #
def test_tanpa_paket_arch_fitur_lain_tetap_berjalan(monkeypatch, series):
    import sys
    monkeypatch.setitem(sys.modules, "arch", None)                   # simulasikan arch tidak terpasang
    assert sim.fit_garch_to_residuals(sim.calibrate_from_actual(series)["resid"]) is None
    r = sim.generate(sim.SimConfig(volatility="garch", n_obs=300, seed=1))   # simulator GARCH tidak butuh arch
    assert r.data["Sigma_t"].std() > 0
