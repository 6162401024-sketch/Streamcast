"""Konfigurasi dan konstanta global aplikasi StreamCast.

Semua nilai tetap (nama sheet, nama kolom, palet warna, parameter bawaan
simulator) dikumpulkan di sini agar modul lain tidak memakai "angka ajaib".
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Lokasi berkas
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_DATA_PATH = DATA_DIR / "dataset_proyek.xlsx"

# --------------------------------------------------------------------------- #
# Dataset StreamCast
# --------------------------------------------------------------------------- #
SHEET_NAME = "StreamCast"
DATE_COL = "Tanggal"
VALUE_COL = "Jumlah_Streaming"
EXPECTED_N_OBS = 730
EXPECTED_START = "2025-01-01"
EXPECTED_END = "2026-12-31"

# --------------------------------------------------------------------------- #
# Pengaturan analisis
# --------------------------------------------------------------------------- #
SEASONAL_PERIOD = 7          # data harian -> pola mingguan
ALPHA = 0.05                 # tingkat signifikansi seluruh uji statistik
TRAIN_FRACTION = 0.80        # pembagian awal training : testing = 80 : 20
HORIZONS = (7, 14, 30)       # horizon peramalan yang disediakan
MAX_CUSTOM_HORIZON = 90
LJUNG_BOX_LAG = 14           # 2 x periode musiman
RANDOM_SEED = 123

DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
              "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
MONTH_NAMES = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
               "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

# --------------------------------------------------------------------------- #
# Palet warna (cukup kontras dan aman untuk buta warna merah-hijau)
# --------------------------------------------------------------------------- #
COLORS = {
    "ink": "#1F2A44",        # data aktual / teks
    "train": "#3A6EA5",      # data training
    "test": "#E08E0B",       # data testing
    "forecast": "#C8434B",   # hasil peramalan
    "sim": "#0E7C7B",        # data simulasi
    "muted": "#8A94A6",
    "grid": "#E3E8EF",
    "weekday": "#3A6EA5",
    "weekend": "#E08E0B",
    "event": "#C8434B",
    "band": "#C8434B",
}
SCENARIO_COLORS = ["#3A6EA5", "#0E7C7B", "#E08E0B", "#C8434B",
                   "#5B4B9A", "#7A8B2E", "#B5527A", "#4F5D75"]

# --------------------------------------------------------------------------- #
# Nilai bawaan simulator (dekat dengan karakteristik data aktual StreamCast
# sehingga perbandingan data aktual vs simulasi bermakna)
# --------------------------------------------------------------------------- #
SIM_DEFAULTS = {
    "n_obs": 365,
    "start_date": EXPECTED_START,
    "mu": 12000.0,
    "slope": 5.0,
    "period": 7,
    "amplitude": 1500.0,
    "noise_sd": 300.0,
    "weekend_pct": 20.0,
    "viral_start": 150,
    "viral_duration": 7,
    "viral_pct": 50.0,
    "vol_start": 200,
    "vol_duration": 60,
    "vol_multiplier": 3.0,
    "garch_omega": 4500.0,     # sigma tak bersyarat = sqrt(4500/(1-0.10-0.85)) = 300
    "garch_alpha": 0.10,
    "garch_beta": 0.85,
    "seed": RANDOM_SEED,
}
SIM_OBS_CHOICES = (100, 180, 365, 730)
SIM_MAX_OBS = 100_000        # batas validasi di modul (uji statistik sampel besar)
SIM_MAX_OBS_UI = 5_000       # batas input di antarmuka agar tabel dan grafik tetap responsif
