"""Pembacaan, validasi, ringkasan, dan pembagian data StreamCast.

Prinsip utama:
* Hanya sheet ``StreamCast`` yang dibaca (tidak pernah dicampur dengan sheet lain).
* Nilai aktual tidak pernah diubah, diisi, atau dihapus secara diam-diam.
  Jika ada masalah, masalah tersebut dilaporkan kepada pengguna.
* Pembagian training/testing selalu mengikuti urutan waktu (tidak diacak).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from . import config as cfg
from .utils import fmt_date

Source = Union[str, Path, bytes, bytearray, io.BytesIO, None]

LOLOS, PERINGATAN, GAGAL = "lolos", "peringatan", "gagal"


# --------------------------------------------------------------------------- #
# Laporan pemeriksaan data
# --------------------------------------------------------------------------- #
@dataclass
class CheckItem:
    nama: str
    status: str            # lolos | peringatan | gagal
    detail: str = ""
    step: int = 99         # nomor langkah pemeriksaan (1-9) sesuai instruksi proyek


@dataclass
class DataReport:
    checks: list = field(default_factory=list)
    sheets_available: list = field(default_factory=list)

    def add(self, nama: str, status: str, detail: str = "", step: int = 99) -> None:
        self.checks.append(CheckItem(nama, status, detail, step))
        self.checks.sort(key=lambda c: c.step)      # sort stabil -> urutan langkah 1..9

    @property
    def ok(self) -> bool:
        """Data dapat dianalisis bila tidak ada pemeriksaan yang gagal."""
        return not any(c.status == GAGAL for c in self.checks)

    @property
    def errors(self) -> list:
        return [c for c in self.checks if c.status == GAGAL]

    @property
    def warnings(self) -> list:
        return [c for c in self.checks if c.status == PERINGATAN]

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for i, c in enumerate(self.checks):
            rows.append({"No": c.step if c.step != 99 else i + 1,
                         "Pemeriksaan": c.nama,
                         "Status": c.status.capitalize(),
                         "Keterangan": c.detail})
        return pd.DataFrame(rows)


def _sample(values, k: int = 3) -> str:
    vals = list(values)
    txt = ", ".join(str(v) for v in vals[:k])
    return txt + (", ..." if len(vals) > k else "")


# --------------------------------------------------------------------------- #
# Membaca dan memvalidasi data
# --------------------------------------------------------------------------- #
def load_streamcast(source: Source = None, sheet_name: str = cfg.SHEET_NAME):
    """Baca sheet StreamCast lalu lakukan pemeriksaan data.

    Mengembalikan ``(series, report)``. ``series`` bernilai ``None`` bila ada
    pemeriksaan yang gagal; ``report`` menjelaskan seluruh masalah yang ditemukan
    dengan pesan yang jelas (tanpa traceback).
    """
    report = DataReport()
    src = cfg.DEFAULT_DATA_PATH if source is None else source
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)

    # 1. Membaca file dan sheet ------------------------------------------------
    try:
        if isinstance(src, (str, Path)) and not Path(src).exists():
            report.add("Membaca file Excel", GAGAL, f"File tidak ditemukan: {src}", step=1)
            return None, report
        with pd.ExcelFile(src, engine="openpyxl") as xl:
            sheet_names = list(xl.sheet_names)
            raw = xl.parse(sheet_name) if sheet_name in sheet_names else None
    except Exception as exc:  # file rusak / bukan xlsx
        report.add("Membaca file Excel", GAGAL,
                   f"File tidak dapat dibuka sebagai Excel (.xlsx): {exc}", step=1)
        return None, report

    report.sheets_available = sheet_names
    if raw is None:
        report.add("Membaca sheet StreamCast", GAGAL,
                   f"Sheet '{sheet_name}' tidak ditemukan. Sheet yang tersedia: "
                   f"{', '.join(sheet_names)}.", step=1)
        return None, report
    raw.columns = [str(c).strip() for c in raw.columns]
    report.add("Membaca sheet StreamCast", LOLOS,
               f"{len(raw)} baris dibaca dari sheet '{sheet_name}' "
               f"({len(sheet_names)} sheet pada workbook; hanya StreamCast yang dipakai).",
               step=1)

    # 2. Kolom wajib -----------------------------------------------------------
    missing_cols = [c for c in (cfg.DATE_COL, cfg.VALUE_COL) if c not in raw.columns]
    if missing_cols:
        report.add("Kolom wajib", GAGAL,
                   f"Kolom {missing_cols} tidak ditemukan. Kolom yang ada: {list(raw.columns)}.",
                   step=2)
        return None, report
    report.add("Kolom wajib", LOLOS,
               f"Kolom {cfg.DATE_COL} dan {cfg.VALUE_COL} tersedia.", step=2)

    df = raw[[cfg.DATE_COL, cfg.VALUE_COL]].copy()
    if df.empty:
        report.add("Isi data", GAGAL, "Sheet tidak berisi baris data.", step=2)
        return None, report

    # 3. Tipe datetime ---------------------------------------------------------
    dates = pd.to_datetime(df[cfg.DATE_COL], errors="coerce")
    bad_date_mask = dates.isna() & df[cfg.DATE_COL].notna()
    if bad_date_mask.any():
        contoh = df.loc[bad_date_mask, cfg.DATE_COL].astype(str).tolist()
        report.add("Tipe tanggal (datetime)", GAGAL,
                   f"{int(bad_date_mask.sum())} nilai tanggal tidak dapat dikenali, "
                   f"contoh: {_sample(contoh)}.", step=3)
    else:
        report.add("Tipe tanggal (datetime)", LOLOS,
                   "Seluruh nilai pada kolom Tanggal berhasil diubah menjadi datetime.", step=3)
    has_time = dates.notna() & (dates != dates.dt.normalize())
    if has_time.any():
        report.add("Komponen jam pada tanggal", PERINGATAN,
                   "Sebagian tanggal memiliki komponen jam; dinormalkan ke tengah malam "
                   "(nilai streaming tidak diubah).", step=3)
    dates = dates.dt.normalize()

    # 6. Nilai kosong ----------------------------------------------------------
    vals = pd.to_numeric(df[cfg.VALUE_COL], errors="coerce")
    non_numeric = vals.isna() & df[cfg.VALUE_COL].notna()
    empty_mask = df[cfg.DATE_COL].isna() | df[cfg.VALUE_COL].isna()
    if empty_mask.any():
        baris = (empty_mask[empty_mask].index + 2).tolist()      # +2: header + indeks 1-based
        report.add("Nilai kosong", GAGAL,
                   f"{int(empty_mask.sum())} baris memiliki nilai kosong "
                   f"(baris Excel ke-{_sample(baris)}). Lengkapi data pada Excel; "
                   "aplikasi tidak mengisi nilai kosong secara otomatis.", step=6)
    else:
        report.add("Nilai kosong", LOLOS, "Tidak ada nilai kosong pada kedua kolom.", step=6)

    # 8. Nilai streaming tidak valid ------------------------------------------
    problems = []
    status8 = LOLOS
    if non_numeric.any():
        contoh = df.loc[non_numeric, cfg.VALUE_COL].astype(str).tolist()
        problems.append(f"{int(non_numeric.sum())} nilai bukan angka (contoh: {_sample(contoh)})")
        status8 = GAGAL
    finite_vals = vals.dropna()
    if np.isinf(finite_vals).any():
        problems.append("terdapat nilai tak hingga (inf)")
        status8 = GAGAL
    if (finite_vals < 0).any():
        problems.append(f"{int((finite_vals < 0).sum())} nilai negatif")
        status8 = GAGAL
    if (finite_vals == 0).any():
        problems.append(f"{int((finite_vals == 0).sum())} nilai nol "
                        "(model multiplikatif tidak dapat dipakai)")
        status8 = PERINGATAN if status8 == LOLOS else status8
    if len(finite_vals) and not np.allclose(finite_vals, np.round(finite_vals)):
        problems.append("terdapat nilai desimal padahal streaming adalah data hitungan")
        status8 = PERINGATAN if status8 == LOLOS else status8
    report.add("Nilai streaming valid", status8,
               ("; ".join(problems) + ".") if problems
               else "Seluruh nilai berupa bilangan bulat positif.", step=8)

    valid = dates.notna() & vals.notna() & np.isfinite(vals.astype(float))
    d_all = dates[dates.notna()]                    # pemeriksaan tanggal hanya melihat kolom Tanggal
    if int(valid.sum()) == 0 or d_all.empty:
        report.add("Data yang dapat diproses", GAGAL, "Tidak ada baris yang valid.", step=8)
        return None, report

    # 7. Tanggal duplikat ------------------------------------------------------
    dup = d_all.duplicated(keep=False)
    if dup.any():
        report.add("Tanggal duplikat", GAGAL,
                   f"{int(d_all.duplicated().sum())} tanggal muncul lebih dari sekali, "
                   f"contoh: {_sample([fmt_date(x) for x in d_all[dup].unique()])}. "
                   "Hapus atau gabungkan baris duplikat pada Excel.", step=7)
    else:
        report.add("Tanggal duplikat", LOLOS, "Tidak ada tanggal duplikat.", step=7)

    # 4. Urutan tanggal --------------------------------------------------------
    if d_all.is_monotonic_increasing:
        report.add("Urutan tanggal", LOLOS, "Data sudah terurut dari tanggal terawal.", step=4)
    else:
        report.add("Urutan tanggal", PERINGATAN,
                   "Data tidak terurut; diurutkan berdasarkan tanggal (nilai tidak diubah).",
                   step=4)

    # 5. Frekuensi harian ------------------------------------------------------
    full = pd.date_range(d_all.min(), d_all.max(), freq="D")
    missing_dates = full.difference(pd.DatetimeIndex(d_all.unique()))
    if len(missing_dates):
        report.add("Frekuensi harian", GAGAL,
                   f"{len(missing_dates)} tanggal hilang di antara {fmt_date(full[0])} dan "
                   f"{fmt_date(full[-1])}, contoh: "
                   f"{_sample([fmt_date(x) for x in missing_dates])}. "
                   "Model deret waktu membutuhkan data harian yang lengkap.", step=5)
    else:
        report.add("Frekuensi harian", LOLOS,
                   f"Data harian lengkap: {len(full)} hari berurutan tanpa tanggal yang hilang.",
                   step=5)

    # 9. Jumlah observasi ------------------------------------------------------
    n_obs = int(valid.sum())
    if n_obs < 60:
        report.add("Jumlah observasi", GAGAL,
                   f"Hanya {n_obs} observasi valid; minimal 60 observasi diperlukan.", step=9)
    elif n_obs != cfg.EXPECTED_N_OBS:
        report.add("Jumlah observasi", PERINGATAN,
                   f"{n_obs} observasi valid, berbeda dari {cfg.EXPECTED_N_OBS} pada instruksi proyek.",
                   step=9)
    else:
        report.add("Jumlah observasi", LOLOS,
                   f"{n_obs} observasi, sesuai instruksi proyek "
                   f"({fmt_date(d_all.min())} s.d. {fmt_date(d_all.max())}).", step=9)

    # 10. Pesan kesalahan yang jelas -> disampaikan melalui DataReport ----------
    if not report.ok:
        return None, report

    d_valid, v_valid = dates[valid], vals[valid]
    order = np.argsort(d_valid.values, kind="stable")
    series = pd.Series(v_valid.values[order].astype(float),
                       index=pd.DatetimeIndex(d_valid.values[order], name=cfg.DATE_COL),
                       name=cfg.VALUE_COL)
    series = series.asfreq("D")           # aman: tidak ada tanggal hilang/duplikat
    return series, report


# --------------------------------------------------------------------------- #
# Statistik deskriptif
# --------------------------------------------------------------------------- #
def describe_series(series: pd.Series) -> dict:
    """Ringkasan statistik (simpangan baku sampel, ddof=1)."""
    s = series.astype(float)
    return {
        "n": int(s.size),
        "start": s.index.min(),
        "end": s.index.max(),
        "min": float(s.min()),
        "date_min": s.idxmin(),
        "max": float(s.max()),
        "date_max": s.idxmax(),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std(ddof=1)),
        "skew": float(s.skew()),
    }


# --------------------------------------------------------------------------- #
# Pembagian training / testing (time series split)
# --------------------------------------------------------------------------- #
@dataclass
class SplitInfo:
    train: pd.Series
    test: pd.Series
    train_frac_requested: float
    notes: list = field(default_factory=list)

    @property
    def n_train(self) -> int:
        return int(self.train.size)

    @property
    def n_test(self) -> int:
        return int(self.test.size)

    @property
    def train_frac_effective(self) -> float:
        return self.n_train / (self.n_train + self.n_test)

    @property
    def train_range(self):
        return self.train.index[0], self.train.index[-1]

    @property
    def test_range(self):
        return self.test.index[0], self.test.index[-1]


def time_series_split(series: pd.Series, train_frac: float = cfg.TRAIN_FRACTION,
                      min_train: int = 30, min_test: int = 7) -> SplitInfo:
    """Bagi data secara berurutan: bagian awal untuk training, bagian akhir untuk testing.

    Data tidak diacak; seluruh tanggal testing berada setelah tanggal training
    terakhir. Proporsi yang tidak layak otomatis disesuaikan (dan dicatat).
    """
    if not 0 < float(train_frac) < 1:
        raise ValueError("Proporsi training harus berada di antara 0 dan 1.")
    n = len(series)
    if n < min_train + min_test:
        raise ValueError(f"Data terlalu pendek untuk dibagi ({n} observasi).")
    n_train = int(round(n * float(train_frac)))
    notes = []
    lo, hi = min_train, n - min_test
    if n_train < lo:
        n_train = lo
        notes.append(f"Proporsi training dinaikkan agar training minimal {min_train} observasi.")
    if n_train > hi:
        n_train = hi
        notes.append(f"Proporsi training diturunkan agar testing minimal {min_test} observasi.")
    train = series.iloc[:n_train]
    test = series.iloc[n_train:]
    if not train.index.max() < test.index.min():
        raise ValueError("Urutan waktu training/testing tidak valid (indeks tidak terurut).")
    return SplitInfo(train=train, test=test, train_frac_requested=float(train_frac), notes=notes)
