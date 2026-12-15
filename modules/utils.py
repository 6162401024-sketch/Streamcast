"""Fungsi bantu: format angka/tanggal gaya Indonesia dan ekspor data."""
from __future__ import annotations

import io
import math
from typing import Mapping

import numpy as np
import pandas as pd

from . import config as cfg


def _is_missing(x) -> bool:
    if x is None:
        return True
    try:
        return bool(np.isnan(x)) or bool(np.isinf(x))
    except TypeError:
        return False


def fmt_num(x, decimals: int = 0) -> str:
    """Format angka gaya Indonesia: titik sebagai pemisah ribuan, koma desimal."""
    if _is_missing(x):
        return "-"
    s = f"{float(x):,.{decimals}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_pct(x, decimals: int = 2, signed: bool = False) -> str:
    if _is_missing(x):
        return "-"
    s = fmt_num(x, decimals)
    if signed and float(x) > 0:
        s = "+" + s
    return s + "%"


def fmt_signed(x, decimals: int = 0) -> str:
    if _is_missing(x):
        return "-"
    s = fmt_num(x, decimals)
    return ("+" + s) if float(x) > 0 else s


def fmt_p(p) -> str:
    """Format p-value: '< 0,001' untuk nilai sangat kecil."""
    if _is_missing(p):
        return "-"
    return "< 0,001" if float(p) < 0.001 else fmt_num(p, 4)


def fmt_date(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {cfg.MONTH_ABBR[ts.month - 1]} {ts.year}"


def fmt_date_range(start, end) -> str:
    return f"{fmt_date(start)} s.d. {fmt_date(end)}"


def safe_div(a, b, default=float("nan")):
    try:
        if b == 0 or _is_missing(a) or _is_missing(b):
            return default
        return a / b
    except Exception:
        return default


def df_to_csv_bytes(df: pd.DataFrame, index: bool = True) -> bytes:
    """CSV UTF-8 tanpa BOM agar bisa dibaca ulang dengan pandas tanpa kolom aneh."""
    return df.to_csv(index=index).encode("utf-8")


def df_to_excel_bytes(sheets: Mapping[str, pd.DataFrame], index: bool = True) -> bytes:
    """Tulis satu atau beberapa DataFrame ke berkas Excel (.xlsx) di memori."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=str(name)[:31], index=index)
    return buf.getvalue()


def plural_hari(n: int) -> str:
    return f"{int(n)} hari"


def is_int_like(x) -> bool:
    """True bila x adalah bilangan bulat (int/np.integer/float tanpa pecahan), bukan bool."""
    if isinstance(x, (bool, np.bool_)):
        return False
    if isinstance(x, (int, np.integer)):
        return True
    if isinstance(x, (float, np.floating)):
        return math.isfinite(x) and float(x).is_integer()
    return False
