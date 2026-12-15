"""Pengujian browser opsional (Playwright + Chromium). Dilewati otomatis bila tidak tersedia.

Memeriksa perilaku yang hanya dapat diamati di browser sungguhan: parameter tetap tersimpan saat
berpindah menu, serta unggahan file Excel yang rusak ditangani dengan pesan jelas.
Persiapan:  pip install playwright && playwright install chromium
"""
import io
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pw = pytest.importorskip("playwright.sync_api")
ROOT = Path(__file__).resolve().parent.parent

if os.name != "posix":
    pytest.skip("Tes browser dirancang untuk Linux/macOS", allow_module_level=True)


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port",
         str(port), "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, preexec_fn=os.setsid)
    try:
        for _ in range(80):
            try:
                if urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1).read() == b"ok":
                    break
            except Exception:
                time.sleep(0.5)
        else:
            pytest.skip("Server Streamlit tidak dapat dijalankan")
        yield port
    finally:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)


@pytest.fixture(scope="module")
def page(server):
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:  # Chromium belum dipasang
            pytest.skip(f"Chromium tidak tersedia: {exc}")
        pg = browser.new_page(viewport={"width": 1400, "height": 950})
        pg.goto(f"http://localhost:{server}", wait_until="networkidle")
        pg.wait_for_timeout(2500)
        yield pg
        browser.close()


def goto(pg, menu):
    pg.locator("section[data-testid='stSidebar']").get_by_text(menu, exact=True).first.click()
    pg.wait_for_timeout(2200)


def test_parameter_tetap_tersimpan_saat_pindah_menu(page):
    goto(page, "Simulator")
    mu = page.get_by_label("Nilai dasar streaming (μ)")
    mu.fill("15000")
    mu.press("Enter")
    page.wait_for_timeout(1500)
    for menu in ("Dashboard", "Analisis Data Aktual", "Simulator"):
        goto(page, menu)
    assert page.get_by_label("Nilai dasar streaming (μ)").input_value() == "15000.0"
    assert page.locator("[data-testid='stException']").count() == 0


def test_setiap_menu_tanpa_kotak_exception(page):
    for menu in ["Dashboard", "Analisis Data Aktual", "Pemodelan dan Peramalan", "Simulator",
                 "Perbandingan Model dan Skenario", "Tentang Aplikasi"]:
        goto(page, menu)
        assert page.locator("[data-testid='stException']").count() == 0, menu


def test_unggah_file_rusak_menampilkan_pesan_dan_menu_lain_tetap_berfungsi(page, tmp_path):
    raw = pd.read_excel(ROOT / "data" / "dataset_proyek.xlsx", sheet_name="StreamCast")
    rusak = raw.drop(index=[10, 11, 12]).reset_index(drop=True)
    rusak.loc[5, "Jumlah_Streaming"] = -10
    f = tmp_path / "rusak.xlsx"
    with pd.ExcelWriter(f, engine="openpyxl") as w:
        rusak.to_excel(w, sheet_name="StreamCast", index=False)
    page.locator("section[data-testid='stSidebar']").get_by_text("Sumber data", exact=True).first.click()
    page.locator("input[type='file']").set_input_files(str(f))
    page.wait_for_timeout(3500)
    goto(page, "Dashboard")
    teks = page.locator("body").inner_text()
    assert "Data aktual tidak dapat diproses" in teks and "tanggal hilang" in teks
    assert page.locator("[data-testid='stException']").count() == 0
    goto(page, "Simulator")
    assert page.get_by_text("1. Pilih skenario").count() > 0
    page.get_by_role("button", name="Generate Data").click()
    page.wait_for_timeout(3000)
    assert page.get_by_text("4. Hasil simulasi").count() > 0
    assert page.locator("[data-testid='stException']").count() == 0
