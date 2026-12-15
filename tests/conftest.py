"""Konfigurasi pytest: pastikan paket proyek dapat diimpor dari folder tests."""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")
