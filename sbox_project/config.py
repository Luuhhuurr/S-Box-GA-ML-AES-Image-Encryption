"""Konfigurasi dan lokasi folder proyek."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
TABLES_DIR = ARTIFACTS_DIR / "tables"

#: Nama berkas keluaran yang jadi sumber kebenaran tunggal bagi app dan PDF.
SBOX_NPY = ARTIFACTS_DIR / "sbox.npy"
SBOX_METRICS_JSON = ARTIFACTS_DIR / "sbox_metrics.json"
COMPARISON_CSV = TABLES_DIR / "sbox_comparison.csv"
IMAGE_METRICS_CSV = TABLES_DIR / "image_metrics.csv"
MODE_COMPARISON_CSV = TABLES_DIR / "mode_comparison.csv"
ABLATION_CSV = TABLES_DIR / "ablation.csv"
CONVERGENCE_CSV = TABLES_DIR / "convergence.csv"
REPORT_PDF = ARTIFACTS_DIR / "laporan_sbox_aes.pdf"


def ensure_dirs() -> None:
    """Buat folder keluaran bila belum ada."""
    for folder in (DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR, TABLES_DIR):
        folder.mkdir(parents=True, exist_ok=True)
