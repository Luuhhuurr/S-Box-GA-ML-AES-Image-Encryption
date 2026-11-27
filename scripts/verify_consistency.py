"""Verifikasi konsistensi: angka di PDF harus sama dengan angka di artifacts/.

PDF dan aplikasi Streamlit membaca berkas yang sama di artifacts/, sehingga
keluaran keduanya tidak mungkin berbeda. Pemeriksaan ini memastikan isi PDF
memang memuat angka yang ada di tabel.

Jalankan:
    python scripts/verify_consistency.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd

from sbox_project import config

MASALAH: list[str] = []


def cek(kondisi: bool, pesan: str) -> None:
    if kondisi:
        print(f"  [OK] {pesan}")
    else:
        print(f"  [GAGAL] {pesan}")
        MASALAH.append(pesan)


def teks_pdf() -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(config.REPORT_PDF))
    return "\n".join(page.extract_text() for page in reader.pages)


POLA_CJK = re.compile(
    "["
    + chr(0x4E00) + "-" + chr(0x9FFF)
    + chr(0x3040) + "-" + chr(0x30FF)
    + chr(0x0600) + "-" + chr(0x06FF)
    + chr(0xFFFD)
    + "]"
)


def cek_teks_bersih(teks: str, label: str) -> None:
    """Pastikan tidak ada karakter rusak yang bocor ke teks keluaran."""
    rusak = [
        (nomor, baris.strip()[:90])
        for nomor, baris in enumerate(teks.split("\n"), 1)
        if POLA_CJK.search(baris)
    ]
    cek(not rusak, f"{label} bebas karakter rusak ({len(rusak)} temuan)")
    for nomor, baris in rusak[:5]:
        print(f"      baris {nomor}: {baris}")


def cek_tabel_teks(teks: str, label: str, nilai: str) -> None:
    """Nilai harus muncul di teks PDF (tanpa memperhatikan spasi hasil ekstraksi)."""
    dirapikan = teks.replace(" ", "")
    cek(nilai.replace(" ", "") in dirapikan, f"{label} = {nilai} ada di PDF")


def main() -> int:
    if not config.REPORT_PDF.exists():
        print("PDF belum dibuat. Jalankan scripts/run_experiments.py --stage report")
        return 1

    teks = teks_pdf()
    print(f"PDF: {config.REPORT_PDF.name}, {len(teks.splitlines())} baris teks\n")

    # --- 1. Tabel perbandingan S-Box ---
    print("1. Tabel perbandingan S-Box")
    perbandingan = pd.read_csv(config.COMPARISON_CSV)
    for _, baris in perbandingan.iterrows():
        cek(
            baris["S-Box"] in teks,
            f"nama S-Box '{baris['S-Box']}' ada di PDF",
        )
        cek_tabel_teks(teks, f"  SAC mean ({baris['S-Box']})", f"{baris['SAC (mean)']:.6f}")
        cek_tabel_teks(
            teks,
            f"  BIC-SAC mean ({baris['S-Box']})",
            f"{baris['BIC-SAC (mean)']:.6f}",
        )
        cek_tabel_teks(teks, f"  skor S ({baris['S-Box']})", f"{baris['S']:.6f}")
        cek_tabel_teks(teks, f"  skor SV ({baris['S-Box']})", f"{baris['SV']:.6f}")
        cek_tabel_teks(teks, f"  skor St ({baris['S-Box']})", f"{baris['St']:.6f}")

    # --- 2. Tabel metrik citra ---
    print("\n2. Tabel metrik enkripsi citra")
    citra = pd.read_csv(config.IMAGE_METRICS_CSV)
    dual = citra[citra["Mode"] == "cbc_dual"]
    for _, baris in dual.iterrows():
        cek(baris["Gambar"] in teks, f"nama citra '{baris['Gambar']}' ada di PDF")
        cek_tabel_teks(
            teks,
            f"  entropi cipher ({baris['Gambar']})",
            f"{baris['Entropi cipher']:.6f}",
        )
        cek_tabel_teks(
            teks,
            f"  NPCR/px ({baris['Gambar']})",
            f"{baris['NPCR (%) per-piksel']:.4f}",
        )
        cek_tabel_teks(
            teks,
            f"  UACI/px ({baris['Gambar']})",
            f"{baris['UACI (%) per-piksel']:.4f}",
        )
    cek(
        bool(dual["Dekripsi identik"].all()),
        "dekripsi identik bit-per-bit untuk semua citra (mode cbc_dual)",
    )

    # --- 3. Tabel mode chaining ---
    print("\n3. Tabel perbandingan mode chaining")
    mode = pd.read_csv(config.MODE_COMPARISON_CSV)
    for _, baris in mode.iterrows():
        cek_tabel_teks(
            teks,
            f"  NPCR CBC standar ({baris['Gambar']})",
            f"{baris['NPCR CBC (%)']:.4f}",
        )

    # --- 4. Tabel ablasi ---
    print("\n4. Tabel ablasi GA vs GA+ML")
    ablasi = pd.read_csv(config.ABLATION_CSV)
    for nama in ablasi["Varian"].unique():
        cek(nama in teks, f"varian '{nama}' ada di PDF")
    polos = ablasi[ablasi["Varian"] == "GA polos"]["SAC deviasi"].mean()
    terbaik = ablasi[ablasi["Varian"] != "GA polos"].groupby("Varian")["SAC deviasi"].mean()
    if len(terbaik):
        nama_terbaik = terbaik.idxmin()
        cek(
            terbaik.min() < polos,
            f"varian '{nama_terbaik}' ({terbaik.min():.6f}) lebih baik dari GA polos ({polos:.6f})",
        )
        cek_tabel_teks(teks, "  deviasi SAC varian terbaik", f"{terbaik.min():.6f}")

    # --- 5. Konsistensi dengan modul inti ---
    print("\n5. Konsistensi dengan modul inti")
    from sbox_project.metrics import calculate_metrics, score_S, score_SV, score_St
    from sbox_project.reference import GA_SBOX

    metrics = calculate_metrics(GA_SBOX)
    cek(
        abs(score_S(metrics) - 0.000453) < 1e-5,
        f"skor S S-Box GA = {score_S(metrics):.6f} (harus ~0.000453)",
    )
    cek(
        abs(score_SV(metrics) - 16.000907) < 1e-5,
        f"skor SV S-Box GA = {score_SV(metrics):.6f} (harus ~16.000907)",
    )
    cek(
        abs(score_St(metrics) - 37.513172) < 1e-5,
        f"skor St S-Box GA = {score_St(metrics):.6f} (harus ~37.513172)",
    )

    # --- 6. Nilai acuan paper harus muncul ---
    print("\n6. Nilai acuan dari paper")
    for label, nilai in [
        ("S-box44 SAC mean", "0.500732"),
        ("S-box44 BIC-SAC mean", "0.502372"),
        ("S-box44 skor S", "0.001552"),
        ("S-box44 skor SV", "16.003104"),
        ("AES S-Box SAC mean", "0.504883"),
        ("batas bawah DAP", "4/256"),
    ]:
        cek_tabel_teks(teks, label, nilai)

    # --- 7. Teks keluaran bebas karakter rusak ---
    print("\n7. Kebersihan teks keluaran")
    cek_teks_bersih(teks, "PDF")

    notebook = config.PROJECT_ROOT / "Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb"
    if notebook.exists():
        nb = json.loads(notebook.read_text(encoding="utf-8"))
        sumber_nb = "\n".join(
            "".join(sel.get("source", [])) for sel in nb.get("cells", [])
        )
        cek_teks_bersih(sumber_nb, "notebook")
    else:
        cek(False, "notebook kelompok tidak ditemukan")

    print()
    if MASALAH:
        print(f"Total masalah: {len(MASALAH)}")
        for item in MASALAH:
            print("  -", item)
        return 1
    print("Seluruh angka konsisten antara artifacts/, modul inti, dan PDF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
