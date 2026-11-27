"""Uji aplikasi Streamlit secara headless memakai AppTest.

AppTest menjalankan app.py sungguhan tanpa browser, sehingga galat pada
kode app (bukan hanya pada impor) akan tertangkap.

Jalankan:
    python scripts/test_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parent.parent / "app.py"


def periksa(tab_label: str, tab) -> list[str]:
    """Kumpulkan pesan galat dari satu tab."""
    galat = []
    for exc in tab.exception:
        galat.append(f"[{tab_label}] EXCEPTION: {exc.value}")
    return galat


def main() -> int:
    print(f"Menjalankan {APP.name} via AppTest ...")
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()

    masalah: list[str] = []

    if at.exception:
        for exc in at.exception:
            masalah.append(f"EXCEPTION tingkat aplikasi: {exc.value}")
    else:
        print("  tidak ada exception tingkat aplikasi")

    # Isi tiap tab
    for label, tab in [
        ("Beranda", at.tabs[0] if len(at.tabs) else None),
        ("Pengujian S-Box", at.tabs[2] if len(at.tabs) > 2 else None),
        ("Enkripsi Citra", at.tabs[3] if len(at.tabs) > 3 else None),
        ("Laporan", at.tabs[4] if len(at.tabs) > 4 else None),
    ]:
        if tab is None:
            masalah.append(f"tab {label} tidak ditemukan")
            continue
        masalah.extend(periksa(label, tab))
        print(f"  tab {label}: ok")

    # Ringkasan elemen yang ditampilkan
    print(f"\n  metric ditampilkan : {len(at.metric)}")
    print(f"  dataframe ditampilkan: {len(at.dataframe)}")
    print(f"  markdown ditampilkan : {len(at.markdown)}")
    print(f"  tab                    : {len(at.tabs)}")
    print(f"  selectbox              : {len(at.selectbox)}")

    # Cek isi tab Enkripsi Citra: ciphertext harus kembali ke citra asli
    pesan = " ".join(s.value for s in at.success) + " " + " ".join(
        s.value for s in at.error
    )
    if "Dekripsi berhasil" in pesan:
        print("  dekripsi pada citra: BERHASIL")
    elif "Dekripsi GAGAL" in pesan:
        masalah.append("dekripsi citra GAGAL di tab Enkripsi")
    else:
        masalah.append("pesan status dekripsi tidak ditemukan di app")

    # Cek tab Laporan: tombol unduh PDF harus ada bila PDF sudah dibuat
    if len(at.tabs) > 4:
        tab = at.tabs[4]
        if not tab.button and not tab.download_button:
            print("  tab Laporan: tombol unduh belum tampil (PDF belum dibuat)")

    print()
    if masalah:
        print("MASALAH:")
        for item in masalah:
            print("  -", item)
        return 1
    print("Semua pemeriksaan lulus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
