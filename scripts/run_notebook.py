"""Jalankan notebook kelompok dari awal sampai akhir untuk memastikan jalan.

Notebook dieksekusi di kernel terpisah sehingga variabel state tidak bocor ke
proses pemanggil. Semua sel harus selesai tanpa galat.

Jalankan:
    python scripts/run_notebook.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb"


def main() -> int:
    import nbformat
    from nbclient import NotebookClient

    if not NOTEBOOK.exists():
        print(f"Notebook tidak ditemukan: {NOTEBOOK}")
        return 1

    nb = nbformat.read(NOTEBOOK, as_version=4)
    jumlah = len(nb.cells)
    print(f"Menjalankan {NOTEBOOK.name} ({jumlah} sel) ...")

    klien = NotebookClient(
        nb,
        timeout=1800,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    try:
        klien.execute()
    except Exception as exc:  # noqa: BLE001
        print(f"\nGAGAL: notebook gagal dijalankan.\n{exc}")
        return 1

    galat = [
        (i, out.get("ename"), "".join(out.get("traceback", []))[-800:])
        for i, sel in enumerate(nb.cells)
        for out in sel.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    if galat:
        print(f"\nGAGAL: {len(galat)} sel menghasilkan error.")
        for i, ename, tb in galat:
            print(f"  sel {i}: {ename}\n{tb}")
        return 1

    print(f"\n[OK] Semua {jumlah} sel selesai tanpa galat.")

    # Sel terakhir biasanya menampilkan ringkasan; tampilkan agar terlihat.
    for sel in reversed(nb.cells):
        keluaran = [
            "".join(o.get("text", []))
            for o in sel.get("outputs", [])
            if o.get("output_type") == "stream"
        ]
        if keluaran:
            isi = "".join(keluaran).strip()
            if isi:
                print("\n--- keluaran sel terakhir ---")
                print(isi[-1500:])
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
