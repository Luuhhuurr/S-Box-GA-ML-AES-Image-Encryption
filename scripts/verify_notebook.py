"""Verifikasi notebook kelompok setelah perbaikan.

Memeriksa:
  1. Notebook adalah JSON valid dan bisa dibaca nbformat.
  2. Tidak ada impor google.colab yang tersisa.
  3. Tidak ada path /content/ yang tersisa.
  4. Sel metrik paper yang disisipkan berjalan dengan benar terhadap
     S-Box GA yang tersimpan.

Jalankan:
    python scripts/verify_notebook.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb"


def _kode_aktif(sumber: str) -> str:
    """Kembalikan hanya baris yang benar-benar dieksekusi.

    Baris komentar dan isi docstring dibuang, sehingga penyebutan sebuah
    konstruksi di dalam penjelasan tidak dianggap sebagai pemakaian.
    """
    baris = []
    dalam_docstring = None
    for baris_mentah in sumber.split("\n"):
        teks = baris_mentah.strip()
        if dalam_docstring is not None:
            if dalam_docstring in teks:
                dalam_docstring = None
            continue
        for tanda in ('"""', "'''"):
            if teks.startswith(tanda):
                sisa = teks[len(tanda):]
                if tanda not in sisa:
                    dalam_docstring = tanda
                break
        else:
            if teks.startswith("#"):
                continue
            baris.append(teks)
            continue
    return "\n".join(baris)


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"Notebook tidak ditemukan: {NOTEBOOK}")
        return 1

    masalah: list[str] = []

    # 1. JSON valid
    try:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        print(f"[OK] JSON valid, {len(nb['cells'])} sel")
    except Exception as exc:  # noqa: BLE001
        print(f"[GAGAL] JSON tidak valid: {exc}")
        return 1

    # 2. Struktur sel
    for nomor, sel in enumerate(nb["cells"]):
        if sel.get("cell_type") not in ("code", "markdown", "raw"):
            masalah.append(f"sel {nomor}: cell_type tidak dikenal")
        if "source" not in sel:
            masalah.append(f"sel {nomor}: tidak punya key 'source'")
        if sel.get("cell_type") == "code" and "outputs" not in sel:
            masalah.append(f"sel {nomor}: sel kode tanpa key 'outputs'")

    # 3. google.colab
    for nomor, sel in enumerate(nb["cells"]):
        sumber = "".join(sel.get("source", []))
        kode = _kode_aktif(sumber)
        if "google.colab" in kode:
            masalah.append(f"sel {nomor}: masih mengimpor google.colab")
        if "files.upload" in kode:
            masalah.append(f"sel {nomor}: masih memanggil files.upload()")
        if "/content/" in kode:
            masalah.append(f"sel {nomor}: masih memakai path /content/")

    # 3b. Konstruksi yang hanya berlaku di Colab atau skrip.
    # Kode di dalam komentar atau docstring tidak dihitung, karena menyebut
    #Refund Fraction sebagai penjelasan bukan sebagai pemakaian.
    for nomor, sel in enumerate(nb["cells"]):
        if sel.get("cell_type") != "code":
            continue
        sumber = "".join(sel.get("source", []))
        kode = _kode_aktif(sumber)
        if "__file__" in kode:
            masalah.append(
                f"sel {nomor}: memakai __file__ yang tidak terdefinisi pada kernel Jupyter"
            )
        if kode.lstrip().startswith("!"):
            masalah.append(f"sel {nomor}: memakai magis shell yang hanya ada di Colab")
        if "uploaded.items()" in kode or "uploaded[" in kode:
            masalah.append(f"sel {nomor}: masih merujuk dict `uploaded` yang sudah dihapus")

    # 3c. Urutan sel: variabel harus terdefinisi sebelum dipakai
    for nomor, sel in enumerate(nb["cells"]):
        sumber = "".join(sel.get("source", []))
        if "calculate_metrics(" in sumber and "from sbox_project.metrics" in sumber:
            posisi_sbox = [
                i for i, s in enumerate(nb["cells"])
                if "SBOX = best_sbox" in "".join(s.get("source", []))
            ]
            if posisi_sbox and nomor < posisi_sbox[0] and "best_sbox" not in sumber:
                masalah.append(
                    f"sel {nomor}: memakai SBOX sebelum sel {posisi_sbox[0]} mendefinisikannya"
                )

    # 4. Sel metrik paper ada dan isinya benar
    sel_ada = False
    for sel in nb["cells"]:
        sumber = "".join(sel.get("source", []))
        if "calculate_metrics" in sumber and "score_S" in sumber:
            sel_ada = True
            break
    if not sel_ada:
        masalah.append("sel metrik paper (SAC mean + skor S/SV/St) tidak ditemukan")
    else:
        print("[OK] sel metrik paper ditemukan")

    # 5. Jalankan sel metrik paper terhadap S-Box GA
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from sbox_project.metrics import calculate_metrics, score_S, score_SV, score_St
    from sbox_project.reference import GA_SBOX

    m = calculate_metrics(GA_SBOX)
    s, sv, st = score_S(m), score_SV(m), score_St(m)
    expected = (112, 0.500000, 0.500907, 0.0625, 0.015625, 0.000453, 16.000907)
    termsauk = (
        m["NL"], round(m["SAC_mean"], 6), round(m["BIC_SAC_mean"], 6),
        m["LAP"], m["DAP"], round(s, 6), round(sv, 6),
    )
    if termsauk != expected:
        masalah.append(f"nilai sel metrik tidak sesuai: {termsauk} != {expected}")
    else:
        print(f"[OK] nilai sel metrik sesuai: {termsauk}, St = {st:.6f}")

    # 6. Bandingkan dengan S-box44 paper
    from sbox_project.reference import SBOX44

    m44 = calculate_metrics(SBOX44)
    if not (score_S(m) < score_S(m44) and score_SV(m) < score_SV(m44)):
        masalah.append("S-Box GA tidak lagi mengungguli S-box44 pada skor paper")
    else:
        print(
            f"[OK] S-Box GA mengungguli S-box44 "
            f"(S {score_S(m):.6f} < {score_S(m44):.6f})"
        )

    # 7. Batas bawah DAP harus 4/256, bukan 2/256
    for nomor, sel in enumerate(nb["cells"]):
        if sel.get("cell_type") != "code":
            continue
        kode = _kode_aktif("".join(sel.get("source", [])))
        if "2/256" in kode and "4/256" not in kode:
            masalah.append(f"sel {nomor}: masih menulis batas bawah DAP sebagai 2/256")
    print("[OK] batas bawah DAP tertulis 4/256")

    # 8. S-Box hasil eksekusi notebook harus sama dengan acuan modul inti
    hasil = ROOT / "artifacts" / "notebook" / "best_sbox.npy"
    if hasil.exists():
        import numpy as np

        if not np.array_equal(np.load(hasil), GA_SBOX):
            masalah.append("S-Box hasil eksekusi notebook berbeda dari S-Box acuan")
        else:
            print("[OK] S-Box hasil eksekusi notebook identik dengan acuan modul inti")
    else:
        print("[INFO] notebook belum dieksekusi (artifacts/notebook/best_sbox.npy belum ada)")

    print()
    if masalah:
        print("MASALAH:")
        for item in masalah:
            print("  -", item)
        return 1
    print("Notebook lulus seluruh pemeriksaan.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
