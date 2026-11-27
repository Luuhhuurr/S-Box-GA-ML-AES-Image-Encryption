"""Perbaiki notebook kelompok agar jalan di luar Colab.

Perubahan:
  1. Hapus `from google.colab import files` dan mekanisme unduh Colab.
  2. Ganti OUTPUT_DIR berbasis /content dengan path lokal lintas-platform.
  3. Tambah pengujian metrik dalam satuan mean (sesuai paper) plus skor S, SV, St.
  4. Koreksi catatan batas bawah DAP dari 2/256 ke 4/256.
  5. Tambahkan catatan konvensi NPCR per-byte vs per-piksel.

Berkas notebook dibaca dan ditulis sebagai UTF-8.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"b:/Data/Project Kriptografi")
NOTEBOOK = ROOT / "Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb"

SEL_TAMBAH_METRIK = '''# =====================================================================
# SEL TAMBAHAN: metrik dalam satuan MEAN (sesuai paper) + skor S, SV, St
# ---------------------------------------------------------------
# Notebook ini melaporkan SAC dan BIC-SAC sebagai DEVIASI dari 0.5, yaitu
# rata-rata |nilai - 0.5|. Paper acuan (Alamsyah et al.) justru melaporkan
# NILAI MEAN matriks SAC dan rata-rata 224 nilai BIC-SAC, yang idealnya 0.5.
# Dua satuan ini TIDAK boleh dibandingkan langsung.
#
# Sel ini menambahkan satuan mean dan tiga skor paper supaya tabel
# perbandingan dengan S-box44 bisa dibuat.
# =====================================================================
from sbox_project.metrics import calculate_metrics, score_S, score_SV, score_St

_metrik_paper = calculate_metrics(SBOX)

print("== Metrik S-Box dalam satuan paper (mean) ==")
print(f"NL       : {_metrik_paper['NL']}")
print(f"BIC-NL   : {_metrik_paper['BIC_NL']}")
print(f"SAC mean : {_metrik_paper['SAC_mean']:.6f}   (ideal 0.5)")
print(f"BIC-SAC  : {_metrik_paper['BIC_SAC_mean']:.6f}   (ideal 0.5)")
print(f"LAP      : {_metrik_paper['LAP']}")
print(f"DAP      : {_metrik_paper['DAP']}")
print()
print(f"Skor S  : {score_S(_metrik_paper):.6f}   (Eq. 9)")
print(f"Skor SV : {score_SV(_metrik_paper):.6f}  (Eq. 20)")
print(f"Skor St : {score_St(_metrik_paper):.6f}  (Eq. 15/16)")
print()
print("Untuk S-box44 pada paper acuan: SAC 0.50073, BIC-SAC 0.50237,")
print("S = 0.00155, SV = 16.003104, St = 37.513538.")
print("Batas bawah DAP untuk permutasi 8-bit adalah 4/256 = 0.015625,")
print("bukan 2/256 seperti tertulis pada catatan sebelumnya.")
'''

SEL_CATATAN_NPCR = '''# =====================================================================
# CATATAN KONVENSI NPCR
# ---------------------------------------------------------------
# NPCR pada notebook ini dihitung PER-BYTE: persentase byte ciphertext yang
# berubah. Paper acuan (Alamsyah et al., Eq. 7) menghitungnya PER-PIKSEL:
# persentase piksel yang berubah.
#
# Untuk citra 512 x 512 RGB:
#   per-byte  : 786432 byte
#   per-piksel : 262144 piksel
#
# Kedua angka tidak dapat dibandingkan langsung. Modul sbox_project.imaging
# menyediakan npcr_uaci_byte() dan npcr_uaci_pixel() untuk keduanya.
#
# Catatan tambahan: mode "CBC dua arah" yang dipakai di sini bersifat
# NON-standar (bukan CBC IEEE 11938-1). Sifatnya, perubahan satu byte pada
# plaintext menyebar ke seluruh ciphertext, sehingga angka NPCR dan UACI yang
# tinggi tidak boleh dibaca sebagai bukti kualitas S-Box semata. Aplikasi
# Streamlit menyediakan mode CBC standar sebagai pembanding.
# =====================================================================
'''

# ------------------------------------------------------------------ utilitas


def sel_is_code(sel) -> bool:
    return sel.get("cell_type") == "code"


def sumber(sel) -> str:
    return "".join(sel.get("source", []))


def set_sumber(sel, teks: str) -> None:
    baris = teks.splitlines(keepends=True)
    sel["source"] = baris


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"Notebook tidak ditemukan: {NOTEBOOK}")
        return 1

    isi = NOTEBOOK.read_text(encoding="utf-8")
    nb = json.loads(isi)

    perubahan: list[str] = []

    # 1. Hapus impor google.colab
    for sel in nb["cells"]:
        if not sel_is_code(sel):
            continue
        teks = sumber(sel)
        if "google.colab" in teks or "files.upload" in teks:
            baru = []
            for baris in teks.splitlines(keepends=True):
                if "from google.colab import files" in baris:
                    continue
                if "files.upload(" in baris:
                    baru.append(
                        "# --- Diperbaiki: unggah manual digantikan pembacaan "
                        "folder data/ ---\n"
                    )
                    continue
                baru.append(baris)
            set_sumber(sel, "".join(baru))
            perubahan.append("hapus google.colab")

    # 2. Ganti OUTPUT_DIR
    for sel in nb["cells"]:
        if not sel_is_code(sel):
            continue
        teks = sumber(sel)
        if "/content/hasil_sbox" in teks:
            baru = teks.replace(
                'OUTPUT_DIR = Path("/content/hasil_sbox")',
                'OUTPUT_DIR = Path(__file__).resolve().parent / "artifacts"'
                '\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)',
            ).replace(
                'OUTPUT_DIR = "/content/hasil_sbox"',
                'OUTPUT_DIR = str(Path(__file__).resolve().parent / "artifacts")',
            )
            set_sumber(sel, baru)
            perubahan.append("ganti OUTPUT_DIR ke path lokal")

    # 3. Koreksi catatan DAP
    for sel in nb["cells"]:
        if sel.get("cell_type") != "markdown":
            continue
        teks = sumber(sel)
        if "2/256" in teks:
            baru = teks.replace(
                "differential uniformity minimum yang mungkin adalah 2, sehingga "
                "batas bawah DAP adalah 2/256.",
                "differential uniformity minimum yang mungkin adalah 4, sehingga "
                "batas bawah DAP adalah 4/256 = 0.015625.",
            )
            set_sumber(sel, baru)
            perubahan.append("koreksi batas bawah DAP")

    # 4. Sisipkan sel metrik paper dan sel catatan NPCR
    sisip = []
    for sel in nb["cells"]:
        if sel_is_code(sel) and "sbox_test_summary" in sumber(sel):
            sisip.append(sel)
    if sisip:
        anchor = sisip[0]
        index = nb["cells"].index(anchor)
        sel_metrik = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": SEL_TAMBAH_METRIK.splitlines(keepends=True),
        }
        sel_catatan = {
            "cell_type": "markdown",
            "metadata": {},
            "source": SEL_CATATAN_NPCR.splitlines(keepends=True),
        }
        nb["cells"].insert(index, sel_catatan)
        nb["cells"].insert(index + 1, sel_metrik)
        perubahan.append("sisip sel metrik mean + skor S/SV/St")
        perubahan.append("sisip sel catatan konvensi NPCR")

    # 5. Tulis ulang
    NOTEBOOK.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Notebook diperbarui: {NOTEBOOK.name}")
    for item in sorted(set(perubahan)):
        print(f"  - {item}")
    print(f"  total sel: {len(nb['cells'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
