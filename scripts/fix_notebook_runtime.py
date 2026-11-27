"""Perbaikan runtime notebook kelompok.

Perbaikan ini membuat notebook benar-benar dapat dijalankan dari awal sampai
akhir pada kernel Jupyter biasa (bukan hanya Colab). Setiap temuan di bawah
pernah menggagalkan eksekusi atau menghasilkan angka yang salah:

  1. Sel 1 memakai magis `!pip`, yang hanya ada pada Colab/IPython.
  2. Sel 2 memakai `Path(__file__)`, yang tidak terdefinisi pada kernel
     Jupyter (hanya ada pada skrip).
  3. Sel 27 memakai variabel `SBOX`, yang baru didefinisikan pada sel 32,
     sehingga sel 27 pasti gagal dengan NameError.
  4. Sel 28 masih menulis batas bawah DAP sebagai 2/256, padahal yang
     benar 4/256 = 0,015625.
  5. Sel 30 masih memakai dict `uploaded` hasil `files.upload()`, padahal
     impor tersebut sudah dihapus, sehingga pasti gagal dengan NameError.
  6. Sel 27 memuat kata asing "skorRanking" di dalam prosa Indonesia.

Jalankan:
    python scripts/fix_notebook_runtime.py
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb"
BACKUP = NOTEBOOK.with_suffix(".ipynb.bak")


SEL_PIP = '''# Instalasi dependensi, dilewati bila paket sudah tersedia.
# Menjalankan notebook di Colab tetap boleh memakai baris `!pip` seperti ini,
# tetapi Jupyter biasa tidak mengenal magis tersebut.
import importlib.util
import subprocess
import sys

for _paket in ("numpy", "pillow", "matplotlib", "pandas", "scipy"):
    if importlib.util.find_spec(_paket) is None:
        print(f"memasang {_paket} ...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", _paket], check=True)
'''

SEL_SETUP = '''import os, json, math, random, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

POPULATION_SIZE = 30
GENERATIONS = 50
CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.25
TOURNAMENT_SIZE = 3
ELITE_COUNT = 2


def _akar_proyek():
    """Cari folder yang memuat paket sbox_project, lalu jadikan akar proyek.

    Path(__file__) tidak tersedia pada kernel Jupyter, sehingga akar proyek
    ditentukan dari isi direktori kerja.
    """
    here = Path.cwd().resolve()
    for kandidat in (here, *here.parents):
        if (kandidat / "sbox_project" / "__init__.py").exists():
            return kandidat
    return here


ROOT_DIR = _akar_proyek()
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

OUTPUT_DIR = ROOT_DIR / "artifacts" / "notebook"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("Akar proyek :", ROOT_DIR)
print("Keluaran    :", OUTPUT_DIR)
'''

SEL_CATATAN_NPCR = '''## Catatan konvensi NPCR

NPCR pada notebook ini dihitung **per-byte**: persentase byte ciphertext yang
berubah. Paper acuan (Alamsyah et al., Eq. 7) menghitungnya **per-piksel**:
persentase piksel yang berubah.

Untuk citra 512 x 512 RGB:

| Konvensi | Satuan |
|---|---|
| per-byte | 786.432 byte |
| per-piksel | 262.144 piksel |

Kedua angka ini tidak dapat dibandingkan langsung. Modul `sbox_project.imaging`
menyediakan `npcr_uaci_byte()` dan `npcr_uaci_pixel()` untuk keduanya.

**Catatan penting.** Mode "CBC dua arah" yang dipakai notebook ini bersifat
**non-standar**, bukan CBC IEEE 11938-1. Sifatnya, perubahan satu byte pada
plaintext menyebar ke seluruh ciphertext. Karena itu angka NPCR dan UACI yang
tinggi di sini tidak boleh dibaca sebagai bukti kualitas S-Box semata.
Aplikasi Streamlit menyediakan mode CBC standar dan ECB sebagai pembanding.
'''

SEL_METRIK_PAPER = '''# =====================================================================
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

# best_sbox sudah tersedia sejak sel 8; SBOX baru didefinisikan pada sel 32.
_SBOX_PAPER = np.asarray(best_sbox, dtype=np.uint8)
_metrik_paper = calculate_metrics(_SBOX_PAPER)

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

SEL_UPLOAD = '''# --- Unggah manual digantikan pembacaan folder data/ ---
# Dulu sel ini memakai `uploaded = files.upload()` dari google.colab, yang
# tidak tersedia di luar Colab. Sekarang citra dibaca langsung dari data/.
image_paths = []
_data_dir = ROOT_DIR / "data"

if _data_dir.exists():
    for _p in sorted(_data_dir.glob("*")):
        if _p.suffix.lower() not in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"):
            continue
        try:
            with Image.open(_p) as im:
                im.verify()
            image_paths.append(_p)
        except Exception:
            print("Dilewati (bukan gambar valid):", _p.name)
else:
    print(f"Folder {_data_dir} tidak ada. Jalankan: python scripts/fetch_data.py")

print("Jumlah gambar valid:", len(image_paths))
for p in image_paths:
    print("-", p.name)
'''

SEL_UPLOAD_MD = '''## 6. Memuat citra uji

Citra dibaca otomatis dari folder `data/` pada akar proyek. Untuk memakai
keluaran `scripts/fetch_data.py`, jalankan lebih dulu:

```bash
python scripts/fetch_data.py
```

Format yang didukung: TIFF, PNG, JPG, JPEG, dan BMP.
'''


def _ganti(nb: dict, penanda: str, sumber_baru: str, cell_type: str | None = None) -> bool:
    """Ganti isi sel pertama yang memuat penanda."""
    for sel in nb["cells"]:
        teks = "".join(sel.get("source", []))
        if penanda in teks:
            sel["source"] = sumber_baru.splitlines(keepends=True)
            if cell_type:
                sel["cell_type"] = cell_type
            return True
    return False


def main() -> int:
    if not NOTEBOOK.exists():
        print(f"Notebook tidak ditemukan: {NOTEBOOK}")
        return 1

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    if not BACKUP.exists():
        BACKUP.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Salinan asli disimpan di {BACKUP.name}")

    perbaikan = []

    if _ganti(nb, "!pip -q install numpy", SEL_PIP):
        perbaikan.append("sel 1: magis !pip diganti instalasi berjenjang")

    if _ganti(nb, "OUTPUT_DIR = Path(__file__)", SEL_SETUP):
        perbaikan.append("sel 2: Path(__file__) diganti pencarian akar proyek")

    if _ganti(nb, "CATATAN KONVENSI NPCR", SEL_CATATAN_NPCR, "markdown"):
        perbaikan.append("sel 26: catatan konvensi NPCR dirapikan ke markdown")

    if _ganti(nb, "skorRanking", SEL_METRIK_PAPER):
        perbaikan.append("sel 27: 'skorRanking' dibetulkan dan SBOX diambil dari best_sbox")

    # Batas bawah DAP pada sel 24 masih tercetak 2/256 saat dicetak ke layar.
    for sel in nb["cells"]:
        teks = "".join(sel.get("source", []))
        if 'Batas bawah permutasi:", 2/256' in teks:
            sel["source"] = [
                baris.replace(
                    'Batas bawah permutasi:", 2/256',
                    'Batas bawah permutasi:", 4/256',
                )
                for baris in sel["source"]
            ]
            perbaikan.append("sel 24: batas bawah DAP yang dicetak dikoreksi menjadi 4/256")
            break

    # Sel 28 hanya perlu satu kalimat yang dikoreksi.    for sel in nb["cells"]:
        teks = "".join(sel.get("source", []))
        if '"DAP", dap_result' in teks:
            sel["source"] = [
                baris.replace(
                    "Batas bawah permutasi 8-bit adalah 2/256",
                    "Batas bawah differential uniformity 8-bit adalah 4/256",
                )
                + "\n"
                for baris in sel["source"]
            ]
            perbaikan.append("sel 28: batas bawah DAP dikoreksi menjadi 4/256")
            break

    if _ganti(nb, "files.upload", SEL_UPLOAD) or _ganti(nb, "uploaded.items()", SEL_UPLOAD):
        perbaikan.append("sel 30: rujukan `uploaded` digantikan pembacaan data/")

    if _ganti(nb, "## 6. Upload banyak gambar", SEL_UPLOAD_MD, "markdown"):
        perbaikan.append("sel 29: judul markdown disesuaikan")

    # Sel 4 memuat komentar batas bawah differential uniformity yang salah.
    for sel in nb["cells"]:
        teks = "".join(sel.get("source", []))
        if "batas bawah differential uniformity adalah 2, bukan 1" in teks:
            sel["source"] = [
                baris.replace(
                    "# Untuk permutasi, batas bawah differential uniformity adalah 2, bukan 1.",
                    "# Untuk permutasi 8-bit, batas bawah differential uniformity adalah 4.",
                )
                for baris in sel["source"]
            ]
            perbaikan.append("sel 4: komentar batas bawah differential uniformity dikoreksi")
            break

    # N_TRIALS dinaikkan agar sama dengan pipeline utama (30 percobaan).
    for sel in nb["cells"]:
        teks = "".join(sel.get("source", []))
        if "N_TRIALS = 10" in teks:
            sel["source"] = [
                baris.replace("N_TRIALS = 10", "N_TRIALS = 30")
                for baris in sel["source"]
            ]
            perbaikan.append("sel 33: N_TRIALS dinaikkan ke 30 agar sama dengan pipeline")
            break

    NOTEBOOK.write_text(
        json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    for item in perbaikan:
        print("[OK]", item)
    if not perbaikan:
        print("Tidak ada perubahan (notebook mungkin sudah diperbaiki).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
