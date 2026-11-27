"""Audit prosa: cari teks rusak/tercampur bahasa pada berkas sumber.

Pemeriksaan berjalan pada dua lapis:
  1. Semua baris pada berkas Python dan Markdown (termasuk prosa di dalam
     docstring), mencari karakter CJK/Cyrillic/Arab dan karakter pengganti.
  2. Semua konstanta string pada berkas Python, untuk mencari kata Inggris
     yang disisipkan ke prosa Indonesia dan kapital di tengah kata.

Lapis pertama menangkap kerusakan yang bocor ke berkas non-Python, seperti
README dan laporan, yang tidak terlihat oleh pemeriksaan AST saja.
"""

import ast
import io
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent

#: Berkas Python: diperiksa per baris dan per konstanta string.
BERKAS_PYTHON = [
    "app.py",
    "sbox_project/aes.py",
    "sbox_project/imaging.py",
    "sbox_project/metrics.py",
    "sbox_project/ga.py",
    "sbox_project/ml_surrogate.py",
    "sbox_project/sbox.py",
    "sbox_project/gf256.py",
    "sbox_project/config.py",
    "sbox_project/report.py",
    "sbox_project/reference/ga_sbox.py",
    "sbox_project/reference/reference_sboxes.py",
    "scripts/audit_prose.py",
    "scripts/diagnose_chaining.py",
    "scripts/fetch_data.py",
    "scripts/fix_notebook.py",
    "scripts/fix_notebook_runtime.py",
    "scripts/make_figures.py",
    "scripts/run_experiments.py",
    "scripts/run_ml_ablation.py",
    "scripts/run_notebook.py",
    "scripts/test_app.py",
    "scripts/verify_consistency.py",
    "scripts/verify_notebook.py",
    "tests/test_metrics.py",
    "tests/test_aes.py",
]

#: Berkas teks bebas: diperiksa per baris saja.
BERKAS_TEKS = [
    "README.md",
]

#: Skrip perbaikan satu kali. Isinya memuat token yang sengaja disalin apa
#: adanya untuk mencari dan mengganti teks rusak, sehingga pemeriksaan prosa
#: tidak berlaku untuk berkas ini.
BERKAS_KECUALIAN = {
    "scripts/fix_notebook.py",
    "scripts/fix_notebook_runtime.py",
}


def _rentang_karakter(awal: int, akhir: int) -> str:
    """Bentuk karakter rentang U+awal..U+akhir tanpa menulisnya langsung.

    Karakter CJK tidak ditulis langsung di berkas sumber supaya berkas ini
    sendiri tidak memicu pemeriksaan yang sama.
    """
    return chr(awal) + "-" + chr(akhir)


#: CJK Unified Ideographs, Hiragana/Katakana, Arabic, dan karakter pengganti.
POLA_CJK = re.compile(
    "["
    + _rentang_karakter(0x4E00, 0x9FFF)
    + _rentang_karakter(0x3040, 0x30FF)
    + _rentang_karakter(0x0600, 0x06FF)
    + chr(0xFFFD)
    + "]"
)

#: Kata Inggris yang disisipkan ke prosa Indonesia.
POLA_SISIP = re.compile(
    r"\b(?:Trusts|acting|evaluates|vulnerabilities|promising|Diameter_enum|Several"
    r"|notebuks|OptimizeSAC|Wkinds|Modell|achieves|strictly|Strictly|Gets|gets"
    r"|makes|means|shows|uses|requires|contains|keeps|holds|performs"
    r"|provides|derives|generates|Generates|causes|brings|comes|goes|takes"
    r"|gives|called|based|used|found|resulting|following|according|note|here"
    r"|then|thus|hence|well|also|only|just|very|much|lots|most|less|more"
    r"|better|worse|best|worst|first|second|third|one|two|three)\s+"
    r"(?:yang|adalah|dengan|untuk|pada|dari|dan|akan|tidak|bisa|ini|itu|"
    r"sebagai|oleh|ke|dalam|saat|karena|agar|supaya|hanya|juga|sudah|"
    r"telah|masih|sangat|cukup|lebih|kurang|sama)\b"
)

#: Kata asing dalam konteks kapital di tengah prosa.
POLA_KAPITAL = re.compile(r"\b([a-z]{3,})([A-Z][a-z]{2,})\b")

#: Kata Indonesia yang terlekat satu sama lain, misalnya "dihasilkangruppen".
#: Dilihat dari gabungan awalan+suffix yang lazim dalam bahasa Indonesia.
POLA_GLEBET = re.compile(
    r"\b(?:dihasilkangrup|hasilkangrup|Planting|kepatuzumab|"
    r"sebenarnyaterjadi|dalamhalini|padaumumnya|adalahlah|"
    r"yangsama|yangbaru|yanglain|sudahselesai|tidaklagi)\b"
)

#: Kata bahasa Inggris yang menyelinap di dalam prosa Indonesia tanpa pola
#: yang bisa ditebak, diperiksa lewat daftar kata umum.
POLA_ASING = re.compile(
    r"\b(?:Planting|Tempel|grosur|Refrigerator|Mandiri|hampers|"
    r"Checkpoint|Overwrite|undergraduate)\b"
)


def _baris_pola_definisi(sumber: str) -> set[int]:
    """Nomor baris yang berisi definisi pola milik skrip ini sendiri.

    Berkas audit tidak boleh menandai dirinya sendiri karena memuat kata-kata
    yang justru dicari.
    """
    dilewati = set()
    dalam_pola = False
    kedalaman = 0
    for nomor, baris in enumerate(sumber.split("\n"), 1):
        if not dalam_pola and re.match(r"^POLA_\w+ = re\.compile\(", baris):
            dalam_pola = True
            kedalaman = baris.count("(") - baris.count(")")
            dilewati.add(nomor)
            if kedalaman <= 0:
                dalam_pola = False
            continue
        if dalam_pola:
            dilewati.add(nomor)
            kedalaman += baris.count("(") - baris.count(")")
            if kedalaman <= 0:
                dalam_pola = False
    return dilewati


def _baris_bermasalah(sumber: str) -> list[tuple[int, str, str]]:
    """Kumpulkan temuan CJK, kata glebet, dan kata asing per baris."""
    dilewati = _baris_pola_definisi(sumber)
    hasil = []
    for nomor, baris in enumerate(sumber.split("\n"), 1):
        if nomor in dilewati:
            continue
        if POLA_CJK.search(baris):
            hasil.append((nomor, "CJK", baris.strip()[:110]))
        for pola, nama in ((POLA_GLEBET, "glebet"), (POLA_ASING, "asing")):
            for cocok in pola.finditer(baris):
                hasil.append((nomor, f"{nama} '{cocok.group(0)}'", baris.strip()[:100]))
    return hasil


def audit_teks(path: Path) -> list[str]:
    """Periksa seluruh baris berkas bebas (Markdown)."""
    sumber = io.open(path, encoding="utf-8").read()
    return [
        f"  {nomor}: {keterangan} -> {isi}"
        for nomor, keterangan, isi in _baris_bermasalah(sumber)
    ]


def audit_python(path: Path) -> list[str]:
    """Periksa baris per baris, lalu konstanta string melalui AST."""
    sumber = io.open(path, encoding="utf-8").read()
    masalah: list[str] = [
        f"  {nomor}: {keterangan} -> {isi}"
        for nomor, keterangan, isi in _baris_bermasalah(sumber)
    ]
    try:
        pohon = ast.parse(sumber)
    except SyntaxError as exc:
        return [f"  SYNTAX ERROR baris {exc.lineno}: {exc.msg}"]

    for node in ast.walk(pohon):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            nilai = node.value
            for cocok in POLA_SISIP.finditer(nilai):
                masalah.append(f"  {node.lineno}: sisipan '{cocok.group(0)}' -> {nilai[:90]}")
            for cocok in POLA_KAPITAL.finditer(nilai):
                masalah.append(f"  {node.lineno}: kapital '{cocok.group(0)}' -> {nilai[:90]}")
    return masalah


def main() -> int:
    total = 0
    for relatif in BERKAS_PYTHON:
        path = ROOT / relatif
        if not path.exists() or relatif in BERKAS_KECUALIAN:
            continue
        masalah = audit_python(path)
        if masalah:
            print(f"[PERLU DIBENARKAN] {relatif}")
            for item in sorted(set(masalah)):
                print(item)
            total += len(set(masalah))
        else:
            print(f"[BERSIH] {relatif}")

    for relatif in BERKAS_TEKS:
        path = ROOT / relatif
        if not path.exists():
            continue
        masalah = audit_teks(path)
        if masalah:
            print(f"[PERLU DIBENARKAN] {relatif}")
            for item in sorted(set(masalah)):
                print(item)
            total += len(set(masalah))
        else:
            print(f"[BERSIH] {relatif}")

    print()
    print("Total temuan: " + str(total))
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
