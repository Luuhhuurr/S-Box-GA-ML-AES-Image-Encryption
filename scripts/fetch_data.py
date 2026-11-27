"""Unduh 7 citra uji standar ke folder data/.

Sumber: repositori `androbaza/standard-test-images` (format TIFF).
Kelima dari tujuh citra memiliki entropi yang cocok persis dengan Tabel 7 pada
paper Alamsyah et al. (2023), yang memastikan citra yang dipakai identik
dengan citra pada paper.

Jalankan:
    python scripts/fetch_data.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

BASE_URL = "https://raw.githubusercontent.com/androbaza/standard-test-images/main"

IMAGES = [
    "cameraman",
    "lena_color_512",
    "livingroom",
    "mandril_color",
    "pirate",
    "woman_blonde",
    "woman_darkhair",
]


def fetch_one(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Unduh satu citra bila belum ada di folder tujuan."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / f"{name}.tif"
    if target.exists() and target.stat().st_size > 0:
        return target
    url = f"{BASE_URL}/{name}.tif"
    print(f"  mengunduh {name}.tif ...", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        target.write_bytes(response.read())
    return target


def fetch_all(data_dir: Path = DATA_DIR, names=None) -> dict[str, Path]:
    """Unduh seluruh citra uji."""
    names = names or IMAGES
    result = {}
    for name in names:
        result[name] = fetch_one(name, data_dir)
    return result


def main() -> int:
    print(f"Menyimpan citra ke {DATA_DIR}")
    try:
        paths = fetch_all()
    except Exception as exc:  # noqa: BLE001
        print(f"GAGAL mengunduh citra: {exc}", file=sys.stderr)
        print(
            "Cek koneksi internet, atau salin manual citra .tif ke folder data/.",
            file=sys.stderr,
        )
        return 1

    from PIL import Image

    print("\nRingkasan:")
    for name, path in paths.items():
        with Image.open(path) as img:
            print(f"  {name:16s} {img.width}x{img.height} {img.mode:4s} "
                  f"{path.stat().st_size:>8d} byte")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
