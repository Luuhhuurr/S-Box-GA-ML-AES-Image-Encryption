"""Metrik kualitas enkripsi citra.

Metrik yang dihitung:
  entropy    : entropi Shannon (ideal 8 untuk data 8-bit)
  NPCR       : Non-Pixel Percentage of Changed pixels
  UACI       : Unchanged Average Cipher Image Intensity
  histogram  : histogram per kanal + uji keseragaman chi-square

Catatan penting soal NPCR: ada dua konvensi yang berbeda dan sering tertukar.

  * per-byte  : Persentase byte ciphertext yang berubah. Dipakai notebook
                 teammate. Untuk citra 512x512 RGB ada 786432 byte.
  * per-pixel : Persentase PIKSEL yang berubah. Dipakai paper Alamsyah et al.
                 (2023) Eq. (7). Untuk citra 512x512 ada 262144 piksel.

Keduanya dihitung di sini dan diberi label eksplisit. Angka dari paper hanya
sebanding bila konvensinya sama.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm

__all__ = [
    "entropy",
    "npcr_uaci_byte",
    "npcr_uaci_pixel",
    "critical_values",
    "histogram_uniformity",
    "truncate_ciphertext",
    "NPCR_IDEAL",
    "UACI_IDEAL",
]

#: Nilai ideal NPCR: 255/256 * 100 = 99.6094 %
NPCR_IDEAL = 255 / 256 * 100

#: Nilai ideal UACI: (255+2)/(3*255+3) * 100 = 33.4635 %
UACI_IDEAL = (255 + 2) / (3 * 255 + 3) * 100


def truncate_ciphertext(ciphertext: bytes, length: int) -> bytes:
    """Potong ciphertext yang ber-padding PKCS#7 ke panjang data asli.

    Ciphertext AES selalu kelipatan 16 byte, sedangkan data citra belum tentu.
    Padding dihitung sebagai bagian dari ciphertext, jadi untuk metrik yang
    membandingkan citra dengan ciphertext, blok padding harus dikeluarkan agar
    kedua susunan dapat dibandingkan byte-per-byte.
    """
    if len(ciphertext) < length:
        raise ValueError("Ciphertext lebih pendek dari data asli.")
    return ciphertext[:length]


def entropy(data) -> float:
    """Entropi Shannon data byte (0..255). Ideal 8 untuk data acak."""
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    p = counts[counts > 0] / len(data)
    return float(-np.sum(p * np.log2(p)))


def npcr_uaci_byte(original, modified) -> tuple[float, float]:
    """NPCR dan UACI per-byte (konvensi notebook teammate)."""
    a = np.frombuffer(original, dtype=np.uint8).astype(np.int16)
    b = np.frombuffer(modified, dtype=np.uint8).astype(np.int16)
    if len(a) != len(b):
        raise ValueError("Data harus memiliki panjang sama.")
    return (
        float(np.mean(a != b) * 100.0),
        float(np.mean(np.abs(a - b) / 255.0) * 100.0),
    )


def npcr_uaci_pixel(original, modified, width: int, height: int,
                    channels: int = 1) -> tuple[float, float]:
    """NPCR dan UACI per-piksel (konvensi paper Eq. 7).

    Citra dianggap sebagai larik piksel; untuk RGB setiap piksel memiliki tiga
    komponen. NPCR menghitung persentase piksel yang berubah, UACI menghitung
    rata-rata nilai absolut selisih intensitas ternormalisasi.
    """
    a = np.frombuffer(original, dtype=np.uint8).reshape(height, width, channels).astype(np.int16)
    b = np.frombuffer(modified, dtype=np.uint8).reshape(height, width, channels).astype(np.int16)
    if a.shape != b.shape:
        raise ValueError("Data harus memiliki bentuk sama.")
    changed = np.any(a != b, axis=2)
    npcr = float(np.mean(changed) * 100.0)
    uaci = float(np.mean(np.abs(a - b) / 255.0) * 100.0)
    return npcr, uaci


def critical_values(length: int, alpha: float = 0.05, F: int = 255):
    """Batas kritis NPCR dan UACI menurut Wu et al. (2011).

    Mengembalikan (npcr_min, uaci_lo, uaci_hi) dalam persen.
    Uji Wu berlaku PER percobaan: dengan alpha=0,05 sekitar 95% percobaan lulus.
    """
    npcr_min = (F - norm.ppf(1 - alpha) * np.sqrt(F / length)) / (F + 1) * 100
    mu = (F + 2) / (3 * F + 3)
    sd = np.sqrt((F + 2) * (F**2 + 2 * F + 3) / (18 * (F + 1) ** 2 * F * length))
    z = norm.ppf(1 - alpha / 2)
    return npcr_min, (mu - z * sd) * 100, (mu + z * sd) * 100


def histogram_uniformity(data, width: int, height: int, channels: int = 1) -> dict:
    """Uji keseragaman histogram per kanal dengan statistik chi-square.

    Hipotesis nol: distribusi nilai pixel seragam pada 256 tingkat.
    Nilai p-value kecil berarti histogram menyimpang dari seragam.
    """
    arr = np.frombuffer(data, dtype=np.uint8).reshape(height, width, channels)
    results = []
    for c in range(channels):
        values = arr[:, :, c] if channels > 1 else arr[:, :, 0]
        counts = np.bincount(values.ravel(), minlength=256).astype(float)
        expected = counts.sum() / 256
        chi2_stat = float(((counts - expected) ** 2 / expected).sum())
        p_value = float(chi2.sf(chi2_stat, 255))
        results.append(
            {
                "channel": c,
                "chi_square": chi2_stat,
                "p_value": p_value,
                "uniform": p_value > 0.05,
                "min_count": int(counts.min()),
                "max_count": int(counts.max()),
            }
        )
    return {
        "channels": results,
        "all_uniform": all(r["uniform"] for r in results),
    }
