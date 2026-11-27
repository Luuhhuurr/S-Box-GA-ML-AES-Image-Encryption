"""Konstruksi dan validasi S-Box 8-bit.

Bentuk S-Box yang digunakan (keluarga ekuivalen-affine dari fungsi invers):

    S(x) = A . inv(B . x XOR d) XOR c

dengan inv = invers perkalian di GF(2^8). Karena S merupakan ekuivalen-affine dari
fungsi invers, S dijamin bijektif, balance, serta memiliki NL = BIC-NL = 112,
LAP = 0.0625, dan DAP = 4/256 secara teoritis. Hanya SAC dan BIC-SAC yang
memiliki degrees of freedom dan menjadi target optimasi.
"""

from __future__ import annotations

import numpy as np

from .gf256 import INVERSE_TABLES, IRREDUCIBLE_POLYS, linear_table

__all__ = [
    "Chromosome",
    "build_sbox",
    "is_valid_sbox",
    "balance_report",
    "inverse_sbox",
    "random_chromosome",
    "copy_chromosome",
    "chromosome_to_bits",
    "bits_to_chromosome",
]

#: Kromosom = (indeks polinomial, matriks A, matriks B, konstanta c, konstanta d)
Chromosome = tuple[int, list[int], list[int], int, int]

_INPUTS = np.arange(256, dtype=np.uint16)


def build_sbox(g: Chromosome) -> np.ndarray:
    """Bangun tabel S-Box 256 elemen dari kromosom (poly, A, B, c, d)."""
    poly, A, B, c, d = g
    inv = INVERSE_TABLES[poly]
    inner = linear_table(B)[_INPUTS.astype(int)] ^ d
    return (linear_table(A)[inv[inner]] ^ c).astype(np.uint8)


def is_valid_sbox(sbox) -> bool:
    """S-Box valid bila memuat setiap nilai 0..255 tepat satu kali (bijektif)."""
    s = np.asarray(sbox)
    return len(s) == 256 and np.array_equal(np.sort(s), np.arange(256))


def balance_report(sbox) -> list[dict]:
    """Periksa keseimbangan tiap bit keluaran: harus 128 nol dan 128 satu."""
    s = np.asarray(sbox, dtype=np.uint8)
    rows = []
    for bit in range(8):
        bits = (s >> bit) & 1
        zeros = int(np.sum(bits == 0))
        ones = int(np.sum(bits == 1))
        rows.append(
            {
                "output_bit": bit,
                "jumlah_0": zeros,
                "jumlah_1": ones,
                "balance": zeros == 128 and ones == 128,
            }
        )
    return rows


def is_balanced(sbox) -> bool:
    """True bila seluruh bit keluaran seimbang 128:128."""
    return all(r["balance"] for r in balance_report(sbox))


def inverse_sbox(sbox) -> np.ndarray:
    """S-Box invers: inverse_sbox[S(x)] = x."""
    s = np.asarray(sbox, dtype=np.uint8)
    out = np.empty(256, dtype=np.uint8)
    out[s] = np.arange(256, dtype=np.uint8)
    return out


def random_chromosome(rng=None) -> Chromosome:
    """Kromosom acak: polinomial acak + dua matriks invertible acak + c, d acak."""
    import random as _random

    from .gf256 import random_invertible_matrix

    randrange = rng.randrange if rng is not None else _random.randrange
    return (
        randrange(len(IRREDUCIBLE_POLYS)),
        random_invertible_matrix(rng),
        random_invertible_matrix(rng),
        randrange(256),
        randrange(256),
    )


def copy_chromosome(g: Chromosome) -> Chromosome:
    """Salinan dalam kromosom (matriks tidak shared, agar mutasi aman)."""
    return (g[0], list(g[1]), list(g[2]), g[3], g[4])


def chromosome_to_bits(g: Chromosome) -> np.ndarray:
    """Reproduksi kromosom sebagai vektor biner 152 dimensi (fitur untuk model ML)."""
    poly, A, B, c, d = g
    bits = [(poly >> i) & 1 for i in range(8)]
    for M in (A, B):
        for row in M:
            bits += [(row >> i) & 1 for i in range(8)]
    bits += [(c >> i) & 1 for i in range(8)]
    bits += [(d >> i) & 1 for i in range(8)]
    return np.array(bits, dtype=np.float64)


def bits_to_chromosome(bits: np.ndarray) -> Chromosome:
    """Kebalikan dari chromosome_to_bits."""
    bits = np.asarray(bits, dtype=int)
    poly = sum(int(bits[i]) << i for i in range(8))
    pos = 8
    matrices = []
    for _ in range(2):
        rows = []
        for _ in range(8):
            rows.append(sum(int(bits[pos + j]) << j for j in range(8)))
            pos += 8
        matrices.append(rows)
    c = sum(int(bits[pos + i]) << i for i in range(8))
    pos += 8
    d = sum(int(bits[pos + i]) << i for i in range(8))
    return (poly, matrices[0], matrices[1], c, d)
