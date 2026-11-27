"""Aritmetika GF(2^8) dan matriks biner untuk konstruksi S-Box.

Kode di modul ini diambil dari sel 5 notebook teammate dan sudah diverifikasi
mem reproductions angka pada paper Alamsyah et al. (Nonlinear Dyn, 2025).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "gf_mul_poly",
    "pmod",
    "is_irreducible",
    "IRREDUCIBLE_POLYS",
    "inverse_table",
    "INVERSE_TABLES",
    "mat_rank",
    "random_invertible_matrix",
    "linear_table",
    "PARITY",
]


def gf_mul_poly(a: int, b: int, poly: int) -> int:
    """Perkalian polinomial di GF(2^8) dengan polinomial takreducible `poly`."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 0x100:
            a ^= poly
        b >>= 1
    return r


def pmod(a: int, b: int) -> int:
    """Sisa pembagian polinomial atas GF(2) (a modulo b)."""
    while a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def is_irreducible(poly: int) -> bool:
    """Polinomial derajat 8 takreducible bila tidak punya faktor derajat 1..4."""
    return all(pmod(poly, d) != 0 for d in range(2, 32))


IRREDUCIBLE_POLYS: list[int] = [p for p in range(0x100, 0x200) if is_irreducible(p)]
assert len(IRREDUCIBLE_POLYS) == 30, "Harus ada tepat 30 polinomial takreducible derajat 8"


def inverse_table(poly: int) -> np.ndarray:
    """Tabel invers perkalian di GF(2^8): a^-1 = a^254."""
    t = np.zeros(256, dtype=np.int64)
    for a in range(1, 256):
        r = 1
        for _ in range(254):
            r = gf_mul_poly(r, a, poly)
        t[a] = r
    return t


INVERSE_TABLES: list[np.ndarray] = [inverse_table(p) for p in IRREDUCIBLE_POLYS]

PARITY: list[int] = [bin(i).count("1") & 1 for i in range(256)]


def mat_rank(rows: list[int]) -> int:
    """Peringkat matriks biner 8x8 yang direpresentasikan sebagai 8 byte baris."""
    rows = list(rows)
    r = 0
    for bit in range(8):
        piv = next((i for i in range(r, 8) if rows[i] >> bit & 1), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(8):
            if i != r and rows[i] >> bit & 1:
                rows[i] ^= rows[r]
        r += 1
    return r


def random_invertible_matrix(rng=None) -> list[int]:
    """Matriks biner 8x8 acak yang tidak singular, disimpan sebagai 8 byte baris."""
    import random as _random

    randrange = rng.randrange if rng is not None else _random.randrange
    while True:
        m = [randrange(1, 256) for _ in range(8)]
        if mat_rank(m) == 8:
            return m


def linear_table(m: list[int]) -> np.ndarray:
    """Tabel linear 8-bit: out = A * v, dengan A matriks biner 8x8."""
    return np.array(
        [sum(PARITY[m[i] & v] << i for i in range(8)) for v in range(256)],
        dtype=np.int64,
    )
