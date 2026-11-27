"""Enam metrik kualitas S-Box plus skor perbandingan dari paper.

Metrik yang dihitung:
  NL       Nonlinearity
  SAC      Strict Avalanche Criterion
  BIC-NL   Bit Independence Criterion - Nonlinearity
  BIC-SAC  Bit Independence Criterion - Strict Avalanche Criterion
  LAP      Linear Approximation Probability
  DAP      Differential Approximation Probability

Penting: SAC dan BIC-SAC punya dua satuan laporan yang berbeda dan keduanya
sering tertukar di literatur.

  * mean      : rata-rata nilai probabilitasnya (dipakai paper Alamsyah et al.,
                 Tabel 10/12/19). Ideal 0.5.
  * deviation : rata-rata |nilai - 0.5| (dipakai notebook teammate). Ideal 0.

Angka dari paper HANYA sebanding bila satuan sama, jadi keduanya selalu
dihitung dan diberi label eksplisit.

Konvensi matriks (dicek terhadap Tabel 17 dan Tabel 18 paper):
  SAC[i][j]       = P(bit keluaran j berubah | bit masukan i dibalik)
  BIC_SAC[i][j]   = rata-rata atas i' dari P(bit j berubah XOR bit k berubah),
                    untuk setiap pasangan k > j; diagonal kosong.
Nilai rata-rata atas seluruh entri matriks SAC = 0.50073 untuk S-box44,
sesuai Tabel 10 paper. Catatan: matriks SAC pada Tabel 17 paper tercetak
dalam orientasi cermin kolom terhadap konvensi di atas; nilai skornya identik.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "fwht",
    "component_nonlinearity",
    "calculate_metrics",
    "score_S",
    "score_S_eq9_verbatim",
    "score_SV",
    "score_St",
    "compare_table",
    "DAP_LOWER_BOUND",
]

_INPUTS = np.arange(256, dtype=np.uint16)
_PARITY = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.uint8)

#: Batas bawah differential uniformity untuk permutasi dengan n=8 genap.
#: Nilai teoretis: 4/256 = 0.015625. (Notebook teammate menulis 2/256 - keliru.)
DAP_LOWER_BOUND = 4 / 256


def fwht(values) -> np.ndarray:
    """Fast Walsh-Hadamard Transform untuk array panjang 256."""
    a = np.asarray(values, dtype=np.int32).copy()
    h = 1
    while h < len(a):
        for start in range(0, len(a), 2 * h):
            x = a[start:start + h].copy()
            y = a[start + h:start + 2 * h]
            a[start:start + h] = x + y
            a[start + h:start + 2 * h] = x - y
        h *= 2
    return a


def component_nonlinearity(truth) -> int:
    """Nonlinearity satu komponen output (mask) dari tabel kebenaran."""
    signs = 1 - 2 * np.asarray(truth, dtype=np.int32)
    walsh = fwht(signs)
    return 128 - int(np.max(np.abs(walsh))) // 2


def calculate_metrics(sbox) -> dict:
    """Hitung seluruh metrik S-Box.

    Mengembalikan dict dengan kunci:
      NL, BIC_NL, LAP, DAP,
      SAC_mean, SAC_deviation, BIC_SAC_mean, BIC_SAC_deviation,
      SAC_matrix (8x8), BIC_SAC_matrix (8x8, diagonal NaN)
    """
    s = np.asarray(sbox, dtype=np.uint8)
    if len(s) != 256 or not np.array_equal(np.sort(s), np.arange(256)):
        raise ValueError("S-Box harus berupa permutasi lengkap 0..255.")

    component_truths = {m: _PARITY[np.bitwise_and(s, m)] for m in range(1, 256)}

    nl = int(min(component_nonlinearity(component_truths[m]) for m in range(1, 256)))

    # --- SAC ---
    sac_matrix = np.zeros((8, 8), dtype=float)
    changed_per_input = []
    for i in range(8):
        changed = np.bitwise_xor(s, s[np.bitwise_xor(_INPUTS, 1 << i)])
        changed_per_input.append(changed)
        for j in range(8):
            sac_matrix[i, j] = np.mean((changed >> j) & 1)

    sac_mean = float(sac_matrix.mean())
    sac_deviation = float(np.abs(sac_matrix - 0.5).mean())

    # --- BIC-SAC ---
    # 224 nilai: 8 bit masukan x 28 pasangan bit keluaran.
    #   nilai = P(bit j berubah XOR bit k berubah | bit masukan i dibalik)
    # Rata-rata keempatnya = nilai BIC-SAC ala paper (0.50237 untuk S-box44).
    # Deviasi = rata-rata |nilai - 0.5| (konvensi notebook teammate).
    bic_sac_values = []
    for changed in changed_per_input:
        for j in range(8):
            for k in range(j + 1, 8):
                bic_sac_values.append(
                    float(np.mean(((changed >> j) ^ (changed >> k)) & 1))
                )
    bic_sac_values = np.array(bic_sac_values)
    bic_sac_mean = float(bic_sac_values.mean())
    bic_sac_deviation = float(np.abs(bic_sac_values - 0.5).mean())

    # Matriks tampilan: rata-rata antar bit masukan untuk tiap pasangan keluaran.
    bic_sac_matrix = np.full((8, 8), np.nan, dtype=float)
    idx = 0
    for i in range(8):
        for j in range(8):
            if j == 7:
                continue
            n_pairs = 7 - j
            bic_sac_matrix[i, j] = float(
                bic_sac_values[idx:idx + n_pairs].mean()
            )
            idx += n_pairs

    bic_nl = int(
        min(
            component_nonlinearity(component_truths[(1 << i) | (1 << j)])
            for i in range(8)
            for j in range(i + 1, 8)
        )
    )

    max_corr = 0
    for out_mask in range(1, 256):
        out_parity = _PARITY[np.bitwise_and(s, out_mask)]
        correlations = fwht(1 - 2 * out_parity.astype(np.int32))
        max_corr = max(max_corr, int(np.max(np.abs(correlations[1:]))))
    lap = max_corr / 512.0

    max_diff_count = 0
    for dx in range(1, 256):
        dy = np.bitwise_xor(s, s[np.bitwise_xor(_INPUTS, dx)])
        counts = np.bincount(dy, minlength=256)
        max_diff_count = max(max_diff_count, int(counts.max()))
    dap = max_diff_count / 256.0

    return {
        "NL": nl,
        "BIC_NL": bic_nl,
        "LAP": lap,
        "DAP": dap,
        "SAC_mean": sac_mean,
        "SAC_deviation": sac_deviation,
        "BIC_SAC_mean": bic_sac_mean,
        "BIC_SAC_deviation": bic_sac_deviation,
        "SAC_matrix": sac_matrix.tolist(),
        "BIC_SAC_matrix": bic_sac_matrix.tolist(),
    }


def score_S(metrics: dict) -> float:
    """Skor S paper: (|SAC-0.5| + |BIC-SAC-0.5|) / 2. Ideal 0.

    Catatan: Eq. (9) di paper tertulis tanpa faktor 1/2, tetapi seluruh angka
    pada Tabel 15 konsisten dengan rumus memakai faktor 1/2 (dicek untuk kelima
    S-Box paper). Nilai ini yang dipakai untuk perbandingan.
    """
    return (
        abs(metrics["SAC_mean"] - 0.5) + abs(metrics["BIC_SAC_mean"] - 0.5)
    ) / 2


def score_S_eq9_verbatim(metrics: dict) -> float:
    """Eq. (9) paper apa adanya: |SAC-0.5| + |BIC-SAC-0.5| (tanpa 1/2)."""
    return abs(metrics["SAC_mean"] - 0.5) + abs(metrics["BIC_SAC_mean"] - 0.5)


def score_SV(metrics: dict) -> float:
    """Skor SV paper Eq. (20). Ideal 0.

    SV = |120-NL| + |0.5-SAC| + |120-BIC-NL| + |0.5-BIC-SAC|
    """
    return (
        abs(120 - metrics["NL"])
        + abs(0.5 - metrics["SAC_mean"])
        + abs(120 - metrics["BIC_NL"])
        + abs(0.5 - metrics["BIC_SAC_mean"])
    )


def score_St(metrics: dict) -> float:
    """Skor kekuatan St paper Eq. (15)/(16): rata-rata enam metrik."""
    return (
        metrics["NL"]
        + metrics["SAC_mean"]
        + metrics["BIC_NL"]
        + metrics["BIC_SAC_mean"]
        + metrics["LAP"]
        + metrics["DAP"]
    ) / 6


def compare_table(sboxes: dict[str, np.ndarray]) -> list[dict]:
    """Bangun tabel perbandingan antar S-Box.

    `sboxes` memetakan nama -> tabel S-Box. Semua baris memakai satuan yang
    sama sehingga bisa langsung dibandingkan dengan tabel paper.
    """
    rows = []
    for name, sb in sboxes.items():
        m = calculate_metrics(sb)
        rows.append(
            {
                "S-Box": name,
                "NL": m["NL"],
                "SAC": m["SAC_mean"],
                "BIC-NL": m["BIC_NL"],
                "BIC-SAC": m["BIC_SAC_mean"],
                "LAP": m["LAP"],
                "DAP": m["DAP"],
                "S": score_S(m),
                "SV": score_SV(m),
                "St": score_St(m),
                "SAC_dev": m["SAC_deviation"],
                "BIC_SAC_dev": m["BIC_SAC_deviation"],
            }
        )
    return rows
