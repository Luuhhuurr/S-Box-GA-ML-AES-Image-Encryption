"""Genetic Algorithm untuk optimasi S-Box.

Di-refactor dari sel 5 notebook `Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb`
dengan parameter dan alur yang sama, tetapi dapat dikonfigurasi dan dipakai ulang.

Fitness minimized. Karena S-Box yang dibentuk adalah ekuivalen-affine dari fungsi
invers, metrik NL, BIC-NL, LAP, dan DAP sudah terjamin secara teoritis. Jadi
fitness hanya-Driven oleh SAC dan BIC-SAC.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np

from .gf256 import IRREDUCIBLE_POLYS, mat_rank
from .sbox import (
    Chromosome,
    build_sbox,
    copy_chromosome,
    random_chromosome,
)

__all__ = ["GAConfig", "GAResult", "fitness_function", "run_ga", "sac_bic_fast"]

_X = np.arange(256)


@dataclass
class GAConfig:
    """Parameter Genetic Algorithm."""

    pop_size: int = 80
    generations: int = 150
    restarts: int = 8
    elite: int = 4
    crossover_rate: float = 0.8
    mutation_rate: float = 0.6
    tournament_size: int = 3
    seed: int = 42

    def scaled(self, factor: float) -> "GAConfig":
        """Salinan dengan ukuran populasi dan generasi dikalikan `factor`."""
        return GAConfig(
            pop_size=max(10, int(self.pop_size * factor)),
            generations=max(5, int(self.generations * factor)),
            restarts=self.restarts,
            elite=self.elite,
            crossover_rate=self.crossover_rate,
            mutation_rate=self.mutation_rate,
            tournament_size=self.tournament_size,
            seed=self.seed,
        )


@dataclass
class GAResult:
    """Hasil satu rangkaian pencarian GA."""

    best_chromosome: Chromosome
    best_fitness: float
    best_sbox: np.ndarray
    history: list[dict] = field(default_factory=list)
    restarts: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    evaluations: int = 0

    def history_frame(self):
        """Riwayat sebagai DataFrame pandas."""
        import pandas as pd

        return pd.DataFrame(self.history)


def sac_bic_fast(sbox) -> tuple[np.ndarray, np.ndarray]:
    """Hitung matriks SAC (8x8) dan 224 nilai BIC-SAC dengan biaya rendah.

    Dipakai di dalam loop fitness, sehingga harus jauh lebih murah daripada
    evaluasi enam metrik penuh.
    """
    s = np.asarray(sbox, dtype=np.int64)
    sac = np.zeros((8, 8))
    bic = []
    for i in range(8):
        ch = s ^ s[_X ^ (1 << i)]
        bits = [(ch >> j) & 1 for j in range(8)]
        for j in range(8):
            sac[i, j] = bits[j].mean()
            for k in range(j + 1, 8):
                bic.append((bits[j] ^ bits[k]).mean())
    return sac, np.array(bic)


def fitness_function(chromosome: Chromosome) -> float:
    """Fitness (makin kecil makin baik) dari kromosom.

    Gabungan tiga suku:
      strict : rata-rata deviasi SAC dan BIC-SAC dari 0.5
      paper  : |mean(SAC) - 0.5| + |mean(BIC-SAC) - 0.5| (gaya skor paper)
      worst  : deviasi SAC terbesar di matriks
    """
    sac, bic = sac_bic_fast(build_sbox(chromosome))
    strict = (np.abs(sac - 0.5).mean() + np.abs(bic - 0.5).mean()) / 2
    paper = abs(sac.mean() - 0.5) + abs(bic.mean() - 0.5)
    worst = np.abs(sac - 0.5).max()
    return float(strict + 0.5 * paper + 0.1 * worst)


def _flip_bit_keep_invertible(matrix: list[int], rng: random.Random) -> list[int]:
    """Balik satu bit secara acak pada matriks biner, pertahankan sifat invertible."""
    for _ in range(20):
        n = list(matrix)
        n[rng.randrange(8)] ^= 1 << rng.randrange(8)
        if mat_rank(n) == 8:
            return n
    return matrix


def _crossover(a: Chromosome, b: Chromosome, rng: random.Random) -> Chromosome:
    """Crossover satu titik per elemen kromosom."""
    child = (
        rng.choice([a[0], b[0]]),
        [rng.choice(p) for p in zip(a[1], b[1])],
        [rng.choice(p) for p in zip(a[2], b[2])],
        rng.choice([a[3], b[3]]),
        rng.choice([a[4], b[4]]),
    )
    if mat_rank(child[1]) < 8 or mat_rank(child[2]) < 8:
        return copy_chromosome(a)
    return child


def _mutate(g: Chromosome, rng: random.Random) -> Chromosome:
    """Mutasi acak: ganti polinomial, balik bit matriks, atau balik bit konstanta."""
    g = copy_chromosome(g)
    for _ in range(rng.randint(1, 3)):
        t = rng.random()
        if t < 0.10:
            g = (rng.randrange(len(IRREDUCIBLE_POLYS)), g[1], g[2], g[3], g[4])
        elif t < 0.45:
            g = (g[0], _flip_bit_keep_invertible(g[1], rng), g[2], g[3], g[4])
        elif t < 0.80:
            g = (g[0], g[1], _flip_bit_keep_invertible(g[2], rng), g[3], g[4])
        elif t < 0.90:
            g = (g[0], g[1], g[2], g[3] ^ (1 << rng.randrange(8)), g[4])
        else:
            g = (g[0], g[1], g[2], g[3], g[4] ^ (1 << rng.randrange(8)))
    return g


def _tournament(pop, scores, rng: random.Random, k: int):
    """Seleksi tournament: ambil k individu acak, menangkan yang terbaik."""
    ids = rng.sample(range(len(pop)), k)
    return pop[min(ids, key=lambda i: scores[i])]


def run_ga(config: GAConfig | None = None, *, progress=None) -> GAResult:
    """Jalankan GA dengan beberapa restart dan kembalikan yang terbaik.

    `progress` bisa berupa callable yang menerima (restart, total_restarts,
    best_fitness) untuk pembaruan antarmuka Streamlit.
    """
    cfg = config or GAConfig()
    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)

    t0 = time.time()
    overall_best: Chromosome | None = None
    overall_score = float("inf")
    best_seed = 0
    all_history: list[dict] = []
    restart_records: list[dict] = []
    evaluations = 0

    for seed in range(1, cfg.restarts + 1):
        rng.seed(seed)
        np.random.seed(seed)
        pop = [random_chromosome(rng) for _ in range(cfg.pop_size)]
        best = None
        best_score = float("inf")
        history: list[dict] = []

        for gen in range(cfg.generations):
            scores = [fitness_function(g) for g in pop]
            evaluations += cfg.pop_size
            order = np.argsort(scores)
            pop = [pop[i] for i in order]
            scores = [scores[i] for i in order]

            if scores[0] < best_score:
                best_score = scores[0]
                best = copy_chromosome(pop[0])

            history.append(
                {
                    "restart": seed,
                    "generation": gen + 1,
                    "best_fitness": float(scores[0]),
                    "mean_fitness": float(np.mean(scores)),
                }
            )

            new_pop = [copy_chromosome(pop[i]) for i in range(cfg.elite)]
            while len(new_pop) < cfg.pop_size:
                p1 = _tournament(pop, scores, rng, cfg.tournament_size)
                p2 = _tournament(pop, scores, rng, cfg.tournament_size)
                child = (
                    _crossover(p1, p2, rng)
                    if rng.random() < cfg.crossover_rate
                    else copy_chromosome(p1)
                )
                if rng.random() < cfg.mutation_rate:
                    child = _mutate(child, rng)
                new_pop.append(child)
            pop = new_pop

        all_history += history
        restart_records.append(
            {
                "restart": seed,
                "best_fitness": float(best_score),
                "polynomial": bin(IRREDUCIBLE_POLYS[best[0]]),
            }
        )
        if best_score < overall_score:
            overall_score = best_score
            overall_best = best
            best_seed = seed

        if progress is not None:
            progress(seed, cfg.restarts, overall_score)

    assert overall_best is not None
    sbox = build_sbox(overall_best)
    return GAResult(
        best_chromosome=overall_best,
        best_fitness=overall_score,
        best_sbox=sbox,
        history=all_history,
        restarts=restart_records,
        elapsed_seconds=time.time() - t0,
        evaluations=evaluations,
    )
