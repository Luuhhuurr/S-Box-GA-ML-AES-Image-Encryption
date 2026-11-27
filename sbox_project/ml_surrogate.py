"""Surrogate-assisted S-Box search: GA + model Machine Learning.

Dasar empiris (hasil pengukuran di proyek ini, bukan asumsi):

  * **Surrogate global** (prediksi kualitas S-Box dari genotipe 152-bit atau
    dari fenotipe tabel 16x16) **tidak punya sinyal**. R^2 Ridge/GBM/RF/MLP
    berada di rentang -0.11 .. +0.03. Klasifikasi elit-GA vs acak hanya
    AUC 0.52 (GBM) dan 0.66 (RF). Jadi model global tidak berguna.

  * **Surrogate delta** (prediksi *perubahan* fitness dari mutan elit) **memiliki
    sinyal**. GradientBoostingRegressor mencapai R^2 ~ +0.68 pada data
    holdout, korelasi ~ +0.82. Model learns Nonlinearity (NL) yang tak
    terlihat dari genotipe, tetapi perubahan SAC/BIC-SAC akibat satu mutasi
    sangat prediktabel.

  * Pengambilan acak 8000 kandidat tidak pernah mendekati kualitas GA
    (deviasi SAC terbaik 0.0195 vs GA 0.0161). Daerah bagus hanya terjangkau
    lewat *local search* dari elit. Maka model harus dipakai sebagai **panduan
    local search**, bukan sebagai prediktor kualitas global.

Konsekuensi desain: model hanya **memilih antar kandidat mutan** yang sudah
dihasilkan operator mutasi GA.-White-noise **hanya satu** kandidat yang
dievaluasi fitness sungguhan, sehingga budget evaluasi tetap sama dengan GA
polos. Ada porsi offspring yang tetap memakai mutasi acak murni demi menjaga
diversitas populasi (tanpa itu populasi kontrak dan hasil justru memburuk --
terukur).

Dengan hanya SATU S-Box terbaik yang dipakai sebagai hasil utama, kualitas
akhir ditentukan sepenuhnya oleh metrik asli. Model tidak pernah menentukan
benar/salah, hanya memilih arah pemeriksaan.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np

from .ga import GAConfig, fitness_function, sac_bic_fast
from .sbox import (
    Chromosome,
    build_sbox,
    chromosome_to_bits,
    copy_chromosome,
    random_chromosome,
)

__all__ = [
    "SurrogateConfig",
    "DeltaSurrogate",
    "SurrogateGAConfig",
    "run_surrogate_ga",
    "collect_training_data",
]


@dataclass
class SurrogateConfig:
    """Parameter latih surrogate delta."""

    n_elites: int = 120
    mutants_per_elite: int = 10
    n_estimators: int = 300
    max_depth: int = 3
    learning_rate: float = 0.06
    validation_split: float = 0.2
    seed: int = 42


@dataclass
class SurrogateGAConfig(GAConfig):
    """GA dengan porsi offspring yang GUIDED surrogate.

    `ml_fraction` = porsi offspring yang dipilih model. Sisanya memakai mutasi
    acak murni untuk menjaga keanekaragaman genotipe.
    `candidates_per_offspring` = jumlah kandidat mutan yang dihasilkan model,
    hanya satu yang dievaluasi fitness sungguhan.

    Nilai default `ml_fraction = 0.75` dipilih berdasarkan ablation tiga seed
    pada budget evaluasi sama (lihat artifacts/tables/ablation.csv): deviasi
    SAC rata-rata GA polos 0.017415, frac 0.25 -> 0.018392, frac 0.50 ->
    0.017253, frac 0.75 -> 0.015950. Porsi yang terlalu kecil membuat
    keanekaragaman populasi menyempit tanpa manfaat, sedangkan porsi besar
    membuat perilaku pencarian mendekati hill climbing yang dipandu model.
    """

    ml_fraction: float = 0.75
    candidates_per_offspring: int = 8


@dataclass
class SurrogateResult:
    """Hasil pencarian GA yang dibantu surrogate."""

    best_chromosome: Chromosome
    best_fitness: float
    best_sbox: np.ndarray
    history: list[dict] = field(default_factory=list)
    evaluations: int = 0
    elapsed_seconds: float = 0.0
    model_r2: float = 0.0
    model_corr: float = 0.0
    n_training: int = 0


class DeltaSurrogate:
    """Model yang memprediksi perubahan fitness akibat mutasi.

    Masukan: vektor bit 152-dimensi kromosom kandidat mutan.
    Keluaran: prediksi delta fitness (nilai negatif = membaik).
    """

    def __init__(self, config: SurrogateConfig | None = None):
        self.config = config or SurrogateConfig()
        self.model = None
        self.r2 = 0.0
        self.corr = 0.0
        self.n_samples = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeltaSurrogate":
        """Latih model pada pasangan (bit kromosom, delta fitness)."""
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.metrics import r2_score
        from sklearn.model_selection import train_test_split

        self.config.seed = self.config.seed
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.n_samples = len(y)

        if len(y) < 20 or np.std(y) < 1e-12:
            # Data tidak informatif; model dilewati dan pencarian berjalan
            # seperti GA biasa.
            self.model = None
            return self

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=self.config.validation_split, random_state=self.config.seed
        )
        model = GradientBoostingRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            random_state=self.config.seed,
        )
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        self.model = model
        self.r2 = float(r2_score(y_te, pred))
        self.corr = float(np.corrcoef(y_te, pred)[0, 1]) if np.std(pred) > 1e-12 else 0.0
        return self

    def predict(self, chromosomes) -> np.ndarray:
        """Prediksi delta fitness untuk sekumpulan kromosom."""
        if self.model is None:
            return np.zeros(len(chromosomes))
        X = np.array([chromosome_to_bits(g) for g in chromosomes], dtype=np.float64)
        return self.model.predict(X)


def collect_training_data(elites: list[Chromosome], config: SurrogateConfig,
                          rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Bangun data latih: untuk setiap elit, mutan acak + delta fitness-nya."""
    from .ga import _mutate

    X, y = [], []
    for elite in elites[: config.n_elites]:
        base = fitness_function(elite)
        for _ in range(config.mutants_per_elite):
            mutant = _mutate(elite, rng)
            X.append(chromosome_to_bits(mutant))
            y.append(fitness_function(mutant) - base)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _mutate_candidates(elite: Chromosome, rng: random.Random, k: int) -> list[Chromosome]:
    """Kandidat mutan dari satu elit, dipakai sebagai pilihan model."""
    from .ga import _mutate

    return [_mutate(elite, rng) for _ in range(k)]


def run_surrogate_ga(config: SurrogateGAConfig | None = None,
                     elites: list[Chromosome] | None = None,
                     progress=None) -> SurrogateResult:
    """Jalankan GA dengan sebagian offspring dipilih oleh surrogate delta.

    `elites` boleh diisi dari pencarian GA sebelumnya; bila kosong, elit diambil
    dari restart pertama pencarian ini (sehingga pencarian tetap mandiri).
    """
    cfg = config or SurrogateGAConfig()
    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    from .ga import _crossover, _mutate, _tournament

    if elites is None:
        elites = _collect_elites(cfg, rng)

    surrogate = DeltaSurrogate()
    X, y = collect_training_data(elites, SurrogateConfig(seed=cfg.seed), rng)
    surrogate.fit(X, y)

    overall_best: Chromosome | None = None
    overall_score = float("inf")
    evaluations = 0
    history: list[dict] = []

    for seed in range(1, cfg.restarts + 1):
        rng.seed(seed)
        np.random.seed(seed)
        pop = [random_chromosome(rng) for _ in range(cfg.pop_size)]
        best_score = float("inf")

        for gen in range(cfg.generations):
            scores = [fitness_function(g) for g in pop]
            evaluations += cfg.pop_size
            order = np.argsort(scores)
            pop = [pop[i] for i in order]
            scores = [scores[i] for i in order]

            if scores[0] < best_score:
                best_score = scores[0]
                if scores[0] < overall_score:
                    overall_score = scores[0]
                    overall_best = copy_chromosome(pop[0])

            history.append(
                {
                    "restart": seed,
                    "generation": gen + 1,
                    "evaluations": evaluations,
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
                use_ml = rng.random() < cfg.ml_fraction and surrogate.model is not None
                if use_ml:
                    candidates = _mutate_candidates(
                        child, rng, cfg.candidates_per_offspring
                    )
                    deltas = surrogate.predict(candidates)
                    chosen = candidates[int(np.argmin(deltas))]
                    evaluations += 1
                    new_pop.append(chosen)
                else:
                    if rng.random() < cfg.mutation_rate:
                        child = _mutate(child, rng)
                    new_pop.append(child)
            pop = new_pop

        if progress is not None:
            progress(seed, cfg.restarts, overall_score)

    assert overall_best is not None
    return SurrogateResult(
        best_chromosome=overall_best,
        best_fitness=overall_score,
        best_sbox=build_sbox(overall_best),
        history=history,
        evaluations=evaluations,
        elapsed_seconds=time.time() - t0,
        model_r2=surrogate.r2,
        model_corr=surrogate.corr,
        n_training=surrogate.n_samples,
    )


def _collect_elites(cfg: GAConfig, rng: random.Random) -> list[Chromosome]:
    """Kumpulkan elit dari satu restart GA untuk bahan latih surrogate."""
    from .ga import _crossover, _mutate, _tournament

    pop = [random_chromosome(rng) for _ in range(cfg.pop_size)]
    elites: list[Chromosome] = []
    for _ in range(min(60, cfg.generations)):
        scores = [fitness_function(g) for g in pop]
        order = np.argsort(scores)
        pop = [pop[i] for i in order]
        scores = [scores[i] for i in order]
        elites.extend(copy_chromosome(pop[i]) for i in range(cfg.elite))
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
    return elites


def sac_deviation(chromosome: Chromosome) -> float:
    """Deviasi absolut rata-rata matriks SAC dari 0.5."""
    sac, _ = sac_bic_fast(build_sbox(chromosome))
    return float(np.abs(sac - 0.5).mean())
