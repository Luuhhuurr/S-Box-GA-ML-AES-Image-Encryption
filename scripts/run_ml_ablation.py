"""Ablasi: GA polos vs GA+ML (surrogate delta) pada budget evaluasi sama.

Semua varian memakai BUDGET EVALUASI FITNESS yang sama agar perbandingan
adil. Yang dibandingkan adalah kurva deviasi SAC terhadap jumlah evaluasi,
bukan hanya hasil akhir, karenathat's yang menunjukkan apakah model
mempercepat convergence.

Varian:
  ga                  : GA polos (operator acak)
  ga_ml (frac f)      : GA dengan porsi `f` offspring dipilih model delta

Tiga seed per varian. Hasil ditulis ke:
  artifacts/tables/ablation.csv     -> tabel per varian
  artifacts/tables/convergence.csv  -> kurva deviasi SAC vs jumlah evaluasi

Jalankan:
    python scripts/run_ml_ablation.py
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sbox_project import config  # noqa: E402
from sbox_project.ga import (  # noqa: E402
    GAConfig,
    _crossover,
    _mutate,
    _tournament,
    fitness_function,
    run_ga,
    sac_bic_fast,
)
from sbox_project.ml_surrogate import (  # noqa: E402
    DeltaSurrogate,
    SurrogateConfig,
    _collect_elites,
    collect_training_data,
)
from sbox_project.sbox import build_sbox, copy_chromosome, random_chromosome  # noqa: E402

SEEDS = (11, 22, 33)
POP = 80
GENERATIONS = 120
ELITE = 4
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.6
TOURNAMENT = 3
ML_FRACTIONS = (0.25, 0.50, 0.75)
BUDGETS = (2400, 4800, 9600)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sac_dev(chromosome) -> float:
    sac, _ = sac_bic_fast(build_sbox(chromosome))
    return float(np.abs(sac - 0.5).mean())


def run_ga_variant(seed: int, model, ml_fraction: float, candidates_per_offspring: int = 8):
    """GA dengan porsi offspring yang dipilih model surrogate.

    Setiap offspringMl-rahasia hanya SATU kandidat yang dievaluasi fitness
    sungguhan, sehingga jumlah evaluasi identik dengan GA polos.
    """
    rng = random.Random(seed)
    np.random.seed(seed)
    pop = [random_chromosome(rng) for _ in range(POP)]
    evaluations = 0
    best = None
    best_score = float("inf")
    curve = []

    for gen in range(GENERATIONS):
        scores = [fitness_function(g) for g in pop]
        evaluations += POP
        order = np.argsort(scores)
        pop = [pop[i] for i in order]
        scores = [scores[i] for i in order]
        if scores[0] < best_score:
            best_score = scores[0]
            best = copy_chromosome(pop[0])
        curve.append((evaluations, sac_dev(best)))

        new_pop = [copy_chromosome(pop[i]) for i in range(ELITE)]
        while len(new_pop) < POP:
            p1 = _tournament(pop, scores, rng, TOURNAMENT)
            p2 = _tournament(pop, scores, rng, TOURNAMENT)
            child = (
                _crossover(p1, p2, rng)
                if rng.random() < CROSSOVER_RATE
                else copy_chromosome(p1)
            )
            if model is not None and rng.random() < ml_fraction:
                candidates = [_mutate(child, rng) for _ in range(candidates_per_offspring)]
                deltas = model.predict(candidates)
                new_pop.append(candidates[int(np.argmin(deltas))])
                continue
            if rng.random() < MUTATION_RATE:
                child = _mutate(child, rng)
            new_pop.append(child)
        pop = new_pop

    return best, evaluations, curve


def curve_at_budget(curve: list[tuple[int, float]], budget: int) -> float:
    """Deviasi SAC terbaik sampai jumlah evaluasi tertentu."""
    reached = [dev for evals, dev in curve if evals <= budget]
    return reached[-1] if reached else float("nan")


def main(force: bool = False) -> list[dict]:
    config.ensure_dirs()
    if config.ABLATION_CSV.exists() and not force:
        log("Ablasi: keluaran sudah ada, dilewati")
        import pandas as pd

        return pd.read_csv(config.ABLATION_CSV).to_dict("records")

    log("Menyiapkan elit dan melatih model surrogate delta ...")
    base_cfg = GAConfig(pop_size=POP, generations=GENERATIONS, restarts=3, seed=42)
    elites = _collect_elites(base_cfg, random.Random(42))
    rng = random.Random(7)
    X, Y = collect_training_data(elites, SurrogateConfig(seed=42), rng)
    model = DeltaSurrogate(SurrogateConfig(seed=42))
    model.fit(X, Y)
    log(f"Model delta: R2={model.r2:+.4f} corr={model.corr:+.4f} n={model.n_samples}")

    rows: list[dict] = []
    curve_rows: list[dict] = []

    def record(variant: str, seed: int, dev: float, evals: int, curve) -> None:
        row = {"Varian": variant, "Seed": seed, "SAC deviasi": round(dev, 6),
               "Budget eval": evals}
        for budget in BUDGETS:
            row[f"SAC dev @ {budget} eval"] = round(curve_at_budget(curve, budget), 6)
        rows.append(row)
        for evals, d in curve:
            curve_rows.append(
                {"Varian": variant, "Seed": seed, "Evaluasi": evals, "SAC deviasi": d}
            )

    for seed in SEEDS:
        best, evals, curve = run_ga_variant(seed, None, 0.0)
        dev = sac_dev(best)
        record("GA polos", seed, dev, evals, curve)
        log(f"GA polos seed {seed}: SAC dev={dev:.6f} eval={evals}")

    for fraction in ML_FRACTIONS:
        variant = f"GA+ML (frac {fraction:.2f})"
        for seed in SEEDS:
            best, evals, curve = run_ga_variant(seed, model, fraction)
            dev = sac_dev(best)
            record(variant, seed, dev, evals, curve)
            log(f"{variant} seed {seed}: SAC dev={dev:.6f} eval={evals}")

    import pandas as pd

    frame = pd.DataFrame(rows)
    frame.to_csv(config.ABLATION_CSV, index=False, encoding="utf-8")
    pd.DataFrame(curve_rows).to_csv(config.CONVERGENCE_CSV, index=False, encoding="utf-8")

    log("Ringkasan (deviasi SAC; makin kecil makin baik):")
    summary = frame.groupby("Varian")["SAC deviasi"].agg(["mean", "min", "max"])
    for name, row in summary.iterrows():
        log(f"  {name:22s} mean={row['mean']:.6f} min={row['min']:.6f} max={row['max']:.6f}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(force=args.force)
