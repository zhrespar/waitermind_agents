"""
GA hiperparametre optimizasyon deneyleri.

Farklı population_size, generations, mutation_rate ve crossover_rate
kombinasyonlarını grid search ile tarar; en iyi parametreleri seçer.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from algorithms.Combination_Items.ga import config as ga_config
from algorithms.Combination_Items.ga.config import BEST_PARAMS_JSON, GAConfig, RANDOM_SEED
from algorithms.Combination_Items.ga.ga_optimizer import run_genetic_algorithm
from experiments.data_config import load_datasets


def run_single_experiment(
    user: Dict[str, Any],
    menu: List[Dict[str, Any]],
    population_size: int,
    generations: int,
    mutation_rate: float,
    crossover_rate: float,
    seed: int = RANDOM_SEED,
) -> Tuple[float, float]:
    """Tek parametre kombinasyonu için (best_fitness, süre_saniye) döndür."""
    config = GAConfig(
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        random_seed=seed,
        track_generations=False,
    )
    start = time.perf_counter()
    result = run_genetic_algorithm(user, menu, config)
    elapsed = time.perf_counter() - start
    return result.best_fitness, elapsed


def run_parameter_grid_search(
    users: List[Dict[str, Any]],
    menu: List[Dict[str, Any]],
    sample_user_count: int = 10,
    seeds: Optional[List[int]] = None,
    output_dir: str = "results/ga_experiments",
) -> pd.DataFrame:
    """
    Grid search ile hiperparametre optimizasyonu.

    Her kombinasyon için birden fazla kullanıcı ve seed üzerinden
    ortalama best fitness, std ve çalışma süresi hesaplanır.
    """
    os.makedirs(output_dir, exist_ok=True)
    seeds = seeds or [RANDOM_SEED, RANDOM_SEED + 1, RANDOM_SEED + 2]
    sampled_users = users[:sample_user_count]

    grid = list(itertools.product(
        ga_config.EXPERIMENT_POPULATION_SIZES,
        ga_config.EXPERIMENT_GENERATIONS,
        ga_config.EXPERIMENT_MUTATION_RATES,
        ga_config.EXPERIMENT_CROSSOVER_RATES,
    ))

    rows: List[Dict[str, Any]] = []

    print(f"\nGrid search: {len(grid)} kombinasyon × {len(sampled_users)} kullanıcı × {len(seeds)} seed")
    print("=" * 70)

    for idx, (pop_size, gens, mut_rate, cross_rate) in enumerate(grid, 1):
        fitness_scores: List[float] = []
        runtimes: List[float] = []

        for user in sampled_users:
            for seed in seeds:
                score, elapsed = run_single_experiment(
                    user, menu, pop_size, gens, mut_rate, cross_rate, seed
                )
                if score > -9999:
                    fitness_scores.append(score)
                    runtimes.append(elapsed)

        avg_fitness = sum(fitness_scores) / len(fitness_scores) if fitness_scores else -9999
        std_fitness = float(np.std(fitness_scores)) if len(fitness_scores) > 1 else 0.0

        row = {
            "population_size": pop_size,
            "generations": gens,
            "mutation_rate": mut_rate,
            "crossover_rate": cross_rate,
            "avg_best_fitness": round(avg_fitness, 4),
            "std_best_fitness": round(std_fitness, 4),
            "min_best_fitness": round(min(fitness_scores), 4) if fitness_scores else -9999,
            "max_best_fitness": round(max(fitness_scores), 4) if fitness_scores else -9999,
            "avg_runtime_sec": round(sum(runtimes) / len(runtimes), 4) if runtimes else 0,
            "compute_cost": pop_size * gens,
            "runs": len(fitness_scores),
        }
        rows.append(row)

        print(
            f"[{idx}/{len(grid)}] pop={pop_size}, gen={gens}, "
            f"mut={mut_rate}, cross={cross_rate} → "
            f"avg={avg_fitness:.2f}±{std_fitness:.2f}"
        )

    results_df = pd.DataFrame(rows)
    # Önce fitness (yüksek), eşitlikte düşük compute_cost (verimlilik)
    results_df = results_df.sort_values(
        ["avg_best_fitness", "std_best_fitness", "compute_cost"],
        ascending=[False, True, True],
    )

    csv_path = os.path.join(output_dir, "parameter_grid_results.csv")
    results_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 70)
    print(f"Sonuçlar kaydedildi: {csv_path}")
    print("\nEn iyi 5 kombinasyon:")
    print(results_df.head(5).to_string(index=False))

    return results_df


def analyze_grid_search_results(results_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Grid search sonuçlarını analiz et — neden skorlar benzer çıkıyor?

    Olası nedenler:
    1. Sonlu arama uzayı (main×drink×dessert) — A* optimal'e yakın tavan
    2. Yeterli nesil/popülasyon sonrası yakınsama parametrelerden bağımsız
    3. Sentetik veride düz fitness manzarası (gerçek veri tercih edilmeli)
    """
    import numpy as np

    fitness_col = results_df["avg_best_fitness"]
    analysis = {
        "n_combinations": len(results_df),
        "fitness_mean": round(float(fitness_col.mean()), 4),
        "fitness_std_across_grid": round(float(fitness_col.std()), 4),
        "fitness_min": round(float(fitness_col.min()), 4),
        "fitness_max": round(float(fitness_col.max()), 4),
        "unique_fitness_values": int(fitness_col.nunique()),
        "flat_landscape": float(fitness_col.std()) < 0.5,
        "interpretation": [],
    }

    if analysis["flat_landscape"]:
        analysis["interpretation"].append(
            "Grid boyunca fitness std < 0.5: parametreler arası fark küçük. "
            "GA çoğu konfigürasyonda benzer kaliteli çözüme yakınsıyor."
        )
    if analysis["unique_fitness_values"] <= 3:
        analysis["interpretation"].append(
            "Çok az benzersiz ortalama fitness: sonlu kombinasyon uzayı veya "
            "yetersiz örneklem (runs) olabilir."
        )
    analysis["interpretation"].append(
        "Tie-break: avg_best_fitness eşitse düşük population×generations tercih edilir."
    )

    return analysis


def get_best_parameters(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Grid search sonuçlarından en iyi parametre setini çıkar."""
    if results_df.empty:
        return {}
    best = results_df.iloc[0]
    return {
        "population_size": int(best["population_size"]),
        "generations": int(best["generations"]),
        "mutation_rate": float(best["mutation_rate"]),
        "crossover_rate": float(best["crossover_rate"]),
        "avg_best_fitness": float(best["avg_best_fitness"]),
    }


def save_best_parameters(best: Dict[str, Any], output_path: str = BEST_PARAMS_JSON) -> str:
    """Grid search en iyi parametrelerini JSON olarak kaydet (GAConfig.from_grid_search okur)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    payload = {
        "population_size": int(best["population_size"]),
        "generations": int(best["generations"]),
        "mutation_rate": float(best["mutation_rate"]),
        "crossover_rate": float(best["crossover_rate"]),
        "avg_best_fitness": float(best.get("avg_best_fitness", 0)),
        "source": "grid_search",
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return output_path


def main(data_source: str = "synthetic") -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "raw"], default=data_source)
    args = parser.parse_args()

    print("WAITERMIND — GA Hiperparametre Optimizasyonu")
    print("=" * 70)

    menu, users, menu_path, users_path = load_datasets(data_source=args.data)
    print(f"Veri kaynağı ({args.data}):\n  {menu_path}\n  {users_path}")
    print(f"  → {len(users)} kullanıcı, {len(menu)} menü öğesi")

    sample_count = 10 if args.data == "synthetic" else 5
    results_df = run_parameter_grid_search(users, menu, sample_user_count=sample_count)

    analysis = analyze_grid_search_results(results_df)
    analysis_path = "results/ga_experiments/grid_search_analysis.json"
    with open(analysis_path, "w", encoding="utf-8") as handle:
        json.dump(analysis, handle, indent=2)
    print(f"\nGrid analizi: {analysis_path}")
    for line in analysis["interpretation"]:
        print(f"  • {line}")

    best = get_best_parameters(results_df)
    if best:
        params_path = save_best_parameters(best)
        print(f"\nEn iyi parametreler kaydedildi: {params_path}")
        print("\nProduction GA (genetic_combination) bu parametreleri kullanır:")
        for key, value in best.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
