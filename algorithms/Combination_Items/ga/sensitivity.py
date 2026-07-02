"""
GA fitness ağırlık duyarlılık analizi (sensitivity analysis).

Her ağırlık ±perturbation oranında değiştirilerek ortalama best fitness
değişimi ölçülür.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from algorithms.Combination_Items.ga.config import FITNESS_WEIGHTS, GAConfig, RANDOM_SEED
from algorithms.Combination_Items.ga.ga_optimizer import run_genetic_algorithm
from experiments.data_config import load_datasets


def run_ga_mean_fitness(
    users: List[Dict[str, Any]],
    menu: List[Dict[str, Any]],
    weights: Dict[str, float],
    sample_count: int = 10,
) -> float:
    """Verilen ağırlıklarla örnek kullanıcılar üzerinde ortalama best fitness."""
    import algorithms.Combination_Items.ga.fitness as fitness_mod

    original = copy.deepcopy(fitness_mod.FITNESS_WEIGHTS)
    fitness_mod.FITNESS_WEIGHTS = weights

    config = GAConfig.from_grid_search()
    scores = []
    try:
        for user in users[:sample_count]:
            result = run_genetic_algorithm(user, menu, config)
            if result.best_fitness > -9999:
                scores.append(result.best_fitness)
    finally:
        fitness_mod.FITNESS_WEIGHTS = original

    return sum(scores) / len(scores) if scores else -9999.0


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()}


def run_sensitivity_analysis(
    perturbation: float = 0.20,
    sample_users: int = 10,
    output_dir: str = "results/ga_experiments",
    data_source: str = "synthetic",
) -> pd.DataFrame:
    """Her ağırlık için ±perturbation duyarlılık analizi."""
    os.makedirs(output_dir, exist_ok=True)
    menu, users, _, _ = load_datasets(data_source=data_source)
    baseline_w = normalize_weights(dict(FITNESS_WEIGHTS))
    baseline_score = run_ga_mean_fitness(users, menu, baseline_w, sample_users)

    rows = [{
        "weight": "baseline",
        "perturbation": 0.0,
        "avg_best_fitness": round(baseline_score, 4),
        "delta_from_baseline": 0.0,
    }]

    for key in FITNESS_WEIGHTS:
        for direction, factor in [("plus", 1 + perturbation), ("minus", 1 - perturbation)]:
            perturbed = copy.deepcopy(baseline_w)
            perturbed[key] *= factor
            perturbed = normalize_weights(perturbed)
            score = run_ga_mean_fitness(users, menu, perturbed, sample_users)
            rows.append({
                "weight": key,
                "perturbation": factor - 1.0,
                "avg_best_fitness": round(score, 4),
                "delta_from_baseline": round(score - baseline_score, 4),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, "fitness_sensitivity.csv"), index=False)

    plot_df = df[df["weight"] != "baseline"].copy()
    plot_df["label"] = plot_df.apply(
        lambda r: f"{r['weight']}\n({r['perturbation']:+.0%})", axis=1
    )
    plt.figure(figsize=(12, 5))
    colors = ["#e74c3c" if d < 0 else "#2ecc71" for d in plot_df["delta_from_baseline"]]
    plt.bar(plot_df["label"], plot_df["delta_from_baseline"], color=colors)
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Δ avg best fitness")
    plt.title(f"Fitness Weight Sensitivity (±{perturbation:.0%}, n={sample_users} users)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fitness_sensitivity.png"), dpi=150)
    plt.close()

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "raw"], default="synthetic")
    args = parser.parse_args()
    df = run_sensitivity_analysis(data_source=args.data)
    print(df.to_string(index=False))
