"""Grid search sonuçlarından ga_parameter_effect.png üret."""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CSV = "results/ga_experiments/parameter_grid_results.csv"
OUT = "results/plots/ga_parameter_effect.png"


def main():
    if not os.path.exists(CSV):
        print(f"Önce grid search çalıştırın: {CSV}")
        return
    os.makedirs("results/plots", exist_ok=True)
    df = pd.read_csv(CSV)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col in zip(axes.flat, ["population_size", "generations", "mutation_rate", "crossover_rate"]):
        grouped = df.groupby(col)["avg_best_fitness"].mean()
        ax.plot(grouped.index, grouped.values, marker="o")
        ax.set_title(f"Etki: {col}")
        ax.set_ylabel("Ort. fitness")
        ax.grid(True, alpha=0.3)
    plt.suptitle("GA Parametre Etkisi (grid search)")
    plt.tight_layout()
    plt.savefig(OUT, dpi=150)
    print(f"Kaydedildi: {OUT}")


if __name__ == "__main__":
    main()
