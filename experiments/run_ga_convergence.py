"""
GA yakınsama (convergence) grafikleri üretir.

Örnek kullanıcılar için nesil bazlı best/average/worst fitness çizer.
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from algorithms.Combination_Items.genetic_combination import genetic_combination
from experiments.data_config import ensure_project_root, load_datasets

OUTPUT_DIR = "results/ga_experiments"
PLOTS_DIR = "results/plots"
SAMPLE_USER_IDS = [1, 2, 3, 5, 10]


def main(data_source: str = "synthetic") -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "raw"], default=data_source)
    args = parser.parse_args()

    ensure_project_root()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    menu, users, menu_path, users_path = load_datasets(data_source=args.data)
    print(f"Veri: {menu_path}, {users_path}")
    user_map = {u["user_id"]: u for u in users}

    all_history = []

    fig, axes = plt.subplots(len(SAMPLE_USER_IDS), 1, figsize=(10, 3 * len(SAMPLE_USER_IDS)))
    if len(SAMPLE_USER_IDS) == 1:
        axes = [axes]

    for ax, uid in zip(axes, SAMPLE_USER_IDS):
        user = user_map[uid]
        combo, score, history = genetic_combination(user, menu, return_history=True)
        history = history.copy()
        history["user_id"] = uid
        all_history.append(history)

        ax.plot(history["generation"], history["best_fitness"], label="Best", linewidth=2)
        ax.plot(history["generation"], history["average_fitness"], label="Average", alpha=0.8)
        ax.plot(history["generation"], history["worst_fitness"], label="Worst", alpha=0.6, linestyle="--")
        ax.set_title(f"User {uid} — final fitness={score:.2f}")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Fitness")
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "ga_convergence.png"), dpi=150)
    plt.savefig(os.path.join(PLOTS_DIR, "ga_convergence.png"), dpi=150)
    plt.close()

    combined = pd.concat(all_history, ignore_index=True)
    combined.to_csv(os.path.join(OUTPUT_DIR, "ga_convergence_history.csv"), index=False)

    print(f"Grafik: {OUTPUT_DIR}/ga_convergence.png")
    print(f"Veri:   {OUTPUT_DIR}/ga_convergence_history.csv")


if __name__ == "__main__":
    main()
