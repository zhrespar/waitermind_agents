"""
SINGLE-ITEM algoritma karşılaştırması — tek ürün önerisi (ör. sadece içecek menüsü).

Kullanım senaryosu: Menüde yalnızca drink/coffee kategorisi veya kullanıcı
tek ürün istiyor. Bu script menüyü içeceklere filtreler ve şu algoritmaları karşılaştırır:
  Greedy, Hill Climbing, Simulated Annealing, Tabu, PSO, Bee Algorithm

Kombinasyon algoritmaları (GA, A*, Greedy Combo) BURADA YOK — onlar için:
  python -m experiments.run_algorithm_comparison
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from algorithms.Single_Items.bee_algorithm import bee_algorithm
from algorithms.Single_Items.greedy import greedy_recommendation
from algorithms.Single_Items.hill_climbing import hill_climbing
from algorithms.Single_Items.pso import pso
from algorithms.Single_Items.simulated_annealing import simulated_annealing
from algorithms.Single_Items.tabu_search import tabu_search
from core.pipeline import filter_menu
from experiments.data_config import EXPERIMENT_USER_COUNT, ensure_project_root, load_datasets

REPEAT_COUNT = 1  # çok kullanıcı ile tek tur yeterli


def _drinks_only_menu(menu: list) -> list:
    """Single-item senaryosu: yalnızca içecekler."""
    return [
        item for item in menu
        if str(item.get("item_type", "")).lower() in ("drink", "coffee")
        or str(item.get("category", "")).lower() in ("drink", "coffee")
    ]


def run_algorithm(name, algorithm, user, menu, run_id):
    start_time = time.time()
    try:
        filtered = filter_menu(user, menu)
        if not filtered:
            return None
        item, score = algorithm(user, filtered)
        return {
            "run_id": run_id,
            "user_id": user["user_id"],
            "mode": "single",
            "algorithm": name,
            "recommended_item": item["name"] if item else "None",
            "fitness_score": round(score, 4),
            "execution_time": round(time.time() - start_time, 6),
            "success": int(item is not None and score > -9999),
        }
    except Exception as e:
        return {
            "run_id": run_id,
            "user_id": user.get("user_id", "unknown"),
            "mode": "single",
            "algorithm": name,
            "recommended_item": "ERROR",
            "fitness_score": -9999,
            "execution_time": 0,
            "success": 0,
            "error": str(e),
        }


def _label_bars(ax, bars, fmt="{:.2f}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h), xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9,
        )


def main(data_source: str = "synthetic", user_limit: int = EXPERIMENT_USER_COUNT) -> pd.DataFrame:
    ensure_project_root()
    os.makedirs("results/plots", exist_ok=True)

    menu, users, menu_path, _ = load_datasets(data_source=data_source)
    drink_menu = _drinks_only_menu(menu)
    users = users[:user_limit]

    print("\nWAITERMIND — SINGLE-ITEM Algoritma Karşılaştırması")
    print("(mod: tek ürün — yalnızca içecek menüsü)")
    print("=" * 60)
    print(f"Tam menü: {len(menu)} öğe → İçecek menüsü: {len(drink_menu)} öğe")
    print(f"Kullanıcı: {len(users)}")

    if len(drink_menu) < 2:
        print("HATA: Yeterli içecek öğesi yok.")
        return pd.DataFrame()

    algorithms = {
        "Greedy": greedy_recommendation,
        "Hill Climbing": lambda u, m: hill_climbing(u, m, iterations=30),
        "Simulated Annealing": lambda u, m: simulated_annealing(u, m, temperature=50, cooling_rate=0.90, iterations=30),
        "Tabu Search": lambda u, m: tabu_search(u, m, iterations=30, tabu_size=5),
        "PSO": lambda u, m: pso(u, m, particles=10, iterations=25),
        "Bee Algorithm": lambda u, m: bee_algorithm(u, m, scout_bees=8, iterations=25),
    }

    results = []
    for run_id in range(1, REPEAT_COUNT + 1):
        for user in users:
            for name, algo in algorithms.items():
                row = run_algorithm(name, algo, user, drink_menu, run_id)
                if row:
                    results.append(row)

    df = pd.DataFrame(results)
    df.to_csv("results/single_item_algorithm_comparison.csv", index=False)

    summary = (
        df[df["success"] == 1]
        .groupby("algorithm")
        .agg(
            avg_fitness=("fitness_score", "mean"),
            std_fitness=("fitness_score", "std"),
            avg_time=("execution_time", "mean"),
            success_rate=("success", "mean"),
            n_runs=("fitness_score", "count"),
        )
        .reset_index()
        .sort_values("avg_fitness", ascending=False)
    )
    summary.to_csv("results/single_item_algorithm_summary.csv", index=False)

    # Kullanıcı bazında algoritma farkı
    valid = df[df["success"] == 1]
    pivot = valid.pivot_table(
        index="user_id", columns="algorithm", values="fitness_score", aggfunc="max"
    )
    if pivot.shape[1] >= 2:
        divergence = pivot.max(axis=1) - pivot.min(axis=1)
        diverge_stats = {
            "users_with_different_scores": int((divergence > 0.01).sum()),
            "total_users": len(divergence),
            "mean_fitness_spread": round(float(divergence.mean()), 4),
            "max_fitness_spread": round(float(divergence.max()), 4),
        }
        pd.DataFrame([diverge_stats]).to_csv("results/single_item_divergence_stats.csv", index=False)
        print("\nSingle-item ayrışması:")
        for k, v in diverge_stats.items():
            print(f"  {k}: {v}")

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(divergence, bins=30, color="#16a085", edgecolor="white")
        ax.set_xlabel("Kullanıcı başına fitness farkı (max - min)")
        ax.set_ylabel("Kullanıcı sayısı")
        ax.set_title("Single-Item — algoritmalar arası fitness ayrışması")
        plt.tight_layout()
        plt.savefig("results/plots/single_item_algorithm_divergence.png", dpi=150)
        plt.close()

    # Fitness grafiği
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(
        summary["algorithm"], summary["avg_fitness"], color="#1abc9c",
        yerr=summary["std_fitness"].fillna(0), capsize=4,
    )
    _label_bars(ax, bars, "{:.2f}")
    ax.set_ylabel("Ortalama Fitness")
    ax.set_title(
        f"Single-Item Algoritmaları — Tek İçecek ({len(users)} kullanıcı, {len(drink_menu)} içecek)"
    )
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right")
    fmin, fmax = summary["avg_fitness"].min(), summary["avg_fitness"].max()
    margin = max(0.5, (fmax - fmin) * 0.4 + 0.5)
    ax.set_ylim(max(0, fmin - margin), fmax + margin)
    plt.tight_layout()
    plt.savefig("results/plots/single_item_algorithm_fitness.png", dpi=150)
    plt.close()

    # Süre grafiği
    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(summary["algorithm"], summary["avg_time"], color="#e67e22")
    _label_bars(ax, bars, "{:.4f}")
    ax.set_ylabel("Ortalama Süre (sn)")
    ax.set_title(f"Single-Item Algoritmaları — Süre ({data_source})")
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right")
    plt.tight_layout()
    plt.savefig("results/plots/single_item_algorithm_time.png", dpi=150)
    plt.close()

    print("\nÖzet:")
    print(summary.to_string(index=False))
    print("\nKayıtlar:")
    print("  results/single_item_algorithm_comparison.csv")
    print("  results/plots/single_item_algorithm_fitness.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "raw"], default="synthetic")
    parser.add_argument("--user-limit", type=int, default=EXPERIMENT_USER_COUNT)
    args = parser.parse_args()
    main(data_source=args.data, user_limit=args.user_limit)
