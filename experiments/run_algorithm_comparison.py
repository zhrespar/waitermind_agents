"""
KOMBINASYON algoritma karşılaştırması — [main, drink, dessert] üçlüsü.

Menüde main+drink+dessert olduğu için pipeline otomatik combination moduna girer.
Single-item (tek kahve/içecek) algoritmaları BURADA YOK — onlar için:
  python -m experiments.run_single_item_comparison

Çıktılar:
  results/combination_algorithm_comparison.csv
  results/combination_algorithm_summary.csv
  results/plots/combination_algorithm_fitness.png
  ...
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.pipeline import recommend_with_comparison, filter_menu
from core.menu_analysis import analyze_menu, select_recommendation_mode
from experiments.data_config import (
    ALGORITHM_COMPARISON_USER_LIMIT,
    EXPERIMENT_MENU_COUNT,
    EXPERIMENT_RANDOM_SEED,
    EXPERIMENT_USER_COUNT,
    ensure_project_root,
    load_datasets,
)


def _format_rec(rec) -> str:
    if rec is None:
        return "None"
    if isinstance(rec, list):
        return " + ".join(i.get("name", "?") for i in rec)
    return rec.get("name", "None")


def main(
    data_source: str = "synthetic",
    user_limit: int | None = ALGORITHM_COMPARISON_USER_LIMIT,
    regenerate: bool = False,
) -> pd.DataFrame:
    ensure_project_root()
    print("WAITERMIND — KOMBINASYON Algoritma Karşılaştırması")
    print("(mod: [main + drink + dessert] — single-item değil)")
    print("=" * 60)

    menu, users, menu_path, users_path = load_datasets(
        data_source=data_source,
        regenerate=regenerate,
        user_count=EXPERIMENT_USER_COUNT,
        menu_count=EXPERIMENT_MENU_COUNT,
        seed=EXPERIMENT_RANDOM_SEED,
    )

    if user_limit:
        users = users[:user_limit]

    print(f"Veri kaynağı: {data_source}")
    print(f"Menü: {menu_path} ({len(menu)} öğe)")
    print(f"Kullanıcı: {users_path} ({len(users)} kullanıcı)")

    profile = analyze_menu(menu)
    print(
        f"Kombinasyon uzayı (tam menü): {profile.combination_space_size:,} "
        f"(main={len(profile.mains)}, drink={len(profile.drinks)}, dessert={len(profile.desserts)})"
    )

    os.makedirs("results/plots", exist_ok=True)
    rows = []

    for user in users:
        filtered = filter_menu(user, menu)
        profile = analyze_menu(filtered)
        mode = select_recommendation_mode(user, profile)

        best, all_results = recommend_with_comparison(user, menu)

        for r in all_results:
            rows.append({
                "user_id": user["user_id"],
                "mode": mode,
                "algorithm_name": r.algorithm_name,
                "recommendation": _format_rec(r.recommendation),
                "fitness_score": r.final_score,
                "execution_time": round(r.execution_time, 6),
                "valid_recommendation": int(r.valid),
                "explanation": r.reason_text,
                "combo_space_size": profile.combination_space_size,
            })

    df = pd.DataFrame(rows)
    df.to_csv("results/combination_algorithm_comparison.csv", index=False)
    df.to_csv("results/algorithm_comparison.csv", index=False)  # geriye uyumluluk

    details_rows = []
    for user in users[:10]:
        _, all_results = recommend_with_comparison(user, menu)
        for r in all_results:
            if r.details:
                row = {"user_id": user["user_id"], "algorithm": r.algorithm_name, **{
                    k: v for k, v in r.details.items() if k.endswith("_score") or k == "final_score"
                }}
                details_rows.append(row)
    if details_rows:
        pd.DataFrame(details_rows).to_csv("results/fitness_details.csv", index=False)

    valid_df = df[df["valid_recommendation"] == 1]
    summary = (
        valid_df.groupby("algorithm_name")
        .agg(
            avg_fitness=("fitness_score", "mean"),
            std_fitness=("fitness_score", "std"),
            min_fitness=("fitness_score", "min"),
            max_fitness=("fitness_score", "max"),
            avg_time=("execution_time", "mean"),
            success_rate=("valid_recommendation", "mean"),
            n_users=("user_id", "nunique"),
        )
        .reset_index()
        .sort_values("avg_fitness", ascending=False)
    )
    summary.to_csv("results/combination_algorithm_summary.csv", index=False)
    summary.to_csv("results/algorithm_comparison_summary.csv", index=False)

    # Algoritmalar arası fark — kullanıcı bazında max-min fitness
    pivot = valid_df.pivot_table(
        index="user_id", columns="algorithm_name", values="fitness_score", aggfunc="max"
    )
    if pivot.shape[1] >= 2:
        divergence = pivot.max(axis=1) - pivot.min(axis=1)
        diverge_stats = {
            "users_with_different_scores": int((divergence > 0.01).sum()),
            "total_users": len(divergence),
            "mean_fitness_spread": round(float(divergence.mean()), 4),
            "max_fitness_spread": round(float(divergence.max()), 4),
        }
        pd.DataFrame([diverge_stats]).to_csv("results/algorithm_divergence_stats.csv", index=False)
        print("\nAlgoritma ayrışması:")
        for k, v in diverge_stats.items():
            print(f"  {k}: {v}")

    def _label_bars(ax, bars, fmt="{:.2f}"):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                fmt.format(h), xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10,
            )

    # Fitness grafiği
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        summary["algorithm_name"], summary["avg_fitness"], color="#3498db",
        yerr=summary["std_fitness"].fillna(0), capsize=4,
    )
    _label_bars(ax, bars, "{:.2f}")
    ax.set_ylabel("Ortalama Fitness Skoru")
    ax.set_title(f"Kombinasyon Algoritmaları — Fitness [main+drink+dessert] ({data_source})")
    ax.tick_params(axis="x", rotation=20)
    plt.setp(ax.get_xticklabels(), ha="right")
    ymin = summary["avg_fitness"].min() - 3
    ax.set_ylim(max(0, ymin), summary["avg_fitness"].max() + 4)
    plt.tight_layout()
    plt.savefig("results/plots/combination_algorithm_fitness.png", dpi=150)
    plt.savefig("results/plots/algorithm_comparison_fitness.png", dpi=150)
    plt.close()

    # Süre grafiği
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(summary["algorithm_name"], summary["avg_time"], color="#e67e22")
    _label_bars(ax, bars, "{:.3f}")
    ax.set_ylabel("Ortalama Süre (sn)")
    ax.set_title(f"Kombinasyon Algoritmaları — Süre [main+drink+dessert] ({data_source})")
    ax.tick_params(axis="x", rotation=20)
    plt.setp(ax.get_xticklabels(), ha="right")
    plt.tight_layout()
    plt.savefig("results/plots/combination_algorithm_time.png", dpi=150)
    plt.savefig("results/plots/algorithm_comparison_time.png", dpi=150)
    plt.close()

    # Ayrışma histogramı
    if pivot.shape[1] >= 2:
        plt.figure(figsize=(8, 4))
        plt.hist(divergence, bins=30, color="#1abc9c", edgecolor="white")
        plt.xlabel("Kullanıcı başına fitness farkı (max - min)")
        plt.ylabel("Kullanıcı sayısı")
        plt.title("Kombinasyon algoritmaları — fitness ayrışması")
        plt.tight_layout()
        plt.savefig("results/plots/combination_algorithm_divergence.png", dpi=150)
        plt.savefig("results/plots/algorithm_comparison_divergence.png", dpi=150)
        plt.close()

    print("\nÖzet:")
    print(summary.to_string(index=False))
    print("\nKayıtlar:")
    print("  results/algorithm_comparison.csv")
    print("  results/algorithm_comparison_summary.csv")
    print("  results/plots/algorithm_comparison_fitness.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["synthetic", "raw"], default="synthetic")
    parser.add_argument("--user-limit", type=int, default=ALGORITHM_COMPARISON_USER_LIMIT)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    main(data_source=args.data, user_limit=args.user_limit, regenerate=args.regenerate)
