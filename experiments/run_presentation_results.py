"""
Hocaya sunum için tam sonuç paketi — sentetik veri.

1. Fitness ağırlıkları (JSON + grafik)
2. KOMBINASYON algoritmaları (GA, A*, Greedy Combo) — 120 kullanıcı
3. SINGLE-ITEM algoritmaları (6 metaheuristic) — 400 kullanıcı, içecek menüsü
4. Özet rapor (results/presentation_report.json)
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from experiments.data_config import (
    ALGORITHM_COMPARISON_USER_LIMIT,
    EXPERIMENT_MENU_COUNT,
    EXPERIMENT_USER_COUNT,
    ensure_project_root,
    ensure_synthetic_data_exists,
)
from experiments.fitness_documentation import export_fitness_docs
from experiments.run_algorithm_comparison import main as run_combination_comparison
from experiments.run_single_item_comparison import main as run_single_item_comparison


def _annotate_best_rows(rows: list, metric: str = "avg_fitness") -> list:
    if not rows:
        return rows
    values = [float(r[metric]) for r in rows if metric in r]
    if not values:
        return [{**row, "is_best": False} for row in rows]
    best = max(values)
    return [{**row, "is_best": float(row.get(metric, float("-inf"))) == best} for row in rows]


def main() -> None:
    ensure_project_root()
    start = time.time()
    os.makedirs("results/plots", exist_ok=True)

    print("=" * 70)
    print("WAITERMIND — Sunum Sonuç Paketi (Sentetik Veri)")
    print("=" * 70)

    ensure_synthetic_data_exists()
    print(f"\nVeri: {EXPERIMENT_USER_COUNT} kullanıcı, {EXPERIMENT_MENU_COUNT} menü öğesi")

    print("\n[1/4] Fitness ağırlıkları dokümantasyonu...")
    fitness_doc = export_fitness_docs()

    print(f"\n[2/4] KOMBINASYON karşılaştırması ({ALGORITHM_COMPARISON_USER_LIMIT} kullanıcı)...")
    combo_summary = run_combination_comparison(
        data_source="synthetic",
        user_limit=ALGORITHM_COMPARISON_USER_LIMIT,
        regenerate=False,
    )

    print(f"\n[3/4] SINGLE-ITEM karşılaştırması ({EXPERIMENT_USER_COUNT} kullanıcı, içecek menüsü)...")
    single_summary = run_single_item_comparison(
        data_source="synthetic",
        user_limit=EXPERIMENT_USER_COUNT,
    )

    print("\n[4/4] Sunum raporu...")
    report = {
        "title": "WaiterMind — Algoritma Karşılaştırma Sonuçları",
        "dataset": {
            "users_total": EXPERIMENT_USER_COUNT,
            "menu_items": EXPERIMENT_MENU_COUNT,
            "combination_users_evaluated": ALGORITHM_COMPARISON_USER_LIMIT,
            "single_item_users_evaluated": EXPERIMENT_USER_COUNT,
            "single_item_menu": "Yalnızca içecekler (drink/coffee) — tek ürün senaryosu",
            "combination_menu": "Tam menü [main + drink + dessert]",
        },
        "fitness_formula": fitness_doc["formula"],
        "weighting_mode": fitness_doc.get("weighting_mode", "fuzzy_adaptive"),
        "fuzzy_rules": fitness_doc.get("fuzzy_rules", []),
        "fitness_weights": {
            k: {"weight": v["weight"], "name": v["turkish"]}
            for k, v in fitness_doc["weights"].items()
        },
        "combination_results": _annotate_best_rows(
            combo_summary.to_dict(orient="records") if not combo_summary.empty else []
        ),
        "single_item_results": _annotate_best_rows(
            single_summary.to_dict(orient="records") if not single_summary.empty else []
        ),
        "plots_for_presentation": {
            "fitness_weights": "results/plots/fitness_weights.png",
            "combination_fitness": "results/plots/combination_algorithm_fitness.png",
            "combination_time": "results/plots/combination_algorithm_time.png",
            "combination_divergence": "results/plots/combination_algorithm_divergence.png",
            "single_item_fitness": "results/plots/single_item_algorithm_fitness.png",
            "single_item_time": "results/plots/single_item_algorithm_time.png",
            "single_item_divergence": "results/plots/single_item_algorithm_divergence.png",
        },
        "elapsed_seconds": round(time.time() - start, 1),
    }

    with open("results/presentation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("SUNUM PAKETİ HAZIR")
    print("=" * 70)
    print(f"Süre: {report['elapsed_seconds']} sn")
    for name, path in report["plots_for_presentation"].items():
        print(f"  {name}: {path}")
    print("  rapor: results/presentation_report.json")
    print("  ağırlıklar: results/fitness_weights.json")


if __name__ == "__main__":
    main()
