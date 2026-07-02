"""
Tam değerlendirme akışı — sentetik veri üretimi, ML ve algoritma karşılaştırması.

1. Genişletilmiş sentetik kullanıcı + menü üret
2. ML interactions.csv oluştur
3. 8 ML modelini tüm metriklerle karşılaştır
4. Kombinasyon algoritmalarını sentetik veri üzerinde çalıştır
5. ML leakage denetimi + birincil metrikler
6. Özet rapor yaz
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algorithms.Combination_Items.ga.data_generation import save_synthetic_datasets
from experiments.data_config import (
    ALGORITHM_COMPARISON_USER_LIMIT,
    EXPERIMENT_MENU_COUNT,
    EXPERIMENT_RANDOM_SEED,
    EXPERIMENT_USER_COUNT,
    SYNTHETIC_INTERACTIONS_CSV,
    ensure_project_root,
    resolve_path,
)
from experiments.run_algorithm_comparison import main as run_algo_comparison
from ml.generate_training_data import build_interactions_dataset
from ml.run_model_comparison import main as run_ml_comparison


def main() -> None:
    ensure_project_root()
    start = time.time()
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/ml", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    print("=" * 70)
    print("WAITERMIND — Tam Değerlendirme (Sentetik Veri)")
    print("=" * 70)

    # 1) Sentetik kullanıcı + menü
    print(f"\n[1/6] Sentetik veri üretiliyor: {EXPERIMENT_USER_COUNT} kullanıcı, {EXPERIMENT_MENU_COUNT} menü...")
    menu_path, users_path = save_synthetic_datasets(
        user_count=EXPERIMENT_USER_COUNT,
        menu_count=EXPERIMENT_MENU_COUNT,
        seed=EXPERIMENT_RANDOM_SEED,
    )
    print(f"  Menü: {menu_path}")
    print(f"  Kullanıcı: {users_path}")

    # 2) ML interactions
    print("\n[2/6] ML eğitim verisi (interactions) oluşturuluyor...")
    interactions = build_interactions_dataset(users_path=users_path, menu_path=menu_path)
    interactions.to_csv(resolve_path(SYNTHETIC_INTERACTIONS_CSV), index=False)
    class_dist = interactions["selected"].value_counts(normalize=True).to_dict()
    print(f"  Satır: {len(interactions):,}")
    print(f"  Sınıf dağılımı: {class_dist}")

    # 3) ML model karşılaştırması
    print("\n[3/6] ML modelleri eğitiliyor ve karşılaştırılıyor (5-fold CV, tüm metrikler)...")
    ml_results = run_ml_comparison(SYNTHETIC_INTERACTIONS_CSV)

    # 4) Algoritma karşılaştırması
    print(f"\n[4/6] Algoritma karşılaştırması ({ALGORITHM_COMPARISON_USER_LIMIT} kullanıcı)...")
    algo_summary = run_algo_comparison(
        data_source="synthetic",
        user_limit=ALGORITHM_COMPARISON_USER_LIMIT,
        regenerate=False,
    )

    # 5) Leakage audit + birincil ML metrikleri
    print("\n[5/6] ML leakage denetimi ve birincil metrikler...")
    import subprocess
    subprocess.run([sys.executable, "ml/leakage_audit.py"], check=True)
    subprocess.run([sys.executable, "ml/evaluate_model.py"], check=True)

    primary_metrics = {}
    primary_path = resolve_path("results/ml/primary_metrics.json")
    if os.path.exists(primary_path):
        with open(primary_path, encoding="utf-8") as handle:
            primary_metrics = json.load(handle)

    # 6) Özet rapor
    print("\n[6/6] Özet rapor yazılıyor...")
    report = {
        "dataset": {
            "users": EXPERIMENT_USER_COUNT,
            "menu_items": EXPERIMENT_MENU_COUNT,
            "interactions": len(interactions),
            "class_distribution": class_dist,
            "seed": EXPERIMENT_RANDOM_SEED,
        },
        "ml_best_model": ml_results.iloc[0].to_dict() if not ml_results.empty else {},
        "ml_all_models": ml_results.to_dict(orient="records"),
        "algorithm_summary": algo_summary.to_dict(orient="records"),
        "ml_primary_metrics": primary_metrics,
        "elapsed_seconds": round(time.time() - start, 1),
    }

    report_path = "results/full_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("TAMAMLANDI")
    print("=" * 70)
    print(f"Süre: {report['elapsed_seconds']} sn")
    print("\nÇıktılar:")
    print("  results/ml/model_comparison.csv")
    print("  results/plots/ml_model_comparison_all_metrics.png")
    print("  results/plots/ml_model_comparison_heatmap.png")
    print("  results/algorithm_comparison.csv")
    print("  results/algorithm_comparison_summary.csv")
    print("  results/plots/algorithm_comparison_fitness.png")
    print("  results/plots/algorithm_comparison_divergence.png")
    print(f"  {report_path}")


if __name__ == "__main__":
    main()
