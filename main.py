"""
WaiterMind — GA tabanlı restoran öneri sistemi.

Kullanıcıya kısa sorular sorar, menü yapısına göre algoritma seçer,
en uygun ürün veya kombinasyonu açıklamalı önerir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from core.menu_analysis import analyze_menu, select_recommendation_mode
from core.pipeline import filter_menu, recommend, recommend_with_comparison
from core.user_profile import collect_interactive_profile, load_profile_from_dataset
from experiments.data_config import (
    ensure_project_root,
    ensure_synthetic_data_exists,
    get_menu_csv,
    get_users_csv,
    load_datasets,
    resolve_path,
)


def line():
    print("=" * 70)


def load_menu(data_source: str = "synthetic"):
    menu, _, menu_path, _ = load_datasets(data_source=data_source)
    return menu, menu_path


def _ml_primary_f1_note() -> str:
    path = resolve_path("results/ml/primary_metrics.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            metrics = json.load(handle)
        cv_f1 = metrics.get("cv_f1")
        if cv_f1 is not None:
            return f"leakage-free F1 ≈ {cv_f1:.2f}"
    return "leakage-free F1 için: python ml/leakage_audit.py"


def show_recommendation(result):
    line()
    print(f"Algoritma: {result.algorithm_name}")
    print(f"Mod: {result.mode}")
    if result.mode == "combination" and result.combination_scenario:
        print(f"Senaryo: {result.combination_scenario_label} ({result.combination_scenario})")
        if result.gene_slots:
            print(f"Kromozom yapısı: [{' → '.join(result.gene_slots)}]")
    print(f"Skor: {result.final_score:.2f}/100")
    print(f"Süre: {result.execution_time:.4f} sn")

    if result.recommendation is None:
        print("\nÖneri bulunamadı.")
        return

    if isinstance(result.recommendation, list):
        print("\nÖnerilen Kombinasyon:")
        for item in result.recommendation:
            itype = item.get("item_type", "")
            print(f"  • [{itype}] {item['name']}")
    else:
        print(f"\nÖnerilen Ürün: {result.recommendation['name']}")

    if result.details:
        print("\nSkor Detayları:")
        for key, val in result.details.items():
            if key.endswith("_score") and isinstance(val, (int, float)):
                print(f"  {key}: {val:.3f}")

    print(f"\nAçıklama:\n  {result.reason_text}")
    line()


def main():
    ensure_project_root()

    parser = argparse.ArgumentParser(description="WaiterMind öneri demo")
    parser.add_argument(
        "--data",
        choices=["synthetic", "raw"],
        default="synthetic",
        help="Veri kaynağı (varsayılan: sentetik)",
    )
    args = parser.parse_args()

    if args.data == "synthetic":
        ensure_synthetic_data_exists()

    print("\nWAITERMIND — Restoran Karar Destek ve Öneri Sistemi")
    print("Genetik Algoritma + Kural Tabanlı Çok Kriterli Karar Verme")
    line()

    menu, menu_path = load_menu(args.data)
    users_path = get_users_csv(args.data)
    user_count = len(pd.read_csv(resolve_path(users_path)))

    print(f"Veri kaynağı: {args.data}")
    print(f"Menü dosyası: {menu_path}")

    print("\nDemo modu:")
    print("1. İnteraktif (soruları cevapla)")
    print("2. Veri setinden örnek kullanıcı")
    choice = input("\nSeçim (1/2): ").strip() or "2"

    if choice == "1":
        user = collect_interactive_profile()
        filtered = filter_menu(user, menu)
        profile = analyze_menu(
            filtered,
            preferred_scenario=user.get("combination_scenario", "auto"),
            user=user,
        )
    else:
        idx = input(f"Kullanıcı indeksi (0-{user_count - 1}, varsayılan 0): ").strip()
        user = load_profile_from_dataset(
            int(idx) if idx.isdigit() else 0,
            users_path=users_path,
        )
        filtered = filter_menu(user, menu)
        profile = analyze_menu(
            filtered,
            preferred_scenario=user.get("combination_scenario", "auto"),
            user=user,
        )

    print(f"Menü: {profile.total_items} uygun ürün | Mod: {profile.menu_mode}")
    if profile.supports_combination:
        print(f"Kombinasyon senaryosu: {profile.combination_scenario_label_tr}")
        print(f"  Gen slotları: {' → '.join(profile.combination_gene_slots)}")
        print(f"  Arama uzayı: ~{profile.combination_space_size} olasılık")
        if profile.appetizers:
            print(f"  Atıştırmalık: {len(profile.appetizers)} ürün")
        if profile.alcoholic_drinks:
            print(f"  Alkollü içecek (menüde): {len(profile.alcoholic_drinks)} ürün")

    mode = select_recommendation_mode(user, profile)
    print(f"\nSeçilen öneri modu: {mode}")

    print("\n--- ANA ÖNERİ ---")
    result = recommend(user, menu)
    show_recommendation(result)

    compare = input("\nTüm algoritmaları karşılaştırmak ister misiniz? (yes/no): ").strip().lower()
    if compare == "yes":
        print("\n--- ALGORİTMA KARŞILAŞTIRMASI ---")
        best, all_results = recommend_with_comparison(user, menu)
        for r in sorted(all_results, key=lambda x: x.final_score, reverse=True):
            name = r.recommendation
            if isinstance(name, list):
                name = " + ".join(i["name"] for i in name)
            elif name:
                name = name.get("name", "?")
            print(f"  {r.algorithm_name:22s} | skor={r.final_score:.2f} | {r.execution_time:.4f}s | {name}")

    print(f"\nNot: ML modülü deneyseldir ({_ml_primary_f1_note()}). Ana sistem kural+GA tabanlıdır.")
    line()


if __name__ == "__main__":
    main()
