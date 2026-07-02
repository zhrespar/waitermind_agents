"""
ML pipeline için özellik mühendisliği.

Ham kullanıcı ve menü öğesi alanlarından türetilmiş skorlar üretir.
Eğitim ve inference (MLPredictionAgent) aynı fonksiyonları kullanır.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from core.filters import has_allergy_conflict, is_available
from core.fitness import (
    calculate_calorie_score,
    calculate_fitness_components,
    calculate_preference_score,
    calculate_price_score,
    calculate_stock_score,
    safe_float,
    split_values,
)

User = Dict[str, Any]
Item = Dict[str, Any]

# Eğitimde kullanılan temel skor sütunları (fitness bileşenleri).
BASE_SCORE_FEATURES: List[str] = [
    "preference_score",
    "calorie_health_score",
    "stock_score",
    "waste_score",
    "menu_ranking_score",
    "price_score",
]

# Yeni mühendislik özellikleri.
ENGINEERED_FEATURES: List[str] = [
    "calorie_target_deviation",
    "macro_compatibility_score",
    "preference_match_score",
    "allergy_compatibility",
    "price_compatibility",
    "activity_level_effect",
    "goal_alignment_score",
    "protein_ratio",
    "stock_price_ratio",
]

FEATURE_COLUMNS: List[str] = BASE_SCORE_FEATURES + ENGINEERED_FEATURES

# Etiket (selection_score) formülünde doğrudan kullanılan özellikler.
# Bu sütunlar FEATURE_COLUMNS içinde de yer alır → target leakage riski.
# Dürüst genelleme ölçümü için RAW_LEAKAGE_FREE_FEATURES kullanın (leakage_audit.py).
LABEL_DERIVED_FEATURE_NAMES: List[str] = [
    "preference_match_score",
    "goal_alignment_score",
    "macro_compatibility_score",
    "calorie_target_deviation",
    "allergy_compatibility",
    "price_compatibility",
    "activity_level_effect",
    "stock_score",
    "preference_score",       # = preference_match_score
    "calorie_health_score",   # = goal_alignment_score (calorie_mode=yes)
    "price_score",              # = price_compatibility
]


def _activity_factor(activity: str) -> float:
    activity = str(activity).lower()
    if activity == "low":
        return 0.90
    if activity == "high":
        return 1.15
    return 1.00


def _goal_calorie_target(user: User) -> float:
    """Kullanıcı hedefine göre hedef kalori (öğe düzeyi proxy)."""
    goal = str(user.get("goal", "")).lower()
    daily = safe_float(user.get("daily_calorie_intake", 0))
    if daily > 0:
        return daily / 3.0

    defaults = {
        "lose_weight": 450.0,
        "maintain_weight": 600.0,
        "gain_muscle": 700.0,
        "healthy_eating": 550.0,
        "healthy": 550.0,
    }
    return defaults.get(goal, 550.0)


def compute_calorie_target_deviation(user: User, item: Item) -> float:
    """
    Kalori hedef sapması — 0 (mükemmel uyum) ile 1 (yüksek sapma) arası.
    """
    target = _goal_calorie_target(user)
    calories = safe_float(item.get("calories", 0))
    activity = _activity_factor(str(user.get("activity_level", "medium")))
    adjusted = calories / activity

    if target <= 0:
        return 0.5

    relative_error = abs(adjusted - target) / target
    return float(np.clip(relative_error, 0.0, 1.0))


def compute_macro_compatibility_score(user: User, item: Item) -> float:
    """Makro besin uyumluluk skoru (0–1)."""
    protein = safe_float(item.get("protein", 0))
    carbs = safe_float(item.get("carbs", 0))
    fat = safe_float(item.get("fat", 0))
    total = protein + carbs + fat
    if total <= 0:
        return 0.5

    protein_ratio = protein / total
    fat_ratio = fat / total
    score = 0.45

    goal = str(user.get("goal", "")).lower()
    if goal == "gain_muscle" and protein >= 25:
        score += 0.30
    elif goal == "lose_weight" and fat_ratio <= 0.30:
        score += 0.25
    elif goal in ("healthy", "healthy_eating") and protein >= 15 and fat <= 30:
        score += 0.25
    else:
        if protein_ratio >= 0.20:
            score += 0.15
        if fat_ratio <= 0.35:
            score += 0.10

    if 0.15 <= carbs / total <= 0.55:
        score += 0.10

    return float(np.clip(score, 0.0, 1.0))


def compute_preference_match_score(user: User, item: Item) -> float:
    """Kullanıcı tercih eşleşmesi — liked/disliked etiket uyumu."""
    return calculate_preference_score(user, item)


def compute_allergy_compatibility(user: User, item: Item) -> float:
    """Alerji uyumluluğu — 1.0 güvenli, 0.0 çakışma."""
    return 0.0 if has_allergy_conflict(user, item) else 1.0


def compute_price_compatibility(user: User, item: Item) -> float:
    """Fiyat uyumluluğu — düşük fiyat yüksek skor."""
    return calculate_price_score(item)


def compute_activity_level_effect(user: User, item: Item) -> float:
    """
    Aktivite seviyesi etkisi — yüksek aktivitede protein/kalori dengesi.
    """
    activity = str(user.get("activity_level", "medium")).lower()
    calories = safe_float(item.get("calories", 0))
    protein = safe_float(item.get("protein", 0))

    if activity == "high":
        if protein >= 30 and 500 <= calories <= 850:
            return 1.0
        if protein >= 20:
            return 0.75
        return 0.45

    if activity == "low":
        if calories <= 550:
            return 1.0
        if calories <= 750:
            return 0.70
        return 0.40

    if 400 <= calories <= 750:
        return 0.90
    return 0.60


def compute_goal_alignment_score(user: User, item: Item) -> float:
    """Sağlık hedefi uyumu — kalori modu ve hedef birlikte."""
    calorie_mode = str(user.get("calorie_mode", "no")).lower()
    if calorie_mode != "yes":
        return 0.70
    return calculate_calorie_score(user, item)


def compute_engineered_features(user: User, item: Item) -> Dict[str, float]:
    """Tüm mühendislik özelliklerini hesapla."""
    calorie_dev = compute_calorie_target_deviation(user, item)
    return {
        "calorie_target_deviation": calorie_dev,
        "calorie_target_deviation_score": 1.0 - calorie_dev,
        "macro_compatibility_score": compute_macro_compatibility_score(user, item),
        "preference_match_score": compute_preference_match_score(user, item),
        "allergy_compatibility": compute_allergy_compatibility(user, item),
        "price_compatibility": compute_price_compatibility(user, item),
        "activity_level_effect": compute_activity_level_effect(user, item),
        "goal_alignment_score": compute_goal_alignment_score(user, item),
        "protein_ratio": _protein_ratio(item),
        "stock_price_ratio": _stock_price_ratio(item),
    }


def _protein_ratio(item: Item) -> float:
    protein = safe_float(item.get("protein", 0))
    calories = safe_float(item.get("calories", 1))
    if calories <= 0:
        return 0.0
    return float(np.clip(protein / (calories / 100.0) / 10.0, 0.0, 1.0))


def _stock_price_ratio(item: Item) -> float:
    stock = safe_float(item.get("stock_quantity", 0))
    price = safe_float(item.get("price", 1))
    if price <= 0:
        return 0.0
    return float(np.clip(stock / (price / 10.0) / 20.0, 0.0, 1.0))


def build_feature_row(user: User, item: Item) -> Optional[Dict[str, float]]:
    """
    Geçerli user-item çifti için tam özellik vektörü oluştur.

    Geçersiz (stok/alerji) öğeler için None döner.
    """
    if not is_available(item) or has_allergy_conflict(user, item):
        return None

    components = calculate_fitness_components(user, item)
    if not components["valid"]:
        return None

    engineered = compute_engineered_features(user, item)

    row = {
        "preference_score": components["preference"],
        "calorie_health_score": components["calorie_health"],
        "stock_score": components["stock"],
        "waste_score": components["waste"],
        "menu_ranking_score": components["menu_ranking"],
        "price_score": components["price"],
        "calorie_target_deviation": engineered["calorie_target_deviation"],
        "macro_compatibility_score": engineered["macro_compatibility_score"],
        "preference_match_score": engineered["preference_match_score"],
        "allergy_compatibility": engineered["allergy_compatibility"],
        "price_compatibility": engineered["price_compatibility"],
        "activity_level_effect": engineered["activity_level_effect"],
        "goal_alignment_score": engineered["goal_alignment_score"],
        "protein_ratio": engineered["protein_ratio"],
        "stock_price_ratio": engineered["stock_price_ratio"],
        "fitness_score": components["fitness"],
    }
    return row


def compute_selection_score(row: Dict[str, float]) -> float:
    """
    Etiket üretimi için birleşik seçim skoru (0–1).

    Ağırlıklar domain bilgisine dayanır; fitness_score doğrudan kullanılmaz
    (döngüsel bağımlılığı önlemek için).
    """
    return (
        0.22 * row["preference_match_score"]
        + 0.18 * row["goal_alignment_score"]
        + 0.15 * row["macro_compatibility_score"]
        + 0.12 * (1.0 - row["calorie_target_deviation"])
        + 0.10 * row["allergy_compatibility"]
        + 0.08 * row["price_compatibility"]
        + 0.08 * row["activity_level_effect"]
        + 0.07 * row["stock_score"]
    )


def features_from_components(components: Dict[str, Any], user: User, item: Item) -> Dict[str, float]:
    """
    MLPredictionAgent için — fitness bileşenlerinden tam feature vektörü.
    """
    engineered = compute_engineered_features(user, item)
    return {
        "preference_score": components["preference"],
        "calorie_health_score": components["calorie_health"],
        "stock_score": components["stock"],
        "waste_score": components["waste"],
        "menu_ranking_score": components["menu_ranking"],
        "price_score": components["price"],
        "calorie_target_deviation": engineered["calorie_target_deviation"],
        "macro_compatibility_score": engineered["macro_compatibility_score"],
        "preference_match_score": engineered["preference_match_score"],
        "allergy_compatibility": engineered["allergy_compatibility"],
        "price_compatibility": engineered["price_compatibility"],
        "activity_level_effect": engineered["activity_level_effect"],
        "goal_alignment_score": engineered["goal_alignment_score"],
        "protein_ratio": engineered["protein_ratio"],
        "stock_price_ratio": engineered["stock_price_ratio"],
    }
