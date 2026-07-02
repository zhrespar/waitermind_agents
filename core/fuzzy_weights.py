"""
Fuzzy logic tabanlı adaptif ağırlıklandırma.

Kullanıcı profili ve ürün/kombinasyon bağlamına göre kriter ağırlıkları
yumuşak geçişli (fuzzy) üyelik fonksiyonlarıyla ayarlanır.
Tüm algoritmalar recommendation_score üzerinden bu ağırlıkları kullanır.
"""

from __future__ import annotations

from typing import Any, Dict, List

from core.recommendation_config import RECOMMENDATION_WEIGHTS

User = Dict[str, Any]
Item = Dict[str, Any]


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        return weights
    return {key: value / total for key, value in weights.items()}


def count_values(value: Any) -> int:
    if value is None:
        return 0
    values = str(value).replace(",", "-").split("-")
    return len([v for v in values if v.strip()])


def fuzzy_high(value: float) -> float:
    """Trapezoidal yüksek üyelik: 0.3 altı 0, 0.7 üstü 1."""
    if value <= 0.3:
        return 0.0
    if value >= 0.7:
        return 1.0
    return (value - 0.3) / 0.4


def fuzzy_low(value: float) -> float:
    """Trapezoidal düşük üyelik."""
    if value <= 0.3:
        return 1.0
    if value >= 0.7:
        return 0.0
    return (0.7 - value) / 0.4


def _stock_input(stock_quantity: float) -> float:
    if stock_quantity >= 30:
        return 1.0
    if stock_quantity >= 15:
        return 0.7
    if stock_quantity >= 5:
        return 0.4
    return 0.2


def _price_input(price: float) -> float:
    if price <= 150:
        return 0.8
    if price <= 350:
        return 0.5
    return 0.3


def get_fuzzy_weights(user: User, item: Item) -> Dict[str, float]:
    """
    Legacy ML feature ağırlıkları (5 bileşen).
    calculate_fitness_components / feature_engineering için korunur.
    """
    calorie_mode = str(user.get("calorie_mode", "no")).lower()
    liked_count = count_values(user.get("liked_categories", ""))
    stock_quantity = float(item.get("stock_quantity", 0))
    price = float(item.get("price", 0))

    preference_input = min(liked_count / 5, 1.0)
    calorie_input = 1.0 if calorie_mode == "yes" else 0.3
    stock_input = _stock_input(stock_quantity)
    price_input = _price_input(price)

    weights = {
        "preference": 0.42 + 0.08 * fuzzy_high(preference_input),
        "calorie_health": 0.20 + 0.08 * fuzzy_high(calorie_input),
        "stock_waste": 0.13 + 0.07 * fuzzy_high(stock_input),
        "menu_ranking": 0.07,
        "price": 0.03 + 0.02 * fuzzy_low(price_input),
    }
    return normalize_weights(weights)


def get_adaptive_recommendation_weights(user: User, items: List[Item]) -> Dict[str, float]:
    """
    Ana öneri skoru için fuzzy adaptif ağırlıklar.

    Sabit RECOMMENDATION_WEIGHTS taban alınır; kullanıcı profili ve
    ürün/kombinasyon bağlamına göre ölçeklenir, sonra normalize edilir.

    Kurallar (fuzzy):
    - Çok tercih belirtilmiş → taste_score artar
    - Kalori modu açık → calorie_score + goal_score artar
    - Fiyat hassasiyeti yüksek → price_score artar
    - Düşük stok → stock_score artar
    - Vegan/vegetarian → diet_score artar
    """
    if not items:
        return dict(RECOMMENDATION_WEIGHTS)

    primary = items[0]
    w = dict(RECOMMENDATION_WEIGHTS)

    liked_count = count_values(user.get("liked_categories", ""))
    calorie_mode = str(user.get("calorie_mode", "no")).lower() == "yes"
    price_sens = str(user.get("price_sensitivity", "medium")).lower()
    diet = str(user.get("diet_preference", "omnivore")).lower()

    min_stock = min(float(i.get("stock_quantity", 0) or 0) for i in items)
    total_price = sum(float(i.get("price", 0) or 0) for i in items)

    pref_mu = fuzzy_high(min(liked_count / 5, 1.0))
    cal_mu = fuzzy_high(1.0 if calorie_mode else 0.3)
    stock_mu = fuzzy_high(_stock_input(min_stock))
    price_mu = fuzzy_high(1.0 if price_sens == "high" else (0.5 if price_sens == "medium" else 0.2))
    diet_mu = fuzzy_high(1.0 if diet in ("vegan", "vegetarian", "gluten_free") else 0.3)

    w["taste_score"] *= 1.0 + 0.18 * pref_mu
    w["calorie_score"] *= 1.0 + 0.22 * cal_mu
    w["goal_score"] *= 1.0 + 0.18 * cal_mu
    w["stock_score"] *= 1.0 + 0.20 * stock_mu
    w["price_score"] *= 1.0 + 0.25 * price_mu
    w["diet_score"] *= 1.0 + 0.15 * diet_mu

    if total_price > 600:
        w["price_score"] *= 1.0 + 0.10 * fuzzy_high(_price_input(total_price / len(items)))

    return normalize_weights(w)
