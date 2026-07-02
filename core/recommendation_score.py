"""
Merkezi öneri skoru — tüm algoritmalar bu fonksiyonu kullanır.

calculate_recommendation_score(user, item_or_combination, return_details=False)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from core.filters import has_allergy_conflict, is_available
from core.fitness import (
    calculate_calorie_score,
    calculate_preference_score,
    calculate_price_score,
    calculate_stock_score,
    safe_float,
)
from core.recommendation_config import (
    INVALID_SCORE,
    RECOMMENDATION_WEIGHTS,
    SCORE_MAX,
    SCORE_MIN,
)
from core.fuzzy_weights import get_adaptive_recommendation_weights

MenuItem = Dict[str, Any]
User = Dict[str, Any]
Combination = List[MenuItem]
ItemOrCombo = Union[MenuItem, Combination]


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _is_combination(item_or_combo: ItemOrCombo) -> bool:
    return isinstance(item_or_combo, list)


def _split_values(value: Any) -> List[str]:
    if value is None:
        return []
    return [
        part.strip().lower()
        for part in str(value).replace(",", "-").split("-")
        if part.strip()
    ]


def is_diet_compatible(user: User, item: MenuItem) -> bool:
    """Beslenme tipi uyumu."""
    diet = str(user.get("diet_preference", "omnivore")).lower()
    tags = _split_values(item.get("tags", ""))
    category = str(item.get("category", "")).lower()
    allergens = _split_values(item.get("allergens", ""))
    meat = {"beef", "chicken", "fish", "seafood", "lamb", "turkey", "shrimp"}

    if diet == "vegan":
        if category in meat or any(t in meat for t in tags):
            return False
        if "lactose" in allergens or "egg" in allergens:
            return False
    if diet == "vegetarian":
        if category in meat or any(t in meat for t in tags):
            return False
    if diet == "gluten_free" and "gluten" in allergens:
        return False
    return True


def passes_hard_constraints(user: User, item_or_combo: ItemOrCombo) -> bool:
    """Alerji, stok ve beslenme tipi sert kısıtları."""
    items = item_or_combo if _is_combination(item_or_combo) else [item_or_combo]
    for item in items:
        if not is_available(item):
            return False
        if has_allergy_conflict(user, item):
            return False
        if not is_diet_compatible(user, item):
            return False
    return True


def _taste_score(user: User, items: List[MenuItem]) -> float:
    scores = [calculate_preference_score(user, item) for item in items]
    return _clamp(sum(scores) / len(scores))


def _calorie_score(user: User, items: List[MenuItem]) -> float:
    if len(items) > 1:
        calorie_mode = str(user.get("calorie_mode", "no")).lower()
        if calorie_mode != "yes":
            return 0.70
        goal = str(user.get("goal", "")).lower()
        activity = str(user.get("activity_level", "medium")).lower()
        total_cal = sum(safe_float(i.get("calories", 0)) for i in items)
        total_protein = sum(safe_float(i.get("protein", 0)) for i in items)
        factor = 1.15 if activity == "high" else (0.90 if activity == "low" else 1.0)
        adjusted = total_cal / factor

        if goal == "lose_weight":
            if adjusted <= 900:
                return 1.0
            if adjusted <= 1100:
                return 0.75
            if adjusted <= 1300:
                return 0.45
            return 0.20
        if goal == "maintain_weight":
            if 800 <= adjusted <= 1200:
                return 1.0
            if 600 <= adjusted <= 1400:
                return 0.75
            return 0.45
        if goal == "gain_muscle":
            if total_protein >= 50:
                return 1.0
            if total_protein >= 35:
                return 0.80
            if total_protein >= 25:
                return 0.55
            return 0.30
        if goal in ("healthy", "healthy_eating"):
            if total_cal <= 1200 and total_protein >= 30:
                return 1.0
            if total_cal <= 1400:
                return 0.65
            return 0.40
        return 0.60
    return calculate_calorie_score(user, items[0])


def _macro_score(user: User, items: List[MenuItem]) -> float:
    total_p = sum(safe_float(i.get("protein", 0)) for i in items)
    total_c = sum(safe_float(i.get("carbs", 0)) for i in items)
    total_f = sum(safe_float(i.get("fat", 0)) for i in items)
    total = total_p + total_c + total_f
    macro = 0.5
    if total > 0:
        pr = total_p / total
        fr = total_f / total
        if 0.20 <= pr <= 0.40:
            macro += 0.25
        if fr <= 0.35:
            macro += 0.25
    return _clamp(macro)


def _allergy_score(user: User, items: List[MenuItem]) -> float:
    for item in items:
        if has_allergy_conflict(user, item):
            return 0.0
    return 1.0


def _diet_score(user: User, items: List[MenuItem]) -> float:
    scores = [1.0 if is_diet_compatible(user, i) else 0.0 for i in items]
    return sum(scores) / len(scores) if scores else 0.0


def _stock_score(items: List[MenuItem]) -> float:
    scores = [calculate_stock_score(i) for i in items]
    return _clamp(min(scores) if len(scores) > 1 else scores[0])


def _price_score(user: User, items: List[MenuItem]) -> float:
    sensitivity = str(user.get("price_sensitivity", "medium")).lower()
    if len(items) == 1:
        base = calculate_price_score(items[0])
    else:
        total = sum(safe_float(i.get("price", 0)) for i in items)
        if total <= 400:
            base = 1.0
        elif total <= 550:
            base = 0.85
        elif total <= 700:
            base = 0.65
        elif total <= 900:
            base = 0.45
        else:
            base = 0.25
    if sensitivity == "high":
        return _clamp(base * 1.1)
    if sensitivity == "low":
        return _clamp(base * 0.9 + 0.05)
    return base


def _preparation_time_score(items: List[MenuItem]) -> float:
    defaults = {"main": 15, "drink": 5, "dessert": 8, "side": 10, "coffee": 5}
    times = []
    for item in items:
        prep = item.get("preparation_time_min")
        if prep is None or prep == "":
            itype = str(item.get("item_type", "main")).lower()
            prep = defaults.get(itype, 12)
        times.append(safe_float(prep))
    if not times:
        return 0.5
    effective = max(times) + 0.3 * (sum(times) - max(times))
    if effective <= 12:
        return 1.0
    if effective <= 18:
        return 0.85
    if effective <= 25:
        return 0.65
    if effective <= 35:
        return 0.45
    return 0.25


def _goal_score(user: User, items: List[MenuItem]) -> float:
    """Sağlık hedefi uyumu — kalori modu + hedef birleşimi."""
    goal = str(user.get("goal", "")).lower()
    if str(user.get("calorie_mode", "no")).lower() != "yes":
        return 0.70
    if len(items) == 1:
        return calculate_calorie_score(user, items[0])
    return _calorie_score(user, items)


def compute_score_details(user: User, item_or_combo: ItemOrCombo) -> Dict[str, float]:
    """Alt kriter skorları (0–1)."""
    items = item_or_combo if _is_combination(item_or_combo) else [item_or_combo]
    return {
        "taste_score": _taste_score(user, items),
        "calorie_score": _calorie_score(user, items),
        "macro_score": _macro_score(user, items),
        "allergy_score": _allergy_score(user, items),
        "diet_score": _diet_score(user, items),
        "stock_score": _stock_score(items),
        "price_score": _price_score(user, items),
        "preparation_time_score": _preparation_time_score(items),
        "goal_score": _goal_score(user, items),
    }


def calculate_recommendation_score(
    user: User,
    item_or_combo: ItemOrCombo,
    return_details: bool = False,
    weights: Optional[Dict[str, float]] = None,
    use_fuzzy: bool = True,
) -> Union[float, Dict[str, Any]]:
    """
    Merkezi öneri skoru (0–100).

    use_fuzzy=True → kullanıcı/ürün bağlamına göre adaptif ağırlıklar (fuzzy logic).
    Hard constraint ihlali → INVALID_SCORE (-9999).
    """
    if not item_or_combo:
        result = {"final_score": INVALID_SCORE, "valid": False} if return_details else INVALID_SCORE
        return result

    if not passes_hard_constraints(user, item_or_combo):
        if return_details:
            return {
                "final_score": INVALID_SCORE,
                "valid": False,
                "reason_text": "Öneri geçersiz: alerji riski, stok yok veya beslenme tipi uyumsuz.",
            }
        return INVALID_SCORE

    details = compute_score_details(user, item_or_combo)
    if details["allergy_score"] < 1.0:
        if return_details:
            return {
                "final_score": INVALID_SCORE,
                "valid": False,
                "reason_text": "Alerji riski nedeniyle öneri geçersiz.",
                **details,
            }
        return INVALID_SCORE

    items = item_or_combo if _is_combination(item_or_combo) else [item_or_combo]
    if weights is not None:
        w = weights
    elif use_fuzzy:
        w = get_adaptive_recommendation_weights(user, items)
    else:
        w = RECOMMENDATION_WEIGHTS

    weighted = sum(w[key] * details[key] for key in w)
    final = round(SCORE_MIN + weighted * (SCORE_MAX - SCORE_MIN), 2)

    if return_details:
        from core.explanation import build_reason_text
        return {
            "final_score": final,
            "valid": True,
            "adaptive_weights": {k: round(v, 4) for k, v in w.items()},
            "use_fuzzy": use_fuzzy,
            **details,
            "reason_text": build_reason_text(user, item_or_combo, details, final),
        }
    return final
