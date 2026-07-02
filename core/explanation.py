"""
Açıklanabilir öneri metinleri.
"""

from __future__ import annotations

from typing import Any, Dict, List, Union

User = Dict[str, Any]
ItemOrCombo = Union[Dict[str, Any], List[Dict[str, Any]]]


def _is_combination(item_or_combo: ItemOrCombo) -> bool:
    return isinstance(item_or_combo, list)


def build_reason_text(
    user: User,
    item_or_combo: ItemOrCombo,
    details: Dict[str, float],
    final_score: float,
) -> str:
    """Türkçe açıklama metni üret."""
    reasons: List[str] = []

    if details.get("taste_score", 0) >= 0.65:
        reasons.append("kullanıcı tercihleriyle uyumlu")
    if details.get("calorie_score", 0) >= 0.70:
        goal = str(user.get("goal", "")).lower()
        if goal == "lose_weight":
            reasons.append("kalori açığı/hedefiyle uyumlu")
        elif goal == "gain_muscle":
            reasons.append("protein ve kalori hedefiyle uyumlu")
        else:
            reasons.append("kalori hedefiyle uyumlu")
    if details.get("macro_score", 0) >= 0.70:
        reasons.append("makro besin dengesi iyi")
    if details.get("allergy_score", 1) >= 1.0:
        reasons.append("alerji riski yok")
    if details.get("diet_score", 0) >= 1.0:
        diet = user.get("diet_preference", "")
        if diet and diet != "omnivore":
            reasons.append(f"{diet} beslenme tipine uygun")
    if details.get("stock_score", 0) >= 0.65:
        reasons.append("stokta mevcut")
    if details.get("price_score", 0) >= 0.70:
        reasons.append("fiyat/kalori dengesi uygun")

    if not reasons:
        reasons.append("genel uygunluk skoru diğer seçeneklere göre daha yüksek")

    kind = "kombinasyon" if _is_combination(item_or_combo) else "ürün"
    joined = ", ".join(reasons)
    return (
        f"Bu {kind} önerildi çünkü {joined}. "
        f"Nihai skor: {final_score:.1f}/100."
    )
