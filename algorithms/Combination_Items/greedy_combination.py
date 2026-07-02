"""
Greedy kombinasyon — her kategori/gen slotundan en yüksek skorlu ürünü seçer.
Hızlı baseline; tüm senaryolarda (full_meal, main_drink, vb.) çalışır.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from core.combination_template import resolve_combination_template
from core.recommendation_score import calculate_recommendation_score
from algorithms.Combination_Items.ga.chromosome import filter_valid_items

User = Dict[str, Any]
Menu = List[Dict[str, Any]]


def greedy_combination(user: User, menu: Menu) -> Tuple[Optional[List[Dict]], float]:
    """Senaryo şablonuna göre kategori bazlı greedy kombinasyon."""
    preferred = str(user.get("combination_scenario", "auto")).lower()
    template = resolve_combination_template(menu, preferred_scenario=preferred, user=user)
    if template is None:
        return None, -9999

    combo: List[Dict] = []
    for gene in template.gene_slots:
        pool = filter_valid_items(user, template.pools.get(gene, []))
        if not pool:
            return None, -9999
        best = max(pool, key=lambda item: calculate_recommendation_score(user, item))
        combo.append(best)

    score = calculate_recommendation_score(user, combo)
    return combo, score
