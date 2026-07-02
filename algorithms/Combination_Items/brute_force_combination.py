"""
Brute force kombinasyon araması — küçük menüler için optimal baseline.

Aktif senaryodaki tüm gen slot kombinasyonlarını tarar
(ör. full_meal → main × drink × dessert).
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Tuple

from core.combination_template import resolve_combination_template
from core.recommendation_score import calculate_recommendation_score
from algorithms.Combination_Items.ga.chromosome import filter_valid_items

User = Dict[str, Any]
Menu = List[Dict[str, Any]]


def brute_force_combination(user: User, menu: Menu) -> Tuple[Optional[List[Dict]], float]:
    """Tüm geçerli kromozom kombinasyonlarını tara."""
    preferred = str(user.get("combination_scenario", "auto")).lower()
    template = resolve_combination_template(menu, preferred_scenario=preferred, user=user)
    if template is None:
        return None, -9999

    pools = [
        filter_valid_items(user, template.pools.get(gene, []))
        for gene in template.gene_slots
    ]
    if any(not pool for pool in pools):
        return None, -9999

    best_combo = None
    best_score = -9999.0

    for combo in itertools.product(*pools):
        combo_list = list(combo)
        score = calculate_recommendation_score(user, combo_list)
        if score > best_score:
            best_score = score
            best_combo = combo_list

    return best_combo, best_score
