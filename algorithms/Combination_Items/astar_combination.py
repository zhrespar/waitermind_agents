"""
A* kombinasyon araması — final skor merkezi recommendation_score ile hesaplanır.

Kategori sırası, aktif kombinasyon şablonundaki gen slotlarına göre belirlenir.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple

from core.combination_template import resolve_combination_template
from core.recommendation_score import calculate_recommendation_score
from algorithms.Combination_Items.ga.chromosome import filter_valid_items

User = Dict[str, Any]
Menu = List[Dict[str, Any]]


def get_best_possible_remaining_score(user: User, categories: List[List[Dict]], next_index: int) -> float:
    """Admissible olmayan ama yönlendirici heuristic: kalan slotların max tekil skoru."""
    total = 0.0
    for i in range(next_index, len(categories)):
        valid_scores = [
            calculate_recommendation_score(user, item)
            for item in categories[i]
        ]
        positive = [s for s in valid_scores if s > 0]
        if positive:
            total += max(positive)
    return total


def astar_combination(user: User, menu: Menu) -> Tuple[Optional[List[Dict]], float]:
    """Gen slot sırasına göre A* ile en iyi kombinasyonu bul."""
    preferred = str(user.get("combination_scenario", "auto")).lower()
    template = resolve_combination_template(menu, preferred_scenario=preferred, user=user)
    if template is None:
        return None, -9999

    categories = [
        filter_valid_items(user, template.pools.get(gene, []))
        for gene in template.gene_slots
    ]
    if any(len(category) == 0 for category in categories):
        return None, -9999

    priority_queue = []
    counter = 0
    start_state = {"index": 0, "combo": [], "g_score": 0.0}
    h_score = get_best_possible_remaining_score(user, categories, 0)
    heapq.heappush(priority_queue, (-(start_state["g_score"] + h_score), counter, start_state))

    best_combo = None
    best_score = -9999.0

    while priority_queue:
        _, _, state = heapq.heappop(priority_queue)
        index = state["index"]
        combo = state["combo"]
        g_score = state["g_score"]

        if index == len(categories):
            combination_score = calculate_recommendation_score(user, combo)
            if combination_score > best_score:
                best_score = combination_score
                best_combo = combo
            continue

        for item in categories[index]:
            item_score = calculate_recommendation_score(user, item)
            if item_score <= 0:
                continue
            new_combo = combo + [item]
            new_g_score = g_score + item_score
            h_score = get_best_possible_remaining_score(user, categories, index + 1)
            counter += 1
            heapq.heappush(
                priority_queue,
                (-(new_g_score + h_score), counter, {
                    "index": index + 1,
                    "combo": new_combo,
                    "g_score": new_g_score,
                }),
            )

    return best_combo, best_score
