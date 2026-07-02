"""Tabu search — son ziyaret edilen öğeleri yasak listesinde tutar (aspiration ile)."""

from __future__ import annotations

import random

from algorithms.Single_Items._search_utils import random_neighbor
from core.recommendation_score import calculate_recommendation_score


def tabu_search(user, menu, iterations=100, tabu_size=10, seed=None):
    if not menu:
        return None, -9999

    rng = random.Random(seed)
    current = rng.choice(menu)
    current_score = calculate_recommendation_score(user, current)

    best = current
    best_score = current_score
    tabu_ids: list = []

    for _ in range(iterations):
        candidates = []
        sample_size = min(len(menu), max(10, len(menu) // 2))
        for neighbor in rng.sample(menu, sample_size):
            nid = neighbor.get("id")
            score = calculate_recommendation_score(user, neighbor)
            if nid in tabu_ids and score <= best_score:
                continue
            candidates.append((neighbor, score))

        if not candidates:
            neighbor = random_neighbor(menu, current, rng)
            neighbor_score = calculate_recommendation_score(user, neighbor)
        else:
            neighbor, neighbor_score = max(candidates, key=lambda x: x[1])

        if neighbor_score > current_score or neighbor.get("id") not in tabu_ids:
            current = neighbor
            current_score = neighbor_score

        if current_score > best_score:
            best = current
            best_score = current_score

        tabu_ids.append(current.get("id"))
        if len(tabu_ids) > tabu_size:
            tabu_ids.pop(0)

    return best, best_score
