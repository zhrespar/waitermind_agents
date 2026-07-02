"""Simulated annealing — sıcaklık ile kötü komşuları kabul ederek yerel optimumdan kaçınır."""

from __future__ import annotations

import math
import random

from algorithms.Single_Items._search_utils import random_neighbor
from core.recommendation_score import calculate_recommendation_score


def simulated_annealing(
    user,
    menu,
    temperature=100.0,
    cooling_rate=0.95,
    iterations=100,
    seed=None,
):
    if not menu:
        return None, -9999

    rng = random.Random(seed)
    current = rng.choice(menu)
    current_score = calculate_recommendation_score(user, current)

    best = current
    best_score = current_score
    temp = temperature

    for _ in range(iterations):
        neighbor = random_neighbor(menu, current, rng)
        neighbor_score = calculate_recommendation_score(user, neighbor)
        delta = neighbor_score - current_score

        if delta > 0 or (temp > 1e-6 and rng.random() < math.exp(delta / temp)):
            current = neighbor
            current_score = neighbor_score

        if current_score > best_score:
            best = current
            best_score = current_score

        temp *= cooling_rate

    return best, best_score
