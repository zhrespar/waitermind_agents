"""
Artificial Bee Colony (ABC) — employed / onlooker / scout fazları.

Sınırlı menü uzayında scout arıları rastgele kaynak keşfeder,
onlooker arılar fitness oranına göre kaynak seçer.
"""

from __future__ import annotations

import random

from core.recommendation_score import calculate_recommendation_score


def bee_algorithm(user, menu, scout_bees=10, iterations=50, limit=8, seed=None):
    if not menu:
        return None, -9999

    rng = random.Random(seed)
    scout_bees = min(scout_bees, len(menu))

    sources = rng.sample(menu, scout_bees)
    trials = [0] * scout_bees
    scores = [calculate_recommendation_score(user, s) for s in sources]

    best_food = max(sources, key=lambda s: calculate_recommendation_score(user, s))
    best_score = calculate_recommendation_score(user, best_food)

    for _ in range(iterations):
        # Employed phase — komşu kaynak dene
        for i, source in enumerate(sources):
            neighbor = rng.choice(menu)
            neighbor_score = calculate_recommendation_score(user, neighbor)
            if neighbor_score > scores[i]:
                sources[i] = neighbor
                scores[i] = neighbor_score
                trials[i] = 0
                if neighbor_score > best_score:
                    best_food = neighbor
                    best_score = neighbor_score
            else:
                trials[i] += 1

        # Onlooker phase — fitness oranına göre seçim
        total = sum(max(s, 0.01) for s in scores)
        probs = [max(s, 0.01) / total for s in scores]
        for _ in range(scout_bees):
            chosen_idx = rng.choices(range(scout_bees), weights=probs, k=1)[0]
            candidate = rng.choice(menu)
            candidate_score = calculate_recommendation_score(user, candidate)
            if candidate_score > scores[chosen_idx]:
                sources[chosen_idx] = candidate
                scores[chosen_idx] = candidate_score
                trials[chosen_idx] = 0
                if candidate_score > best_score:
                    best_food = candidate
                    best_score = candidate_score

        # Scout phase — abandon stale sources
        for i, trial in enumerate(trials):
            if trial >= limit:
                sources[i] = rng.choice(menu)
                scores[i] = calculate_recommendation_score(user, sources[i])
                trials[i] = 0

    return best_food, best_score
