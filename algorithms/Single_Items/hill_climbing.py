"""Hill climbing — her adımda en iyi komşuya tırmanır (çoklu restart)."""

from __future__ import annotations

import random

from algorithms.Single_Items._search_utils import default_score_fn


def hill_climbing(user, menu, iterations=100, restarts=3, seed=None):
    if not menu:
        return None, -9999

    rng = random.Random(seed)
    score_fn = default_score_fn
    global_best = None
    global_best_score = -9999.0

    for _ in range(restarts):
        current = rng.choice(menu)
        current_score = score_fn(user, current)

        for _ in range(iterations):
            improved = False
            for neighbor in menu:
                if neighbor.get("id") == current.get("id"):
                    continue
                neighbor_score = score_fn(user, neighbor)
                if neighbor_score > current_score:
                    current = neighbor
                    current_score = neighbor_score
                    improved = True
            if not improved:
                break

        if current_score > global_best_score:
            global_best = current
            global_best_score = current_score

    return global_best, global_best_score
