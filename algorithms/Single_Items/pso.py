"""
Discrete PSO — parçacıklar menü öğeleridir.

Kişisel en iyi (pbest) ve küresel en iyi (gbest) skorlara göre
parçacıklar olasılıksal olarak daha iyi öğelere kaydırılır.
"""

from __future__ import annotations

import random

from core.recommendation_score import calculate_recommendation_score


def pso(user, menu, particles=20, iterations=50, seed=None):
    if not menu:
        return None, -9999

    rng = random.Random(seed)
    particles = min(particles, len(menu))

    swarm = rng.sample(menu, particles)
    pbest = {id(item): item for item in swarm}
    pbest_scores = {
        id(item): calculate_recommendation_score(user, item) for item in swarm
    }

    global_best = max(swarm, key=lambda item: calculate_recommendation_score(user, item))
    global_best_score = calculate_recommendation_score(user, global_best)

    for _ in range(iterations):
        for idx, particle in enumerate(swarm):
            score = calculate_recommendation_score(user, particle)
            pid = id(particle)

            if score > pbest_scores.get(pid, -9999):
                pbest[pid] = particle
                pbest_scores[pid] = score

            if score > global_best_score:
                global_best = particle
                global_best_score = score

            # Sosyal/bilişsel çekim: gbest veya pbest'e kayma olasılığı
            attractors = [global_best]
            personal = pbest.get(pid)
            if personal is not None:
                attractors.append(personal)

            if rng.random() < 0.7:
                swarm[idx] = rng.choice(attractors)
            else:
                swarm[idx] = rng.choice(menu)

    return global_best, global_best_score
