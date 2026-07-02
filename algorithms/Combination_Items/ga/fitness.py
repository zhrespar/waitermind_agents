"""
GA fitness — merkezi recommendation_score delegasyonu.

Tüm algoritmalar core.recommendation_score.calculate_recommendation_score kullanır.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from core.recommendation_config import INVALID_SCORE
from core.recommendation_score import (
    calculate_recommendation_score,
    compute_score_details,
    passes_hard_constraints,
)
from algorithms.Combination_Items.ga.chromosome import Chromosome, is_valid_chromosome

User = Dict[str, Any]
INVALID_FITNESS = INVALID_SCORE


def calculate_combination_fitness(
    user: User,
    combination: Chromosome,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Kombinasyon skoru — merkezi fonksiyon."""
    if not combination or not is_valid_chromosome(user, combination):
        return INVALID_SCORE
    return calculate_recommendation_score(user, combination, weights=weights)


def calculate_fitness_breakdown(user: User, combination: Chromosome) -> Dict[str, float]:
    return compute_score_details(user, combination)


def calculate_combination_fitness_detailed(user: User, combination: Chromosome) -> Dict[str, Any]:
    result = calculate_recommendation_score(user, combination, return_details=True)
    if isinstance(result, dict):
        return {
            "fitness": result.get("final_score", INVALID_SCORE),
            "breakdown": {k: v for k, v in result.items() if k.endswith("_score")},
            "valid": result.get("valid", False),
        }
    return {"fitness": result, "breakdown": {}, "valid": result > INVALID_SCORE}
