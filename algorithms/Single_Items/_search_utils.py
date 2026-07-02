"""Single-item metaheuristic arama yardımcıları."""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

from core.recommendation_score import calculate_recommendation_score

MenuItem = Dict[str, str]
User = Dict[str, str]
ScoreFn = Callable[[User, MenuItem], float]


def default_score_fn(user: User, item: MenuItem) -> float:
    return calculate_recommendation_score(user, item)


def best_item(user: User, menu: List[MenuItem], score_fn: ScoreFn = default_score_fn) -> Tuple[Optional[MenuItem], float]:
    if not menu:
        return None, -9999.0
    best = max(menu, key=lambda item: score_fn(user, item))
    return best, score_fn(user, best)


def random_neighbor(
    menu: List[MenuItem],
    current: MenuItem,
    rng: random.Random,
) -> MenuItem:
    """Mevcut öğeden farklı rastgele bir komşu seç."""
    if len(menu) <= 1:
        return current
    candidates = [item for item in menu if item.get("id") != current.get("id")]
    return rng.choice(candidates) if candidates else current
