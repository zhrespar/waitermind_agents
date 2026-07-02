"""
Genetik algoritma ile menü kombinasyon önerisi — geriye dönük uyumlu arayüz.

Detaylı implementasyon algorithms.Combination_Items.ga paketinde modüler
olarak organize edilmiştir. Bu dosya main.py ve deney scriptlerinin
mevcut import yapısını korur.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from algorithms.Combination_Items.ga.config import GAConfig
from algorithms.Combination_Items.ga.ga_optimizer import GAResult, run_genetic_algorithm

MenuItem = Dict[str, Any]
User = Dict[str, Any]
Menu = List[MenuItem]


def genetic_combination(
    user: User,
    menu: Menu,
    config: Optional[GAConfig] = None,
    return_history: bool = False,
) -> Tuple[Optional[List[MenuItem]], float] | Tuple[Optional[List[MenuItem]], float, Any]:
    """
    Kullanıcı profiline uygun [main, drink, dessert] kombinasyonu öner.

    Args:
        user: Kullanıcı profili sözlüğü.
        menu: Menü öğeleri listesi.
        config: İsteğe bağlı GA yapılandırması.
        return_history: True ise nesil geçmişi DataFrame de döner.

    Returns:
        (best_chromosome, best_fitness) veya history ile birlikte.
    """
    result: GAResult = run_genetic_algorithm(
        user,
        menu,
        config or GAConfig.from_grid_search(),
    )

    if return_history:
        return result.best_chromosome, result.best_fitness, result.generation_history

    return result.best_chromosome, result.best_fitness
