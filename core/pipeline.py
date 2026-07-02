"""
Öneri pipeline — veri akışının merkezi orchestrator'ı.

Kullanıcı profili → Menü → Ön filtreleme → Algoritma seçimi → Skorlama → Öneri
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.filters import is_valid_item
from core.menu_analysis import (
    MenuProfile,
    analyze_menu,
    select_combination_algorithms,
    select_recommendation_mode,
)
from core.recommendation_config import INVALID_SCORE
from core.recommendation_score import calculate_recommendation_score, is_diet_compatible

MenuItem = Dict[str, Any]
User = Dict[str, Any]

SINGLE_ALGORITHM_REGISTRY: Dict[str, Callable] = {}


def _load_single_algorithms() -> Dict[str, Callable]:
    if SINGLE_ALGORITHM_REGISTRY:
        return SINGLE_ALGORITHM_REGISTRY

    from algorithms.Single_Items.bee_algorithm import bee_algorithm
    from algorithms.Single_Items.greedy import greedy_recommendation
    from algorithms.Single_Items.hill_climbing import hill_climbing
    from algorithms.Single_Items.pso import pso
    from algorithms.Single_Items.simulated_annealing import simulated_annealing
    from algorithms.Single_Items.tabu_search import tabu_search

    SINGLE_ALGORITHM_REGISTRY.update({
        "greedy_single": greedy_recommendation,
        "hill_climbing": hill_climbing,
        "simulated_annealing": simulated_annealing,
        "tabu_search": tabu_search,
        "pso": pso,
        "bee_algorithm": bee_algorithm,
    })
    return SINGLE_ALGORITHM_REGISTRY


@dataclass
class RecommendationResult:
    """Öneri çıktısı."""

    recommendation: Any  # MenuItem veya List[MenuItem]
    algorithm_name: str
    final_score: float
    execution_time: float
    valid: bool
    reason_text: str
    details: Dict[str, Any] = field(default_factory=dict)
    mode: str = "single"  # single | combination
    combination_scenario: str = ""
    combination_scenario_label: str = ""
    gene_slots: Tuple[str, ...] = ()


def filter_menu(user: User, menu: List[MenuItem]) -> List[MenuItem]:
    """Ön filtreleme: alerji, stok, beslenme."""
    return [
        item for item in menu
        if is_valid_item(user, item) and is_diet_compatible(user, item)
    ]


def _format_recommendation(rec: Any) -> str:
    if isinstance(rec, list):
        return " + ".join(item.get("name", "?") for item in rec)
    return str(rec.get("name", "None"))


INVALID_FALLBACK = INVALID_SCORE


def _run_single(
    user: User,
    menu: List[MenuItem],
    fast: bool,
    algorithm: Optional[str] = None,
) -> RecommendationResult:
    registry = _load_single_algorithms()
    chosen = algorithm or user.get("single_algorithm")

    if fast or not chosen:
        chosen = "greedy_single"

    fn = registry.get(chosen, registry["greedy_single"])
    algo_name = chosen if chosen in registry else "greedy_single"

    start = time.perf_counter()
    item, score = fn(user, menu)
    elapsed = time.perf_counter() - start

    details = calculate_recommendation_score(user, item, return_details=True) if item else {}
    return RecommendationResult(
        recommendation=item,
        algorithm_name=algo_name,
        final_score=details.get("final_score", score) if details else INVALID_FALLBACK,
        execution_time=elapsed,
        valid=bool(item and score > -9999),
        reason_text=details.get("reason_text", ""),
        details=details if isinstance(details, dict) else {},
        mode="single",
    )


def _run_combination_algo(
    name: str,
    fn: Callable,
    user: User,
    menu: List[MenuItem],
    profile: MenuProfile,
) -> RecommendationResult:
    start = time.perf_counter()
    combo, score = fn(user, menu)
    elapsed = time.perf_counter() - start

    if combo:
        details = calculate_recommendation_score(user, combo, return_details=True)
    else:
        details = {"final_score": -9999, "valid": False, "reason_text": "Geçerli kombinasyon bulunamadı."}

    return RecommendationResult(
        recommendation=combo,
        algorithm_name=name,
        final_score=details.get("final_score", score),
        execution_time=elapsed,
        valid=details.get("valid", False),
        reason_text=details.get("reason_text", ""),
        details=details,
        mode="combination",
        combination_scenario=profile.combination_scenario,
        combination_scenario_label=profile.combination_scenario_label_tr,
        gene_slots=profile.combination_gene_slots,
    )


def recommend(
    user: User,
    menu: List[MenuItem],
    algorithm: Optional[str] = None,
) -> RecommendationResult:
    """
    Ana öneri fonksiyonu — menü yapısına göre algoritma seçer.
    """
    filtered = filter_menu(user, menu)
    if not filtered:
        return RecommendationResult(
            recommendation=None,
            algorithm_name="none",
            final_score=-9999,
            execution_time=0,
            valid=False,
            reason_text="Uygun ürün bulunamadı (alerji/stok/beslenme filtresi).",
            mode="single",
        )

    preferred_scenario = str(user.get("combination_scenario", "auto")).lower()
    profile = analyze_menu(filtered, preferred_scenario=preferred_scenario, user=user)
    mode = select_recommendation_mode(user, profile)

    if mode == "single":
        return _run_single(user, filtered, user.get("prefer_fast", False), algorithm=algorithm)

    algos = select_combination_algorithms(profile, fast=user.get("prefer_fast", False))
    chosen = algorithm or algos[0]

    from algorithms.Combination_Items.brute_force_combination import brute_force_combination
    from algorithms.Combination_Items.greedy_combination import greedy_combination
    from algorithms.Combination_Items.genetic_combination import genetic_combination
    from algorithms.Combination_Items.astar_combination import astar_combination

    registry = {
        "brute_force": ("brute_force", brute_force_combination),
        "genetic_algorithm": ("genetic_algorithm", genetic_combination),
        "greedy_combination": ("greedy_combination", greedy_combination),
        "astar": ("astar", astar_combination),
    }

    if chosen not in registry:
        chosen = "genetic_algorithm" if "genetic_algorithm" in algos else algos[0]

    name, fn = registry[chosen]
    return _run_combination_algo(name, fn, user, filtered, profile)


def recommend_with_comparison(
    user: User,
    menu: List[MenuItem],
) -> Tuple[RecommendationResult, List[RecommendationResult]]:
    """Tüm uygun algoritmaları çalıştır ve en iyisini döndür."""
    filtered = filter_menu(user, menu)
    preferred_scenario = str(user.get("combination_scenario", "auto")).lower()
    profile = analyze_menu(filtered, preferred_scenario=preferred_scenario, user=user)
    mode = select_recommendation_mode(user, profile)

    results: List[RecommendationResult] = []

    if mode == "single":
        registry = _load_single_algorithms()
        for algo_name, fn in registry.items():
            start = time.perf_counter()
            item, score = fn(user, filtered)
            elapsed = time.perf_counter() - start
            details = calculate_recommendation_score(user, item, return_details=True) if item else {}
            results.append(RecommendationResult(
                recommendation=item,
                algorithm_name=algo_name,
                final_score=details.get("final_score", score) if details else INVALID_FALLBACK,
                execution_time=elapsed,
                valid=bool(item and score > -9999),
                reason_text=details.get("reason_text", ""),
                details=details if isinstance(details, dict) else {},
                mode="single",
            ))
    else:
        from algorithms.Combination_Items.brute_force_combination import brute_force_combination
        from algorithms.Combination_Items.greedy_combination import greedy_combination
        from algorithms.Combination_Items.genetic_combination import genetic_combination
        from algorithms.Combination_Items.astar_combination import astar_combination

        algos = select_combination_algorithms(profile, fast=False)
        registry = {
            "brute_force": brute_force_combination,
            "genetic_algorithm": genetic_combination,
            "greedy_combination": greedy_combination,
            "astar": astar_combination,
        }
        for algo in algos:
            if algo in registry:
                results.append(
                    _run_combination_algo(algo, registry[algo], user, filtered, profile)
                )

    valid = [r for r in results if r.valid]
    best = max(valid, key=lambda r: r.final_score) if valid else results[0]
    return best, results
