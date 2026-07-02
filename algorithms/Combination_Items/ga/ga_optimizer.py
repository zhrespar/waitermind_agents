"""
Genetik algoritma ana döngüsü.

Popülasyon oluşturma, nesil iterasyonu, elitizm, seçim, crossover,
mutation ve nesil istatistikleri takibi burada yönetilir.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from algorithms.Combination_Items.ga.chromosome import (
    Chromosome,
    build_template_from_menu,
    create_random_chromosome,
    remove_duplicate_chromosomes,
)
from algorithms.Combination_Items.ga.config import GAConfig, INVALID_FITNESS
from algorithms.Combination_Items.ga.crossover import generate_offspring
from algorithms.Combination_Items.ga.fitness import calculate_combination_fitness
from algorithms.Combination_Items.ga.mutation import mutate_chromosome
from algorithms.Combination_Items.ga.selection import select_parents

User = Dict[str, Any]
Menu = List[Dict[str, Any]]


@dataclass
class GAResult:
    """GA çalıştırma sonucu."""

    best_chromosome: Optional[Chromosome]
    best_fitness: float
    generation_history: pd.DataFrame = field(default_factory=pd.DataFrame)
    config: Optional[GAConfig] = None


def _evaluate_population(
    user: User,
    population: List[Chromosome],
    fitness_fn: Callable[[Chromosome], float],
) -> List[Tuple[Chromosome, float]]:
    return [(c, fitness_fn(c)) for c in population]


def _generation_stats(scored: List[Tuple[Chromosome, float]]) -> Dict[str, float]:
    fitness_values = [s for _, s in scored if s > INVALID_FITNESS]
    if not fitness_values:
        return {"best": INVALID_FITNESS, "average": INVALID_FITNESS, "worst": INVALID_FITNESS}

    return {
        "best": max(fitness_values),
        "average": sum(fitness_values) / len(fitness_values),
        "worst": min(fitness_values),
    }


def run_genetic_algorithm(
    user: User,
    menu: Menu,
    config: Optional[GAConfig] = None,
) -> GAResult:
    """
    Genetik algoritma ile en iyi menü kombinasyonunu bul.

    Returns:
        GAResult: en iyi kromozom, fitness ve nesil geçmişi.
    """
    config = config or GAConfig()
    rng = random.Random(config.random_seed)

    preferred = str(user.get("combination_scenario", "auto")).lower()
    template = build_template_from_menu(menu, preferred_scenario=preferred, user=user)
    if template is None:
        return GAResult(best_chromosome=None, best_fitness=INVALID_FITNESS, config=config)

    def fitness_fn(chromosome: Chromosome) -> float:
        return calculate_combination_fitness(user, chromosome)

    # Başlangıç popülasyonu — yalnızca geçerli kromozomlar
    population: List[Chromosome] = []
    max_attempts = config.population_size * 20
    attempts = 0
    while len(population) < config.population_size and attempts < max_attempts:
        attempts += 1
        try:
            chromosome = create_random_chromosome(user, template, rng)
            if fitness_fn(chromosome) > INVALID_FITNESS:
                population.append(chromosome)
        except ValueError:
            break

    if not population:
        return GAResult(best_chromosome=None, best_fitness=INVALID_FITNESS, config=config)

    best_chromosome: Optional[Chromosome] = None
    best_fitness = INVALID_FITNESS
    history_rows: List[Dict[str, Any]] = []

    offspring_count = max(1, config.population_size - config.elite_size)

    for generation in range(0, config.generations + 1):
        population = remove_duplicate_chromosomes(population)

        scored = _evaluate_population(user, population, fitness_fn)
        scored.sort(key=lambda x: x[1], reverse=True)

        stats = _generation_stats(scored)
        if config.track_generations:
            history_rows.append({
                "generation": generation,
                "best_fitness": round(stats["best"], 4),
                "average_fitness": round(stats["average"], 4),
                "worst_fitness": round(stats["worst"], 4),
            })

        current_best, current_score = scored[0]
        if current_score > best_fitness:
            best_fitness = current_score
            best_chromosome = current_best

        if generation >= config.generations:
            break

        elites = [c for c, _ in scored[:config.elite_size]]

        parent_pool = select_parents(
            population=[c for c, _ in scored],
            fitness_fn=fitness_fn,
            parent_count=max(2, config.population_size // 2),
            tournament_size=config.tournament_size,
            rng=rng,
        )

        offspring = generate_offspring(
            parents=parent_pool,
            user=user,
            template=template,
            offspring_count=offspring_count,
            crossover_rate=config.crossover_rate,
            rng=rng,
        )

        mutated_offspring = [
            mutate_chromosome(user, child, template, config.mutation_rate, rng)
            for child in offspring
        ]

        next_generation = elites + mutated_offspring
        next_generation = remove_duplicate_chromosomes(next_generation)

        while len(next_generation) < config.population_size:
            try:
                next_generation.append(
                    create_random_chromosome(user, template, rng)
                )
            except ValueError:
                break

        population = next_generation[:config.population_size]

    history_df = pd.DataFrame(history_rows)

    return GAResult(
        best_chromosome=best_chromosome,
        best_fitness=best_fitness,
        generation_history=history_df,
        config=config,
    )
