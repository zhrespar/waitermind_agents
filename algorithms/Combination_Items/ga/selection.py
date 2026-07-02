"""
Seçim (selection) operatörleri.

Tournament selection tercih edilmiştir:
    Küçük ve orta ölçekli popülasyonlarda dengeli seçim baskısı sağlar.
    Roulette wheel'e göre implementasyonu basittir ve elitizm ile
    birlikte iyi çalışır (Goldberg & Deb, 1991).
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional

from algorithms.Combination_Items.ga.chromosome import Chromosome

FitnessFn = Callable[[Chromosome], float]


def tournament_selection(
    population: List[Chromosome],
    fitness_fn: FitnessFn,
    tournament_size: int = 3,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """
    Turnuva seçimi — rastgele tournament_size birey seç, en iyisini döndür.

    tournament_size ↑ → seçim baskısı artar (daha agresif seçilim).
    """
    rng = rng or random.Random()
    if tournament_size > len(population):
        tournament_size = len(population)

    contestants = rng.sample(population, tournament_size)
    return max(contestants, key=fitness_fn)


def select_parents(
    population: List[Chromosome],
    fitness_fn: FitnessFn,
    parent_count: int,
    tournament_size: int = 3,
    rng: Optional[random.Random] = None,
) -> List[Chromosome]:
    """Turnuva seçimi ile ebeveyn havuzu oluştur."""
    rng = rng or random.Random()
    parents: List[Chromosome] = []
    for _ in range(parent_count):
        parents.append(
            tournament_selection(population, fitness_fn, tournament_size, rng)
        )
    return parents


def roulette_wheel_selection(
    population: List[Chromosome],
    fitness_fn: FitnessFn,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """
    Rulet tekerleği seçimi — fitness oranına göre olasılıksal seçim.

    Negatif fitness değerleri için shift uygulanır.
    Alternatif yöntem olarak mevcuttur; varsayılan tournament selection'dır.
    """
    rng = rng or random.Random()
    fitness_values = [fitness_fn(c) for c in population]
    min_fit = min(fitness_values)
    shifted = [f - min_fit + 1.0 for f in fitness_values]
    total = sum(shifted)

    if total <= 0:
        return rng.choice(population)

    pick = rng.uniform(0, total)
    cumulative = 0.0
    for chromosome, fit in zip(population, shifted):
        cumulative += fit
        if cumulative >= pick:
            return chromosome

    return population[-1]
