"""
Crossover (çaprazlama) operatörleri.

Kategori yapılı kromozom: her gen indeksi sabit bir kategori havuzuna karşılık gelir.
Crossover, gen bazında ebeveyn genlerini birleştirir (kategori uyumlu kalır).
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from algorithms.Combination_Items.ga.chromosome import (
    Chromosome,
    CombinationTemplate,
    repair_chromosome,
)

User = Dict[str, Any]


def uniform_category_crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """Uniform kategori crossover — her gen için %50 parent1 veya parent2."""
    rng = rng or random.Random()
    if len(parent1) != len(parent2):
        return parent1.copy()

    child: Chromosome = []
    for i in range(len(parent1)):
        child.append(parent1[i] if rng.random() < 0.5 else parent2[i])
    return child


def two_point_category_crossover(
    parent1: Chromosome,
    parent2: Chromosome,
) -> Tuple[Chromosome, Chromosome]:
    """
    Kategori bazlı iki noktalı crossover — değişken uzunlukta genelleştirilmiş.

    2 gen: [p1[0], p2[1]] / [p2[0], p1[1]]
    3 gen: [p1[0], p2[1], p2[2]] / [p2[0], p1[1], p1[2]]
    """
    if len(parent1) != len(parent2):
        return parent1.copy(), parent2.copy()

    n = len(parent1)
    if n == 1:
        return parent1.copy(), parent2.copy()
    if n == 2:
        return [parent1[0], parent2[1]], [parent2[0], parent1[1]]
    # n >= 3 — tam öğün ve daha uzun şablonlar
    child1 = [parent1[0], parent2[1], *parent2[2:]]
    child2 = [parent2[0], parent1[1], *parent1[2:]]
    return child1, child2


def crossover(
    parent1: Chromosome,
    parent2: Chromosome,
    user: User,
    template: CombinationTemplate,
    crossover_rate: float = 0.75,
    rng: Optional[random.Random] = None,
) -> Tuple[Chromosome, Chromosome]:
    """Crossover uygula; oran altında kalırsa ebeveynleri kopyala."""
    rng = rng or random.Random()

    if rng.random() >= crossover_rate:
        return parent1.copy(), parent2.copy()

    child1, child2 = two_point_category_crossover(parent1, parent2)
    child1 = repair_chromosome(user, child1, template, rng)
    child2 = repair_chromosome(user, child2, template, rng)
    return child1, child2


def generate_offspring(
    parents: List[Chromosome],
    user: User,
    template: CombinationTemplate,
    offspring_count: int,
    crossover_rate: float = 0.75,
    rng: Optional[random.Random] = None,
) -> List[Chromosome]:
    """Ebeveyn havuzundan crossover ile yavru kromozomlar üret."""
    rng = rng or random.Random()
    offspring: List[Chromosome] = []

    while len(offspring) < offspring_count:
        parent1 = rng.choice(parents)
        parent2 = rng.choice(parents)
        child1, child2 = crossover(
            parent1, parent2, user, template, crossover_rate, rng
        )
        offspring.extend([child1, child2])

    return offspring[:offspring_count]
