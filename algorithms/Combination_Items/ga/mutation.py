"""
Mutation (mutasyon) operatörleri.

Rastgele gen değişimi yerine kategori uyumlu mutasyon uygulanır:
main geni değişiyorsa yalnızca geçerli main öğelerinden seçilir.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from algorithms.Combination_Items.ga.chromosome import (
    Chromosome,
    CombinationTemplate,
    filter_valid_items,
    is_valid_chromosome,
    repair_chromosome,
)

User = Dict[str, Any]


def mutate_gene(
    user: User,
    chromosome: Chromosome,
    gene_index: int,
    template: CombinationTemplate,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """Belirli bir geni kategori havuzundan geçerli yeni öğe ile değiştir."""
    rng = rng or random.Random()
    mutated = chromosome.copy()

    if gene_index >= len(template.gene_slots):
        return mutated

    slot = template.gene_slots[gene_index]
    pool = filter_valid_items(user, template.pools.get(slot, []))
    if not pool:
        return mutated

    current_id = mutated[gene_index].get("id")
    candidates = [item for item in pool if item.get("id") != current_id]
    if not candidates:
        candidates = pool

    mutated[gene_index] = rng.choice(candidates)
    return mutated


def mutate_chromosome(
    user: User,
    chromosome: Chromosome,
    template: CombinationTemplate,
    mutation_rate: float = 0.10,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """Mutasyon uygula — her gen için mutation_rate olasılığıyla değiştir."""
    rng = rng or random.Random()
    mutated = chromosome.copy()

    for gene_idx in range(template.chromosome_length):
        if rng.random() < mutation_rate:
            mutated = mutate_gene(user, mutated, gene_idx, template, rng)

    mutated = repair_chromosome(user, mutated, template, rng)

    if not is_valid_chromosome(user, mutated, template):
        return chromosome

    return mutated


def mutate_population(
    user: User,
    population: List[Chromosome],
    template: CombinationTemplate,
    mutation_rate: float = 0.10,
    rng: Optional[random.Random] = None,
) -> List[Chromosome]:
    """Popülasyondaki her kromozoma mutasyon uygula."""
    rng = rng or random.Random()
    return [
        mutate_chromosome(user, c, template, mutation_rate, rng)
        for c in population
    ]
