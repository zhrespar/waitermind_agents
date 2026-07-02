"""
Kromozom yapısı ve geçerlilik kontrolü.

Kromozom, ``CombinationTemplate`` içindeki gen slotlarına göre oluşturulur.
Tam öğün senaryosunda: [main, drink, dessert] (uzunluk = 3).
Diğer senaryolarda uzunluk 2 olabilir (ör. main_drink → [main, drink]).

Her gen (gene) bir menü öğesini temsil eder; gen indeksi kategori havuzuna sabitlenir.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

from core.combination_template import (
    CHROMOSOME_LENGTH_FULL_MEAL,
    GENE_DESSERT,
    GENE_DRINK,
    GENE_MAIN,
    GENE_NAMES_FULL_MEAL,
    CombinationTemplate,
    resolve_combination_template,
    split_menu_by_type,
)
from core.filters import has_allergy_conflict, is_available

# Geriye dönük sabitler (tam öğün)
GENE_NAMES: Tuple[str, ...] = GENE_NAMES_FULL_MEAL
CHROMOSOME_LENGTH: int = CHROMOSOME_LENGTH_FULL_MEAL

MenuItem = Dict[str, Any]
Chromosome = List[MenuItem]
CategorizedMenu = CombinationTemplate


def _split_values(value: Any) -> List[str]:
    if value is None:
        return []
    return [
        part.strip().lower()
        for part in str(value).replace(",", "-").split("-")
        if part.strip()
    ]


def is_diet_compatible(user: Dict[str, Any], item: MenuItem) -> bool:
    """Beslenme tipi uyumu — merkezi recommendation_score ile aynı."""
    from core.recommendation_score import is_diet_compatible as _central
    return _central(user, item)


def is_valid_gene(user: Dict[str, Any], item: MenuItem) -> bool:
    """Tek bir gen (menü öğesi) kullanıcı kısıtlarına uygun mu?"""
    if not is_available(item):
        return False
    if has_allergy_conflict(user, item):
        return False
    if not is_diet_compatible(user, item):
        return False
    return True


def filter_valid_items(user: Dict[str, Any], items: List[MenuItem]) -> List[MenuItem]:
    """Kullanıcıya uygun geçerli öğeleri filtrele."""
    return [item for item in items if is_valid_gene(user, item)]


def is_valid_chromosome(
    user: Dict[str, Any],
    chromosome: Chromosome,
    template: Optional[CombinationTemplate] = None,
) -> bool:
    """Tüm genler geçerli mi ve şablon uzunluğu ile uyumlu mu?"""
    if not chromosome:
        return False
    if template is not None and len(chromosome) != template.chromosome_length:
        return False
    return all(is_valid_gene(user, gene) for gene in chromosome)


def build_template_from_menu(
    menu: List[MenuItem],
    preferred_scenario: str = "auto",
    user: Optional[Dict[str, Any]] = None,
) -> Optional[CombinationTemplate]:
    """Menüden kombinasyon şablonu oluştur."""
    return resolve_combination_template(
        menu, preferred_scenario=preferred_scenario, user=user,
    )


def create_random_chromosome(
    user: Dict[str, Any],
    template: CombinationTemplate,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """
    Kullanıcı kısıtlarına uygun rastgele kromozom oluştur.

    Her gen yalnızca kendi kategori havuzundan seçilir.
    """
    rng = rng or random.Random()
    chromosome: Chromosome = []

    for gene in template.gene_slots:
        pool = filter_valid_items(user, template.pools.get(gene, []))
        if not pool:
            raise ValueError(
                f"Geçerli kromozom oluşturmak için '{gene}' kategorisinde ürün yok."
            )
        chromosome.append(rng.choice(pool))

    return chromosome


def repair_chromosome(
    user: Dict[str, Any],
    chromosome: Chromosome,
    template: CombinationTemplate,
    rng: Optional[random.Random] = None,
) -> Chromosome:
    """
    Geçersiz genleri kategori uyumlu geçerli öğelerle değiştir.

    Crossover veya mutation sonrası kromozom onarımı için kullanılır.
    """
    rng = rng or random.Random()
    repaired: Chromosome = []

    for gene_idx, gene in enumerate(chromosome):
        if gene_idx >= len(template.gene_slots):
            break
        slot = template.gene_slots[gene_idx]
        pool = filter_valid_items(user, template.pools.get(slot, []))

        if is_valid_gene(user, gene):
            repaired.append(gene)
        elif pool:
            repaired.append(rng.choice(pool))
        else:
            return chromosome

    if len(repaired) != template.chromosome_length:
        return chromosome
    return repaired


def chromosome_key(chromosome: Chromosome) -> Tuple[Any, ...]:
    """Tekrarlayan kromozomları tespit etmek için benzersiz anahtar."""
    return tuple(item.get("id") for item in chromosome)


def remove_duplicate_chromosomes(population: List[Chromosome]) -> List[Chromosome]:
    """Popülasyondan yinelenen kromozomları çıkar."""
    unique: List[Chromosome] = []
    seen: set = set()
    for chromosome in population:
        key = chromosome_key(chromosome)
        if key not in seen:
            seen.add(key)
            unique.append(chromosome)
    return unique
