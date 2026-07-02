"""
Menü yapısı analizi ve algoritma seçimi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from core.combination_template import (
    CombinationTemplate,
    categorize_menu_items,
    resolve_combination_template,
)
from core.recommendation_config import BRUTE_FORCE_MAX_COMBINATIONS, GA_MIN_COMBINATIONS

MenuItem = Dict[str, Any]


@dataclass
class MenuProfile:
    """Menü yapısı özeti."""

    total_items: int
    item_types: Set[str]
    mains: List[MenuItem] = field(default_factory=list)
    drinks: List[MenuItem] = field(default_factory=list)
    desserts: List[MenuItem] = field(default_factory=list)
    appetizers: List[MenuItem] = field(default_factory=list)
    alcoholic_drinks: List[MenuItem] = field(default_factory=list)
    sides: List[MenuItem] = field(default_factory=list)
    other: List[MenuItem] = field(default_factory=list)
    combination_space_size: int = 0
    supports_combination: bool = False
    supports_single: bool = True
    menu_mode: str = "mixed"  # single_category | full_menu | mixed | partial_combo
    combination_scenario: str = ""
    combination_scenario_label_tr: str = ""
    combination_scenario_label_en: str = ""
    combination_gene_slots: tuple = ()
    combination_template: Optional[CombinationTemplate] = None


def analyze_menu(
    menu: List[MenuItem],
    preferred_scenario: str = "auto",
    user: Optional[Dict[str, Any]] = None,
) -> MenuProfile:
    """Menü kategorilerini, senaryoyu ve kombinasyon uzayını analiz et."""
    buckets = categorize_menu_items(menu, user=user)
    mains = buckets["main"]
    drinks = buckets["drink"]
    desserts = buckets["dessert"]
    sides = buckets["side"]
    appetizers = buckets["appetizer"]
    alcoholic_drinks = buckets["alcoholic_drink"]
    other: List[MenuItem] = []

    types: Set[str] = set()
    for item in menu:
        types.add(str(item.get("item_type", "main")).lower())

    template = resolve_combination_template(
        menu, preferred_scenario=preferred_scenario, user=user,
    )
    supports_combo = template is not None
    combo_size = template.combination_space_size if template else 0

    if len(types) == 1:
        mode = "single_category"
    elif template and template.scenario == "full_meal":
        mode = "full_menu"
    elif supports_combo:
        mode = "partial_combo"
    else:
        mode = "mixed"

    return MenuProfile(
        total_items=len(menu),
        item_types=types,
        mains=mains,
        drinks=drinks,
        desserts=desserts,
        sides=sides,
        appetizers=appetizers,
        alcoholic_drinks=alcoholic_drinks,
        other=other,
        combination_space_size=combo_size,
        supports_combination=supports_combo,
        supports_single=True,
        menu_mode=mode,
        combination_scenario=template.scenario if template else "",
        combination_scenario_label_tr=template.label_tr if template else "",
        combination_scenario_label_en=template.label_en if template else "",
        combination_gene_slots=template.gene_slots if template else (),
        combination_template=template,
    )


def select_recommendation_mode(user: Dict[str, Any], profile: MenuProfile) -> str:
    """
    single | combination

    Kullanıcı tercihi ve menü yapısına göre.
    """
    pref = str(user.get("recommendation_mode", "auto")).lower()
    if pref == "single":
        return "single"
    if pref == "combination":
        return "combination" if profile.supports_combination else "single"
    if profile.menu_mode == "single_category":
        return "single"
    if profile.supports_combination:
        return "combination"
    return "single"


def select_combination_algorithms(profile: MenuProfile, fast: bool = False) -> List[str]:
    """
    Kombinasyon için algoritma listesi.

    - Küçük uzay: brute_force
    - Orta-büyük: genetic_algorithm
    - Hızlı: greedy_combination
    - A* karşılaştırma baseline
    """
    if not profile.supports_combination:
        return []

    algos: List[str] = []
    size = profile.combination_space_size

    if fast:
        return ["greedy_combination"]

    if 0 < size <= BRUTE_FORCE_MAX_COMBINATIONS:
        algos.append("brute_force")
    if size >= GA_MIN_COMBINATIONS:
        algos.append("genetic_algorithm")
    if "greedy_combination" not in algos:
        algos.append("greedy_combination")
    algos.append("astar")
    return list(dict.fromkeys(algos))
