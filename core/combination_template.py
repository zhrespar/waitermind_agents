"""
Kombinasyon kromozom şablonu — restoran bağımsız, senaryo bazlı gen yapısı.

Prensip:
  1. Sistem tüm olası menü kategorilerini tanır (atıştırmalık, ana yemek,
     garnitür, alkolsüz/alkollü içecek, tatlı).
  2. Menüde olmayan kategori → o gen slotu devre dışı (kromozoma girmez).
  3. Kullanıcı alkol istemiyorsa → alcoholic_drink havuzu filtrelenir.
  4. Senaryo menüye göre otomatik seçilir; tek restoran yapısına bağlı değildir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.menu_categories import (
    CHROMOSOME_LENGTH_FULL_MEAL,
    GENE_DESSERT,
    GENE_DRINK,
    GENE_MAIN,
    GENE_NAMES_FULL_MEAL,
    MEAL_SLOT_ORDER,
    classify_item_to_slot,
    item_has_alcohol_marker,
    slot_label,
    user_allows_alcohol,
)

MenuItem = Dict[str, Any]
Chromosome = List[MenuItem]

# Geriye dönük sabitler
GENE_NAMES: Tuple[str, ...] = GENE_NAMES_FULL_MEAL
CHROMOSOME_LENGTH: int = CHROMOSOME_LENGTH_FULL_MEAL

# Önceden tanımlı senaryolar (sunum + bilinen restoran kalıpları)
SCENARIO_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "extended_full_meal": {
        "genes": ("appetizer", "main", "drink", "dessert"),
        "label_tr": "Genişletilmiş tam öğün (atıştırmalık + ana yemek + içecek + tatlı)",
        "label_en": "Extended full meal (appetizer + main + drink + dessert)",
        "description_tr": "Fine-dining veya tam servis restoran menüsü.",
    },
    "full_meal": {
        "genes": ("main", "drink", "dessert"),
        "label_tr": "Tam öğün (ana yemek + içecek + tatlı)",
        "label_en": "Full meal (main + drink + dessert)",
        "description_tr": "Klasik restoran tam menü kombinasyonu.",
    },
    "full_meal_with_alcohol": {
        "genes": ("main", "drink", "alcoholic_drink", "dessert"),
        "label_tr": "Tam öğün + alkollü içecek seçeneği",
        "label_en": "Full meal with alcoholic beverage option",
        "description_tr": "Bar/restoran menüsü; alkolsüz ve alkollü içecek ayrı gen slotlarında.",
    },
    "main_appetizer_drink": {
        "genes": ("appetizer", "main", "drink"),
        "label_tr": "Atıştırmalık + ana yemek + içecek",
        "label_en": "Appetizer + main + drink",
        "description_tr": "Tatlı servis etmeyen restoranlar için.",
    },
    "main_drink": {
        "genes": ("main", "drink"),
        "label_tr": "Ana yemek + içecek",
        "label_en": "Main course + drink",
        "description_tr": "Menüde tatlı kategorisi yok.",
    },
    "main_dessert": {
        "genes": ("main", "dessert"),
        "label_tr": "Ana yemek + tatlı",
        "label_en": "Main course + dessert",
        "description_tr": "Menüde ayrı içecek kategorisi yok.",
    },
    "main_side": {
        "genes": ("main", "side"),
        "label_tr": "Ana yemek + garnitür/çorba",
        "label_en": "Main course + side",
        "description_tr": "Yan ürün ağırlıklı menü.",
    },
    "main_appetizer": {
        "genes": ("appetizer", "main"),
        "label_tr": "Atıştırmalık + ana yemek",
        "label_en": "Appetizer + main",
        "description_tr": "Başlangıç + ana yemek kombinasyonu.",
    },
}

# Öncelik: daha zengin senaryolar önce
SCENARIO_PRIORITY: Tuple[str, ...] = (
    "extended_full_meal",
    "full_meal_with_alcohol",
    "full_meal",
    "main_appetizer_drink",
    "main_drink",
    "main_dessert",
    "main_appetizer",
    "main_side",
)


@dataclass
class CombinationTemplate:
    """Aktif kombinasyon senaryosu ve gen havuzları."""

    scenario: str
    gene_slots: Tuple[str, ...]
    pools: Dict[str, List[MenuItem]] = field(default_factory=dict)
    label_tr: str = ""
    label_en: str = ""
    description_tr: str = ""
    active_slots: Tuple[str, ...] = ()
    inactive_slots: Tuple[str, ...] = ()

    @property
    def chromosome_length(self) -> int:
        return len(self.gene_slots)

    @property
    def combination_space_size(self) -> int:
        if not self.gene_slots:
            return 0
        size = 1
        for gene in self.gene_slots:
            count = len(self.pools.get(gene, []))
            if count == 0:
                return 0
            size *= count
        return size

    def pools_list(self) -> List[List[MenuItem]]:
        return [self.pools[gene] for gene in self.gene_slots]

    def gene_labels(self, lang: str = "tr") -> List[str]:
        return [slot_label(g, lang) for g in self.gene_slots]

    def format_chromosome(self, chromosome: Chromosome) -> str:
        parts = []
        for gene, item in zip(self.gene_slots, chromosome):
            name = item.get("name", "?")
            parts.append(f"{gene}={name}")
        return " | ".join(parts)


def _empty_buckets() -> Dict[str, List[MenuItem]]:
    return {slot: [] for slot in MEAL_SLOT_ORDER}


def categorize_menu_items(
    menu: List[MenuItem],
    user: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[MenuItem]]:
    """
    Menüyü gen slotlarına ayır.

    Alkollü ürünler drink havuzuna karışmaz — ayrı slota gider.
    Kullanıcı alkole izin vermiyorsa alcoholic_drink havuzu boşaltılır.
    """
    buckets = _empty_buckets()
    for item in menu:
        slot = classify_item_to_slot(item)
        if slot:
            buckets[slot].append(item)

    # drink havuzundan yanlışlıkla giren alkollüleri ayır
    clean_drinks = []
    for item in buckets["drink"]:
        if item_has_alcohol_marker(item):
            buckets["alcoholic_drink"].append(item)
        else:
            clean_drinks.append(item)
    buckets["drink"] = clean_drinks

    if user is not None and not user_allows_alcohol(user):
        buckets["alcoholic_drink"] = []

    return buckets


def _scenario_available(scenario: str, buckets: Dict[str, List[MenuItem]]) -> bool:
    genes = SCENARIO_DEFINITIONS[scenario]["genes"]
    return all(len(buckets.get(g, [])) > 0 for g in genes)


def _build_adaptive_template(
    buckets: Dict[str, List[MenuItem]],
) -> Optional[Tuple[str, Tuple[str, ...]]]:
    """
    Menüde mevcut tüm slotları canonical sırayla birleştir.

    En az 2 dolu slot gerekir (gerçek kombinasyon için).
    """
    active = tuple(slot for slot in MEAL_SLOT_ORDER if buckets.get(slot))
    inactive = tuple(slot for slot in MEAL_SLOT_ORDER if not buckets.get(slot))
    if len(active) < 2:
        return None
    return "adaptive_meal", active


def _make_template(
    scenario: str,
    genes: Tuple[str, ...],
    buckets: Dict[str, List[MenuItem]],
    meta: Optional[Dict[str, Any]] = None,
) -> CombinationTemplate:
    meta = meta or SCENARIO_DEFINITIONS.get(scenario, {})
    active = tuple(g for g in MEAL_SLOT_ORDER if buckets.get(g))
    inactive = tuple(g for g in MEAL_SLOT_ORDER if not buckets.get(g))

    if scenario == "adaptive_meal":
        label_tr = "Uyarlamalı menü (" + " + ".join(slot_label(g) for g in genes) + ")"
        label_en = "Adaptive meal (" + " + ".join(slot_label(g, "en") for g in genes) + ")"
        desc = (
            "Menüde mevcut kategorilere göre otomatik oluşturulmuş kombinasyon. "
            f"Aktif slotlar: {', '.join(genes)}."
        )
    else:
        label_tr = meta.get("label_tr", scenario)
        label_en = meta.get("label_en", scenario)
        desc = meta.get("description_tr", "")

    return CombinationTemplate(
        scenario=scenario,
        gene_slots=genes,
        pools={gene: buckets[gene] for gene in genes},
        label_tr=label_tr,
        label_en=label_en,
        description_tr=desc,
        active_slots=active,
        inactive_slots=inactive,
    )


def resolve_combination_template(
    menu: List[MenuItem],
    preferred_scenario: str = "auto",
    user: Optional[Dict[str, Any]] = None,
) -> Optional[CombinationTemplate]:
    """
    Menü + kullanıcı profiline göre kombinasyon şablonu belirle.

    preferred_scenario:
      auto | full_meal | extended_full_meal | adaptive_meal | ...
    """
    buckets = categorize_menu_items(menu, user=user)
    pref = str(preferred_scenario or "auto").lower()

    if pref == "adaptive_meal":
        adaptive = _build_adaptive_template(buckets)
        if adaptive is None:
            return None
        scenario, genes = adaptive
        return _make_template(scenario, genes, buckets)

    if pref != "auto" and pref in SCENARIO_DEFINITIONS:
        if _scenario_available(pref, buckets):
            genes = tuple(SCENARIO_DEFINITIONS[pref]["genes"])
            return _make_template(pref, genes, buckets)
        return None

    for candidate in SCENARIO_PRIORITY:
        if _scenario_available(candidate, buckets):
            genes = tuple(SCENARIO_DEFINITIONS[candidate]["genes"])
            return _make_template(candidate, genes, buckets)

    adaptive = _build_adaptive_template(buckets)
    if adaptive is None:
        return None
    scenario, genes = adaptive
    return _make_template(scenario, genes, buckets)


def get_menu_capability_report(
    menu: List[MenuItem],
    user: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Restoran menüsünün sistem yetenekleri raporu (sunum/entegrasyon)."""
    buckets = categorize_menu_items(menu, user=user)
    template = resolve_combination_template(menu, user=user)
    return {
        "supported_slots": list_supported_slots(),
        "menu_inventory": {
            slot: len(buckets.get(slot, [])) for slot in MEAL_SLOT_ORDER
        },
        "active_slots": list(template.active_slots) if template else [],
        "inactive_slots": list(template.inactive_slots) if template else list(MEAL_SLOT_ORDER),
        "selected_scenario": template.scenario if template else None,
        "selected_scenario_label_tr": template.label_tr if template else None,
        "chromosome_length": template.chromosome_length if template else 0,
        "combination_space_size": template.combination_space_size if template else 0,
        "supports_combination": template is not None,
        "alcohol_in_menu": len(buckets.get("alcoholic_drink", [])) > 0,
        "user_allows_alcohol": user_allows_alcohol(user),
    }


def list_supported_slots() -> List[Dict[str, str]]:
    from core.menu_categories import list_supported_slots as _list
    return _list()


def split_menu_by_type(menu: List[MenuItem]) -> Tuple[List[MenuItem], List[MenuItem], List[MenuItem]]:
    """Geriye dönük uyumluluk: (main, drink, dessert)."""
    buckets = categorize_menu_items(menu)
    return buckets["main"], buckets["drink"], buckets["dessert"]
