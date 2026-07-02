"""
Restoran bağımsız menü kategori kaydı (Menu Category Registry).

Her restoran farklı menü yapısına sahip olabilir. Sistem tüm olası
kategori tiplerini tanır; menüde olmayan kategoriler otomatik devre dışı kalır.

Entegrasyon: menü CSV/JSON'da `item_type` alanı bu kayıtla eşleşir.
Yeni restoran eklemek için yalnızca menü verisi yüklenir — kod değişmez.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Set, Tuple

MenuItem = Dict[str, Any]

# ---------------------------------------------------------------------------
# Gen slot tanımları — kromozomdaki her pozisyon bir "gen slot"dur.
# item_types: bu slota düşen item_type değerleri
# tag_markers: tags alanında aranacak anahtar kelimeler (ek sınıflandırma)
# ---------------------------------------------------------------------------
GENE_SLOT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "appetizer": {
        "item_types": frozenset({"appetizer", "snack", "starter", "atistirmalik"}),
        "tag_markers": frozenset({"appetizer", "starter", "snack"}),
        "label_tr": "Atıştırmalık / başlangıç",
        "label_en": "Appetizer / starter",
        "order": 0,
    },
    "main": {
        "item_types": frozenset({"main"}),
        "tag_markers": frozenset(),
        "label_tr": "Ana yemek",
        "label_en": "Main course",
        "order": 1,
    },
    "side": {
        "item_types": frozenset({"side"}),
        "tag_markers": frozenset({"side", "soup"}),
        "label_tr": "Garnitür / çorba",
        "label_en": "Side dish",
        "order": 2,
    },
    "drink": {
        "item_types": frozenset({"drink", "coffee", "beverage", "icecek"}),
        "tag_markers": frozenset(),
        "label_tr": "İçecek (alkolsüz)",
        "label_en": "Non-alcoholic drink",
        "order": 3,
        "exclude_if_alcoholic": True,
    },
    "alcoholic_drink": {
        "item_types": frozenset({
            "alcoholic_drink", "alcohol", "wine", "beer", "cocktail", "spirits",
        }),
        "tag_markers": frozenset({
            "alcohol", "alcoholic", "wine", "beer", "cocktail", "spirits", "rakı", "bira", "sarap",
        }),
        "label_tr": "Alkollü içecek",
        "label_en": "Alcoholic beverage",
        "order": 4,
        "requires_alcohol_consent": True,
    },
    "dessert": {
        "item_types": frozenset({"dessert", "tatli"}),
        "tag_markers": frozenset({"dessert"}),
        "label_tr": "Tatlı",
        "label_en": "Dessert",
        "order": 5,
    },
}

# Kromozom gen sırası — uyarlamalı senaryo bu sırayı kullanır
MEAL_SLOT_ORDER: Tuple[str, ...] = (
    "appetizer",
    "main",
    "side",
    "drink",
    "alcoholic_drink",
    "dessert",
)

# Geriye dönük uyumluluk
GENE_NAMES_FULL_MEAL: Tuple[str, ...] = ("main", "drink", "dessert")
CHROMOSOME_LENGTH_FULL_MEAL: int = 3
GENE_MAIN, GENE_DRINK, GENE_DESSERT = 0, 1, 2

ALCOHOL_TAG_MARKERS: FrozenSet[str] = frozenset({
    "alcohol", "alcoholic", "wine", "beer", "cocktail", "spirits", "rakı", "bira", "sarap",
})

UNDERAGE_AGE_RANGES: FrozenSet[str] = frozenset({"under_18", "13-17", "0-17"})


def _split_tags(item: MenuItem) -> Set[str]:
    raw = item.get("tags", "") or ""
    parts = str(raw).replace(",", "-").split("-")
    return {p.strip().lower() for p in parts if p.strip()}


def item_has_alcohol_marker(item: MenuItem) -> bool:
    """Ürün alkollü mü? item_type veya tags üzerinden."""
    itype = str(item.get("item_type", "")).lower()
    if itype in GENE_SLOT_REGISTRY["alcoholic_drink"]["item_types"]:
        return True
    tags = _split_tags(item)
    return bool(tags & ALCOHOL_TAG_MARKERS)


def user_allows_alcohol(user: Dict[str, Any] | None) -> bool:
    """Kullanıcı alkollü içecek önerisi alabilir mi?"""
    if user is None:
        return False

    pref = str(user.get("alcohol_preference", "")).lower()
    if pref == "yes":
        return True
    if pref == "no":
        return False

    age = str(user.get("age_range", "")).lower()
    if age in UNDERAGE_AGE_RANGES:
        return False

    # Varsayılan: açık onay yoksa alkolsüz (güvenli varsayılan)
    return pref == "yes"


def slot_label(slot: str, lang: str = "tr") -> str:
    meta = GENE_SLOT_REGISTRY.get(slot, {})
    key = f"label_{lang}"
    return meta.get(key, slot)


def list_supported_slots() -> List[Dict[str, str]]:
    """Sunum/dokümantasyon için desteklenen tüm slotların listesi."""
    rows = []
    for slot in MEAL_SLOT_ORDER:
        meta = GENE_SLOT_REGISTRY[slot]
        rows.append({
            "slot": slot,
            "label_tr": meta["label_tr"],
            "label_en": meta["label_en"],
            "item_types": ", ".join(sorted(meta["item_types"])),
        })
    return rows


def classify_item_to_slot(item: MenuItem) -> str | None:
    """Tek bir ürünü uygun gen slotuna ata."""
    itype = str(item.get("item_type", "main")).lower()
    tags = _split_tags(item)

    # Önce alkollü içecek (drink'ten ayrılması gerekir)
    if item_has_alcohol_marker(item):
        return "alcoholic_drink"

    for slot in MEAL_SLOT_ORDER:
        meta = GENE_SLOT_REGISTRY[slot]
        if itype in meta["item_types"]:
            return slot
        if tags & meta.get("tag_markers", frozenset()):
            return slot

    return None
