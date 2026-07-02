"""
Sentetik kullanıcı ve menü verisi üretimi.

Gerçek veri seti sınırlı olduğu için GA hiperparametre optimizasyonu ve
fitness fonksiyonu değerlendirmesi için kontrollü, tekrarlanabilir sentetik
veri üretilir. Tüm rastgelelik RANDOM_SEED ile sabitlenir.
"""

from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Tuple

import pandas as pd

from algorithms.Combination_Items.ga.config import (
    DEFAULT_SYNTHETIC_MENU_COUNT,
    DEFAULT_SYNTHETIC_USER_COUNT,
    RANDOM_SEED,
    SYNTHETIC_MENU_CSV,
    SYNTHETIC_USERS_CSV,
)
from core.json_safe import dataframe_to_records

# ---------------------------------------------------------------------------
# Sentetik veri sınırları — gerçekçi ama kontrollü aralıklar
# ---------------------------------------------------------------------------
AGE_RANGES: Tuple[str, ...] = ("18-24", "25-34", "35-44", "45+")
ACTIVITY_LEVELS: Tuple[str, ...] = ("low", "medium", "high")
GOALS: Tuple[str, ...] = (
    "lose_weight",
    "maintain_weight",
    "gain_muscle",
    "healthy_eating",
)
DIET_PREFERENCES: Tuple[str, ...] = (
    "omnivore",
    "vegetarian",
    "vegan",
    "gluten_free",
)
GENDERS: Tuple[str, ...] = ("male", "female", "not_specified")

MAIN_CATEGORIES: Tuple[str, ...] = (
    "pasta", "salad", "pizza", "burger", "seafood", "vegan",
    "wrap", "chicken", "grill", "bowl", "sandwich", "asian", "mexican",
)
DRINK_CATEGORIES: Tuple[str, ...] = ("drink", "coffee")
DESSERT_CATEGORIES: Tuple[str, ...] = ("dessert",)

ALLERGENS: Tuple[str, ...] = (
    "", "gluten", "lactose", "egg", "seafood", "nuts", "soy", "sesame",
    "gluten-lactose", "gluten-lactose-egg", "seafood-soy",
)

MEAT_TAGS: Tuple[str, ...] = (
    "chicken", "beef", "fish", "seafood", "lamb", "turkey", "shrimp",
)
VEGAN_TAGS: Tuple[str, ...] = ("vegan", "vegetable", "fruit")


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _pick_tags(rng: random.Random, category: str, diet_hint: str) -> str:
    """Kategori ve beslenme tipine uygun etiketler üret."""
    base = [category]
    if diet_hint == "vegan":
        base.extend(rng.sample(list(VEGAN_TAGS), k=rng.randint(1, 2)))
    elif diet_hint == "vegetarian":
        base.extend(rng.choice(["vegetarian", "healthy", "protein"]).split())
    else:
        if rng.random() < 0.6:
            base.append(rng.choice(MEAT_TAGS))
        base.append(rng.choice(["protein", "healthy", "spicy"]))
    return "-".join(dict.fromkeys(base))


def generate_synthetic_menu(
    count: int = DEFAULT_SYNTHETIC_MENU_COUNT,
    seed: int = RANDOM_SEED,
) -> List[Dict[str, Any]]:
    """
    Sentetik menü öğeleri üret.

    Her öğe: kalori, makro besinler, fiyat, stok, hazırlama süresi içerir.
    Kategoriler: main, drink, dessert.
    """
    rng = _rng(seed)
    items: List[Dict[str, Any]] = []
    item_id = 1

    type_plan = (
        [("main", MAIN_CATEGORIES)] * int(count * 0.55)
        + [("drink", DRINK_CATEGORIES)] * int(count * 0.25)
        + [("dessert", DESSERT_CATEGORIES)] * int(count * 0.20)
    )
    while len(type_plan) < count:
        type_plan.append(("main", MAIN_CATEGORIES))

    for item_type, categories in type_plan[:count]:
        category = rng.choice(categories)
        diet_hint = rng.choice(DIET_PREFERENCES)

        if item_type == "main":
            calories = rng.randint(350, 950)
            protein = rng.randint(10, 48)
            carbs = rng.randint(8, 105)
            fat = rng.randint(4, 50)
            price = rng.randint(180, 520)
            prep_time = rng.randint(8, 25)
            stock = rng.randint(0, 40)
        elif item_type == "drink":
            calories = rng.randint(0, 280)
            protein = rng.randint(0, 25)
            carbs = rng.randint(0, 40)
            fat = rng.randint(0, 10)
            price = rng.randint(30, 180)
            prep_time = rng.randint(2, 8)
            stock = rng.randint(5, 80)
        else:
            calories = rng.randint(120, 480)
            protein = rng.randint(2, 18)
            carbs = rng.randint(20, 60)
            fat = rng.randint(1, 25)
            price = rng.randint(100, 200)
            prep_time = rng.randint(3, 12)
            stock = rng.randint(5, 35)

        stock_status = "active"
        if stock == 0:
            stock_status = "out_of_stock"
        elif stock <= 5:
            stock_status = "low_stock"

        tags = _pick_tags(rng, category, diet_hint)
        allergens = rng.choice(ALLERGENS)

        items.append({
            "id": item_id,
            "name": f"Synthetic {category.title()} {item_id}",
            "category": category,
            "item_type": item_type,
            "price": price,
            "calories": calories,
            "protein": protein,
            "carbs": carbs,
            "fat": fat,
            "stock_quantity": stock,
            "stock_status": stock_status,
            "allergens": allergens,
            "tags": tags,
            "preparation_time_min": prep_time,
        })
        item_id += 1

    return items


def generate_synthetic_users(
    count: int = DEFAULT_SYNTHETIC_USER_COUNT,
    seed: int = RANDOM_SEED,
) -> List[Dict[str, Any]]:
    """
    Sentetik kullanıcı profilleri üret.

    Alanlar: yaş, aktivite, hedef, beslenme tercihi, alerji,
    sevilen/sevilenmeyen kategoriler.
    """
    rng = _rng(seed + 1)
    users: List[Dict[str, Any]] = []

    liked_pool = list(MAIN_CATEGORIES) + ["healthy", "protein", "salad", "vegan"]
    disliked_pool = ["mushroom", "spicy", "coffee", "dessert", "gluten", "seafood"]

    for user_id in range(1, count + 1):
        diet = rng.choice(DIET_PREFERENCES)
        liked = rng.sample(liked_pool, k=rng.randint(1, 3))
        disliked = rng.sample(disliked_pool, k=rng.randint(0, 2))

        if diet == "vegan":
            liked = list(dict.fromkeys(liked + ["vegan", "salad"]))
            disliked = list(dict.fromkeys(disliked + ["beef", "chicken", "seafood"]))
        elif diet == "vegetarian":
            disliked = list(dict.fromkeys(disliked + ["beef", "seafood"]))

        allergies = ""
        if rng.random() < 0.35:
            allergies = rng.choice([a for a in ALLERGENS if a])

        users.append({
            "user_id": user_id,
            "age_range": rng.choice(AGE_RANGES),
            "liked_categories": "-".join(liked),
            "disliked_categories": "-".join(disliked),
            "allergies": allergies,
            "calorie_mode": rng.choice(["yes", "no"]),
            "gender": rng.choice(GENDERS),
            "height": rng.randint(155, 195),
            "weight": rng.randint(50, 95),
            "activity_level": rng.choice(ACTIVITY_LEVELS),
            "daily_calorie_intake": rng.choice([300, 500, 700, 900, 1100, 1300, 1500, ""]),
            "goal": rng.choice(GOALS),
            "diet_preference": diet,
        })

    return users


def save_synthetic_datasets(
    output_dir: str = "data/synthetic",
    user_count: int = DEFAULT_SYNTHETIC_USER_COUNT,
    menu_count: int = DEFAULT_SYNTHETIC_MENU_COUNT,
    seed: int = RANDOM_SEED,
) -> Tuple[str, str]:
    """Sentetik veriyi CSV olarak kaydet; dosya yollarını döndür."""
    os.makedirs(output_dir, exist_ok=True)

    menu = generate_synthetic_menu(menu_count, seed)
    users = generate_synthetic_users(user_count, seed)

    menu_path = os.path.join(output_dir, "synthetic_menu_items.csv")
    users_path = os.path.join(output_dir, "synthetic_user_profiles.csv")

    pd.DataFrame(menu).to_csv(menu_path, index=False)
    pd.DataFrame(users).to_csv(users_path, index=False)

    return menu_path, users_path


def load_synthetic_menu(
    csv_path: str = SYNTHETIC_MENU_CSV,
    regenerate_if_missing: bool = True,
    seed: int = RANDOM_SEED,
    menu_count: int = DEFAULT_SYNTHETIC_MENU_COUNT,
) -> List[Dict[str, Any]]:
    """
    Sentetik menüyü CSV'den yükle.

    Dosya yoksa regenerate_if_missing=True ile üretip kaydeder.
    """
    if not os.path.exists(csv_path):
        if not regenerate_if_missing:
            raise FileNotFoundError(f"Sentetik menü bulunamadı: {csv_path}")
        save_synthetic_datasets(menu_count=menu_count, seed=seed)
    return dataframe_to_records(pd.read_csv(csv_path))


def load_synthetic_users(
    csv_path: str = SYNTHETIC_USERS_CSV,
    regenerate_if_missing: bool = True,
    seed: int = RANDOM_SEED,
    user_count: int = DEFAULT_SYNTHETIC_USER_COUNT,
) -> List[Dict[str, Any]]:
    """
    Sentetik kullanıcı profillerini CSV'den yükle.

    Dosya yoksa regenerate_if_missing=True ile üretip kaydeder.
    """
    if not os.path.exists(csv_path):
        if not regenerate_if_missing:
            raise FileNotFoundError(f"Sentetik kullanıcı verisi bulunamadı: {csv_path}")
        save_synthetic_datasets(user_count=user_count, seed=seed)
    return dataframe_to_records(pd.read_csv(csv_path))


def load_synthetic_datasets(
    regenerate: bool = False,
    seed: int = RANDOM_SEED,
    user_count: int = DEFAULT_SYNTHETIC_USER_COUNT,
    menu_count: int = DEFAULT_SYNTHETIC_MENU_COUNT,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str]:
    """
    Sentetik menü ve kullanıcı verisini yükle (GA optimizasyonu için).

    regenerate=True ise CSV'ler yeniden üretilir.
    Aksi halde mevcut CSV okunur; yoksa otomatik oluşturulur.

    Returns:
        (menu, users, menu_csv_path, users_csv_path)
    """
    if regenerate:
        menu_path, users_path = save_synthetic_datasets(
            user_count=user_count,
            menu_count=menu_count,
            seed=seed,
        )
    else:
        menu_path = SYNTHETIC_MENU_CSV
        users_path = SYNTHETIC_USERS_CSV

    menu = load_synthetic_menu(
        menu_path,
        regenerate_if_missing=not regenerate,
        seed=seed,
        menu_count=menu_count,
    )
    users = load_synthetic_users(
        users_path,
        regenerate_if_missing=not regenerate,
        seed=seed,
        user_count=user_count,
    )
    return menu, users, menu_path, users_path


if __name__ == "__main__":
    menu_path, users_path = save_synthetic_datasets()
    print(f"Sentetik menü: {menu_path}")
    print(f"Sentetik kullanıcı: {users_path}")
