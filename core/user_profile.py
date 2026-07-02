"""
Kullanıcı profili oluşturma — kısa soru seti.
"""

from __future__ import annotations

import os
from typing import Any, Dict


def collect_interactive_profile() -> Dict[str, Any]:
    """Terminal üzerinden kullanıcı profili topla."""
    print("\n" + "=" * 60)
    print("KİŞİSEL TERCİH ANKETİ")
    print("Restoran menüsüne göre size en uygun öneriyi hazırlayalım.")
    print("=" * 60)

    user: Dict[str, Any] = {}
    user["user_id"] = input("\nAdınız (isteğe bağlı): ").strip() or "guest"
    user["age_range"] = input("Yaş aralığı (18-24 / 25-34 / 35-44 / 45+): ").strip() or "25-34"

    user["activity_level"] = input(
        "Aktivite seviyesi (low/medium/high): "
    ).strip().lower() or "medium"

    user["goal"] = input(
        "Sağlık hedefi (lose_weight/maintain_weight/gain_muscle/healthy_eating): "
    ).strip().lower() or "maintain_weight"

    user["calorie_mode"] = input(
        "Kalori hassasiyeti aktif olsun mu? (yes/no): "
    ).strip().lower() or "yes"

    user["diet_preference"] = input(
        "Beslenme tipi (omnivore/vegetarian/vegan/gluten_free): "
    ).strip().lower() or "omnivore"

    user["allergies"] = input(
        "Alerjiler (ör: lactose-gluten, boş bırakılabilir): "
    ).strip() or ""

    user["liked_categories"] = input(
        "Sevdiğiniz kategoriler (ör: chicken-pasta-salad): "
    ).strip() or "chicken-pasta"

    user["disliked_categories"] = input(
        "Sevmediğiniz kategoriler (boş bırakılabilir): "
    ).strip() or ""

    user["price_sensitivity"] = input(
        "Fiyat hassasiyeti (low/medium/high): "
    ).strip().lower() or "medium"

    user["recommendation_mode"] = input(
        "Öneri tipi (auto/single/combination): "
    ).strip().lower() or "auto"

    user["prefer_fast"] = input(
        "Hızlı sonuç tercih edilsin mi? (yes/no): "
    ).strip().lower() == "yes"

    user["alcohol_preference"] = input(
        "Alkollü içecek önerisi dahil edilsin mi? (yes/no, varsayılan no): "
    ).strip().lower() or "no"

    return user


def load_profile_from_dataset(
    index: int = 0,
    users_path: str = "data/synthetic/synthetic_user_profiles.csv",
) -> Dict[str, Any]:
    """CSV veri setinden profil yükle."""
    import pandas as pd

    from experiments.data_config import RAW_USERS_CSV, ensure_project_root, resolve_path

    ensure_project_root()
    path = resolve_path(users_path)
    if not os.path.exists(path):
        path = resolve_path(RAW_USERS_CSV)

    df = pd.read_csv(path)
    if index < 0 or index >= len(df):
        raise IndexError(f"Kullanıcı indeksi 0–{len(df) - 1} arasında olmalıdır.")
    row = df.iloc[index]
    user = row.to_dict()
    user.setdefault("diet_preference", "omnivore")
    user.setdefault("price_sensitivity", "medium")
    user.setdefault("recommendation_mode", "auto")
    user.setdefault("prefer_fast", False)
    user.setdefault("alcohol_preference", "no")
    return user
