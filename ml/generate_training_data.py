"""
ML eğitim verisi üretimi — geliştirilmiş etiketleme ve özellik mühendisliği.

Etiketler çok kriterli selection_score ile deterministik üretilir;
kontrollü sınır gürültüsü (seed=42) gerçekçilik için eklenir.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.data_config import (
    SYNTHETIC_INTERACTIONS_CSV,
    SYNTHETIC_MENU_CSV,
    SYNTHETIC_USERS_CSV,
    ensure_project_root,
    resolve_path,
)
from ml.feature_engineering import (
    FEATURE_COLUMNS,
    build_feature_row,
    compute_selection_score,
)

RANDOM_SEED = 42
LABEL_THRESHOLD_HIGH = 0.73
LABEL_THRESHOLD_LOW = 0.63
BORDERLINE_NOISE_RATE = 0.05


def generate_selected_label(selection_score: float, rng: np.random.Generator) -> int:
    """
    Birleşik seçim skorundan etiket üret.

    - score >= 0.73 → seçildi (1)
    - score <= 0.63 → seçilmedi (0)
    - ara bölge → skor eşiğine göre deterministik + %5 sınır gürültüsü
    """
    if selection_score >= LABEL_THRESHOLD_HIGH:
        return 1
    if selection_score <= LABEL_THRESHOLD_LOW:
        return 0

    borderline_label = 1 if selection_score >= 0.68 else 0
    if rng.random() < BORDERLINE_NOISE_RATE:
        return 1 - borderline_label
    return borderline_label


def build_interactions_dataset(
    users_path: str = SYNTHETIC_USERS_CSV,
    menu_path: str = SYNTHETIC_MENU_CSV,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Kullanıcı × menü etkileşim matrisini özelliklerle oluştur."""
    rng = np.random.default_rng(seed)
    users = pd.read_csv(users_path)
    menu = pd.read_csv(menu_path)

    rows = []
    for _, user_row in users.iterrows():
        user_dict = user_row.to_dict()
        for _, item_row in menu.iterrows():
            item_dict = item_row.to_dict()
            features = build_feature_row(user_dict, item_dict)
            if features is None:
                continue

            selection_score = compute_selection_score(features)
            selected = generate_selected_label(selection_score, rng)

            rows.append({
                "user_id": user_dict["user_id"],
                "item_id": item_dict["id"],
                **{col: features[col] for col in FEATURE_COLUMNS},
                "fitness_score": features["fitness_score"],
                "selection_score": round(selection_score, 4),
                "selected": selected,
            })

    return pd.DataFrame(rows)


def main() -> None:
    ensure_project_root()
    df = build_interactions_dataset()
    os.makedirs(os.path.dirname(resolve_path(SYNTHETIC_INTERACTIONS_CSV)), exist_ok=True)
    output_path = resolve_path(SYNTHETIC_INTERACTIONS_CSV)
    df.to_csv(output_path, index=False)

    print("Geliştirilmiş ML eğitim verisi oluşturuldu.")
    print(f"Satır sayısı: {len(df)}")
    print(f"Sınıf dağılımı:\n{df['selected'].value_counts(normalize=True)}")
    print(f"Dosya: {output_path}")


if __name__ == "__main__":
    main()
