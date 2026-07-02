"""
Deney veri seti yapılandırması — sentetik veri ölçeği ve dosya yolları.

Tüm scriptler veri yollarını buradan okumalıdır.
Varsayılan: genişletilmiş sentetik veri (algoritma ayrışması için).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from core.json_safe import dataframe_to_records

# Proje kökü (experiments/ bir üst dizin)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Sentetik veri boyutları
EXPERIMENT_USER_COUNT: int = 400
EXPERIMENT_MENU_COUNT: int = 200
EXPERIMENT_RANDOM_SEED: int = 42
ALGORITHM_COMPARISON_USER_LIMIT: int = 120

SYNTHETIC_DIR: str = "data/synthetic"
SYNTHETIC_USERS_CSV: str = "data/synthetic/synthetic_user_profiles.csv"
SYNTHETIC_MENU_CSV: str = "data/synthetic/synthetic_menu_items.csv"
SYNTHETIC_INTERACTIONS_CSV: str = "data/synthetic/interactions.csv"

RAW_USERS_CSV: str = "data/raw/user_profiles.csv"
RAW_MENU_CSV: str = "data/raw/menu_items.csv"

RESULTS_DIR: str = "results"
ML_RESULTS_DIR: str = "results/ml"
PLOTS_DIR: str = "results/plots"


def resolve_path(rel_path: str) -> str:
    """Göreli yolu proje köküne göre mutlak yola çevir."""
    return str(PROJECT_ROOT / rel_path)


def ensure_project_root() -> None:
    """Script'lerin proje kökünden çalışmasını sağla."""
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)


def load_datasets(
    data_source: str = "synthetic",
    regenerate: bool = False,
    user_count: int = EXPERIMENT_USER_COUNT,
    menu_count: int = EXPERIMENT_MENU_COUNT,
    seed: int = EXPERIMENT_RANDOM_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str, str]:
    """
    Menü ve kullanıcı listelerini yükle.

    data_source: "synthetic" | "raw"
    """
    ensure_project_root()

    if data_source == "synthetic":
        from algorithms.Combination_Items.ga.data_generation import load_synthetic_datasets

        menu, users, menu_path, users_path = load_synthetic_datasets(
            regenerate=regenerate,
            seed=seed,
            user_count=user_count,
            menu_count=menu_count,
        )
        return menu, users, menu_path, users_path

    menu = dataframe_to_records(pd.read_csv(resolve_path(RAW_MENU_CSV)))
    users = dataframe_to_records(pd.read_csv(resolve_path(RAW_USERS_CSV)))
    return menu, users, RAW_MENU_CSV, RAW_USERS_CSV


def ensure_synthetic_data_exists() -> Tuple[str, str]:
    """Sentetik kullanıcı/menü yoksa üret."""
    ensure_project_root()
    users_path = resolve_path(SYNTHETIC_USERS_CSV)
    menu_path = resolve_path(SYNTHETIC_MENU_CSV)
    if not os.path.exists(users_path) or not os.path.exists(menu_path):
        from algorithms.Combination_Items.ga.data_generation import save_synthetic_datasets

        save_synthetic_datasets(
            user_count=EXPERIMENT_USER_COUNT,
            menu_count=EXPERIMENT_MENU_COUNT,
            seed=EXPERIMENT_RANDOM_SEED,
        )
    return SYNTHETIC_USERS_CSV, SYNTHETIC_MENU_CSV


def get_users_csv(data_source: str = "synthetic") -> str:
    return SYNTHETIC_USERS_CSV if data_source == "synthetic" else RAW_USERS_CSV


def get_menu_csv(data_source: str = "synthetic") -> str:
    return SYNTHETIC_MENU_CSV if data_source == "synthetic" else RAW_MENU_CSV
