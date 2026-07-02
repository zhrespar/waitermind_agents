"""
Genetik algoritma yapılandırma sabitleri.

Tüm hiperparametreler ve fitness ağırlıkları burada tanımlanır.
Sabit değerler deneysel grid search sonuçlarına dayanır (experiments.py).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
# Sentetik veri ve GA deneylerinde tekrarlanabilirlik için sabit seed.
RANDOM_SEED: int = 42


# ---------------------------------------------------------------------------
# Legacy fitness ağırlıkları — YALNIZCA ML feature_engineering geriye dönük uyumu.
# GA ve tüm öneri algoritmaları core.recommendation_score kullanır.
# ---------------------------------------------------------------------------
LEGACY_FITNESS_WEIGHTS: Dict[str, float] = {
    "taste": 0.35,
    "calorie": 0.25,
    "nutrition": 0.15,
    "stock": 0.10,
    "price": 0.10,
    "preparation_time": 0.05,
}

FITNESS_WEIGHTS = LEGACY_FITNESS_WEIGHTS

# Alerji ihlali durumunda döndürülecek fitness (geçersiz kombinasyon).
INVALID_FITNESS: float = -9999.0

# Fitness normalizasyon aralığı.
FITNESS_MIN: float = 0.0
FITNESS_MAX: float = 100.0


# ---------------------------------------------------------------------------
# GA hiperparametreleri — grid search varsayılanları
# ---------------------------------------------------------------------------
# Deney ızgarası (experiments.py tarafından taranır):
EXPERIMENT_POPULATION_SIZES: List[int] = [30, 50, 100]
EXPERIMENT_GENERATIONS: List[int] = [40, 80, 120]
EXPERIMENT_MUTATION_RATES: List[float] = [0.05, 0.10, 0.15, 0.20]
EXPERIMENT_CROSSOVER_RATES: List[float] = [0.6, 0.75, 0.9]

# Grid search ile seçilen en iyi kombinasyon (experiments.py çıktısına göre güncellenir).
# Başlangıç değerleri: orta ölçekli popülasyon, yeterli nesil sayısı,
# literatürde yaygın mutation/crossover aralıkları (De Jong, 2006).
DEFAULT_POPULATION_SIZE: int = 50
DEFAULT_GENERATIONS: int = 80
DEFAULT_MUTATION_RATE: float = 0.10
DEFAULT_CROSSOVER_RATE: float = 0.75
DEFAULT_TOURNAMENT_SIZE: int = 3
DEFAULT_ELITE_SIZE: int = 5

# Sentetik veri üretim boyutları (gerçek veri az olduğu için genişletme).
DEFAULT_SYNTHETIC_USER_COUNT: int = 400
DEFAULT_SYNTHETIC_MENU_COUNT: int = 200

# Sentetik veri dosya yolları (GA hiperparametre optimizasyonu için).
SYNTHETIC_DATA_DIR: str = "data/synthetic"
SYNTHETIC_MENU_CSV: str = "data/synthetic/synthetic_menu_items.csv"
SYNTHETIC_USERS_CSV: str = "data/synthetic/synthetic_user_profiles.csv"

# Grid search sonrası en iyi parametreler bu dosyaya yazılır.
BEST_PARAMS_JSON: str = "results/ga_experiments/best_parameters.json"


@dataclass
class GAConfig:
    """Tek bir GA çalıştırması için yapılandırma."""

    population_size: int = DEFAULT_POPULATION_SIZE
    generations: int = DEFAULT_GENERATIONS
    mutation_rate: float = DEFAULT_MUTATION_RATE
    crossover_rate: float = DEFAULT_CROSSOVER_RATE
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE
    elite_size: int = DEFAULT_ELITE_SIZE
    random_seed: int = RANDOM_SEED
    track_generations: bool = True

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size en az 2 olmalıdır.")
        if self.generations < 1:
            raise ValueError("generations en az 1 olmalıdır.")
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate [0, 1] aralığında olmalıdır.")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate [0, 1] aralığında olmalıdır.")
        if self.tournament_size < 2:
            raise ValueError("tournament_size en az 2 olmalıdır.")
        if self.elite_size < 0:
            raise ValueError("elite_size negatif olamaz.")

    @classmethod
    def from_grid_search(cls, fallback: bool = True) -> "GAConfig":
        """
        Grid search sonuç dosyasından optimize edilmiş parametreleri yükle.

        best_parameters.json yoksa ve fallback=True ise DEFAULT_* değerleri kullanılır.
        """
        if os.path.exists(BEST_PARAMS_JSON):
            with open(BEST_PARAMS_JSON, encoding="utf-8") as handle:
                best = json.load(handle)
            return cls(
                population_size=int(best["population_size"]),
                generations=int(best["generations"]),
                mutation_rate=float(best["mutation_rate"]),
                crossover_rate=float(best["crossover_rate"]),
            )
        if fallback:
            return cls()
        raise FileNotFoundError(
            f"Grid search sonucu bulunamadı: {BEST_PARAMS_JSON}. "
            "Önce `python -m algorithms.Combination_Items.ga.experiments` çalıştırın."
        )


def load_grid_search_best_params() -> Optional[Dict[str, float]]:
    """Kayıtlı en iyi GA parametrelerini oku; yoksa None döndür."""
    if not os.path.exists(BEST_PARAMS_JSON):
        return None
    with open(BEST_PARAMS_JSON, encoding="utf-8") as handle:
        return json.load(handle)
