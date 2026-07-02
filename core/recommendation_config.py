"""
Merkezi öneri skoru yapılandırması.

Tüm algoritmalar (Greedy, Brute Force, GA, A*) aynı ağırlıkları kullanır.
"""

from typing import Dict

INVALID_SCORE: float = -9999.0
SCORE_MIN: float = 0.0
SCORE_MAX: float = 100.0

# Kombinasyon arama uzayı eşikleri
BRUTE_FORCE_MAX_COMBINATIONS: int = 500
GA_MIN_COMBINATIONS: int = 50

# Ağırlıklı toplam (toplam = 1.0)
RECOMMENDATION_WEIGHTS: Dict[str, float] = {
    "taste_score": 0.30,
    "calorie_score": 0.20,
    "macro_score": 0.12,
    "goal_score": 0.10,
    "diet_score": 0.08,
    "stock_score": 0.08,
    "price_score": 0.07,
    "preparation_time_score": 0.05,
}
