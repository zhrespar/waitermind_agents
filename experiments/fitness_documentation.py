"""
Fitness skoru ve ağırlık dokümantasyonu — sunum çıktıları.

Çıktılar:
  results/fitness_weights.json
  results/plots/fitness_weights.png
"""

from __future__ import annotations

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import matplotlib.pyplot as plt

from core.recommendation_config import RECOMMENDATION_WEIGHTS, SCORE_MAX, SCORE_MIN


WEIGHT_RATIONALE = {
    "taste_score": {
        "weight": RECOMMENDATION_WEIGHTS["taste_score"],
        "turkish": "Tat / tercih uyumu",
        "rationale": (
            "Kişiselleştirilmiş önerinin temelidir. Kullanıcının sevdiği/sevmediği "
            "kategoriler ve ürün etiketleriyle eşleşme. En yüksek ağırlık."
        ),
    },
    "calorie_score": {
        "weight": RECOMMENDATION_WEIGHTS["calorie_score"],
        "turkish": "Kalori uyumu",
        "rationale": (
            "Kullanıcının kalori modu ve günlük hedefiyle ürün/kombinasyon kalorisi "
            "karşılaştırılır. Sağlık odaklı öneri için ikinci öncelik."
        ),
    },
    "macro_score": {
        "weight": RECOMMENDATION_WEIGHTS["macro_score"],
        "turkish": "Makro besin dengesi",
        "rationale": "Protein/karbonhidrat/yağ oranının dengeli olması (protein %20–40 ideal).",
    },
    "goal_score": {
        "weight": RECOMMENDATION_WEIGHTS["goal_score"],
        "turkish": "Sağlık hedefi",
        "rationale": (
            "Kilo verme, kas kazanma, sağlıklı beslenme hedeflerine göre "
            "kalori ve protein uyumu."
        ),
    },
    "diet_score": {
        "weight": RECOMMENDATION_WEIGHTS["diet_score"],
        "turkish": "Beslenme tipi",
        "rationale": "Vegan, vejetaryen, glutensiz uyumluluk (sert kural ön filtresinden sonra yumuşak skor).",
    },
    "stock_score": {
        "weight": RECOMMENDATION_WEIGHTS["stock_score"],
        "turkish": "Stok durumu",
        "rationale": "Stokta olmayan ürün zaten filtrelenir; kalan ürünlerde stok miktarı tercih edilir.",
    },
    "price_score": {
        "weight": RECOMMENDATION_WEIGHTS["price_score"],
        "turkish": "Fiyat uyumu",
        "rationale": "Kullanıcının fiyat hassasiyeti ve toplam kombinasyon fiyatına göre.",
    },
    "preparation_time_score": {
        "weight": RECOMMENDATION_WEIGHTS["preparation_time_score"],
        "turkish": "Hazırlık süresi",
        "rationale": "Mutfak operasyonu — kısa hazırlık süresi daha yüksek skor.",
    },
}

FORMULA_TR = (
    "final_score = 100 × Σ(ağırlık_i × alt_skor_i), her alt_skor ∈ [0, 1]. "
    "Ağırlıklar fuzzy logic ile kullanıcı/ürün bağlamına göre adaptif ayarlanır "
    "(get_adaptive_recommendation_weights). "
    "Alerji/stok/beslenme ihlali → -9999 (geçersiz). "
    "Tüm algoritmalar aynı formülü kullanır."
)

FUZZY_RULES = [
    "Çok tercih kategorisi → taste_score ağırlığı artar",
    "Kalori modu açık → calorie_score + goal_score artar",
    "Fiyat hassasiyeti yüksek → price_score artar",
    "Düşük stok → stock_score artar",
    "Vegan/vejetaryen → diet_score artar",
]


def export_fitness_docs(output_dir: str = "results") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    payload = {
        "formula": FORMULA_TR,
        "weighting_mode": "fuzzy_adaptive (varsayılan) — core/fuzzy_weights.py",
        "fuzzy_rules": FUZZY_RULES,
        "base_weights": WEIGHT_RATIONALE,
        "score_range": {"min": SCORE_MIN, "max": SCORE_MAX, "invalid": -9999},
        "weights_sum": round(sum(RECOMMENDATION_WEIGHTS.values()), 4),
        "weights": WEIGHT_RATIONALE,
        "hard_constraints": [
            "Alerji çakışması → önerilmez",
            "Stok yok → önerilmez",
            "Beslenme tipi uyumsuz → önerilmez",
        ],
    }

    path = os.path.join(output_dir, "fitness_weights.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    labels = [WEIGHT_RATIONALE[k]["turkish"] for k in RECOMMENDATION_WEIGHTS]
    values = list(RECOMMENDATION_WEIGHTS.values())
    colors = plt.cm.Set3(range(len(labels)))

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(labels, values, color=colors)
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.0%}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Ağırlık (toplam = 100%)")
    ax.set_title("Fitness Skoru — Kriter Ağırlıkları")
    ax.set_xlim(0, max(values) + 0.08)
    plt.tight_layout()
    plt.savefig("results/plots/fitness_weights.png", dpi=150)
    plt.close()

    return payload


if __name__ == "__main__":
    export_fitness_docs()
    print("Kayıt: results/fitness_weights.json")
    print("Grafik: results/plots/fitness_weights.png")
