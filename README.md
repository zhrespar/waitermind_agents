# WaiterMind Agents — Sunum Sürümü

## GA + Fuzzy Logic + Çok Kriterli Karar Verme ile Restoran Öneri Sistemi

Kullanıcı profiline göre kişiselleştirilmiş **tek ürün** veya **kategori yapılı menü kombinasyonu** önerir.

**Ana yaklaşım:** Genetik Algoritma + Fuzzy adaptif ağırlıklandırma + merkezi fitness skoru  
**ML:** Deneysel yardımcı modül (birincil iddia değil)

---

## Sistem Akışı

```
Kullanıcı anketi → Menü → Ön filtreleme (alerji/stok/beslenme)
    → Menü tipi analizi → Senaryo seçimi → Mod (single | combination)
    → Algoritma seçimi → Fuzzy adaptif skorlama → Öneri + açıklama
```

---

## İki Öneri Modu

| Mod | Ne zaman? | Algoritmalar | Örnek menü |
|-----|-----------|--------------|------------|
| **Combination** | Menüde kombinasyon şablonu çözülebilir | GA, A*, Greedy Combo, Brute Force | Tam menü veya kısmi combo |
| **Single-item** | Tek kategori menüsü veya kullanıcı ister | Greedy, Hill Climbing, PSO, Tabu, SA, Bee | Sadece içecekler |

### Kombinasyon senaryoları (kromozom yapısı)

Detaylı açıklama: [`docs/combination_scenarios.md`](docs/combination_scenarios.md)

| Senaryo | Kromozom (gen slotları) | Uzunluk | Türkçe |
|---------|-------------------------|---------|--------|
| `full_meal` | `[main, drink, dessert]` | 3 | Tam öğün |
| `main_drink` | `[main, drink]` | 2 | Ana yemek + içecek |
| `main_dessert` | `[main, dessert]` | 2 | Ana yemek + tatlı |
| `main_side` | `[main, side]` | 2 | Ana yemek + garnitür/çorba |

> Demo pipeline (single mod): varsayılan **Greedy**. Karşılaştırma scriptleri tüm metaheuristic'leri çalıştırır.

---

## Fitness Skoru (Fuzzy Adaptif)

**Formül:** `final_score = 100 × Σ(ağırlık_i × alt_skor_i)`

**Taban ağırlıklar** (`core/recommendation_config.py`):

| Kriter | Taban ağırlık |
|--------|---------------|
| Tat / tercih | 30% |
| Kalori | 20% |
| Makro besin | 12% |
| Sağlık hedefi | 10% |
| Beslenme tipi | 8% |
| Stok | 8% |
| Fiyat | 7% |
| Hazırlık süresi | 5% |

**Fuzzy adaptasyon** (`core/fuzzy_weights.py`): Kullanıcı profiline göre ağırlıklar dinamik ayarlanır.

Tüm algoritmalar **aynı** `calculate_recommendation_score()` fonksiyonunu kullanır.

---

## Kurulum ve Komutlar

```bash
# Bağımlılıklar (Windows: py -3 kullanın)
py -3 -m pip install -r requirements.txt

# Testler
py -3 -m unittest discover -s tests -v

# TAM SUNUM PAKETİ (önerilen)
py -3 -m experiments.run_presentation_results

# İnteraktif demo
py -3 main.py

# Kombinasyon karşılaştırması
py -3 -m experiments.run_algorithm_comparison

# Single-item karşılaştırması (400 kullanıcı)
py -3 -m experiments.run_single_item_comparison

# ML (deneysel)
py -3 -m ml.run_model_comparison

# ★ SUNUM DEMOSU (web arayüz)
py -3 demo/app.py
# → http://127.0.0.1:5050
```

---

## Proje Yapısı

```
waitermind_agents/
├── main.py
├── core/
│   ├── pipeline.py
│   ├── combination_template.py          # ★ Senaryo + kromozom şablonu
│   ├── recommendation_score.py
│   ├── fuzzy_weights.py
│   ├── menu_analysis.py
│   └── user_profile.py
├── algorithms/
│   ├── Single_Items/                    # Tek ürün metaheuristic
│   └── Combination_Items/
│       ├── ga/                          # Genetik algoritma modülü
│       └── ...
├── tests/                               # Unit testler
├── experiments/
├── ml/
├── data/
└── results/
```

---

## ML Notu

ML modülü deneyseldir. Birincil metrik: GroupKFold + ham özellikler (F1 ≈ 0.80).  
Engineered feature F1 ≈ 0.96 target leakage içerir — raporlanmaz.

---

## Yazarlar

Zahra Esparghami · Nardin Fardidasl · MohammadParsa Malek
