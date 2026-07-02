# WaiterMind — Sistem Özeti

## Bileşenler

| Modül | Dosya | Görev |
|-------|-------|-------|
| Pipeline | `core/pipeline.py` | Kullanıcı → filtre → algoritma → öneri |
| Kombinasyon şablonu | `core/combination_template.py` | Senaryo + gen slotları |
| Merkezi skor | `core/recommendation_score.py` | 0–100 fitness, fuzzy adaptif |
| Fuzzy ağırlıklar | `core/fuzzy_weights.py` | Kullanıcıya göre dinamik ağırlık |
| Menü analizi | `core/menu_analysis.py` | single vs combination seçimi |
| GA | `algorithms/Combination_Items/ga/` | Kombinasyon optimizasyonu |

## Mod ve Senaryo Seçimi

```
Menü analizi
  ├─ Tek kategori → SINGLE-ITEM
  ├─ Kombinasyon şablonu var → COMBINATION
  │     full_meal     [main, drink, dessert]
  │     main_drink    [main, drink]
  │     main_dessert  [main, dessert]
  │     main_side     [main, side]
  └─ Aksi halde → SINGLE-ITEM
```

Algoritma seçimi (combination):
- uzay ≤ 500 → brute_force
- uzay ≥ 50 → genetic_algorithm
- her zaman → greedy_combination, astar

## Skorlama

1. Sert kurallar: alerji, stok, beslenme → elenir
2. 8 alt kriter skoru hesaplanır (0–1)
3. Fuzzy adaptif ağırlıklar uygulanır
4. Ağırlıklı toplam × 100 = final fitness

## Deney Verisi

- Sentetik: 400 kullanıcı, 200 menü, seed=42
- Kombinasyon değerlendirme: 120 kullanıcı (full_meal senaryosu)
- Single-item değerlendirme: 400 kullanıcı, 50 içecek

## Test

```bash
py -3 -m unittest discover -s tests -v
```
