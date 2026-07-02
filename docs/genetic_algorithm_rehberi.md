# Genetik Algoritma Rehberi

## Kromozom (Senaryo Bazlı)

Kromozom uzunluğu menü yapısına göre değişir — **sabit 3 değildir**.

| Senaryo | Yapı |
|---------|------|
| Tam öğün (`full_meal`) | `[main, drink, dessert]` |
| Ana + içecek (`main_drink`) | `[main, drink]` |
| Ana + tatlı (`main_dessert`) | `[main, dessert]` |
| Ana + garnitür (`main_side`) | `[main, side]` |

Detay: [`combination_scenarios.md`](combination_scenarios.md)

Her gen, sabit bir `item_type` havuzundan seçilir (kategori yapılı kromozom).

## Operatörler

| Operatör | Yöntem |
|----------|--------|
| Selection | Tournament (size=3) + elitizm |
| Crossover | Kategori bazlı two-point crossover (değişken uzunluk) |
| Mutation | Gen indeksine göre kategori uyumlu değişim |

## Fitness

Tüm algoritmalar (GA, A*, Greedy, Brute Force) aynı fonksiyonu kullanır:

`calculate_recommendation_score(user, combination)` → 0–100

## Hiperparametreler

Grid search sonucu: `results/ga_experiments/best_parameters.json`

```bash
py -3 -m algorithms.Combination_Items.ga.experiments
```

## Karşılaştırma

```bash
py -3 -m experiments.run_algorithm_comparison      # kombinasyon
py -3 -m experiments.run_single_item_comparison    # single-item
py -3 -m experiments.run_presentation_results      # tam sunum paketi
```
