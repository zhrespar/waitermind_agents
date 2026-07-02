# Kombinasyon Kromozom Senaryoları — Restoran Bağımsız Mimari

## Tasarım Prensibi

WaiterMind **tek bir restoran menüsüne bağlı değildir**. Sistem bir **Menü Kategori Kaydı** (Menu Category Registry) üzerine kuruludur:

1. Tüm olası kategori tipleri projede tanımlıdır.
2. Restoran menüsü yüklendiğinde sistem hangi kategorilerin **mevcut** olduğunu otomatik tespit eder.
3. Olmayan kategori → ilgili gen slotu **devre dışı** kalır (kromozoma girmez).
4. Yeni restoran entegrasyonu = menü CSV/JSON yüklemek (kod değişikliği gerekmez).

---

## Desteklenen Gen Slotları

| Gen slot | `item_type` değerleri | Türkçe | İngilizce |
|----------|----------------------|--------|-----------|
| `appetizer` | appetizer, snack, starter | Atıştırmalık / başlangıç | Appetizer / starter |
| `main` | main | Ana yemek | Main course |
| `side` | side | Garnitür / çorba | Side dish |
| `drink` | drink, coffee, beverage | İçecek (alkolsüz) | Non-alcoholic drink |
| `alcoholic_drink` | alcoholic_drink, wine, beer, cocktail | Alkollü içecek | Alcoholic beverage |
| `dessert` | dessert | Tatlı | Dessert |

**Alkol ayrımı:** `tags` alanında `wine`, `beer`, `alcohol` vb. varsa ürün otomatik `alcoholic_drink` slotuna gider — `drink` havuzuna karışmaz.

**Kullanıcı onayı:** `alcohol_preference=no` (varsayılan) ise alkollü slot tamamen filtrelenir; menüde olsa bile önerilmez.

---

## Senaryo Örnekleri (Gerçek Hayat)

| Restoran tipi | Menüde ne var? | Seçilen senaryo | Kromozom |
|---------------|----------------|-----------------|----------|
| Fine dining | Meze + ana + içecek + tatlı | `extended_full_meal` | 4 gen |
| Klasik restoran | Ana + içecek + tatlı | `full_meal` | 3 gen |
| Bar & grill | Ana + soft drink + bira/şarap + tatlı | `full_meal_with_alcohol` | 4 gen |
| Kafe / fast casual | Atıştırmalık + ana + içecek (tatlı yok) | `main_appetizer_drink` | 3 gen |
| Lahmacun salonu | Ana + ayran (tatlı yok) | `main_drink` | 2 gen |
| Alkolsüz aile restoranı | Ana + içecek + tatlı (alkol yok) | `full_meal` | 3 gen |
| Sadece içecek menüsü | Yalnızca drink | — | **Single-item** mod |

Hiçbir senaryo uymazsa → **`adaptive_meal`**: menüde dolu olan tüm slotlar canonical sırayla birleştirilir.

---

## Mod Seçimi

```
Menü yükle
    ↓
Kategori envanteri (hangi slotlar dolu?)
    ↓
Tek kategori mi? ──EVET──→ SINGLE-ITEM (1 ürün)
    │
    HAYIR
    ↓
En az 2 slot dolu mu? ──EVET──→ COMBINATION (kromozom)
    │
    HAYIR
    ↓
SINGLE-ITEM
```

---

## Kod Modülleri

| Modül | Görev |
|-------|-------|
| `core/menu_categories.py` | Kategori kaydı, alkol sınıflandırması |
| `core/combination_template.py` | Senaryo çözümleme, uyarlamalı şablon |
| `core/menu_analysis.py` | Menü profili + mod seçimi |

---

## Yeni Restoran Entegrasyonu

```csv
id,name,category,item_type,price,...,tags
1,Çıtır Kalamar,seafood,appetizer,180,...,seafood-appetizer
2,Izgara Köfte,grill,main,320,...,beef-protein
3,Ayran,drink,drink,40,...,dairy
4,Ev Yapımı Şarap,wine,alcoholic_drink,120,...,wine-alcohol
5,Künefe,dessert,dessert,150,...,dessert-sweet
```

Sistem otomatik olarak uygun senaryoyu ve kromozom uzunluğunu belirler.

---

## Sunum Cümlesi

> “Kromozomumuz sabit üç parçadan ibaret değildir. Sistem restoran bağımsız bir kategori kaydına sahiptir: atıştırmalık, ana yemek, garnitür, alkolsüz ve alkollü içecek, tatlı. Menüde hangi kategoriler varsa yalnızca onlar kromozoma girer; olmayan kategori sessizce devre dışı kalır. Böylece aynı agent fine-dining restoranında dört genli, kafe menüsünde üç genli, alkolsüz işletmede alkolsüz tam öğün kombinasyonu üretebilir.”
