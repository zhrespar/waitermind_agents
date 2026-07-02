# Overleaf Yukleme Rehberi (Guncel)

## Dosya Paketi

```
report/
├── waitermind_ieee.tex       ← IEEE makale (Ingilizce, cift sutun)
├── waitermind_rapor_tr.tex   ← Kapsamli rapor (Turkce, tek sutun)
├── references.bib            ← IEEE makale referanslari (12 kaynak)
├── figures/                  ← 20 PNG
├── prepare_overleaf.py
└── regenerate_assets.py
```

## Overleaf Adimlari

### IEEE Makale
1. Yeni proje → Upload → `report/` icerigini zipleyin
2. Ana dosya: **waitermind_ieee.tex**
3. Compiler: **pdfLaTeX** → **BibTeX** → **pdfLaTeX** → **pdfLaTeX**
4. `references.bib` ayni klasorde olmali

### Turkce Detayli Rapor
1. Ana dosya: **waitermind_rapor_tr.tex**
2. Compiler: **pdfLaTeX** (BibTeX gerekmez)
3. Turkce karakterler icin Overleaf'te compiler otomatik UTF-8 destekler

## Onemli Farklar

| | IEEE Makale | Turkce Rapor |
|---|-------------|--------------|
| Dil | Ingilizce | Turkce |
| Format | Cift sutun (IEEEtran) | Tek sutun (article) |
| Uzunluk | ~6-8 sayfa | ~25+ sayfa |
| Referans | references.bib | Metin ici |
| Grafikler | Metin arasinda yorumlu | Metin arasinda detayli yorumlu |
| Kod | 3 listing | 6+ listing |

## Grafikleri Yenile

```powershell
$env:PYTHONUTF8='1'; $env:MPLBACKEND='Agg'
py -3 report/regenerate_assets.py
py -3 report/prepare_overleaf.py
```
