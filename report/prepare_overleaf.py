"""Tum PNG ciktilarini report/figures/ klasorune kopyala (Overleaf icin)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = Path(__file__).resolve().parent / "figures"
SEARCH_DIRS = [
    ROOT / "results" / "plots",
    ROOT / "results" / "ga_experiments",
    ROOT / "results" / "ml",
]


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    copied = []
    for base in SEARCH_DIRS:
        if not base.exists():
            continue
        for png in base.glob("*.png"):
            dest = FIGURES / png.name
            if png.name in {p.name for p in copied}:
                stem = png.parent.name
                dest = FIGURES / f"{stem}_{png.name}"
            shutil.copy2(png, dest)
            copied.append(dest)
            print(f"  {png.relative_to(ROOT)} -> {dest.name}")

    print(f"\nToplam {len(copied)} PNG -> {FIGURES}")
    if not copied:
        print("UYARI: PNG bulunamadi. Once sunum paketini calistirin:")
        print("  py -3 -m experiments.run_presentation_results")


if __name__ == "__main__":
    main()
