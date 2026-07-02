"""
ML birincil metrik özeti — run_model_comparison.py çıktısını okur.
"""

from __future__ import annotations

import json
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.data_config import ensure_project_root


def main() -> None:
    ensure_project_root()

    primary_path = "results/ml/primary_metrics.json"
    comparison_path = "results/ml/model_comparison.csv"

    print("=" * 60)
    print("ML BİRİNCİL METRİKLER")
    print("=" * 60)

    if os.path.exists(primary_path):
        with open(primary_path, encoding="utf-8") as f:
            m = json.load(f)
        print(f"\n[Birincil — {m.get('feature_set', 'ham özellikler')}]")
        print(f"  CV stratejisi: {m.get('cv_strategy', 'group_kfold_by_user')}")
        print(f"  En iyi model:  {m.get('best_model', '?')}")
        print(f"  CV F1:         {m.get('cv_f1', '?')}")
        print(f"  Overfit gap:   {m.get('overfit_gap', '?')}")
        print(f"\n[Referans engineered — sızıntılı, raporlanmaz]")
        print(f"  F1:            {m.get('reference_engineered_f1', '?')} (target leakage)")
        print(f"\n  {m.get('note', '')}")
    else:
        print("\nÖnce çalıştırın: python ml/run_model_comparison.py")

    if os.path.exists(comparison_path):
        print(f"\nDetay tablo: {comparison_path}")


if __name__ == "__main__":
    main()
