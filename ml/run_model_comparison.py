"""
ML model karşılaştırması — dürüst birincil + referans değerlendirme.

Birincil (sunumda kullanın):
  - Ham özellikler, GroupKFold (kullanıcı bazlı), regularize modeller
  - overfit_gap sütunu ile overfitting izleme

Referans (sızıntılı — sadece karşılaştırma):
  - Engineered özellikler, StratifiedKFold

Çıktılar:
  results/ml/model_comparison.csv              (birincil)
  results/ml/model_comparison_reference.csv    (referans, leakage uyarısı)
  results/plots/ml_model_comparison.png
  results/plots/ml_model_comparison_all_metrics.png
  results/plots/ml_model_comparison_heatmap.png
  results/plots/ml_overfit_gap.png
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.data_config import SYNTHETIC_INTERACTIONS_CSV, ensure_project_root, resolve_path
from ml.evaluation import (
    METRIC_COLUMNS,
    evaluate_models,
    load_primary_dataset,
    load_reference_dataset,
    select_best_model,
)

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1",
    "roc_auc": "ROC-AUC",
}
METRIC_COLORS = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6", "#f39c12"]


def _autolabel_bars(ax, bars, fmt: str = "{:.4f}", fontsize: float = 8, offset: float = 3) -> None:
    for bar in bars:
        height = bar.get_height()
        if height <= 0:
            continue
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=0,
        )


def plot_f1_with_labels(result_df: pd.DataFrame, output_path: str, title: str, ylim: tuple | None = None) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(result_df["model"], result_df["f1_score"], color="#9b59b6", edgecolor="white")
    _autolabel_bars(ax, bars, fmt="{:.4f}", fontsize=9)

    if ylim:
        ax.set_ylim(*ylim)
    else:
        ymin = max(0, result_df["f1_score"].min() - 0.08)
        ymax = min(1.05, result_df["f1_score"].max() + 0.06)
        ax.set_ylim(ymin, ymax)

    ax.set_ylabel("F1 Score (CV)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_all_metrics(result_df: pd.DataFrame, output_path: str, title: str) -> None:
    models = result_df["model"].tolist()
    n_models = len(models)
    n_metrics = len(METRIC_COLUMNS)
    x = np.arange(n_models)
    width = 0.15

    fig, ax = plt.subplots(figsize=(15, 7))
    for i, metric in enumerate(METRIC_COLUMNS):
        offset = (i - n_metrics / 2) * width + width / 2
        bars = ax.bar(
            x + offset,
            result_df[metric],
            width,
            label=METRIC_LABELS[metric],
            color=METRIC_COLORS[i],
        )
        _autolabel_bars(ax, bars, fmt="{:.3f}", fontsize=6, offset=2)

    ymin = max(0, result_df[METRIC_COLUMNS].min().min() - 0.05)
    ymax = min(1.08, result_df[METRIC_COLUMNS].max().max() + 0.08)
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("Skor (CV ortalaması)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.legend(loc="lower right", ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_metric_heatmap(result_df: pd.DataFrame, output_path: str, title: str) -> None:
    data = result_df.set_index("model")[METRIC_COLUMNS].rename(columns=METRIC_LABELS)
    vmin = max(0, data.values.min() - 0.05)
    vmax = min(1.0, data.values.max() + 0.05)

    fig, ax = plt.subplots(figsize=(10, max(5, len(result_df) * 0.5)))
    im = ax.imshow(data.values, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index)
    ax.set_title(title)

    for row in range(data.shape[0]):
        for col in range(data.shape[1]):
            ax.text(
                col, row, f"{data.values[row, col]:.4f}",
                ha="center", va="center", fontsize=9, fontweight="bold",
            )

    plt.colorbar(im, ax=ax, label="Skor")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_overfit_gap(result_df: pd.DataFrame, output_path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#e74c3c" if g > 0.05 else "#2ecc71" for g in result_df["overfit_gap"]]
    bars = ax.bar(result_df["model"], result_df["overfit_gap"], color=colors, edgecolor="white")
    _autolabel_bars(ax, bars, fmt="{:.4f}", fontsize=9)
    ax.axhline(0.05, color="#e67e22", linestyle="--", linewidth=1, label="Uyarı eşiği (0.05)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Overfit Gap (train F1 − test F1)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=25)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _print_table(df: pd.DataFrame, label: str) -> None:
    print(f"\n{'=' * 70}")
    print(label)
    print("=" * 70)
    for _, row in df.iterrows():
        print(
            f"{row['model']:22s}  F1={row['f1_score']:.4f}  "
            f"train={row['train_f1']:.4f}  gap={row['overfit_gap']:+.4f}  "
            f"acc={row['accuracy']:.4f}  prec={row['precision']:.4f}  "
            f"rec={row['recall']:.4f}  auc={row['roc_auc']:.4f}"
        )


def main(data_path: str = SYNTHETIC_INTERACTIONS_CSV) -> pd.DataFrame:
    ensure_project_root()
    os.makedirs("results/ml", exist_ok=True)
    os.makedirs("results/plots", exist_ok=True)

    abs_path = resolve_path(data_path)

    # --- Birincil: ham özellikler + kullanıcı bazlı CV ---
    print("Birincil değerlendirme: ham özellikler + GroupKFold (kullanıcı bazlı)")
    X_primary, y_primary, groups = load_primary_dataset(abs_path)
    primary_df = evaluate_models(
        X_primary, y_primary, groups=groups,
        evaluation_type="primary_honest", use_smote=False,
    )
    _print_table(primary_df, "BİRİNCİL — leakage-free + GroupKFold")

    primary_df.to_csv("results/ml/model_comparison.csv", index=False)

    plot_f1_with_labels(
        primary_df,
        "results/plots/ml_model_comparison.png",
        "ML Karşılaştırması — F1 (birincil: ham özellikler, kullanıcı bazlı CV)",
    )
    plot_all_metrics(
        primary_df,
        "results/plots/ml_model_comparison_all_metrics.png",
        "ML Karşılaştırması — Tüm Metrikler (birincil, değerler çubuk üstünde)",
    )
    plot_metric_heatmap(
        primary_df,
        "results/plots/ml_model_comparison_heatmap.png",
        "ML Isı Haritası (birincil — ham özellikler)",
    )
    plot_overfit_gap(
        primary_df,
        "results/plots/ml_overfit_gap.png",
        "Overfitting Kontrolü — train F1 − test F1 (birincil)",
    )

    # --- Referans: engineered özellikler (yüksek skor = leakage, overfit değil) ---
    print("\nReferans değerlendirme: engineered özellikler (sızıntı riski — sadece karşılaştırma)")
    X_ref, y_ref = load_reference_dataset(abs_path)
    reference_df = evaluate_models(
        X_ref, y_ref, groups=None,
        evaluation_type="reference_engineered", use_smote=False,
    )
    _print_table(reference_df, "REFERANS — engineered features (sızıntılı, yüksek skor normal)")

    reference_df.to_csv("results/ml/model_comparison_reference.csv", index=False)

    fmin = reference_df["f1_score"].min() - 0.015
    fmax = reference_df["f1_score"].max() + 0.012
    plot_f1_with_labels(
        reference_df,
        "results/plots/ml_model_comparison_reference.png",
        "ML Referans — F1 (engineered, yakın skorlar — değerler etiketli)",
        ylim=(fmin, fmax),
    )
    plot_all_metrics(
        reference_df,
        "results/plots/ml_model_comparison_reference_all_metrics.png",
        "ML Referans — Tüm Metrikler (engineered, sızıntı riski)",
    )

    # Birincil metrikleri güncelle (overfit gap > 0.05 olanlar elenir)
    best = select_best_model(primary_df)
    import json
    primary_metrics = {
        "metric_type": "primary_honest",
        "cv_strategy": "group_kfold_by_user",
        "feature_set": "raw_leakage_free",
        "best_model": best["model"],
        "cv_f1": best["f1_score"],
        "overfit_gap": best["overfit_gap"],
        "note": (
            "Engineered feature F1~0.96 target leakage'dır, overfitting değil. "
            "Sunumda bu birincil tabloyu kullanın."
        ),
        "reference_engineered_f1": float(reference_df.iloc[0]["f1_score"]),
    }
    with open("results/ml/primary_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(primary_metrics, handle, indent=2, ensure_ascii=False)

    print(f"\nBirincil tablo: results/ml/model_comparison.csv")
    print(f"Referans tablo: results/ml/model_comparison_reference.csv")
    print(f"Overfit grafiği: results/plots/ml_overfit_gap.png")
    return primary_df


if __name__ == "__main__":
    main()
