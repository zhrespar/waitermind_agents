"""
Veri sızıntısı (data leakage) denetimi ve leakage-free yeniden değerlendirme.

selection_score etiket üretiminde kullanılan bileşenlerin feature setine
dahil olup olmadığını analiz eder; sızıntısız özellik setiyle aynı
pipeline'ı yeniden çalıştırır.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from experiments.data_config import (
    RAW_MENU_CSV,
    RAW_USERS_CSV,
    SYNTHETIC_INTERACTIONS_CSV,
    SYNTHETIC_MENU_CSV,
    SYNTHETIC_USERS_CSV,
    ensure_project_root,
    resolve_path,
)
from ml.feature_engineering import FEATURE_COLUMNS, compute_selection_score

RANDOM_SEED = 42
N_CV_FOLDS = 5
RESULTS_DIR = "results/ml_leakage_audit"
DATA_PATH = SYNTHETIC_INTERACTIONS_CSV

# selection_score formülünde DOĞRUDAN kullanılan özellikler (feature_engineering.py)
SELECTION_SCORE_COMPONENTS: List[str] = [
    "preference_match_score",       # = preference_score
    "goal_alignment_score",         # = calorie_health_score (calorie_mode=yes iken)
    "macro_compatibility_score",
    "calorie_target_deviation",     # label'da (1 - x) olarak
    "allergy_compatibility",
    "price_compatibility",          # = price_score
    "activity_level_effect",
    "stock_score",
]

# Birebir kopya / türev duplicate'ler
DUPLICATE_FEATURES: Dict[str, str] = {
    "preference_score": "preference_match_score",
    "calorie_health_score": "goal_alignment_score",
    "price_score": "price_compatibility",
}

# selection_score formülünde YER ALMAYAN mevcut özellikler
INDIRECT_FEATURES: List[str] = [
    "waste_score",
    "menu_ranking_score",  # 0.75*preference + 0.25*stock → dolaylı sızıntı
    "protein_ratio",
    "stock_price_ratio",
]

# Ham user/item alanları — etiket formülünde hiç kullanılmaz
RAW_LEAKAGE_FREE_FEATURES: List[str] = [
    "item_calories",
    "item_protein",
    "item_carbs",
    "item_fat",
    "item_price",
    "item_stock_quantity",
    "user_height",
    "user_weight",
    "user_daily_calorie_intake",
    "user_calorie_mode_yes",
    "user_activity_encoded",
    "user_goal_encoded",
    "item_category_encoded",
]


def build_raw_feature_dataset(
    users_path: str = SYNTHETIC_USERS_CSV,
    menu_path: str = SYNTHETIC_MENU_CSV,
    interactions_path: str = DATA_PATH,
) -> pd.DataFrame:
    """Ham user/item alanlarından sızıntısız özellik matrisi oluştur."""
    interactions = pd.read_csv(resolve_path(interactions_path))
    users = pd.read_csv(resolve_path(users_path))
    menu = pd.read_csv(resolve_path(menu_path))

    activity_map = {"low": 0, "medium": 1, "high": 2}
    goal_map = {
        "lose_weight": 0, "maintain_weight": 1,
        "gain_muscle": 2, "healthy_eating": 3, "healthy": 3, "": 1,
    }
    category_codes = {c: i for i, c in enumerate(menu["category"].unique())}

    user_feats = {}
    for _, row in users.iterrows():
        uid = row["user_id"]
        daily = row.get("daily_calorie_intake", 0)
        try:
            daily = float(daily) if pd.notna(daily) and daily != "" else 0.0
        except (ValueError, TypeError):
            daily = 0.0
        user_feats[uid] = {
            "user_height": float(row.get("height", 170)),
            "user_weight": float(row.get("weight", 70)),
            "user_daily_calorie_intake": daily,
            "user_calorie_mode_yes": 1 if str(row.get("calorie_mode", "")).lower() == "yes" else 0,
            "user_activity_encoded": activity_map.get(str(row.get("activity_level", "medium")).lower(), 1),
            "user_goal_encoded": goal_map.get(str(row.get("goal", "")).lower(), 1),
        }

    item_feats = {}
    for _, row in menu.iterrows():
        iid = row["id"]
        item_feats[iid] = {
            "item_calories": float(row.get("calories", 0)),
            "item_protein": float(row.get("protein", 0)),
            "item_carbs": float(row.get("carbs", 0)),
            "item_fat": float(row.get("fat", 0)),
            "item_price": float(row.get("price", 0)),
            "item_stock_quantity": float(row.get("stock_quantity", 0)),
            "item_category_encoded": category_codes.get(row.get("category", ""), 0),
        }

    raw_rows = []
    for _, row in interactions.iterrows():
        uid, iid = row["user_id"], row["item_id"]
        if uid not in user_feats or iid not in item_feats:
            continue
        raw_rows.append({
            "user_id": uid,
            "item_id": iid,
            **user_feats[uid],
            **item_feats[iid],
            "selected": row["selected"],
            "selection_score": row.get("selection_score", np.nan),
        })

    return pd.DataFrame(raw_rows)


def analyze_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """selection_score ve selected ile feature korelasyonları."""
    rows = []
    if "selection_score" not in df.columns:
        df = df.copy()
        df["selection_score"] = df.apply(
            lambda r: compute_selection_score(r.to_dict()), axis=1
        )

    for col in FEATURE_COLUMNS:
        corr_sel = df[col].corr(df["selection_score"])
        corr_label = df[col].corr(df["selected"])
        rows.append({
            "feature": col,
            "corr_with_selection_score": round(corr_sel, 4),
            "corr_with_label": round(corr_label, 4),
            "in_selection_formula": col in SELECTION_SCORE_COMPONENTS
                or col in DUPLICATE_FEATURES
                or col in {"preference_score", "calorie_health_score", "price_score"},
            "is_duplicate_of_label_component": col in DUPLICATE_FEATURES,
        })

    return pd.DataFrame(rows).sort_values("corr_with_selection_score", ascending=False)


def rule_based_f1(df: pd.DataFrame) -> float:
    """Etiket kurallarını doğrudan uygulayarak üst sınır F1 hesapla."""
    from ml.generate_training_data import generate_selected_label, LABEL_THRESHOLD_HIGH, LABEL_THRESHOLD_LOW
    rng = np.random.default_rng(RANDOM_SEED)
    preds = []
    for score in df["selection_score"]:
        preds.append(generate_selected_label(score, rng))
    return f1_score(df["selected"], preds, zero_division=0)


def run_cv_f1(X: pd.DataFrame, y: pd.Series, use_smote: bool = True) -> Dict[str, float]:
    """Aynı pipeline: StandardScaler + SMOTE + LogisticRegression, 5-fold CV."""
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    steps = [("scaler", StandardScaler())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("model", LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED, C=1.0
    )))
    pipe = ImbPipeline(steps)

    scores = cross_validate(
        pipe, X, y, cv=cv,
        scoring=["f1", "precision", "recall", "roc_auc", "accuracy"],
        n_jobs=-1,
    )
    return {
        "f1_mean": round(scores["test_f1"].mean(), 4),
        "f1_std": round(scores["test_f1"].std(), 4),
        "precision_mean": round(scores["test_precision"].mean(), 4),
        "recall_mean": round(scores["test_recall"].mean(), 4),
        "roc_auc_mean": round(scores["test_roc_auc"].mean(), 4),
        "accuracy_mean": round(scores["test_accuracy"].mean(), 4),
    }


def run_holdout_f1(X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
    """Holdout değerlendirme (optimize_pipeline ile aynı split)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_SEED)),
        ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]

    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.25, 0.75, 0.01):
        f1 = f1_score(y_test, (proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t

    y_pred = (proba >= best_t).astype(int)
    train_pred = (pipe.predict_proba(X_train)[:, 1] >= best_t).astype(int)

    return {
        "f1_holdout": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "precision_holdout": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall_holdout": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc_holdout": round(roc_auc_score(y_test, proba), 4),
        "threshold": round(best_t, 2),
        "train_f1": round(f1_score(y_train, train_pred, zero_division=0), 4),
        "overfit_gap": round(
            f1_score(y_train, train_pred, zero_division=0)
            - f1_score(y_test, y_pred, zero_division=0),
            4,
        ),
    }


def ablation_study(df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Her problemli feature grubunu çıkararak F1 düşüşünü ölç."""
    baseline = run_cv_f1(df[FEATURE_COLUMNS], y)
    rows = [{
        "experiment": "all_features (baseline — leaky)",
        "n_features": len(FEATURE_COLUMNS),
        **baseline,
    }]

    # selection_score bileşenlerini çıkar
    leaky = set(SELECTION_SCORE_COMPONENTS) | set(DUPLICATE_FEATURES.keys())
    no_direct = [c for c in FEATURE_COLUMNS if c not in leaky]
    if no_direct:
        rows.append({
            "experiment": "without_label_formula_components",
            "n_features": len(no_direct),
            **run_cv_f1(df[no_direct], y),
        })

    # Yalnızca dolaylı özellikler
    if INDIRECT_FEATURES:
        rows.append({
            "experiment": "indirect_only (waste, menu_ranking, protein_ratio, stock_price_ratio)",
            "n_features": len(INDIRECT_FEATURES),
            **run_cv_f1(df[INDIRECT_FEATURES], y),
        })

    # Tek tek en yüksek korelasyonlu leaky feature çıkarma
    for feat in SELECTION_SCORE_COMPONENTS + list(DUPLICATE_FEATURES.keys()):
        if feat not in df.columns:
            continue
        cols = [c for c in FEATURE_COLUMNS if c != feat]
        # duplicate varsa ikisini birden çıkar
        dup = DUPLICATE_FEATURES.get(feat)
        if dup and dup in cols:
            cols = [c for c in cols if c != dup]
        rows.append({
            "experiment": f"drop_{feat}",
            "n_features": len(cols),
            **run_cv_f1(df[cols], y),
        })

    return pd.DataFrame(rows)


def main() -> None:
    ensure_project_root()
    os.makedirs(resolve_path(RESULTS_DIR), exist_ok=True)
    df = pd.read_csv(resolve_path(DATA_PATH))
    y = df["selected"]

    print("=" * 70)
    print("VERİ SIZINTISI DENETİMİ")
    print("=" * 70)

    # 1. Korelasyon analizi
    print("\n[1] selection_score ↔ feature korelasyonları:")
    corr_df = analyze_correlations(df)
    print(corr_df.to_string(index=False))
    corr_df.to_csv(f"{RESULTS_DIR}/correlation_analysis.csv", index=False)

    # 2. Birebir ilişki — selection_score ile etiket
    print("\n[2] Etiket kuralları vs selection_score:")
    clear_high = (df["selection_score"] >= 0.73) & (df["selected"] == 1)
    clear_low = (df["selection_score"] <= 0.63) & (df["selected"] == 0)
    border = (df["selection_score"] > 0.63) & (df["selection_score"] < 0.73)
    print(f"  Net pozitif bölge doğruluğu: {clear_high.sum() / max(((df['selection_score'] >= 0.73).sum()), 1):.2%}")
    print(f"  Net negatif bölge doğruluğu: {clear_low.sum() / max(((df['selection_score'] <= 0.63).sum()), 1):.2%}")
    print(f"  Sınır bölgesi oranı: {border.mean():.2%}")
    rb_f1 = rule_based_f1(df)
    print(f"  Kural tabanlı F1 (selection_score → label): {rb_f1:.4f}")

    # 3. Ablation
    print("\n[3] Feature ablation (5-fold CV F1):")
    ablation_df = ablation_study(df, y)
    print(ablation_df.to_string(index=False))
    ablation_df.to_csv(f"{RESULTS_DIR}/ablation_results.csv", index=False)

    # 4. Leakage-free deney — ham özellikler
    print("\n[4] Leakage-free deney (ham user/item özellikleri):")
    raw_df = build_raw_feature_dataset()
    X_raw = raw_df[RAW_LEAKAGE_FREE_FEATURES]
    y_raw = raw_df["selected"]

    leaky_cv = run_cv_f1(df[FEATURE_COLUMNS], y)
    leaky_holdout = run_holdout_f1(df[FEATURE_COLUMNS], y)
    clean_cv = run_cv_f1(X_raw, y_raw)
    clean_holdout = run_holdout_f1(X_raw, y_raw)

    comparison = pd.DataFrame([
        {"setup": "leaky (13 derived features)", "stage": "cv", **leaky_cv},
        {"setup": "leaky (13 derived features)", "stage": "holdout", **{
            k.replace("_holdout", "_mean"): v for k, v in leaky_holdout.items()
            if k.endswith("_holdout") or k in ("threshold", "train_f1", "overfit_gap")
        }},
        {"setup": "leakage-free (13 raw features)", "stage": "cv", **clean_cv},
        {"setup": "leakage-free (13 raw features)", "stage": "holdout", **{
            "f1_mean": clean_holdout["f1_holdout"],
            "precision_mean": clean_holdout["precision_holdout"],
            "recall_mean": clean_holdout["recall_holdout"],
            "roc_auc_mean": clean_holdout["roc_auc_holdout"],
            "train_f1": clean_holdout["train_f1"],
            "overfit_gap": clean_holdout["overfit_gap"],
            "threshold": clean_holdout["threshold"],
        }},
    ])
    print(comparison.to_string(index=False))
    comparison.to_csv(f"{RESULTS_DIR}/leakage_comparison.csv", index=False)

    report = {
        "leakage_detected": True,
        "leakage_type": "target_leakage — label is deterministic function of features in X",
        "selection_score_in_features": False,
        "label_components_in_features": SELECTION_SCORE_COMPONENTS,
        "duplicate_features": DUPLICATE_FEATURES,
        "rule_based_f1": rb_f1,
        "leaky_cv_f1": leaky_cv["f1_mean"],
        "leaky_holdout_f1": leaky_holdout["f1_holdout"],
        "leakage_free_cv_f1": clean_cv["f1_mean"],
        "leakage_free_holdout_f1": clean_holdout["f1_holdout"],
        "f1_drop_cv": round(leaky_cv["f1_mean"] - clean_cv["f1_mean"], 4),
        "conclusion": (
            "F1=0.92 largely reflects target leakage, not generalization. "
            f"Leakage-free holdout F1={clean_holdout['f1_holdout']:.4f}."
        ),
    }
    with open(f"{RESULTS_DIR}/leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print("ÖZET")
    print("=" * 70)
    print(f"  Sızıntılı CV F1:      {leaky_cv['f1_mean']:.4f}")
    print(f"  Sızıntılı Holdout F1: {leaky_holdout['f1_holdout']:.4f}")
    print(f"  Leakage-free CV F1:   {clean_cv['f1_mean']:.4f}")
    print(f"  Leakage-free Holdout: {clean_holdout['f1_holdout']:.4f}")
    print(f"  Kural tabanlı F1:     {rb_f1:.4f}")
    print(f"\nRapor: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
