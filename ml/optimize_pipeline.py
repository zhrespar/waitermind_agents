"""
Kapsamlı ML optimizasyon pipeline'ı.

Veri analizi → feature engineering → model karşılaştırması →
hiperparametre optimizasyonu → class imbalance → stratified CV →
final model seçimi ve görselleştirme.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.feature_engineering import FEATURE_COLUMNS

warnings.filterwarnings("ignore")

RANDOM_SEED = 42
RESULTS_DIR = "results/ml_optimization"
MODELS_DIR = "ml/saved_models"
DATA_PATH = "data/synthetic/interactions.csv"
TARGET_F1 = 0.87
N_CV_FOLDS = 5


def ensure_data() -> pd.DataFrame:
    """Veri yoksa veya eski formatta ise yeniden üret."""
    if not os.path.exists(DATA_PATH):
        from ml.generate_training_data import main as gen_main
        gen_main()
    df = pd.read_csv(DATA_PATH)
    if "selection_score" not in df.columns:
        from ml.generate_training_data import main as gen_main
        gen_main()
        df = pd.read_csv(DATA_PATH)
    return df


def analyze_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Veri kalitesi ve sınıf dağılımı analizi."""
    report = {
        "n_samples": len(df),
        "n_features": len(FEATURE_COLUMNS),
        "class_counts": df["selected"].value_counts().to_dict(),
        "class_ratio_positive": float(df["selected"].mean()),
        "missing_values": int(df[FEATURE_COLUMNS + ["selected"]].isnull().sum().sum()),
        "duplicate_user_item": int(df.duplicated(["user_id", "item_id"]).sum()),
    }

    train_idx, test_idx = train_test_split(
        df.index, test_size=0.2, random_state=RANDOM_SEED, stratify=df["selected"]
    )
    train_dist = df.loc[train_idx, "selected"].mean()
    test_dist = df.loc[test_idx, "selected"].mean()
    report["train_positive_rate"] = float(train_dist)
    report["test_positive_rate"] = float(test_dist)
    report["train_test_drift"] = abs(train_dist - test_dist)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/data_analysis.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    df["selected"].value_counts().plot(kind="bar", ax=axes[0], color=["#e74c3c", "#2ecc71"])
    axes[0].set_title("Class Distribution")
    axes[0].set_xticklabels(["Not Selected (0)", "Selected (1)"], rotation=0)

    if "selection_score" in df.columns:
        for label, group in df.groupby("selected"):
            axes[1].hist(group["selection_score"], bins=30, alpha=0.6, label=f"class={label}")
        axes[1].set_title("Selection Score by Class")
        axes[1].legend()

    df.boxplot(column="fitness_score", by="selected", ax=axes[2])
    axes[2].set_title("Fitness Score by Class")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/data_analysis.png", dpi=150)
    plt.close()

    return report


def get_models(scale_pos_weight: float) -> Dict[str, Any]:
    """Karşılaştırılacak modeller."""
    models: Dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            max_iter=500,
            random_state=RANDOM_SEED,
            early_stopping=True,
        ),
    }

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
            n_jobs=-1,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(
            iterations=300,
            auto_class_weights="Balanced",
            random_state=RANDOM_SEED,
            verbose=0,
        )
    except ImportError:
        pass

    return models


def build_pipeline(model: Any, use_smote: bool = False) -> Any:
    """StandardScaler + opsiyonel SMOTE + model."""
    steps: List[Tuple[str, Any]] = [("scaler", StandardScaler())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("model", model))
    return ImbPipeline(steps)


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    scale_pos_weight: float,
) -> pd.DataFrame:
    """5-fold stratified CV ile model karşılaştırması."""
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    rows = []

    for model_name, model in get_models(scale_pos_weight).items():
        for balance_name, use_smote in [("class_weight", False), ("smote", True)]:
            pipe = build_pipeline(model, use_smote=use_smote)
            try:
                scores = cross_validate(
                    pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise"
                )
            except Exception as exc:
                print(f"  SKIP {model_name}/{balance_name}: {exc}")
                continue

            rows.append({
                "model": model_name,
                "balancing": balance_name,
                "accuracy_mean": round(scores["test_accuracy"].mean(), 4),
                "precision_mean": round(scores["test_precision"].mean(), 4),
                "recall_mean": round(scores["test_recall"].mean(), 4),
                "f1_mean": round(scores["test_f1"].mean(), 4),
                "roc_auc_mean": round(scores["test_roc_auc"].mean(), 4),
                "f1_std": round(scores["test_f1"].std(), 4),
            })
            print(
                f"  {model_name:22s} [{balance_name:12s}] "
                f"F1={scores['test_f1'].mean():.4f}±{scores['test_f1'].std():.4f}"
            )

    results_df = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    results_df.to_csv(f"{RESULTS_DIR}/model_comparison_cv.csv", index=False)
    return results_df


def hyperparameter_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: str,
    use_smote: bool,
    scale_pos_weight: float,
) -> Tuple[Any, Dict[str, Any]]:
    """RandomizedSearchCV ile F1 maksimizasyonu."""
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    if model_name == "XGBoost":
        base = XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
        )
        param_dist = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [3, 5, 7, 9],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__subsample": [0.7, 0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "model__min_child_weight": [1, 3, 5],
        }
    elif model_name == "Random Forest":
        base = RandomForestClassifier(class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1)
        param_dist = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [5, 10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    elif model_name == "Logistic Regression":
        base = LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED, max_iter=3000)
        param_dist = {
            "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs", "liblinear"],
        }
    elif model_name == "LightGBM":
        from lightgbm import LGBMClassifier
        base = LGBMClassifier(class_weight="balanced", random_state=RANDOM_SEED, verbose=-1, n_jobs=-1)
        param_dist = {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [3, 5, 7, -1],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__num_leaves": [15, 31, 63],
        }
    else:
        base = XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_SEED, n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
        )
        param_dist = {
            "model__n_estimators": [200, 300],
            "model__max_depth": [5, 7],
            "model__learning_rate": [0.05, 0.1],
        }

    pipe = build_pipeline(base, use_smote=use_smote)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=30,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def optimize_threshold(model: Any, X_val: pd.DataFrame, y_val: pd.Series) -> float:
    """F1 maksimize eden sınıflandırma eşiği."""
    proba = model.predict_proba(X_val)[:, 1]
    best_thresh = 0.5
    best_f1 = 0.0
    for thresh in np.arange(0.25, 0.75, 0.01):
        preds = (proba >= thresh).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh)


def plot_confusion_matrix(y_true, y_pred, model_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Selected", "Selected"],
                yticklabels=["Not Selected", "Selected"])
    plt.title(f"{model_name} — Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_proba, model_name: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} — ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/roc_curve.png", dpi=150)
    plt.close()


def plot_pr_curve(y_true, y_proba, model_name: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name} — Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/precision_recall_curve.png", dpi=150)
    plt.close()


def plot_feature_importance(model: Any, feature_names: List[str], model_name: str) -> None:
    """Feature importance grafiği."""
    importances = None
    fitted_model = model.named_steps["model"] if hasattr(model, "named_steps") else model

    if hasattr(fitted_model, "feature_importances_"):
        importances = fitted_model.feature_importances_
    elif hasattr(fitted_model, "coef_"):
        importances = np.abs(fitted_model.coef_[0])

    if importances is None:
        return

    idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(
        [feature_names[i] for i in idx[:15]][::-1],
        importances[idx[:15]][::-1],
        color="#3498db",
    )
    plt.title(f"{model_name} — Feature Importance (Top 15)")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/feature_importance.png", dpi=150)
    plt.close()

    pd.DataFrame({
        "feature": [feature_names[i] for i in idx],
        "importance": importances[idx],
    }).to_csv(f"{RESULTS_DIR}/feature_importance.csv", index=False)


def main() -> None:
    print("=" * 70)
    print("WAITERMIND — ML Pipeline Optimizasyonu")
    print("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Veri
    print("\n[1/6] Veri analizi...")
    df = ensure_data()
    data_report = analyze_data(df)
    print(f"  Örnek: {data_report['n_samples']}, pozitif oran: {data_report['class_ratio_positive']:.2%}")

    X = df[FEATURE_COLUMNS]
    y = df["selected"]
    scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)

    # 2. Model karşılaştırması (CV)
    print("\n[2/6] Model karşılaştırması (5-fold Stratified CV)...")
    cv_results = evaluate_models_cv(X, y, scale_pos_weight)
    print("\nEn iyi 5 kombinasyon:")
    print(cv_results.head(5).to_string(index=False))

    best_row = cv_results.iloc[0]
    best_model_name = best_row["model"]
    best_balancing = best_row["balancing"]
    use_smote = best_balancing == "smote"

    # 3. Train/val/test split
    print("\n[3/6] Hiperparametre optimizasyonu...")
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train
    )

    best_pipeline, best_params = hyperparameter_search(
        X_train, y_train, best_model_name, use_smote, scale_pos_weight
    )

    # Threshold optimization on validation set
    threshold = optimize_threshold(best_pipeline, X_val, y_val)
    print(f"  Optimal threshold: {threshold:.2f}")

    # 4. Final evaluation on holdout
    print("\n[4/6] Final değerlendirme (holdout)...")
    proba = best_pipeline.predict_proba(X_holdout)[:, 1]
    y_pred = (proba >= threshold).astype(int)

    metrics = {
        "model": best_model_name,
        "balancing": best_balancing,
        "threshold": threshold,
        "best_params": best_params,
        "accuracy": round(accuracy_score(y_holdout, y_pred), 4),
        "precision": round(precision_score(y_holdout, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_holdout, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_holdout, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_holdout, proba), 4),
    }

    # Overfitting check
    train_proba = best_pipeline.predict_proba(X_train)[:, 1]
    train_pred = (train_proba >= threshold).astype(int)
    metrics["train_f1"] = round(f1_score(y_train, train_pred, zero_division=0), 4)
    metrics["overfit_gap"] = round(metrics["train_f1"] - metrics["f1_score"], 4)

    print(f"\n  Holdout F1: {metrics['f1_score']:.4f} (hedef: {TARGET_F1})")
    print(f"  Train F1:   {metrics['train_f1']:.4f}")
    print(f"  Overfit gap: {metrics['overfit_gap']:.4f}")

    # 5. Retrain on full train+val for production model
    print("\n[5/6] Final model eğitimi ve kayıt...")
    X_full_train = pd.concat([X_train, X_val])
    y_full_train = pd.concat([y_train, y_val])
    best_pipeline.fit(X_full_train, y_full_train)

    # Save
    model_bundle = {
        "pipeline": best_pipeline,
        "threshold": threshold,
        "features": FEATURE_COLUMNS,
        "metrics": metrics,
        "model_name": best_model_name,
    }
    joblib.dump(model_bundle, f"{MODELS_DIR}/best_model.pkl")
    joblib.dump(best_pipeline, f"{MODELS_DIR}/gradient_boosting.pkl")  # geriye dönük uyum

    # 6. Plots and reports
    print("\n[6/6] Grafikler ve raporlar...")
    plot_confusion_matrix(y_holdout, y_pred, best_model_name)
    plot_roc_curve(y_holdout, proba, best_model_name)
    plot_pr_curve(y_holdout, proba, best_model_name)
    plot_feature_importance(best_pipeline, FEATURE_COLUMNS, best_model_name)

    # Combine all experiment results
    final_report = pd.concat([
        cv_results.assign(stage="cv"),
        pd.DataFrame([{
            "model": best_model_name,
            "balancing": best_balancing,
            "accuracy_mean": metrics["accuracy"],
            "precision_mean": metrics["precision"],
            "recall_mean": metrics["recall"],
            "f1_mean": metrics["f1_score"],
            "roc_auc_mean": metrics["roc_auc"],
            "f1_std": 0.0,
            "stage": "holdout_final",
        }]),
    ])
    final_report.to_csv(f"{RESULTS_DIR}/all_experiments.csv", index=False)

    with open(f"{RESULTS_DIR}/final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("SONUÇ")
    print("=" * 70)
    print(f"Final model : {best_model_name} ({best_balancing})")
    print(f"F1 Score    : {metrics['f1_score']:.4f}")
    print(f"Precision   : {metrics['precision']:.4f}")
    print(f"Recall      : {metrics['recall']:.4f}")
    print(f"ROC-AUC     : {metrics['roc_auc']:.4f}")
    print(f"Overfit gap : {metrics['overfit_gap']:.4f}")
    print(f"\nKayıtlar: {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
