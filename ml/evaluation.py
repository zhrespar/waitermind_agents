"""
ML değerlendirme yardımcıları — overfitting kontrolü ve dürüst CV.

Birincil değerlendirme:
  - Ham (leakage-free) özellikler
  - GroupKFold (kullanıcı bazlı — aynı kullanıcı train/test'te karışmaz)
  - Regularize modeller, SMOTE yok

Referans değerlendirme (sadece karşılaştırma):
  - Engineered özellikler (target leakage riski yüksek)
  - StratifiedKFold
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.feature_engineering import FEATURE_COLUMNS
from ml.leakage_audit import RAW_LEAKAGE_FREE_FEATURES, build_raw_feature_dataset

RANDOM_SEED = 42
N_FOLDS = 5
METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]


def get_regularized_models(scale_pos_weight: float) -> Dict[str, Any]:
    """Overfitting'i azaltmak için regularize edilmiş modeller."""
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            C=0.25, max_iter=3000, class_weight="balanced", random_state=RANDOM_SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=25,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=RANDOM_SEED,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=40,
            class_weight="balanced",
            random_state=RANDOM_SEED,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=0.05,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_SEED,
        ),
    }
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.05,
            num_leaves=24,
            reg_alpha=0.5,
            reg_lambda=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            verbose=-1,
        )
    except ImportError:
        pass
    return models


def _make_pipeline(model: Any, use_smote: bool = False) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if use_smote:
        from imblearn.over_sampling import SMOTE
        steps.append(("smote", SMOTE(random_state=RANDOM_SEED)))
    steps.append(("model", model))
    if use_smote:
        return ImbPipeline(steps)
    return Pipeline(steps)


def evaluate_models(
    X: pd.DataFrame,
    y: pd.Series,
    groups: Optional[pd.Series] = None,
    evaluation_type: str = "primary",
    use_smote: bool = False,
) -> pd.DataFrame:
    """CV ile tüm modelleri değerlendir; train/test F1 ve overfit gap raporla."""
    scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)

    if groups is not None:
        cv = GroupKFold(n_splits=N_FOLDS)
        cv_strategy = "group_kfold_by_user"
    else:
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        cv_strategy = "stratified_kfold"

    rows: List[Dict[str, Any]] = []

    for name, model in get_regularized_models(scale_pos_weight).items():
        pipe = _make_pipeline(model, use_smote=use_smote)
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            groups=groups,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        train_f1 = float(scores["train_f1"].mean())
        test_f1 = float(scores["test_f1"].mean())
        gap = round(train_f1 - test_f1, 4)
        rows.append({
            "model": name,
            "evaluation_type": evaluation_type,
            "cv_strategy": cv_strategy,
            "n_features": X.shape[1],
            "accuracy": round(scores["test_accuracy"].mean(), 4),
            "precision": round(scores["test_precision"].mean(), 4),
            "recall": round(scores["test_recall"].mean(), 4),
            "f1_score": round(test_f1, 4),
            "roc_auc": round(scores["test_roc_auc"].mean(), 4),
            "train_f1": round(train_f1, 4),
            "overfit_gap": gap,
            "overfit_warning": int(gap > 0.05),
            "accuracy_std": round(scores["test_accuracy"].std(), 4),
            "f1_std": round(scores["test_f1"].std(), 4),
        })

    return pd.DataFrame(rows).sort_values("f1_score", ascending=False)


def select_best_model(df: pd.DataFrame, max_overfit_gap: float = 0.05) -> pd.Series:
    """Overfit gap eşiğini aşmayan en yüksek F1'li modeli seç."""
    eligible = df[df["overfit_gap"] <= max_overfit_gap]
    if eligible.empty:
        return df.iloc[0]
    return eligible.iloc[0]


def load_primary_dataset(interactions_path: str) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Ham özellikler + kullanıcı grupları (dürüst değerlendirme)."""
    raw_df = build_raw_feature_dataset(interactions_path=interactions_path)
    X = raw_df[RAW_LEAKAGE_FREE_FEATURES]
    y = raw_df["selected"]
    groups = raw_df["user_id"]
    return X, y, groups


def load_reference_dataset(interactions_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Engineered özellikler (referans — leakage riski)."""
    df = pd.read_csv(interactions_path)
    return df[FEATURE_COLUMNS], df["selected"]
