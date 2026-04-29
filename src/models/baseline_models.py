"""
Baseline and Advanced Classifiers

Model hierarchy (complexity ladder):
  1. Logistic Regression  — linear baseline, interpretable coefficients
  2. Random Forest        — non-linear, feature importance
  3. XGBoost              — gradient boosting, typically best single-modal performance
  4. Voting Ensemble      — combines above for robustness

Imbalance handling:
  - SMOTE on training folds only (never on validation/test)
  - class_weight='balanced' for tree-based models as complementary guard

Hyperparameter tuning:
  - Optuna with stratified 5-fold CV, maximizing ROC-AUC
  - Early stopping on XGBoost to prevent overfitting
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import optuna
import joblib
from pathlib import Path
from loguru import logger

from src.utils.config import CONFIG

optuna.logging.set_verbosity(optuna.logging.WARNING)


class ModelRegistry:
    """Stores trained models and their cross-validation metrics."""

    def __init__(self):
        self.models: dict[str, object] = {}
        self.cv_results: dict[str, dict] = {}

    def register(self, name: str, model, metrics: dict):
        self.models[name] = model
        self.cv_results[name] = metrics
        logger.info(
            f"  [{name}] AUC={metrics.get('roc_auc', 0):.4f} | "
            f"F1={metrics.get('f1', 0):.4f} | "
            f"Recall={metrics.get('recall', 0):.4f}"
        )

    def best_model(self, metric: str = "roc_auc") -> tuple[str, object]:
        best = max(self.cv_results, key=lambda k: self.cv_results[k].get(metric, 0))
        return best, self.models[best]

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.cv_results).T.sort_values("roc_auc", ascending=False)


def build_lr_pipeline(config: dict | None = None) -> ImbPipeline:
    cfg = (config or CONFIG)["models"]["logistic_regression"]
    return ImbPipeline([
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=cfg["max_iter"],
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )),
    ])


def build_rf_pipeline(config: dict | None = None) -> ImbPipeline:
    return ImbPipeline([
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def build_xgb_pipeline(config: dict | None = None) -> ImbPipeline:
    return ImbPipeline([
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf", xgb.XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            tree_method="hist",
            device="cpu",
        )),
    ])


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    results = cross_validate(
        model,
        X, y,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
            "average_precision": "average_precision",
        },
        return_train_score=False,
        n_jobs=1,
    )
    return {
        k.replace("test_", ""): float(np.mean(v))
        for k, v in results.items()
        if k.startswith("test_")
    }


class OptunaXGBTuner:
    """Bayesian hyperparameter search for XGBoost using Optuna."""

    def __init__(self, n_trials: int = 50, config: dict | None = None):
        self.n_trials = n_trials
        self.best_params: dict = {}

    def tune(self, X: pd.DataFrame, y: pd.Series) -> dict:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0, 0.5),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
            }
            clf = xgb.XGBClassifier(
                **params,
                eval_metric="logloss",
                random_state=42,
                tree_method="hist",
                device="cpu",
            )
            pipe = ImbPipeline([
                ("smote", SMOTE(random_state=42, k_neighbors=5)),
                ("clf", clf),
            ])
            aucs = []
            for train_idx, val_idx in cv.split(X, y):
                X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                pipe.fit(X_tr, y_tr)
                aucs.append(roc_auc_score(y_val, pipe.predict_proba(X_val)[:, 1]))
            return float(np.mean(aucs))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        self.best_params = study.best_params
        logger.info(f"Optuna best AUC: {study.best_value:.4f} | params: {self.best_params}")
        return self.best_params

    def build_tuned_pipeline(self) -> ImbPipeline:
        clf = xgb.XGBClassifier(
            **self.best_params,
            eval_metric="logloss",
            random_state=42,
            tree_method="hist",
            device="cpu",
        )
        return ImbPipeline([
            ("smote", SMOTE(random_state=42, k_neighbors=5)),
            ("clf", clf),
        ])
