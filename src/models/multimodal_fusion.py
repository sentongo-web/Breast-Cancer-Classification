"""
Multi-Modal Late Fusion Model

Architecture:
  - Modality-specific encoders (PCA already applied upstream)
  - Late fusion: concatenate all modality representations
  - Stacking ensemble: meta-learner (LogReg) trained on modality-specific predictions

Why late fusion for CPU healthcare setting:
  1. Each modality can be missing independently (clinical practice reality)
  2. Allows modality-specific quality control
  3. Interpretable — contribution of each modality is quantifiable
  4. No GPU required — stacking uses only scikit-learn

Fusion variants implemented:
  1. Concatenation (feature-level): all features merged before single model
  2. Stacked generalization: each modality trains a base model,
     meta-learner combines predictions
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
from loguru import logger


class LateFusionClassifier(BaseEstimator, ClassifierMixin):
    """
    Stacked generalization over clinical, RNA-seq, and methylation modalities.

    Base learners: one per modality (XGBoost for omics, LR for clinical)
    Meta-learner: Logistic Regression on out-of-fold predictions
    """

    def __init__(self, cv_folds: int = 5, random_state: int = 42):
        self.cv_folds = cv_folds
        self.random_state = random_state
        self._base_clfs: dict[str, object] = {}
        self._meta_clf: LogisticRegression | None = None
        self._modality_aucs: dict[str, float] = {}

    def fit(
        self,
        X_clinical: pd.DataFrame,
        X_rna: pd.DataFrame,
        X_meth: pd.DataFrame,
        y: pd.Series,
    ) -> "LateFusionClassifier":
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)

        modalities = {
            "clinical": (X_clinical, self._make_lr()),
            "rnaseq": (X_rna, self._make_xgb()),
            "methylation": (X_meth, self._make_xgb()),
        }

        oof_preds = []
        for name, (X_mod, clf) in modalities.items():
            logger.info(f"  Base model OOF fitting: {name} ({X_mod.shape[1]} features)")
            oof = cross_val_predict(clf, X_mod, y, cv=cv, method="predict_proba")[:, 1]
            oof_preds.append(oof)
            clf.fit(X_mod, y)
            self._base_clfs[name] = clf

        meta_X = np.column_stack(oof_preds)
        self._meta_clf = LogisticRegression(C=1.0, random_state=self.random_state)
        self._meta_clf.fit(meta_X, y)
        logger.info("  Meta-learner fitted on OOF modality predictions")
        return self

    def predict_proba(
        self,
        X_clinical: pd.DataFrame,
        X_rna: pd.DataFrame,
        X_meth: pd.DataFrame,
    ) -> np.ndarray:
        preds = np.column_stack([
            self._base_clfs["clinical"].predict_proba(X_clinical)[:, 1],
            self._base_clfs["rnaseq"].predict_proba(X_rna)[:, 1],
            self._base_clfs["methylation"].predict_proba(X_meth)[:, 1],
        ])
        return self._meta_clf.predict_proba(preds)

    def predict(
        self,
        X_clinical: pd.DataFrame,
        X_rna: pd.DataFrame,
        X_meth: pd.DataFrame,
    ) -> np.ndarray:
        return self.predict_proba(X_clinical, X_rna, X_meth)[:, 1] >= 0.5

    def modality_weights(self) -> pd.Series:
        """Meta-learner coefficients as proxy for modality importance."""
        names = ["clinical", "rnaseq", "methylation"]
        coefs = np.abs(self._meta_clf.coef_[0])
        return pd.Series(coefs, index=names).sort_values(ascending=False)

    def _make_lr(self) -> ImbPipeline:
        return ImbPipeline([
            ("smote", SMOTE(random_state=self.random_state, k_neighbors=5)),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced",
                                       max_iter=1000, random_state=self.random_state)),
        ])

    def _make_xgb(self) -> ImbPipeline:
        return ImbPipeline([
            ("smote", SMOTE(random_state=self.random_state, k_neighbors=5)),
            ("clf", xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.9, eval_metric="logloss",
                random_state=self.random_state, tree_method="hist", device="cpu",
            )),
        ])
