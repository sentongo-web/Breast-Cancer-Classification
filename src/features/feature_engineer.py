"""
Multi-Modal Feature Engineering

Combines clinical, RNA-seq PCA, and methylation PCA representations
into a unified patient-level feature matrix.

Optionally includes:
  - PAM50 gene expression scores (clinically interpretable)
  - Derived risk scores from clinical variables
  - Mutual information-based feature selection
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from loguru import logger

from src.utils.config import CONFIG


class MultiModalFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Orchestrates feature fusion from all three modalities.

    Feature engineering decisions:
    1. Derived clinical risk score: combines age, Ki67, grade, time-to-met
       → surrogate for biological aggressiveness independent of subtype
    2. PAM50 scores: direct biological interpretability for SHAP analysis
    3. Mutual information selection: non-parametric, handles discrete+continuous
    4. Final dimensionality: ~80-120 features (tractable for XGBoost + SHAP)
    """

    def __init__(
        self,
        k_best: int | None = None,
        use_pam50: bool = True,
        config: dict | None = None,
    ):
        self.cfg = (config or CONFIG)["preprocessing"]["feature_selection"]
        self.k_best = k_best or self.cfg["k_best"]
        self.use_pam50 = use_pam50
        self._selector: SelectKBest | None = None
        self._selected_cols: list[str] = []

    def fit(
        self,
        clinical_features: pd.DataFrame,
        rna_features: pd.DataFrame,
        meth_features: pd.DataFrame,
        pam50_features: pd.DataFrame | None,
        y: pd.Series,
    ) -> "MultiModalFeatureEngineer":
        merged = self._merge(clinical_features, rna_features, meth_features, pam50_features)
        merged = self._add_derived_features(merged, clinical_features)
        logger.info(f"Merged feature matrix: {merged.shape}")

        k = min(self.k_best, merged.shape[1])
        self._selector = SelectKBest(mutual_info_classif, k=k)
        self._selector.fit(merged.fillna(0), y)
        self._selected_cols = list(merged.columns[self._selector.get_support()])
        logger.info(f"Feature selection: {len(self._selected_cols)} features retained (k={k})")
        return self

    def transform(
        self,
        clinical_features: pd.DataFrame,
        rna_features: pd.DataFrame,
        meth_features: pd.DataFrame,
        pam50_features: pd.DataFrame | None,
    ) -> pd.DataFrame:
        merged = self._merge(clinical_features, rna_features, meth_features, pam50_features)
        merged = self._add_derived_features(merged, clinical_features)
        selected = merged[self._selected_cols].fillna(0)
        return selected

    def _merge(
        self,
        clinical: pd.DataFrame,
        rna: pd.DataFrame,
        meth: pd.DataFrame,
        pam50: pd.DataFrame | None,
    ) -> pd.DataFrame:
        frames = [clinical, rna, meth]
        if pam50 is not None and self.use_pam50:
            frames.append(pam50)
        return pd.concat(frames, axis=1)

    def _add_derived_features(
        self, df: pd.DataFrame, clinical: pd.DataFrame
    ) -> pd.DataFrame:
        df = df.copy()
        # Composite aggressiveness score (higher → more aggressive primary tumor)
        if "ki67_primary" in clinical.columns and "tumor_grade" in clinical.columns:
            ki67 = clinical["ki67_primary"].fillna(clinical["ki67_primary"].median())
            grade = clinical["tumor_grade"].fillna(2)
            df["aggressiveness_score"] = (ki67 / 100) * 0.6 + ((grade - 1) / 2) * 0.4

        # Treatment pressure index: how many systemic therapies received
        therapy_cols = ["chemotherapy", "hormone_therapy", "targeted_therapy"]
        present = [c for c in therapy_cols if c in clinical.columns]
        if present:
            df["treatment_pressure"] = clinical[present].sum(axis=1)

        # Age-standardized risk (age > 50 changes hormonal milieu significantly)
        if "age_at_diagnosis" in clinical.columns:
            df["post_menopausal_proxy"] = (clinical["age_at_diagnosis"] > 50).astype(float)

        return df

    def get_selected_features(self) -> list[str]:
        return list(self._selected_cols)

    def get_feature_importances_mi(self) -> pd.Series:
        scores = self._selector.scores_[self._selector.get_support()]
        return pd.Series(scores, index=self._selected_cols).sort_values(ascending=False)
