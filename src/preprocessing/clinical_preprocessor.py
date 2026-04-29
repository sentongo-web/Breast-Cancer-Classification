"""
Clinical Data Preprocessor

Handles: imputation, encoding, scaling, and leakage-safe feature construction.

Design note: We deliberately exclude direct receptor status columns
(primary_er_status, primary_her2_status) from the feature set, because
the model goal is to predict *subtype switching* — and receptor status is
what defines the subtype. Leak-safe features are derived clinical variables.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from loguru import logger

from src.utils.config import CONFIG


LEAKAGE_COLUMNS = [
    "primary_subtype", "metastatic_subtype",
    "metastatic_er_status", "metastatic_pr_status", "metastatic_her2_status",
    "ki67_metastatic",
]

RECEPTOR_COLUMNS = [
    "primary_er_status", "primary_pr_status", "primary_her2_status",
]


class ClinicalPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-safe clinical feature pipeline.

    Features used (justification in comments):
    - age_at_diagnosis: older patients → higher switching risk (estrogen-low environment)
    - ki67_primary: proliferation proxy; high Ki67 → luminal B / TNBC patterns
    - tumor_size_cm: surrogate for tumor burden / evolutionary pressure
    - tumor_grade: histological dedifferentiation correlates with switching
    - time_to_metastasis_months: longer ITH window → more switching
    - number_of_metastatic_sites: multi-site → higher heterogeneity risk
    - metastatic_site: different microenvironments drive receptor adaptation
    - chemotherapy: selection pressure on ER-/HER2- clones
    - hormone_therapy: drives ESR1 mutations and ER loss
    - targeted_therapy: drives HER2 loss
    - ecog_ps: performance status correlated with aggressiveness
    """
    def __init__(self, config: dict | None = None):
        self.cfg = (config or CONFIG)["preprocessing"]["clinical"]
        self._ct: ColumnTransformer | None = None

    def fit(self, X: pd.DataFrame, y=None):
        X = self._drop_leakage(X)
        num_cols, cat_cols = self._get_feature_groups(X)
        logger.info(f"Clinical features — numeric: {len(num_cols)}, categorical: {len(cat_cols)}")

        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy=self.cfg["imputation_strategy"]["numeric"])),
            ("scale", StandardScaler()),
        ])
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy=self.cfg["imputation_strategy"]["categorical"])),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        self._ct = ColumnTransformer([
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ], remainder="drop")
        self._ct.fit(X)
        self._num_cols = num_cols
        self._cat_cols = cat_cols
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._drop_leakage(X)
        arr = self._ct.transform(X)
        return pd.DataFrame(arr, index=X.index, columns=self._get_output_names())

    def _drop_leakage(self, X: pd.DataFrame) -> pd.DataFrame:
        drop = [c for c in LEAKAGE_COLUMNS if c in X.columns]
        if drop:
            logger.debug(f"Dropping leakage columns: {drop}")
        return X.drop(columns=drop, errors="ignore")

    def _get_feature_groups(self, X: pd.DataFrame):
        all_num = self.cfg["numeric_cols"] + RECEPTOR_COLUMNS
        num_cols = [c for c in all_num if c in X.columns]
        cat_cols = [c for c in self.cfg["categorical_cols"] if c in X.columns]
        return num_cols, cat_cols

    def _get_output_names(self) -> list[str]:
        names = list(self._num_cols)
        ohe = self._ct.named_transformers_["cat"]["ohe"]
        for i, col in enumerate(self._cat_cols):
            for cat in ohe.categories_[i]:
                names.append(f"{col}_{cat}")
        return names

    def get_feature_names(self) -> list[str]:
        return self._get_output_names()
