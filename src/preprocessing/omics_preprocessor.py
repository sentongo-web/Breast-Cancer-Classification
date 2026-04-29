"""
Multi-Omics Preprocessor (RNA-seq + DNA Methylation)

RNA-seq normalization pipeline:
  1. Log2(CPM+1) normalization — stabilizes variance across expression range
  2. Variance-based filtering — removes non-informative genes
  3. PCA — reduces to biologically meaningful principal components

Methylation pipeline:
  1. Beta-value clipping — removes extreme values (probe noise)
  2. Variance filtering — focuses on differentially methylated CpGs
  3. PCA — captures methylation program axes

Justification for PCA (vs raw features):
  - n_genes >> n_patients → PCA prevents overfitting
  - PCs capture correlated expression programs (e.g., ESR1 regulon, proliferation)
  - CPU-tractable for downstream models
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from loguru import logger

from src.utils.config import CONFIG
from src.data.synthetic_generator import PAM50_GENES


class RNAseqPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, config: dict | None = None):
        rna_cfg = (config or CONFIG)["preprocessing"]["omics"]["rnaseq"]
        self.variance_threshold = rna_cfg["variance_threshold"]
        self.n_pca_components = rna_cfg["n_pca_components"]
        self._var_filter: VarianceThreshold | None = None
        self._scaler: StandardScaler | None = None
        self._pca: PCA | None = None
        self._selected_genes: list[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        logger.info(f"RNA-seq fit: {X.shape[0]} samples × {X.shape[1]} genes")
        # Step 1: log2(x+1) — data should already be in this space from generator
        X_log = np.log2(X.values + 1)

        # Step 2: variance filter
        self._var_filter = VarianceThreshold(threshold=self.variance_threshold)
        self._var_filter.fit(X_log)
        self._selected_genes = list(np.array(X.columns)[self._var_filter.get_support()])
        logger.info(f"  After variance filter: {len(self._selected_genes)} genes retained")

        X_filtered = self._var_filter.transform(X_log)

        # Step 3: standardize → PCA
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_filtered)

        n_components = min(self.n_pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1])
        self._pca = PCA(n_components=n_components, random_state=42)
        self._pca.fit(X_scaled)
        evr = self._pca.explained_variance_ratio_.sum()
        logger.info(f"  PCA: {n_components} components → {evr:.2%} variance explained")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_log = np.log2(X.values + 1)
        X_filtered = self._var_filter.transform(X_log)
        X_scaled = self._scaler.transform(X_filtered)
        pcs = self._pca.transform(X_scaled)
        cols = [f"rna_pc{i+1}" for i in range(pcs.shape[1])]
        return pd.DataFrame(pcs, index=X.index, columns=cols)

    def get_pam50_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        """Extract PAM50 gene expression values as interpretable features."""
        pam50_present = [g for g in PAM50_GENES if g in X.columns]
        if not pam50_present:
            return pd.DataFrame(index=X.index)
        X_log = np.log2(X[pam50_present].values + 1)
        return pd.DataFrame(X_log, index=X.index, columns=[f"pam50_{g}" for g in pam50_present])

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self._pca.explained_variance_ratio_ if self._pca else np.array([])


class MethylationPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, config: dict | None = None):
        meth_cfg = (config or CONFIG)["preprocessing"]["omics"]["methylation"]
        self.beta_clip = meth_cfg["beta_clip"]
        self.variance_threshold = meth_cfg["variance_threshold"]
        self.n_pca_components = meth_cfg["n_pca_components"]
        self._var_filter: VarianceThreshold | None = None
        self._scaler: StandardScaler | None = None
        self._pca: PCA | None = None

    def fit(self, X: pd.DataFrame, y=None):
        logger.info(f"Methylation fit: {X.shape[0]} samples × {X.shape[1]} CpGs")
        X_clip = np.clip(X.values, *self.beta_clip)

        self._var_filter = VarianceThreshold(threshold=self.variance_threshold)
        self._var_filter.fit(X_clip)
        n_retained = self._var_filter.get_support().sum()
        logger.info(f"  After variance filter: {n_retained} CpGs retained")

        X_filtered = self._var_filter.transform(X_clip)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_filtered)

        n_components = min(self.n_pca_components, X_scaled.shape[0] - 1, X_scaled.shape[1])
        self._pca = PCA(n_components=n_components, random_state=42)
        self._pca.fit(X_scaled)
        evr = self._pca.explained_variance_ratio_.sum()
        logger.info(f"  PCA: {n_components} components → {evr:.2%} variance explained")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_clip = np.clip(X.values, *self.beta_clip)
        X_filtered = self._var_filter.transform(X_clip)
        X_scaled = self._scaler.transform(X_filtered)
        pcs = self._pca.transform(X_scaled)
        cols = [f"meth_pc{i+1}" for i in range(pcs.shape[1])]
        return pd.DataFrame(pcs, index=X.index, columns=cols)
