"""
AURORA Dataset Loader

Handles loading from either:
  1. Real AURORA data files (when available under DUA)
  2. Synthetic generated data (for development/reproducibility)

All downstream code is agnostic to the source.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

from src.utils.config import CONFIG


class AURORALoader:
    def __init__(self, config: dict | None = None):
        self.cfg = config or CONFIG
        self.data_cfg = self.cfg["data"]

    def load_all(self, use_synthetic: bool = True) -> dict[str, pd.DataFrame]:
        if use_synthetic or not self._real_data_available():
            logger.warning("Using synthetic data — replace with real AURORA files under DUA")
            return self._load_synthetic()
        return self._load_real()

    def _real_data_available(self) -> bool:
        return (
            Path(self.data_cfg["clinical_file"]).exists()
            and Path(self.data_cfg["rnaseq_file"]).exists()
        )

    def _load_synthetic(self) -> dict[str, pd.DataFrame]:
        from src.data.synthetic_generator import AUROASyntheticGenerator
        syn_cfg = self.data_cfg.get("synthetic", {})
        gen = AUROASyntheticGenerator(seed=self.cfg["project"]["seed"])
        return gen.generate(
            n_patients=syn_cfg.get("n_patients", 400),
            n_rna_genes=syn_cfg.get("n_rna_genes", 500),
            n_cpg_sites=syn_cfg.get("n_cpg_sites", 1000),
            switching_rate=syn_cfg.get("switching_rate", 0.30),
            missingness_rate=syn_cfg.get("missingness_rate", 0.08),
            output_dir=self.data_cfg["raw_dir"],
        )

    def _load_real(self) -> dict[str, pd.DataFrame]:
        logger.info("Loading real AURORA data files")
        pid = self.data_cfg["patient_id_col"]
        clinical = pd.read_csv(self.data_cfg["clinical_file"])
        rnaseq = pd.read_csv(self.data_cfg["rnaseq_file"], index_col=0)
        methylation = pd.read_csv(self.data_cfg["methylation_file"], index_col=0)
        logger.info(f"Clinical: {clinical.shape}, RNA-seq: {rnaseq.shape}, Methylation: {methylation.shape}")
        return {"clinical": clinical, "rnaseq": rnaseq, "methylation": methylation}

    @staticmethod
    def validate_schema(data: dict[str, pd.DataFrame]) -> bool:
        required_clinical = {"patient_id", "subtype_switch", "age_at_diagnosis", "primary_subtype"}
        missing = required_clinical - set(data["clinical"].columns)
        if missing:
            logger.error(f"Missing clinical columns: {missing}")
            return False
        return True
