"""
Synthetic AURORA-like Multi-Omics Dataset Generator

Generates realistic paired primary-metastatic breast cancer data that mirrors
the AURORA study's structure (Piccart et al., 2021, Nature Medicine).

Biological design principles:
  - Four molecular subtypes: LumA, LumB, HER2E, TNBC
  - Subtype switching rate ~30% (observed in real AURORA cohort)
  - PAM50 gene expression signatures embedded in synthetic RNA-seq
  - Realistic CpG methylation patterns correlated with ER/HER2 status
  - Clinical metadata matching AURORA eligibility criteria
"""
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger


SUBTYPES = ["LumA", "LumB", "HER2E", "TNBC"]
SUBTYPE_PRIOR = [0.38, 0.24, 0.17, 0.21]   # AURORA-reported proportions

PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDCA1", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR",
    "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7",
    "KIF2C", "KNTC2", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80",
    "NUF2", "ORC6L", "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6",
    "TMEM45B", "TYMS",
]

SWITCHING_PROB = {
    "LumA":  {"LumA": 0.72, "LumB": 0.16, "HER2E": 0.04, "TNBC": 0.08},
    "LumB":  {"LumA": 0.12, "LumB": 0.68, "HER2E": 0.10, "TNBC": 0.10},
    "HER2E": {"LumA": 0.04, "LumB": 0.08, "HER2E": 0.72, "TNBC": 0.16},
    "TNBC":  {"LumA": 0.05, "LumB": 0.05, "HER2E": 0.08, "TNBC": 0.82},
}

SUBTYPE_RECEPTOR = {
    "LumA":  {"er": 1, "pr": 1, "her2": 0, "ki67_mean": 12},
    "LumB":  {"er": 1, "pr": 0.7, "her2": 0.3, "ki67_mean": 28},
    "HER2E": {"er": 0, "pr": 0, "her2": 1, "ki67_mean": 35},
    "TNBC":  {"er": 0, "pr": 0, "her2": 0, "ki67_mean": 42},
}

GENE_CENTROIDS = {
    "LumA":  np.array([2.5, -1.5, 1.8, -2.0, -1.8]),
    "LumB":  np.array([1.5, -0.5, 2.5, -1.0, -0.8]),
    "HER2E": np.array([-1.5, 2.5, 1.5, 1.5, 0.5]),
    "TNBC":  np.array([-2.5, -2.5, -1.5, 2.5, 2.5]),
}


class AUROASyntheticGenerator:
    """Generates AURORA-mirroring multi-omics data for reproducible development."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.seed = seed

    def generate(
        self,
        n_patients: int = 400,
        n_rna_genes: int = 500,
        n_cpg_sites: int = 1000,
        switching_rate: float = 0.30,
        missingness_rate: float = 0.08,
        output_dir: str = "data/raw",
    ) -> dict[str, pd.DataFrame]:
        logger.info(f"Generating synthetic AURORA dataset: {n_patients} patients")
        output_path = Path(output_dir)
        (output_path / "clinical").mkdir(parents=True, exist_ok=True)
        (output_path / "omics").mkdir(parents=True, exist_ok=True)

        primary_subtypes = self.rng.choice(
            SUBTYPES, size=n_patients, p=SUBTYPE_PRIOR
        )
        metastatic_subtypes = self._assign_metastatic_subtypes(primary_subtypes)

        # Scale switching probability to match requested rate
        naive_rate = np.mean(primary_subtypes != metastatic_subtypes)
        if naive_rate > 0:
            switch_mask = primary_subtypes != metastatic_subtypes
            excess = naive_rate - switching_rate
            if excess > 0:
                switch_indices = np.where(switch_mask)[0]
                n_flip = int(abs(excess) * n_patients)
                flip_idx = self.rng.choice(switch_indices, size=min(n_flip, len(switch_indices)), replace=False)
                metastatic_subtypes[flip_idx] = primary_subtypes[flip_idx]

        patient_ids = [f"AURORA_{i:04d}" for i in range(1, n_patients + 1)]
        clinical_df = self._generate_clinical(patient_ids, primary_subtypes, metastatic_subtypes)
        rnaseq_df = self._generate_rnaseq(patient_ids, primary_subtypes, n_rna_genes)
        methylation_df = self._generate_methylation(patient_ids, primary_subtypes, n_cpg_sites)

        self._inject_missingness(clinical_df, missingness_rate)

        clinical_df.to_csv(output_path / "clinical" / "aurora_clinical.csv", index=False)
        rnaseq_df.to_csv(output_path / "omics" / "aurora_rnaseq.csv")
        methylation_df.to_csv(output_path / "omics" / "aurora_methylation.csv")

        actual_switch = (clinical_df["subtype_switch"] == 1).mean()
        logger.info(f"  Switching rate: {actual_switch:.2%}")
        logger.info(f"  Clinical shape: {clinical_df.shape}")
        logger.info(f"  RNA-seq shape:  {rnaseq_df.shape}")
        logger.info(f"  Methylation shape: {methylation_df.shape}")

        return {"clinical": clinical_df, "rnaseq": rnaseq_df, "methylation": methylation_df}

    def _assign_metastatic_subtypes(self, primary_subtypes: np.ndarray) -> np.ndarray:
        meta = np.empty_like(primary_subtypes)
        for i, ps in enumerate(primary_subtypes):
            probs_dict = SWITCHING_PROB[ps]
            meta[i] = self.rng.choice(list(probs_dict.keys()), p=list(probs_dict.values()))
        return meta

    def _generate_clinical(
        self,
        patient_ids: list,
        primary_subtypes: np.ndarray,
        metastatic_subtypes: np.ndarray,
    ) -> pd.DataFrame:
        n = len(patient_ids)
        records = []
        for i, pid in enumerate(patient_ids):
            ps, ms = primary_subtypes[i], metastatic_subtypes[i]
            pr = SUBTYPE_RECEPTOR[ps]
            mr = SUBTYPE_RECEPTOR[ms]
            age = int(np.clip(self.rng.normal(52, 10), 28, 80))
            ki67_primary = int(np.clip(self.rng.normal(pr["ki67_mean"], 8), 1, 95))
            ki67_meta = int(np.clip(self.rng.normal(mr["ki67_mean"], 8), 1, 95))
            records.append({
                "patient_id": pid,
                "age_at_diagnosis": age,
                "primary_subtype": ps,
                "metastatic_subtype": ms,
                "subtype_switch": int(ps != ms),
                "primary_er_status": self._noisy_binary(pr["er"], noise=0.05),
                "primary_pr_status": self._noisy_binary(pr["pr"] if isinstance(pr["pr"], (int, float)) else 0.5, noise=0.10),
                "primary_her2_status": self._noisy_binary(pr["her2"] if isinstance(pr["her2"], (int, float)) else 0.0, noise=0.08),
                "metastatic_er_status": self._noisy_binary(mr["er"], noise=0.05),
                "metastatic_pr_status": self._noisy_binary(mr["pr"] if isinstance(mr["pr"], (int, float)) else 0.5, noise=0.10),
                "metastatic_her2_status": self._noisy_binary(mr["her2"] if isinstance(mr["her2"], (int, float)) else 0.0, noise=0.08),
                "ki67_primary": ki67_primary,
                "ki67_metastatic": ki67_meta,
                "tumor_grade": self.rng.choice([1, 2, 3], p=[0.15, 0.40, 0.45]),
                "tumor_size_cm": round(float(np.clip(self.rng.lognormal(0.8, 0.5), 0.5, 8.0)), 1),
                "metastatic_site": self.rng.choice(
                    ["liver", "lung", "bone", "brain", "lymph_node", "other"],
                    p=[0.28, 0.22, 0.30, 0.08, 0.08, 0.04],
                ),
                "number_of_metastatic_sites": int(self.rng.choice([1, 2, 3, 4], p=[0.45, 0.30, 0.18, 0.07])),
                "time_to_metastasis_months": int(np.clip(self.rng.gamma(shape=3, scale=18), 3, 240)),
                "chemotherapy": self.rng.choice([0, 1], p=[0.25, 0.75]),
                "hormone_therapy": int(pr["er"] > 0),
                "targeted_therapy": int(pr["her2"] > 0),
                "line_of_therapy": self.rng.choice([1, 2, 3], p=[0.50, 0.35, 0.15]),
                "ecog_ps": self.rng.choice([0, 1, 2], p=[0.40, 0.45, 0.15]),
            })
        return pd.DataFrame(records)

    def _generate_rnaseq(
        self,
        patient_ids: list,
        primary_subtypes: np.ndarray,
        n_genes: int,
    ) -> pd.DataFrame:
        n = len(patient_ids)
        gene_names = PAM50_GENES + [f"GENE_{j:04d}" for j in range(n_genes - len(PAM50_GENES))]
        X = self.rng.standard_normal((n, n_genes))

        # Embed subtype-specific signal in first 5 PCs via PAM50 genes
        for i, st in enumerate(primary_subtypes):
            centroid = GENE_CENTROIDS[st]
            X[i, :len(PAM50_GENES)] += np.dot(
                centroid,
                self.rng.standard_normal((5, len(PAM50_GENES))) * 0.8,
            )

        # Simulate log2(CPM+1) range
        X = X * 2.5 + 8.0
        X = np.clip(X, 0, 20)
        return pd.DataFrame(X, index=patient_ids, columns=gene_names)

    def _generate_methylation(
        self,
        patient_ids: list,
        primary_subtypes: np.ndarray,
        n_cpg: int,
    ) -> pd.DataFrame:
        n = len(patient_ids)
        # Beta values in [0,1] — bimodal distribution (hypo/hypermethylated)
        beta = self.rng.beta(0.5, 0.5, size=(n, n_cpg))

        # ER-correlated CpGs: first half of sites
        n_er_sites = min(n_cpg // 2, 200)
        er_status = np.array([SUBTYPE_RECEPTOR[s]["er"] for s in primary_subtypes])
        er_signal = (er_status[:, None] * self.rng.uniform(0.15, 0.35, size=(1, n_er_sites)))
        beta[:, :n_er_sites] = np.clip(beta[:, :n_er_sites] + er_signal, 0, 1)

        # HER2-correlated CpGs: second half of sites (if enough CpGs)
        if n_cpg > n_er_sites:
            n_her2_sites = min(n_cpg - n_er_sites, 200)
            her2_status = np.array([SUBTYPE_RECEPTOR[s]["her2"] for s in primary_subtypes])
            her2_signal = (her2_status[:, None] * self.rng.uniform(0.10, 0.25, size=(1, n_her2_sites)))
            beta[:, n_er_sites:n_er_sites+n_her2_sites] = np.clip(beta[:, n_er_sites:n_er_sites+n_her2_sites] + her2_signal, 0, 1)

        cpg_names = [f"cg{j:08d}" for j in range(n_cpg)]
        return pd.DataFrame(beta, index=patient_ids, columns=cpg_names)

    def _noisy_binary(self, prob: float, noise: float = 0.05) -> int:
        p = float(np.clip(prob + self.rng.uniform(-noise, noise), 0, 1))
        return int(self.rng.random() < p)

    def _inject_missingness(self, df: pd.DataFrame, rate: float) -> None:
        miss_cols = ["ki67_primary", "tumor_size_cm", "ecog_ps", "ki67_metastatic"]
        for col in miss_cols:
            if col in df.columns:
                mask = self.rng.random(len(df)) < rate
                df.loc[mask, col] = np.nan


if __name__ == "__main__":
    gen = AUROASyntheticGenerator(seed=42)
    datasets = gen.generate(n_patients=400, output_dir="data/raw")
    print(datasets["clinical"].head())
    print(f"Switch rate: {datasets['clinical']['subtype_switch'].mean():.2%}")
