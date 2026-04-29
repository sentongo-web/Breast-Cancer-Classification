import pytest
import pandas as pd
import numpy as np
from src.data.synthetic_generator import AUROASyntheticGenerator
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor
from src.preprocessing.omics_preprocessor import RNAseqPreprocessor, MethylationPreprocessor


@pytest.fixture(scope="module")
def synthetic_data():
    gen = AUROASyntheticGenerator(seed=42)
    return gen.generate(n_patients=80, n_rna_genes=100, n_cpg_sites=200, output_dir="data/raw")


def test_synthetic_switching_rate(synthetic_data):
    rate = synthetic_data["clinical"]["subtype_switch"].mean()
    assert 0.15 < rate < 0.50, f"Unexpected switching rate: {rate:.2%}"


def test_clinical_preprocessor_no_leakage(synthetic_data):
    clin = synthetic_data["clinical"].set_index("patient_id")
    prep = ClinicalPreprocessor()
    X = prep.fit_transform(clin)
    forbidden = {"primary_subtype", "metastatic_subtype", "metastatic_er_status"}
    assert not forbidden.intersection(set(X.columns)), "Leakage columns found in output"


def test_clinical_preprocessor_shape(synthetic_data):
    clin = synthetic_data["clinical"].set_index("patient_id")
    prep = ClinicalPreprocessor()
    X = prep.fit_transform(clin)
    assert X.shape[0] == 80
    assert X.shape[1] > 10


def test_rnaseq_preprocessor(synthetic_data):
    rna = synthetic_data["rnaseq"]
    prep = RNAseqPreprocessor()
    X_out = prep.fit_transform(rna)
    assert X_out.shape[0] == 80
    assert X_out.shape[1] <= 50


def test_methylation_preprocessor(synthetic_data):
    meth = synthetic_data["methylation"]
    prep = MethylationPreprocessor()
    X_out = prep.fit_transform(meth)
    assert X_out.shape[0] == 80
    assert X_out.shape[1] <= 30


def test_no_nan_after_preprocessing(synthetic_data):
    clin = synthetic_data["clinical"].set_index("patient_id")
    prep = ClinicalPreprocessor()
    X = prep.fit_transform(clin)
    assert not X.isnull().any().any(), "NaN values found after preprocessing"
