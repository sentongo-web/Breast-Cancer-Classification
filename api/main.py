"""
AURORA Subtype Switching Prediction API

FastAPI backend exposing two endpoints:
  POST /predict — single patient prediction
  GET  /health  — service health check

Architecture decision: the API loads pre-trained artifacts from disk.
In production this would be replaced by MLflow model serving,
but for the Render/Docker deployment this approach is self-contained.
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api.schemas import PatientClinicalInput, PredictionResponse

MODELS_DIR = Path("models")

app = FastAPI(
    title="AURORA Breast Cancer Subtype Switching API",
    description=(
        "Predicts whether a breast cancer patient's metastatic tumor will have "
        "a different molecular subtype than the primary tumor. "
        "This informs treatment strategy at metastatic presentation."
    ),
    version="1.0.0",
    docs_url="/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ARTIFACTS: dict = {}


@app.on_event("startup")
async def load_models():
    global _ARTIFACTS
    required = ["best_model", "clinical_preprocessor", "rnaseq_preprocessor",
                "methylation_preprocessor", "feature_engineer"]
    for name in required:
        path = MODELS_DIR / f"{name}.pkl"
        if path.exists():
            _ARTIFACTS[name] = joblib.load(path)
            logger.info(f"Loaded artifact: {name}")
        else:
            logger.warning(f"Artifact not found: {path} — run `make train` first")


@app.get("/health")
async def health():
    trained = all(k in _ARTIFACTS for k in ["best_model", "clinical_preprocessor"])
    return {
        "status": "healthy" if trained else "degraded",
        "model_loaded": trained,
        "artifacts": list(_ARTIFACTS.keys()),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientClinicalInput):
    if "best_model" not in _ARTIFACTS:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run `make train` to train the model first.",
        )
    try:
        clin_df = _build_clinical_df(patient)
        clin_prep = _ARTIFACTS["clinical_preprocessor"]
        rna_prep = _ARTIFACTS["rnaseq_preprocessor"]
        meth_prep = _ARTIFACTS["methylation_preprocessor"]
        feat_eng = _ARTIFACTS["feature_engineer"]

        X_clin = clin_prep.transform(clin_df)

        # For inference without omics data: use zero-filled PCA representations
        # In clinical deployment this would accept actual omics CSV uploads
        n_rna_pcs = rna_prep._pca.n_components_
        n_meth_pcs = meth_prep._pca.n_components_
        X_rna = pd.DataFrame(
            np.zeros((1, n_rna_pcs)),
            columns=[f"rna_pc{i+1}" for i in range(n_rna_pcs)],
            index=clin_df.index,
        )
        X_meth = pd.DataFrame(
            np.zeros((1, n_meth_pcs)),
            columns=[f"meth_pc{i+1}" for i in range(n_meth_pcs)],
            index=clin_df.index,
        )

        X_fused = feat_eng.transform(X_clin, X_rna, X_meth, None)
        prob = float(_ARTIFACTS["best_model"].predict_proba(X_fused)[0, 1])
        return _build_response(prob, patient_id=None)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _build_clinical_df(patient: PatientClinicalInput) -> pd.DataFrame:
    data = patient.model_dump()
    return pd.DataFrame([data])


def _build_response(prob: float, patient_id: str | None) -> PredictionResponse:
    if prob >= 0.65:
        risk = "HIGH"
        rec = (
            "SWITCH PREDICTED with high confidence. Repeat biopsy of the metastatic site "
            "is strongly recommended before initiating systemic therapy. "
            "Re-assess ER, PR, HER2, and Ki67 on the new biopsy specimen."
        )
        confidence = "HIGH"
    elif prob >= 0.40:
        risk = "INTERMEDIATE"
        rec = (
            "Subtype switching is possible. Clinical judgment and available biopsy "
            "material should guide treatment decisions. Consider metastatic biopsy if feasible."
        )
        confidence = "INTERMEDIATE"
    else:
        risk = "LOW"
        rec = (
            "Low probability of subtype switching. Treatment may be guided by primary "
            "tumor biomarkers if metastatic biopsy is not feasible."
        )
        confidence = "HIGH"

    return PredictionResponse(
        patient_id=patient_id,
        switch_probability=round(prob, 4),
        prediction="SWITCH PREDICTED" if prob >= 0.5 else "NO SWITCH PREDICTED",
        risk_category=risk,
        clinical_recommendation=rec,
        confidence=confidence,
    )
