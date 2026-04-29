from pydantic import BaseModel, Field
from typing import Optional


class PatientClinicalInput(BaseModel):
    age_at_diagnosis: float = Field(..., ge=18, le=90, description="Age at primary diagnosis (years)")
    primary_er_status: int = Field(..., ge=0, le=1, description="Primary ER status (0=negative, 1=positive)")
    primary_pr_status: int = Field(..., ge=0, le=1, description="Primary PR status")
    primary_her2_status: int = Field(..., ge=0, le=1, description="Primary HER2 status")
    ki67_primary: Optional[float] = Field(None, ge=0, le=100, description="Ki67 proliferation index (%)")
    tumor_grade: int = Field(..., ge=1, le=3, description="Histological grade (1-3)")
    tumor_size_cm: Optional[float] = Field(None, ge=0.1, le=20, description="Primary tumor size (cm)")
    time_to_metastasis_months: Optional[float] = Field(None, ge=1, le=300, description="Months from primary to metastasis")
    metastatic_site: str = Field(..., description="Metastatic site (liver/lung/bone/brain/lymph_node/other)")
    number_of_metastatic_sites: int = Field(1, ge=1, le=10)
    chemotherapy: int = Field(..., ge=0, le=1, description="Received chemotherapy (0/1)")
    hormone_therapy: int = Field(..., ge=0, le=1, description="Received hormone therapy (0/1)")
    targeted_therapy: int = Field(..., ge=0, le=1, description="Received targeted therapy (0/1)")
    line_of_therapy: int = Field(1, ge=1, le=5)
    ecog_ps: int = Field(0, ge=0, le=4, description="ECOG performance status")


class PredictionResponse(BaseModel):
    patient_id: Optional[str] = None
    switch_probability: float = Field(..., description="Probability of molecular subtype switching [0-1]")
    prediction: str = Field(..., description="'SWITCH PREDICTED' or 'NO SWITCH PREDICTED'")
    risk_category: str = Field(..., description="LOW / INTERMEDIATE / HIGH")
    clinical_recommendation: str
    confidence: str
    model_version: str = "1.0.0"

    class Config:
        json_schema_extra = {
            "example": {
                "switch_probability": 0.73,
                "prediction": "SWITCH PREDICTED",
                "risk_category": "HIGH",
                "clinical_recommendation": "Repeat biopsy of metastatic site strongly recommended before initiating systemic therapy.",
                "confidence": "HIGH",
            }
        }
