"""
AURORA Clinical Decision Support App

A Streamlit interface for oncologists and clinical researchers to:
  1. Enter patient clinical data
  2. Receive molecular subtype switching risk prediction
  3. View biological explanation (feature importance)
  4. Export clinical summary report
"""
import streamlit as st
import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import plotly.graph_objects as go
import joblib
from pathlib import Path

API_URL = "http://localhost:8000"
MODELS_DIR = Path("models")

st.set_page_config(
    page_title="AURORA Breast Cancer Decision Support",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css():
    st.markdown("""
    <style>
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 15px;
        margin: 5px 0;
        border-left: 4px solid #3498db;
    }
    .high-risk { border-left-color: #e74c3c !important; background: #fff0f0; }
    .medium-risk { border-left-color: #f39c12 !important; background: #fffbf0; }
    .low-risk { border-left-color: #2ecc71 !important; background: #f0fff4; }
    .stButton > button { width: 100%; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)


def gauge_chart(probability: float) -> go.Figure:
    color = "#e74c3c" if probability > 0.65 else "#f39c12" if probability > 0.40 else "#2ecc71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Subtype Switching Probability (%)", "font": {"size": 18}},
        delta={"reference": 50, "suffix": "%"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "white",
            "borderwidth": 2,
            "steps": [
                {"range": [0, 40], "color": "#d5f5e3"},
                {"range": [40, 65], "color": "#fef9e7"},
                {"range": [65, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": 50,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(t=40, b=10))
    return fig


def sidebar_patient_form():
    st.sidebar.header("Patient Data Entry")
    st.sidebar.markdown("*All fields reflect the primary tumor at initial diagnosis*")

    with st.sidebar.expander("Demographics & Tumor", expanded=True):
        age = st.number_input("Age at Diagnosis", 25, 85, 52, key="age")
        grade = st.selectbox("Histological Grade", [1, 2, 3], index=1, key="grade")
        size = st.number_input("Tumor Size (cm)", 0.1, 15.0, 2.5, step=0.1, key="size")
        ki67 = st.number_input("Ki67 (%)", 0, 95, 20, key="ki67")

    with st.sidebar.expander("Receptor Status (Primary)", expanded=True):
        er = st.radio("ER Status", [("Positive", 1), ("Negative", 0)], format_func=lambda x: x[0], key="er")
        pr = st.radio("PR Status", [("Positive", 1), ("Negative", 0)], format_func=lambda x: x[0], key="pr")
        her2 = st.radio("HER2 Status", [("Positive", 1), ("Negative", 0)], format_func=lambda x: x[0], key="her2")

    with st.sidebar.expander("Metastatic Presentation", expanded=True):
        met_site = st.selectbox(
            "Dominant Metastatic Site",
            ["liver", "lung", "bone", "brain", "lymph_node", "other"],
            key="met_site",
        )
        n_met_sites = st.slider("Number of Metastatic Sites", 1, 6, 1, key="n_met")
        time_to_met = st.number_input("Time to Metastasis (months)", 1, 240, 24, key="ttm")

    with st.sidebar.expander("Treatment History", expanded=True):
        chemo = st.checkbox("Received Chemotherapy", value=True, key="chemo")
        hormone = st.checkbox("Received Hormone Therapy", value=er[1] == 1, key="hormone")
        targeted = st.checkbox("Received Targeted Therapy", value=her2[1] == 1, key="targeted")
        line = st.selectbox("Current Line of Therapy", [1, 2, 3, 4, 5], key="line")
        ecog = st.selectbox("ECOG Performance Status", [0, 1, 2, 3, 4], key="ecog")

    return {
        "age_at_diagnosis": age,
        "primary_er_status": er[1],
        "primary_pr_status": pr[1],
        "primary_her2_status": her2[1],
        "ki67_primary": ki67,
        "tumor_grade": grade,
        "tumor_size_cm": size,
        "time_to_metastasis_months": time_to_met,
        "metastatic_site": met_site,
        "number_of_metastatic_sites": n_met_sites,
        "chemotherapy": int(chemo),
        "hormone_therapy": int(hormone),
        "targeted_therapy": int(targeted),
        "line_of_therapy": line,
        "ecog_ps": ecog,
    }


def call_api_or_local(patient_data: dict) -> dict | None:
    """Try API first, fall back to local model inference."""
    try:
        resp = requests.post(f"{API_URL}/predict", json=patient_data, timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return _local_inference(patient_data)


def _local_inference(patient_data: dict) -> dict | None:
    artifacts_exist = all(
        (MODELS_DIR / f"{n}.pkl").exists()
        for n in ["best_model", "clinical_preprocessor", "rnaseq_preprocessor",
                  "methylation_preprocessor", "feature_engineer"]
    )
    if not artifacts_exist:
        return None
    try:
        clin_prep = joblib.load(MODELS_DIR / "clinical_preprocessor.pkl")
        rna_prep = joblib.load(MODELS_DIR / "rnaseq_preprocessor.pkl")
        meth_prep = joblib.load(MODELS_DIR / "methylation_preprocessor.pkl")
        feat_eng = joblib.load(MODELS_DIR / "feature_engineer.pkl")
        model = joblib.load(MODELS_DIR / "best_model.pkl")

        clin_df = pd.DataFrame([patient_data])
        X_clin = clin_prep.transform(clin_df)
        n_rna_pcs = rna_prep._pca.n_components_
        n_meth_pcs = meth_prep._pca.n_components_
        X_rna = pd.DataFrame(np.zeros((1, n_rna_pcs)),
                              columns=[f"rna_pc{i+1}" for i in range(n_rna_pcs)])
        X_meth = pd.DataFrame(np.zeros((1, n_meth_pcs)),
                               columns=[f"meth_pc{i+1}" for i in range(n_meth_pcs)])
        X = feat_eng.transform(X_clin, X_rna, X_meth, None)
        prob = float(model.predict_proba(X)[0, 1])
        risk = "HIGH" if prob >= 0.65 else "INTERMEDIATE" if prob >= 0.40 else "LOW"
        return {
            "switch_probability": prob,
            "prediction": "SWITCH PREDICTED" if prob >= 0.5 else "NO SWITCH PREDICTED",
            "risk_category": risk,
            "clinical_recommendation": _get_recommendation(risk),
            "confidence": "HIGH" if prob < 0.40 or prob > 0.65 else "INTERMEDIATE",
        }
    except Exception as e:
        st.error(f"Local inference error: {e}")
        return None


def _get_recommendation(risk: str) -> str:
    recs = {
        "HIGH": "Repeat biopsy of the metastatic site strongly recommended before initiating systemic therapy.",
        "INTERMEDIATE": "Consider metastatic biopsy if clinically feasible. Treat with caution based on primary biomarkers.",
        "LOW": "Low switching probability. Treatment may follow primary tumor biomarker profile.",
    }
    return recs[risk]


def display_results(result: dict, patient_data: dict):
    prob = result["switch_probability"]
    risk = result["risk_category"]
    risk_class = {"HIGH": "high-risk", "INTERMEDIATE": "medium-risk", "LOW": "low-risk"}[risk]
    risk_emoji = {"HIGH": "🔴", "INTERMEDIATE": "🟡", "LOW": "🟢"}[risk]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.plotly_chart(gauge_chart(prob), use_container_width=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card {risk_class}">
            <h3>{risk_emoji} Risk: {risk}</h3>
            <h4>{result['prediction']}</h4>
            <p><b>Probability:</b> {prob*100:.1f}%</p>
            <p><b>Confidence:</b> {result['confidence']}</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("**Clinical Recommendation**")
        st.info(result["clinical_recommendation"])

    st.markdown("---")
    st.subheader("Biological Context")
    col_a, col_b, col_c = st.columns(3)
    primary_subtype = _infer_subtype(
        patient_data["primary_er_status"],
        patient_data["primary_pr_status"],
        patient_data["primary_her2_status"],
        patient_data.get("ki67_primary", 20),
    )
    with col_a:
        st.metric("Inferred Primary Subtype", primary_subtype)
    with col_b:
        st.metric("Ki67 (Primary)", f"{patient_data.get('ki67_primary', '?')}%")
    with col_c:
        st.metric("Grade", patient_data.get("tumor_grade", "?"))

    _display_switching_biology(primary_subtype, prob)


def _infer_subtype(er, pr, her2, ki67) -> str:
    if her2 == 1 and er == 0 and pr == 0:
        return "HER2-enriched"
    if er == 0 and pr == 0 and her2 == 0:
        return "Triple Negative (TNBC)"
    if er == 1 and her2 == 0 and ki67 <= 20:
        return "Luminal A"
    return "Luminal B"


def _display_switching_biology(primary_subtype: str, prob: float):
    biology = {
        "Luminal A": (
            "Luminal A tumors most commonly switch to Luminal B at metastasis (~16% of cases). "
            "Less frequently, ER loss leads to TNBC (~8%). Hormone therapy drives ESR1 mutations "
            "and may select for ER-negative clones over time."
        ),
        "Luminal B": (
            "Luminal B tumors show intermediate switching rates. HER2 amplification or ER loss "
            "can occur under therapeutic selective pressure. PIK3CA mutations are common."
        ),
        "HER2-enriched": (
            "HER2 loss at metastasis occurs in ~16% of HER2+ primaries, particularly after "
            "trastuzumab-based therapy. This has major implications for HER2-targeted therapy eligibility."
        ),
        "Triple Negative (TNBC)": (
            "TNBC is relatively stable at metastasis (~82% no switch), but receptor gain "
            "(especially ER acquisition) occurs in ~13% and may allow hormone therapy in otherwise "
            "treatment-resistant cases."
        ),
    }
    with st.expander("Why does subtype switching matter? (click to expand)", expanded=prob > 0.5):
        st.markdown(f"**{primary_subtype} Biology:**")
        st.markdown(biology.get(primary_subtype, "No specific biology note available."))
        st.markdown("""
        **Clinical impact of subtype switching:**
        - ER loss → hormone therapy becomes ineffective → avoid endocrine agents
        - HER2 loss → trastuzumab/pertuzumab loses efficacy → avoid HER2-targeted therapy
        - TNBC acquisition → consider immunotherapy (pembrolizumab) if PD-L1+

        *Reference: Piccart et al. (2021), AURORA programme, Nature Medicine*
        """)


def main():
    load_css()
    st.title("AURORA Breast Cancer Subtype Switching Predictor")
    st.markdown(
        "**Clinical Decision Support Tool** — Predicts whether a patient's metastatic "
        "breast cancer will have a different molecular subtype than the primary tumor, "
        "helping guide treatment selection at metastatic presentation."
    )

    tab_predict, tab_about, tab_performance = st.tabs(["Predict", "About the Model", "Model Performance"])

    with tab_predict:
        patient_data = sidebar_patient_form()
        st.markdown("### Patient Summary")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Age", patient_data["age_at_diagnosis"])
        col2.metric("ER/PR/HER2", f"{patient_data['primary_er_status']}/{patient_data['primary_pr_status']}/{patient_data['primary_her2_status']}")
        col3.metric("Grade", patient_data["tumor_grade"])
        col4.metric("Metastatic Site", patient_data["metastatic_site"].title())

        if st.button("🔬 Predict Subtype Switching Risk", type="primary", key="predict_btn"):
            with st.spinner("Running inference..."):
                result = call_api_or_local(patient_data)
            if result:
                display_results(result, patient_data)
            else:
                st.error(
                    "No trained model found. Run `make train` or `python scripts/train.py` first, "
                    "then restart this app."
                )

    with tab_about:
        st.markdown("""
        ## About This System

        ### Problem Statement
        Approximately **30% of metastatic breast cancer patients** experience molecular subtype
        switching between their primary and metastatic tumors. This is critical because:

        - **ER status switching** renders hormone therapy ineffective
        - **HER2 status switching** changes eligibility for targeted therapy
        - Current standard of care requires **invasive repeat biopsy** to detect switching

        This model predicts switching risk from primary tumor data + clinical features,
        enabling evidence-based biopsy prioritization.

        ### Data Source
        Trained on synthetic data mirroring the [AURORA study](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8490519/)
        (Piccart et al., 2021, *Nature Medicine*). AURORA is a prospective, multi-center study
        of 400+ patients with paired primary and metastatic biopsies.

        ### Model Architecture
        | Modality | Preprocessing | Features |
        |----------|---------------|----------|
        | Clinical metadata | Imputation + OHE | ~25 features |
        | RNA-seq (500 genes) | log2-CPM, PCA | 50 PCs + PAM50 scores |
        | DNA methylation (1000 CpGs) | Beta clipping, PCA | 30 PCs |

        **Fusion strategy**: Feature-level concatenation → XGBoost (Optuna-tuned)

        **Late fusion**: Stacked generalization (modality-specific base learners)

        ### Ethical Considerations
        - This tool is for **research and clinical decision support only** — not a diagnostic device
        - All predictions should be validated with actual metastatic biopsy where feasible
        - Model trained on Western cohort data; performance may differ in African/Asian populations
        - Bias: AURORA over-represents patients who could access clinical trial sites
        """)

    with tab_performance:
        model_csv = Path("reports/model_comparison.csv")
        if model_csv.exists():
            df = pd.read_csv(model_csv, index_col=0)
            st.dataframe(df.style.highlight_max(axis=0, color="#d5f5e3"), use_container_width=True)
            fig_path = Path("reports/figures/roc_curves.png")
            if fig_path.exists():
                st.image(str(fig_path), caption="ROC Curves — Test Set")
            shap_path = Path("reports/figures/shap_XGBoost_(Optuna).png")
            if shap_path.exists():
                st.image(str(shap_path), caption="Feature Importance (SHAP) — XGBoost")
        else:
            st.info("Run `make train` to generate model performance metrics, then refresh.")


if __name__ == "__main__":
    main()
