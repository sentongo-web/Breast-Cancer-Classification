"""
End-to-End Training Pipeline with MLflow Experiment Tracking

Pipeline stages:
  1. Data loading (synthetic or real AURORA)
  2. Train/test split (stratified, no leakage)
  3. Modality preprocessing (fit on train, transform test)
  4. Feature engineering + selection
  5. Class imbalance correction (SMOTE inside CV folds)
  6. Model training: LR → RF → XGB (Optuna tuned) → Late Fusion
  7. Evaluation with SHAP
  8. MLflow logging of all artifacts, params, metrics
  9. Model serialization (best model registered)
"""
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.model_selection import train_test_split
from loguru import logger

from src.data.aurora_loader import AURORALoader
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor
from src.preprocessing.omics_preprocessor import RNAseqPreprocessor, MethylationPreprocessor
from src.features.feature_engineer import MultiModalFeatureEngineer
from src.models.baseline_models import (
    ModelRegistry, build_lr_pipeline, build_rf_pipeline,
    build_xgb_pipeline, cross_validate_model, OptunaXGBTuner,
)
from src.models.multimodal_fusion import LateFusionClassifier
from src.evaluation.evaluator import ClinicalEvaluator
from src.utils.config import CONFIG


MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")


class AURORATrainingPipeline:
    """
    Orchestrates the full AURORA subtype-switching prediction system.

    Clinical framing: the model answers the question
    "Given this patient's primary tumor profile, will their metastatic
     tumor have a different molecular subtype than the primary?"

    A positive prediction triggers immediate metastatic biopsy recommendation
    to guide treatment selection.
    """

    def __init__(self, config: dict | None = None, use_synthetic: bool = True):
        self.cfg = config or CONFIG
        self.use_synthetic = use_synthetic
        self.seed = self.cfg["project"]["seed"]
        MODELS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)

    def run(self, n_optuna_trials: int = 30, run_fusion: bool = True) -> dict:
        logger.info("=" * 60)
        logger.info("AURORA Subtype Switching Prediction Pipeline")
        logger.info("=" * 60)

        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

        # ── Stage 1: Load data ──────────────────────────────────────────
        logger.info("\n[1/7] Loading data")
        loader = AURORALoader(self.cfg)
        data = loader.load_all(use_synthetic=self.use_synthetic)
        clinical, rnaseq, methylation = data["clinical"], data["rnaseq"], data["methylation"]
        logger.info(f"  Patients: {len(clinical)} | Switch rate: {clinical['subtype_switch'].mean():.2%}")

        # ── Stage 2: Split ──────────────────────────────────────────────
        logger.info("\n[2/7] Stratified train/test split (80/20)")
        y = clinical["subtype_switch"]
        pid_col = self.cfg["data"]["patient_id_col"]
        idx_train, idx_test = train_test_split(
            clinical.index, test_size=0.20, random_state=self.seed, stratify=y
        )
        clin_tr = clinical.loc[idx_train].set_index(pid_col)
        clin_te = clinical.loc[idx_test].set_index(pid_col)
        rna_tr = rnaseq.loc[clin_tr.index] if all(i in rnaseq.index for i in clin_tr.index) else rnaseq.iloc[idx_train]
        rna_te = rnaseq.loc[clin_te.index] if all(i in rnaseq.index for i in clin_te.index) else rnaseq.iloc[idx_test]
        meth_tr = methylation.loc[clin_tr.index] if all(i in methylation.index for i in clin_tr.index) else methylation.iloc[idx_train]
        meth_te = methylation.loc[clin_te.index] if all(i in methylation.index for i in clin_te.index) else methylation.iloc[idx_test]
        y_train = clin_tr["subtype_switch"]
        y_test = clin_te["subtype_switch"]
        logger.info(f"  Train: {len(y_train)} | Test: {len(y_test)}")

        # ── Stage 3: Preprocessing ──────────────────────────────────────
        logger.info("\n[3/7] Fitting preprocessors (train set only)")
        clin_prep = ClinicalPreprocessor(self.cfg)
        rna_prep = RNAseqPreprocessor(self.cfg)
        meth_prep = MethylationPreprocessor(self.cfg)

        X_clin_tr = clin_prep.fit_transform(clin_tr)
        X_rna_tr = rna_prep.fit_transform(rna_tr)
        X_meth_tr = meth_prep.fit_transform(meth_tr)
        pam50_tr = rna_prep.get_pam50_scores(rna_tr)

        X_clin_te = clin_prep.transform(clin_te)
        X_rna_te = rna_prep.transform(rna_te)
        X_meth_te = meth_prep.transform(meth_te)
        pam50_te = rna_prep.get_pam50_scores(rna_te)

        # ── Stage 4: Feature engineering ───────────────────────────────
        logger.info("\n[4/7] Feature engineering + selection")
        feat_eng = MultiModalFeatureEngineer(config=self.cfg)
        feat_eng.fit(X_clin_tr, X_rna_tr, X_meth_tr, pam50_tr, y_train)
        X_train = feat_eng.transform(X_clin_tr, X_rna_tr, X_meth_tr, pam50_tr)
        X_test_fused = feat_eng.transform(X_clin_te, X_rna_te, X_meth_te, pam50_te)
        logger.info(f"  Final feature matrix: {X_train.shape}")

        # ── Stage 5: Model training ─────────────────────────────────────
        logger.info("\n[5/7] Training models with MLflow tracking")
        registry = ModelRegistry()
        evaluator = ClinicalEvaluator("reports/figures")
        all_model_probs: dict[str, tuple] = {}

        # Logistic Regression
        with mlflow.start_run(run_name="logistic_regression", nested=False):
            logger.info("\n  Training Logistic Regression")
            lr = build_lr_pipeline(self.cfg)
            cv_metrics = cross_validate_model(lr, X_train, y_train)
            registry.register("Logistic Regression", lr, cv_metrics)
            lr.fit(X_train, y_train)
            mlflow.log_params({"model": "logistic_regression", "C": 1.0})
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
            test_metrics = evaluator.evaluate(lr, X_test_fused, y_test, "Logistic Regression")
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)})
            y_prob_lr = lr.predict_proba(X_test_fused)[:, 1]
            all_model_probs["Logistic Regression"] = (y_prob_lr, test_metrics)

        # Random Forest
        with mlflow.start_run(run_name="random_forest", nested=False):
            logger.info("\n  Training Random Forest")
            rf = build_rf_pipeline(self.cfg)
            cv_metrics = cross_validate_model(rf, X_train, y_train)
            registry.register("Random Forest", rf, cv_metrics)
            rf.fit(X_train, y_train)
            mlflow.log_params({"model": "random_forest", "n_estimators": 200, "max_depth": 10})
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
            test_metrics = evaluator.evaluate(rf, X_test_fused, y_test, "Random Forest")
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)})
            y_prob_rf = rf.predict_proba(X_test_fused)[:, 1]
            all_model_probs["Random Forest"] = (y_prob_rf, test_metrics)

        # XGBoost (Optuna tuned)
        with mlflow.start_run(run_name="xgboost_optuna", nested=False):
            logger.info(f"\n  XGBoost Optuna tuning ({n_optuna_trials} trials)")
            tuner = OptunaXGBTuner(n_trials=n_optuna_trials)
            best_params = tuner.tune(X_train, y_train)
            xgb_model = tuner.build_tuned_pipeline()
            cv_metrics = cross_validate_model(xgb_model, X_train, y_train)
            registry.register("XGBoost (Optuna)", xgb_model, cv_metrics)
            xgb_model.fit(X_train, y_train)
            mlflow.log_params({"model": "xgboost_optuna", **best_params})
            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_metrics.items()})
            test_metrics = evaluator.evaluate(xgb_model, X_test_fused, y_test, "XGBoost (Optuna)")
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)})
            y_prob_xgb = xgb_model.predict_proba(X_test_fused)[:, 1]
            all_model_probs["XGBoost (Optuna)"] = (y_prob_xgb, test_metrics)
            shap_df = evaluator.compute_shap(xgb_model, X_train, X_test_fused, "XGBoost (Optuna)")
            if not shap_df.empty:
                mlflow.log_artifact("reports/figures/shap_XGBoost_(Optuna).png")

        # Late Fusion
        if run_fusion:
            with mlflow.start_run(run_name="late_fusion", nested=False):
                logger.info("\n  Training Late Fusion (stacking) model")
                fusion = LateFusionClassifier(cv_folds=5, random_state=self.seed)
                fusion.fit(X_clin_tr, X_rna_tr, X_meth_tr, y_train)
                y_prob_fusion = fusion.predict_proba(X_clin_te, X_rna_te, X_meth_te)[:, 1]
                from sklearn.metrics import roc_auc_score, average_precision_score
                fusion_metrics = {
                    "roc_auc": roc_auc_score(y_test, y_prob_fusion),
                    "average_precision": average_precision_score(y_test, y_prob_fusion),
                }
                mlflow.log_params({"model": "late_fusion_stacking"})
                mlflow.log_metrics({f"test_{k}": v for k, v in fusion_metrics.items()})
                registry.register("Late Fusion", fusion, fusion_metrics)
                all_model_probs["Late Fusion"] = (y_prob_fusion, fusion_metrics)
                weights = fusion.modality_weights()
                logger.info(f"  Modality weights: {weights.to_dict()}")

        # ── Stage 6: Plots ──────────────────────────────────────────────
        logger.info("\n[6/7] Generating evaluation plots")
        evaluator.plot_roc_curves(all_model_probs, y_test)
        evaluator.plot_precision_recall(all_model_probs, y_test)
        best_name, best_model = registry.best_model("roc_auc")
        y_pred_best = (all_model_probs[best_name][0] >= 0.5).astype(int)
        evaluator.plot_confusion_matrix(y_test, y_pred_best, best_name)

        # ── Stage 7: Save artifacts ─────────────────────────────────────
        logger.info(f"\n[7/7] Saving best model: {best_name}")
        artifacts = {
            "best_model": best_model,
            "clinical_preprocessor": clin_prep,
            "rnaseq_preprocessor": rna_prep,
            "methylation_preprocessor": meth_prep,
            "feature_engineer": feat_eng,
            "model_registry": registry,
        }
        for name, obj in artifacts.items():
            joblib.dump(obj, MODELS_DIR / f"{name}.pkl")
        logger.info(f"  Artifacts saved to {MODELS_DIR}/")

        summary = registry.summary()
        summary.to_csv(REPORTS_DIR / "model_comparison.csv")
        logger.info(f"\n{'='*60}\nFinal Model Rankings:\n{summary.to_string()}\n{'='*60}")

        return {
            "registry": registry,
            "best_model_name": best_name,
            "evaluator": evaluator,
            "artifacts": artifacts,
            "test_metrics": evaluator.results,
        }
