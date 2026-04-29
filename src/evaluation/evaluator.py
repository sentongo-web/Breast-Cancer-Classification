"""
Comprehensive Model Evaluation Framework

Clinical ML evaluation philosophy:
  - Sensitivity (recall) is paramount — missing a subtype switch → wrong treatment
  - AUC-ROC: threshold-independent discrimination
  - Precision-Recall AUC: more informative than ROC under class imbalance
  - Matthews Correlation Coefficient: balanced metric for imbalanced datasets
  - Calibration: critical for clinical probability estimates

SHAP interpretation strategy:
  - Global: mean |SHAP| per feature → ranked importance
  - Local: per-patient waterfall plots for explainability
  - Biological mapping: link top SHAP features to known cancer biology
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report,
    f1_score, recall_score, precision_score,
    matthews_corrcoef, brier_score_loss,
)
from sklearn.calibration import calibration_curve
import shap
from pathlib import Path
from loguru import logger


class ClinicalEvaluator:
    def __init__(self, output_dir: str = "reports/figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results: dict = {}

    def evaluate(
        self,
        model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        model_name: str = "model",
        threshold: float | None = None,
    ) -> dict:
        y_prob = model.predict_proba(X_test)[:, 1]
        thresh = threshold or self._youden_j_threshold(y_test, y_prob)
        y_pred = (y_prob >= thresh).astype(int)

        metrics = self._compute_metrics(y_test, y_pred, y_prob, thresh)
        self.results[model_name] = metrics
        logger.info(f"\n{'='*55}")
        logger.info(f"Evaluation: {model_name}")
        for k, v in metrics.items():
            if isinstance(v, float):
                logger.info(f"  {k:<28} {v:.4f}")
        return metrics

    def _compute_metrics(self, y_true, y_pred, y_prob, thresh) -> dict:
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        return {
            "roc_auc": roc_auc_score(y_true, y_prob),
            "average_precision": average_precision_score(y_true, y_prob),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "sensitivity": recall_score(y_true, y_pred, zero_division=0),
            "specificity": tn / (tn + fp + 1e-9),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "mcc": matthews_corrcoef(y_true, y_pred),
            "brier_score": brier_score_loss(y_true, y_prob),
            "optimal_threshold": thresh,
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        }

    def _youden_j_threshold(self, y_true, y_prob) -> float:
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        j_scores = tpr - fpr
        return float(thresholds[np.argmax(j_scores)])

    def plot_roc_curves(self, models_results: dict[str, tuple], y_test: pd.Series) -> Path:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random (AUC=0.50)")
        for name, (y_prob, _) in models_results.items():
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
        ax.set_title("ROC Curves — Subtype Switching Prediction", fontsize=13)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        path = self.output_dir / "roc_curves.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_precision_recall(self, models_results: dict[str, tuple], y_test: pd.Series) -> Path:
        fig, ax = plt.subplots(figsize=(8, 6))
        baseline = y_test.mean()
        ax.axhline(baseline, color="k", linestyle="--", alpha=0.5, label=f"No-skill (P={baseline:.2f})")
        for name, (y_prob, _) in models_results.items():
            prec, rec, _ = precision_recall_curve(y_test, y_prob)
            ap = average_precision_score(y_test, y_prob)
            ax.step(rec, prec, where="post", lw=2, label=f"{name} (AP={ap:.3f})")
        ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
        ax.set_ylabel("Precision (PPV)", fontsize=12)
        ax.set_title("Precision-Recall Curves — Subtype Switching", fontsize=13)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
        path = self.output_dir / "pr_curves.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def plot_confusion_matrix(self, y_true, y_pred, model_name: str) -> Path:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Switch", "Switch"],
            yticklabels=["No Switch", "Switch"],
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title(f"Confusion Matrix: {model_name}", fontsize=13)
        path = self.output_dir / f"cm_{model_name.replace(' ', '_')}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def compute_shap(
        self,
        model,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        model_name: str = "model",
        max_samples: int = 200,
    ) -> pd.DataFrame:
        """
        Compute SHAP values for XGBoost/tree models.

        Healthcare justification: SHAP provides patient-level explanations,
        allowing clinicians to understand which features drove each prediction.
        """
        try:
            clf = model.named_steps.get("clf") if hasattr(model, "named_steps") else model
            explainer = shap.TreeExplainer(clf)
            X_sample = X_test.iloc[:min(max_samples, len(X_test))]
            shap_values = explainer.shap_values(X_sample)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            shap_df = pd.DataFrame(shap_values, columns=X_sample.columns)
            self._plot_shap_summary(shap_values, X_sample, model_name)
            return shap_df
        except Exception as e:
            logger.warning(f"SHAP computation failed for {model_name}: {e}")
            return pd.DataFrame()

    def _plot_shap_summary(self, shap_values, X: pd.DataFrame, model_name: str) -> Path:
        mean_abs = np.abs(shap_values).mean(axis=0)
        importance = pd.Series(mean_abs, index=X.columns).sort_values(ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(9, 7))
        colors = ["#e74c3c" if "pam50" in f else "#3498db" if "rna_pc" in f
                  else "#2ecc71" if "meth_pc" in f else "#9b59b6" for f in importance.index]
        importance.plot(kind="barh", ax=ax, color=colors[::-1], edgecolor="white")
        ax.invert_yaxis()
        ax.set_xlabel("Mean |SHAP value|", fontsize=12)
        ax.set_title(f"Global Feature Importance (SHAP): {model_name}", fontsize=13)
        ax.grid(axis="x", alpha=0.3)

        from matplotlib.patches import Patch
        legend = [
            Patch(color="#9b59b6", label="Clinical"),
            Patch(color="#e74c3c", label="PAM50 genes"),
            Patch(color="#3498db", label="RNA-seq PCs"),
            Patch(color="#2ecc71", label="Methylation PCs"),
        ]
        ax.legend(handles=legend, loc="lower right", fontsize=9)
        path = self.output_dir / f"shap_{model_name.replace(' ', '_')}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

    def comparison_table(self) -> pd.DataFrame:
        rows = []
        for name, metrics in self.results.items():
            rows.append({
                "Model": name,
                "AUC-ROC": metrics.get("roc_auc", np.nan),
                "AUC-PR": metrics.get("average_precision", np.nan),
                "F1": metrics.get("f1", np.nan),
                "Sensitivity": metrics.get("sensitivity", np.nan),
                "Specificity": metrics.get("specificity", np.nan),
                "MCC": metrics.get("mcc", np.nan),
                "Brier": metrics.get("brier_score", np.nan),
            })
        return pd.DataFrame(rows).set_index("Model").sort_values("AUC-ROC", ascending=False)
