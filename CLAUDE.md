# AURORA Breast Cancer ML System — Claude Code Guide

## Project Purpose
Publication-ready, clinically meaningful ML system predicting molecular subtype
switching in metastatic breast cancer, using the AURORA multi-omics dataset.

## Architecture
```
src/
├── data/           synthetic_generator.py  aurora_loader.py
├── preprocessing/  clinical_preprocessor.py  omics_preprocessor.py
├── features/       feature_engineer.py
├── models/         baseline_models.py  multimodal_fusion.py
├── evaluation/     evaluator.py
├── pipeline/       train_pipeline.py
└── utils/          config.py
api/                main.py (FastAPI)  schemas.py
app/                streamlit_app.py
scripts/            train.py
tests/              test_preprocessing.py
configs/            config.yaml
```

## Common Commands
```bash
pip install -r requirements.txt       # install deps
make train                             # full pipeline (30 Optuna trials)
make train-fast                        # quick run (10 trials, no fusion)
make api                               # start FastAPI on :8000
make app                               # start Streamlit on :8501
make mlflow-ui                         # MLflow UI on :5000
make test                              # pytest with coverage
```

## Key Design Decisions
- **Prediction task**: subtype switching (binary) — clinically more impactful than subtype classification
- **Leakage guard**: metastatic receptor status is explicitly excluded from features (ClinicalPreprocessor)
- **SMOTE inside folds only**: imbalance correction never touches the validation fold
- **CPU-only**: no GPU dependencies — all models use scikit-learn / XGBoost hist
- **Synthetic data as default**: run with real AURORA data by passing `--real-data` flag

## Data Notes
- Real AURORA data requires a Data Use Agreement (DUA) with BIG/NABCG
- Synthetic generator (AUROASyntheticGenerator) mirrors AURORA distributions faithfully
- Replace `data/raw/` with real files and pass `use_synthetic=False` to AURORALoader

## Config
All hyperparameters, file paths, and flags live in `configs/config.yaml`.
Override per-run with environment variables or CLI args.

## Code Conventions
- No comments on obvious code — only explain non-obvious biological decisions
- All preprocessors are sklearn-compatible (fit/transform API)
- MLflow: one run per model family, nested runs for Optuna trials
- SHAP: computed post-hoc on test set — never on training folds
