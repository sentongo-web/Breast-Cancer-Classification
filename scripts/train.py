"""
Main training entry point.

Usage:
  python scripts/train.py
  python scripts/train.py --trials 50
  python scripts/train.py --real-data
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from loguru import logger
from src.pipeline.train_pipeline import AURORATrainingPipeline


@click.command()
@click.option("--trials", default=30, help="Optuna hyperparameter tuning trials")
@click.option("--real-data", is_flag=True, default=False, help="Use real AURORA data")
@click.option("--no-fusion", is_flag=True, default=False, help="Skip late fusion model")
def main(trials: int, real_data: bool, no_fusion: bool):
    logger.info(f"Starting AURORA pipeline | trials={trials} | real_data={real_data}")
    pipeline = AURORATrainingPipeline(use_synthetic=not real_data)
    results = pipeline.run(n_optuna_trials=trials, run_fusion=not no_fusion)
    best = results["best_model_name"]
    metrics = results["test_metrics"].get(best, {})
    logger.info(f"\nBest model: {best}")
    logger.info(f"  AUC-ROC: {metrics.get('roc_auc', 0):.4f}")
    logger.info(f"  Sensitivity: {metrics.get('sensitivity', 0):.4f}")
    logger.info(f"  F1: {metrics.get('f1', 0):.4f}")


if __name__ == "__main__":
    main()
