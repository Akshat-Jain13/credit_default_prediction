"""Run the full synthetic or Kaggle credit risk pipeline end-to-end."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data_prep import prepare_data, save_splits
from src.evaluate import evaluate_splits
from src.explain import explain_global
from src.ingest import load_data
from src.monitoring import monitor_drift
from src.train import train_models


def run_pipeline(source: str = "synthetic", input_path: str | Path | None = None,
                 rows: int = 50_000, trials: int = 20, seed: int = 42,
                 artifact_dir: str | Path = "artifacts") -> dict:
    """Generate/ingest data, split, train, evaluate, explain, and monitor."""
    raw_path = Path("data/raw/loans.csv")
    print("[1/6] Loading loan data")
    raw = load_data(source, input_path, raw_path, rows=rows, seed=seed)
    print("[2/6] Cleaning target and creating chronological splits")
    splits = prepare_data(raw)
    save_splits(splits)
    print("[3/6] Training train-only WoE and monotonic LightGBM models")
    bundle = train_models({"train": splits["train"], "validation": splits["validation"]},
                          artifact_dir, n_trials=trials, seed=seed)
    print("[4/6] Evaluating train, validation, and OOT vintages")
    metrics = evaluate_splits(splits, bundle, artifact_dir, "lightgbm")
    print("[5/6] Generating SHAP explanations")
    explain_global(bundle, splits["oot"], artifact_dir)
    print("[6/6] Monitoring OOT score and feature drift")
    monitoring = monitor_drift(splits["train"], splits["oot"], bundle, artifact_dir)
    return {"metrics": metrics, "monitoring": monitoring, "bundle": bundle}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["synthetic", "kaggle"], default="synthetic")
    parser.add_argument("--input", type=Path, help="Kaggle accepted_2007_to_2018Q4.csv path")
    parser.add_argument("--rows", type=int, default=50_000, help="Synthetic row count")
    parser.add_argument("--trials", type=int, default=20, help="Optuna tuning trials")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    if args.source == "kaggle" and args.input is None:
        parser.error("--input is required with --source kaggle")
    run_pipeline(args.source, args.input, args.rows, args.trials, args.seed, args.artifact_dir)


if __name__ == "__main__":
    main()
