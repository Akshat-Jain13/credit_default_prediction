"""Train and persist a WoE logistic scorecard and monotonic LightGBM model."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import build_features, numeric_model_features
from src.woe_iv import WoeIVEncoder

POSITIVE_MONOTONE = ("dti", "int_rate", "delinq_2yrs", "credit_utilization", "revol_util",
                     "inq_last_6mths", "inquiry_velocity", "loan_to_income",
                     "installment_to_income", "delinquencies_per_account", "term_months")
NEGATIVE_MONOTONE = ("annual_inc", "emp_length")


def _target(frame: pd.DataFrame) -> pd.Series:
    if "target" not in frame:
        raise ValueError("Prepared split must include a 'target' column")
    return frame["target"].astype(int)


def _lightgbm_matrix(train: pd.DataFrame, other: pd.DataFrame | None = None):
    train_x = numeric_model_features(train)
    medians = train_x.median().fillna(0.0)
    train_x = train_x.fillna(medians).fillna(0.0)
    result = [train_x]
    if other is not None:
        other_x = numeric_model_features(other).reindex(columns=train_x.columns)
        result.append(other_x.fillna(medians).fillna(0.0))
    constraints = []
    for col in train_x.columns:
        constraints.append(1 if col in POSITIVE_MONOTONE else -1 if col in NEGATIVE_MONOTONE else 0)
    return result, medians, constraints


def train_models(splits: dict[str, pd.DataFrame], artifact_dir: str | Path = "artifacts",
                 n_trials: int = 20, seed: int = 42, tracking_uri: str | None = None) -> dict:
    """Fit models on train, use validation for tuning, and save OOT-ready bundle."""
    train, valid = splits["train"].copy(), splits["validation"].copy()
    y_train, y_valid = _target(train), _target(valid)
    feature_train, feature_valid = build_features(train), build_features(valid)

    woe = WoeIVEncoder(n_bins=10, min_iv=0.01, max_features=30)
    train_woe = woe.fit_transform(feature_train, y_train)
    valid_woe = woe.transform(feature_valid)
    logistic = LogisticRegression(C=1.0, max_iter=2_000, solver="lbfgs", class_weight=None,
                                  random_state=seed)
    logistic.fit(train_woe, y_train)

    (matrices, medians, monotone) = _lightgbm_matrix(train, valid)
    x_train, x_valid = matrices

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary", "verbosity": -1, "n_jobs": -1,
            "random_state": seed, "monotone_constraints": monotone,
            "n_estimators": trial.suggest_int("n_estimators", 180, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 12, 48),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 150),
            "subsample": trial.suggest_float("subsample", .7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", .7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        model = lgb.LGBMClassifier(**params)
        model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)],
                  callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])
        return float(roc_auc_score(y_valid, model.predict_proba(x_valid)[:, 1]))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=max(1, n_trials), show_progress_bar=False)
    best_params = {
        **study.best_params, "objective": "binary", "verbosity": -1, "n_jobs": -1,
        "random_state": seed, "monotone_constraints": monotone,
    }
    lightgbm_model = lgb.LGBMClassifier(**best_params)
    lightgbm_model.fit(x_train, y_train, eval_set=[(x_valid, y_valid)],
                       callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)])

    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = {
        "logistic_model": logistic, "woe_encoder": woe,
        "lightgbm_model": lightgbm_model, "lightgbm_medians": medians,
        "lightgbm_features": list(x_train.columns), "monotone_constraints": dict(zip(x_train.columns, monotone)),
        "selected_woe_features": woe.features_, "best_lightgbm_params": study.best_params,
        "model_version": "1.0.0",
    }
    with (output / "model_bundle.pkl").open("wb") as file:
        pickle.dump(bundle, file, protocol=pickle.HIGHEST_PROTOCOL)
    woe.get_iv_table().to_csv(output / "woe_iv.csv", index=False)
    (output / "training_params.json").write_text(json.dumps({
        "best_lightgbm_params": study.best_params,
        "n_trials": len(study.trials), "best_validation_auc": study.best_value,
        "logistic_features": woe.features_, "lightgbm_features": list(x_train.columns),
        "monotone_constraints": bundle["monotone_constraints"],
    }, indent=2, default=str), encoding="utf-8")

    # MLflow 3.x rejects the legacy filesystem tracking store by default.
    # SQLite remains local and creates the database when the first run starts.
    default_db = (output / "mlflow.db").resolve().as_posix()
    uri = tracking_uri or f"sqlite:///{default_db}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("credit-default-scorecard")
    with mlflow.start_run(run_name="scorecard-and-lightgbm"):
        mlflow.log_params({f"lgb_{key}": value for key, value in study.best_params.items()})
        mlflow.log_param("woe_selected_features", ",".join(woe.features_))
        mlflow.log_param("train_rows", len(train)); mlflow.log_param("validation_rows", len(valid))
        mlflow.log_metric("validation_auc_lightgbm", float(study.best_value))
        mlflow.log_metric("validation_auc_logistic", float(roc_auc_score(y_valid, logistic.predict_proba(valid_woe)[:, 1])))
        mlflow.log_artifact(str(output / "training_params.json"))
        mlflow.log_artifact(str(output / "woe_iv.csv"))
        mlflow.log_artifact(str(output / "model_bundle.pkl"))
    print(f"Validation AUC — logistic: {roc_auc_score(y_valid, logistic.predict_proba(valid_woe)[:, 1]):.4f}; "
          f"LightGBM: {study.best_value:.4f} ({len(study.trials)} Optuna trials)")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tracking-uri")
    args = parser.parse_args()
    splits = {name: pd.read_csv(args.data_dir / f"{name}.csv", low_memory=False, parse_dates=["issue_d"])
              for name in ("train", "validation")}
    train_models(splits, args.artifact_dir, args.trials, args.seed, args.tracking_uri)


if __name__ == "__main__":
    main()
