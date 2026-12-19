"""Evaluate binary default models and save calibration-independent diagnostics."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from src.features import build_features, numeric_model_features


def ks_statistic(y_true, probability) -> float:
    """Maximum absolute separation between cumulative good and bad rates."""
    fpr, tpr, _ = roc_curve(y_true, probability)
    return float(np.max(np.abs(tpr - fpr)))


def decile_table(y_true, probability, n_bins: int = 10) -> pd.DataFrame:
    """Return risk-ranked bands with bad rate and cumulative bad capture."""
    frame = pd.DataFrame({"target": np.asarray(y_true, dtype=int), "pd": np.asarray(probability, dtype=float)})
    frame["decile"] = pd.qcut(frame["pd"].rank(method="first", ascending=False),
                              q=min(n_bins, len(frame)), labels=False, duplicates="drop") + 1
    table = frame.groupby("decile", observed=True).agg(
        applications=("target", "size"), defaults=("target", "sum"), mean_pd=("pd", "mean"),
        bad_rate=("target", "mean"),
    ).reset_index().sort_values("decile")
    table["population_share"] = table["applications"] / len(frame)
    table["default_capture"] = table["defaults"].cumsum() / max(1, int(frame["target"].sum()))
    return table


def evaluate_predictions(y_true, probability) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Evaluation requires both target classes")
    auc = float(roc_auc_score(y, p))
    return {"roc_auc": auc, "pr_auc": float(average_precision_score(y, p)),
            "ks": ks_statistic(y, p), "gini": 2 * auc - 1,
            "bad_rate": float(y.mean()), "n": int(len(y))}


def _predict(bundle: dict, frame: pd.DataFrame, model_name: str) -> np.ndarray:
    if model_name == "logistic":
        x = bundle["woe_encoder"].transform(build_features(frame))
        return bundle["logistic_model"].predict_proba(x)[:, 1]
    x = numeric_model_features(frame).reindex(columns=bundle["lightgbm_features"])
    x = x.fillna(bundle["lightgbm_medians"]).fillna(0.0)
    return bundle["lightgbm_model"].predict_proba(x)[:, 1]


def evaluate_splits(splits: dict[str, pd.DataFrame], bundle: dict,
                    artifact_dir: str | Path = "artifacts", model_name: str = "lightgbm") -> dict:
    output = Path(artifact_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics, predictions = {}, {}
    for name, frame in splits.items():
        if "target" not in frame:
            raise ValueError(f"Split '{name}' has no target column")
        probability = _predict(bundle, frame, model_name)
        predictions[name] = probability
        metrics[name] = evaluate_predictions(frame["target"], probability)
        decile_table(frame["target"], probability).to_csv(output / f"{name}_deciles.csv", index=False)

    (output / "metrics.json").write_text(json.dumps({"model": model_name, **metrics}, indent=2), encoding="utf-8")
    # ROC and precision-recall curves for each temporal partition.
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, frame in splits.items():
        fpr, tpr, _ = roc_curve(frame["target"], predictions[name])
        ax.plot(fpr, tpr, label=f"{name} (AUC={metrics[name]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC by vintage")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(output / "roc_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, frame in splits.items():
        fpr, tpr, _ = roc_curve(frame["target"], predictions[name])
        ax.plot(fpr, tpr, label=f"{name} (KS={metrics[name]['ks']:.3f})")
    ax.set(xlabel="Cumulative good rate (FPR)", ylabel="Cumulative bad rate (TPR)", title="KS by vintage")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(output / "ks_curve.png", dpi=160); plt.close(fig)

    print(f"Evaluation ({model_name})")
    for name, values in metrics.items():
        print(f"{name:10s} AUC={values['roc_auc']:.4f} PR-AUC={values['pr_auc']:.4f} "
              f"KS={values['ks']:.4f} Gini={values['gini']:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--model", choices=["logistic", "lightgbm"], default="lightgbm")
    args = parser.parse_args()
    with (args.artifact_dir / "model_bundle.pkl").open("rb") as file:
        bundle = pickle.load(file)
    splits = {name: pd.read_csv(args.data_dir / f"{name}.csv", low_memory=False, parse_dates=["issue_d"])
              for name in ("train", "validation", "oot")}
    evaluate_splits(splits, bundle, args.artifact_dir, args.model)


if __name__ == "__main__":
    main()
