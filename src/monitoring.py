"""Population and characteristic stability monitoring."""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_features, numeric_model_features

PSI_THRESHOLD = 0.20


def population_stability_index(reference, current, bins: int = 10, epsilon: float = 1e-6) -> float:
    """Compute PSI using reference quantile bins and a dedicated missing bin."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce")
    cur = pd.to_numeric(pd.Series(current), errors="coerce")
    finite_ref = ref.dropna()
    if finite_ref.empty:
        return 0.0 if cur.isna().all() else float("inf")
    edges = np.unique(np.nanquantile(finite_ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([finite_ref.iloc[0] - 0.5, finite_ref.iloc[0] + 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_bucket = pd.cut(ref, edges, include_lowest=True).astype("string").fillna("__MISSING__")
    cur_bucket = pd.cut(cur, edges, include_lowest=True).astype("string").fillna("__MISSING__")
    labels = sorted(set(ref_bucket) | set(cur_bucket))
    ref_dist = ref_bucket.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy(dtype=float)
    cur_dist = cur_bucket.value_counts(normalize=True).reindex(labels, fill_value=0).to_numpy(dtype=float)
    ref_dist = np.clip(ref_dist, epsilon, None); cur_dist = np.clip(cur_dist, epsilon, None)
    return float(np.sum((cur_dist - ref_dist) * np.log(cur_dist / ref_dist)))


def characteristic_stability(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """CSI uses PSI's distribution formula for one application feature."""
    if pd.api.types.is_numeric_dtype(reference):
        return population_stability_index(reference, current, bins)
    ref = reference.astype("string").fillna("__MISSING__")
    cur = current.astype("string").fillna("__MISSING__")
    ref_freq = ref.value_counts(normalize=True)
    cur_freq = cur.value_counts(normalize=True)
    categories = sorted(set(ref_freq.index) | set(cur_freq.index))
    expected = np.clip(ref_freq.reindex(categories, fill_value=0).to_numpy(float), 1e-6, None)
    actual = np.clip(cur_freq.reindex(categories, fill_value=0).to_numpy(float), 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def score_population(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    matrix = numeric_model_features(frame).reindex(columns=bundle["lightgbm_features"])
    matrix = matrix.fillna(bundle["lightgbm_medians"]).fillna(0.0)
    pd_values = bundle["lightgbm_model"].predict_proba(matrix)[:, 1]
    factor = 20.0 / np.log(2); offset = 600.0 - factor * np.log(50.0)
    return np.clip(offset - factor * np.log(np.clip(pd_values, 1e-6, 1-1e-6) /
                                              (1-np.clip(pd_values, 1e-6, 1-1e-6))), 300, 850)


def monitor_drift(reference: pd.DataFrame, current: pd.DataFrame, bundle: dict,
                  artifact_dir: str | Path = "artifacts", threshold: float = PSI_THRESHOLD) -> dict:
    """Compare current cohort to reference and persist score PSI / top-feature CSI."""
    output = Path(artifact_dir); output.mkdir(parents=True, exist_ok=True)
    ref_scores = score_population(bundle, reference)
    cur_scores = score_population(bundle, current)
    score_psi = population_stability_index(ref_scores, cur_scores)

    ranked = pd.read_csv(output / "woe_iv.csv") if (output / "woe_iv.csv").exists() else pd.DataFrame()
    candidates = ranked["feature"].head(10).tolist() if "feature" in ranked else []
    ref_features = build_features(reference)
    cur_features = build_features(current)
    csi = {}
    for feature in candidates:
        if feature in ref_features and feature in cur_features:
            csi[feature] = characteristic_stability(ref_features[feature], cur_features[feature])
    result = {"reference_rows": len(reference), "current_rows": len(current),
              "score_psi": score_psi, "score_drift_flag": bool(score_psi > threshold),
              "psi_threshold": threshold, "top_feature_csi": csi,
              "feature_drift_flags": {name: bool(value > threshold) for name, value in csi.items()}}
    (output / "monitoring.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Score PSI={score_psi:.4f} (threshold={threshold:.2f}; drift={result['score_drift_flag']})")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--current", type=Path, default=Path("data/processed/oot.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    with (args.artifact_dir / "model_bundle.pkl").open("rb") as file:
        bundle = pickle.load(file)
    reference = pd.read_csv(args.reference, low_memory=False)
    current = pd.read_csv(args.current, low_memory=False)
    monitor_drift(reference, current, bundle, args.artifact_dir)


if __name__ == "__main__":
    main()
