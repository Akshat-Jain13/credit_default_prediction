"""Global SHAP explanations and local adverse-action reason codes."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.features import numeric_model_features

REASON_TEXT = {
    "loan_amnt": "Large requested loan amount",
    "funded_amnt": "Large loan principal",
    "installment": "High monthly payment amount",
    "dti": "High debt-to-income ratio",
    "loan_to_income": "Loan amount is high relative to income",
    "installment_to_income": "Monthly installment is high relative to income",
    "int_rate": "Higher priced loan terms indicate elevated risk",
    "delinq_2yrs": "Recent delinquencies on credit history",
    "delinquencies_per_account": "Delinquencies are high relative to credit history",
    "credit_utilization": "High revolving credit utilization",
    "revol_util": "High revolving credit utilization",
    "inq_last_6mths": "Multiple recent credit inquiries",
    "inquiry_velocity": "High recent credit inquiry velocity",
    "term_months": "Longer loan term",
    "emp_length": "Limited employment history",
    "annual_inc": "Lower annual income",
    "open_acc": "Limited number of open credit accounts",
    "total_acc": "Limited depth of credit history",
    "funded_to_requested": "Requested loan amount is not fully funded",
    "pub_rec": "Public records in the credit file",
    "pub_rec_bankruptcies": "Bankruptcy records in the credit file",
}
_EXPLAINER_CACHE: dict[int, object] = {}


def _model_matrix(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    matrix = numeric_model_features(frame).reindex(columns=bundle["lightgbm_features"])
    return matrix.fillna(bundle["lightgbm_medians"]).fillna(0.0)


def _positive_shap_values(explainer, matrix: pd.DataFrame) -> np.ndarray:
    values = explainer.shap_values(matrix)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    return values


def _get_explainer(bundle: dict):
    model = bundle["lightgbm_model"]
    key = id(model)
    if key not in _EXPLAINER_CACHE:
        _EXPLAINER_CACHE[key] = shap.TreeExplainer(model)
    return _EXPLAINER_CACHE[key]


def explain_global(bundle: dict, frame: pd.DataFrame, artifact_dir: str | Path = "artifacts",
                   max_rows: int = 2_000, seed: int = 42):
    """Save a SHAP beeswarm plot using a bounded, reproducible sample."""
    output = Path(artifact_dir); output.mkdir(parents=True, exist_ok=True)
    sample = frame.sample(min(len(frame), max_rows), random_state=seed) if len(frame) > max_rows else frame
    matrix = _model_matrix(bundle, sample)
    explainer = _get_explainer(bundle)
    values = _positive_shap_values(explainer, matrix)
    with (output / "shap_explainer.pkl").open("wb") as file:
        pickle.dump(explainer, file, protocol=pickle.HIGHEST_PROTOCOL)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(values, matrix, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(output / "shap_summary.png", dpi=160, bbox_inches="tight"); plt.close()
    return explainer


def top_risk_factors(bundle: dict, frame: pd.DataFrame, top_n: int = 3,
                     explainer=None) -> list[list[str]]:
    """Return up to three positive SHAP drivers, largest contribution first."""
    if top_n < 1:
        raise ValueError("top_n must be at least one")
    matrix = _model_matrix(bundle, frame)
    explainer = explainer or _get_explainer(bundle)
    values = _positive_shap_values(explainer, matrix)
    names = list(matrix.columns)
    outputs: list[list[str]] = []
    for row_values in values:
        order = np.argsort(row_values)[::-1]
        reasons = [REASON_TEXT[names[i]] for i in order if row_values[i] > 0 and names[i] in REASON_TEXT]
        # Avoid unsupported or empty reason codes if the model has no recognized adverse driver.
        if not reasons:
            reasons = ["Overall application risk is elevated"]
        outputs.append(reasons[:top_n])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/oot.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    with (args.artifact_dir / "model_bundle.pkl").open("rb") as file:
        bundle = pickle.load(file)
    frame = pd.read_csv(args.data, low_memory=False, parse_dates=["issue_d"])
    explain_global(bundle, frame, args.artifact_dir)
    reasons = top_risk_factors(bundle, frame.head(100), 3)
    pd.DataFrame({"loan_id": frame.head(100).get("loan_id", pd.Series(range(min(100, len(frame))))),
                  "top_3_risk_factors": ["; ".join(row) for row in reasons]}).to_csv(
                      args.artifact_dir / "sample_risk_reasons.csv", index=False)


if __name__ == "__main__":
    main()
