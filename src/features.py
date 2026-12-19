"""Application-time financial and behavioral feature transforms."""
from __future__ import annotations

import numpy as np
import pandas as pd

APPLICATION_COLUMNS = {
    "loan_amnt", "funded_amnt", "annual_inc", "dti", "int_rate", "installment",
    "term", "grade", "emp_length", "home_ownership", "purpose", "revol_util",
    "inq_last_6mths", "delinq_2yrs", "open_acc", "total_acc", "verification_status",
    "application_type", "pub_rec", "pub_rec_bankruptcies",
}


def _numeric(frame: pd.DataFrame, column: str, default: float = np.nan) -> pd.Series:
    if column not in frame:
        return pd.Series(default, index=frame.index, dtype="float64")
    return pd.to_numeric(frame[column].astype("string").str.replace("%", "", regex=False)
                         .str.replace(",", "", regex=False).str.replace(" months", "", regex=False),
                         errors="coerce")


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe model inputs; preserve original categorical fields.

    All features use application/origination fields only. The target, status,
    issue date, and identifiers are excluded from the returned matrix.
    """
    # Allowlist application/origination fields. LendingClub performance columns
    # such as recoveries, total_pymnt, last_pymnt_d, and settlement_status never
    # enter a model even if they exist in the raw Kaggle file.
    out = frame[[c for c in frame.columns if c in APPLICATION_COLUMNS]].copy()
    for col in ("loan_amnt", "funded_amnt", "annual_inc", "dti", "int_rate", "installment",
                "revol_util", "inq_last_6mths", "delinq_2yrs", "open_acc", "total_acc", "emp_length"):
        if col in out:
            out[col] = _numeric(out, col)
    if "emp_length" in frame and not pd.api.types.is_numeric_dtype(frame["emp_length"]):
        tenure = frame["emp_length"].astype("string").str.strip().str.lower()
        tenure = tenure.str.replace(" years", "", regex=False).str.replace(" year", "", regex=False)
        tenure = tenure.replace({"< 1": "0", "<1": "0", "10+": "10", "n/a": None, "nan": None})
        parsed = pd.to_numeric(tenure, errors="coerce")
        out["emp_length"] = parsed.where(parsed.notna(), out["emp_length"])
    loan = _numeric(out, "loan_amnt")
    income = _numeric(out, "annual_inc").where(lambda s: s > 0)
    installment = _numeric(out, "installment")
    revolving = _numeric(out, "revol_util")

    out["loan_to_income"] = loan / income
    out["installment_to_income"] = installment * 12 / income
    out["credit_utilization"] = revolving / 100.0
    out["inquiry_velocity"] = _numeric(out, "inq_last_6mths") / 6.0
    out["delinquencies_per_account"] = _numeric(out, "delinq_2yrs") / _numeric(out, "total_acc").where(lambda s: s > 0)
    out["open_to_total_accounts"] = _numeric(out, "open_acc") / _numeric(out, "total_acc").where(lambda s: s > 0)
    out["funded_to_requested"] = _numeric(out, "funded_amnt") / loan.where(lambda s: s > 0)
    # Normalize term across values like "36 months" and numeric 36.
    term = _numeric(out, "term")
    if "term" in out:
        out["term_months"] = term
        out = out.drop(columns="term")

    numeric_cols = out.select_dtypes(include=[np.number]).columns
    out.loc[:, numeric_cols] = out.loc[:, numeric_cols].replace([np.inf, -np.inf], np.nan)
    return out


def numeric_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select numeric fields for tree models, excluding known target metadata."""
    features = build_features(frame)
    features = features.select_dtypes(include=[np.number]).copy()
    return features.replace([np.inf, -np.inf], np.nan)
