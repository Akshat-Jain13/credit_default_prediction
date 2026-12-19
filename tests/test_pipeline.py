"""Unit and API tests for core scorecard behavior."""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api import main as api_main
from src.features import build_features
from src.scorecard import pd_to_score, score_to_risk_band


def test_feature_ratios_and_leakage_allowlist():
    frame = pd.DataFrame({
        "loan_amnt": [12_000.0], "funded_amnt": [12_000.0], "annual_inc": [60_000.0],
        "installment": [400.0], "dti": [20.0], "int_rate": [12.0],
        "revol_util": [50.0], "inq_last_6mths": [3], "delinq_2yrs": [1],
        "open_acc": [5], "total_acc": [10], "term": ["36 months"],
        "loan_status": ["Fully Paid"], "total_pymnt": [12_500.0], "target": [0],
    })
    features = build_features(frame)
    assert np.isclose(features.loc[0, "loan_to_income"], .2)
    assert np.isclose(features.loc[0, "installment_to_income"], .08)
    assert np.isclose(features.loc[0, "credit_utilization"], .5)
    assert np.isclose(features.loc[0, "inquiry_velocity"], .5)
    assert "total_pymnt" not in features.columns
    assert "loan_status" not in features.columns
    assert "target" not in features.columns


def test_scorecard_base_odds_pdo_and_risk_ordering():
    base_pd = 1 / 51
    doubled_good_odds_pd = 1 / 101
    assert np.isclose(pd_to_score(base_pd), 600)
    assert np.isclose(pd_to_score(doubled_good_odds_pd) - pd_to_score(base_pd), 20)
    assert pd_to_score(.4) < pd_to_score(.1)
    assert score_to_risk_band(550) == "High"
    assert score_to_risk_band(620) == "Medium"
    assert score_to_risk_band(720) == "Low"


class _StubModel:
    def predict_proba(self, matrix):
        return np.array([[.83, .17]] * len(matrix))


def test_predict_endpoint(monkeypatch):
    monkeypatch.setattr(api_main, "MODEL_BUNDLE", {
        "lightgbm_model": _StubModel(), "lightgbm_features": ["loan_amnt"],
        "lightgbm_medians": pd.Series({"loan_amnt": 10_000.0}),
    })
    monkeypatch.setattr(api_main, "top_risk_factors", lambda bundle, frame, top_n: [["High debt-to-income ratio"]])
    client = TestClient(api_main.app)
    response = client.post("/predict", json={
        "loan_amnt": 10_000, "annual_inc": 80_000, "dti": 18,
        "int_rate": 11.5, "term": "36 months",
    })
    assert response.status_code == 200
    body = response.json()
    assert body["pd"] == .17
    assert 300 <= body["credit_score"] <= 850
    assert body["risk_band"] in {"Low", "Medium", "High"}
    assert body["top_3_risk_factors"] == ["High debt-to-income ratio"]
