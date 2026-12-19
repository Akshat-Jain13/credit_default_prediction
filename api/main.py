"""FastAPI application for online credit default scoring."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import ApplicationInput, HealthResponse, PredictionResponse
from src.explain import top_risk_factors
from src.features import numeric_model_features
from src.scorecard import pd_to_score, score_to_risk_band


def _load_model_bundle() -> dict | None:
    bundle_path = Path(os.environ.get("MODEL_BUNDLE_PATH", "artifacts/model_bundle.pkl"))
    if not bundle_path.is_file():
        return None
    try:
        with bundle_path.open("rb") as file:
            loaded = pickle.load(file)
        required = {"lightgbm_model", "lightgbm_features", "lightgbm_medians"}
        if not required.issubset(loaded):
            raise ValueError(f"Model bundle is missing keys: {sorted(required - set(loaded))}")
        return loaded
    except Exception as exc:
        raise RuntimeError(f"Could not load model bundle at {bundle_path}: {exc}") from exc


MODEL_BUNDLE = _load_model_bundle()
app = FastAPI(title="Credit Default Scorecard API", version="1.0.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=MODEL_BUNDLE is not None)


@app.post("/predict", response_model=PredictionResponse)
def predict(application: ApplicationInput) -> PredictionResponse:
    if MODEL_BUNDLE is None:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded. Run run_pipeline.py first.")
    frame = pd.DataFrame([application.model_dump(exclude_none=True)])
    matrix = numeric_model_features(frame).reindex(columns=MODEL_BUNDLE["lightgbm_features"])
    matrix = matrix.fillna(MODEL_BUNDLE["lightgbm_medians"]).fillna(0.0)
    try:
        probability = float(MODEL_BUNDLE["lightgbm_model"].predict_proba(matrix)[0, 1])
        if not 0 <= probability <= 1:
            raise ValueError("Model returned a probability outside [0, 1]")
        score = int(round(float(pd_to_score(probability))))
        reasons = top_risk_factors(MODEL_BUNDLE, frame, top_n=3)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {exc}") from exc
    return PredictionResponse(pd=probability, credit_score=score,
                              risk_band=score_to_risk_band(score),
                              top_3_risk_factors=reasons[:3])
