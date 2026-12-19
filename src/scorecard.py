"""Credit score scaling from probability of default."""
from __future__ import annotations

import numpy as np


def pd_to_score(pd_values, base_score: float = 600.0, base_good_to_bad_odds: float = 50.0,
                points_to_double_odds: float = 20.0):
    """Map PD to a 300-850 score using a configurable PDO scale.

    ``base_score`` corresponds to the supplied good:bad odds. Each PDO points
    reflects a doubling of good:bad odds. PD is clipped to keep scores finite.
    """
    if base_good_to_bad_odds <= 0 or points_to_double_odds <= 0:
        raise ValueError("base odds and PDO must be positive")
    p = np.clip(np.asarray(pd_values, dtype=float), 1e-6, 1 - 1e-6)
    factor = points_to_double_odds / np.log(2)
    offset = base_score - factor * np.log(base_good_to_bad_odds)
    score = offset - factor * np.log(p / (1 - p))
    score = np.clip(score, 300, 850)
    return float(score) if score.ndim == 0 else score


def score_to_risk_band(scores):
    """Assign transparent score bands; scalar input returns a string."""
    values = np.asarray(scores, dtype=float)
    bands = np.where(values < 580, "High", np.where(values < 670, "Medium", "Low"))
    return str(bands.item()) if bands.ndim == 0 else bands


def score_predictions(pd_values) -> dict[str, np.ndarray]:
    """Return bounded PDs, scores, and risk bands for predictions."""
    probability = np.clip(np.asarray(pd_values, dtype=float), 0.0, 1.0)
    scores = pd_to_score(probability)
    bands = score_to_risk_band(scores)
    return {"pd": probability, "credit_score": scores, "risk_band": bands}
