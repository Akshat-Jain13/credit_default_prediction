"""Request and response models for the credit scoring API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ApplicationInput(BaseModel):
    """Origination-time applicant fields consumed by the model."""
    model_config = ConfigDict(extra="forbid")

    loan_amnt: float = Field(gt=0, le=100_000, description="Requested loan principal")
    annual_inc: float = Field(gt=0, le=10_000_000, description="Annual gross income")
    dti: float = Field(ge=0, le=100, description="Debt-to-income ratio, in percent")
    int_rate: float = Field(gt=0, le=100, description="Annual interest rate, in percent")
    funded_amnt: float | None = Field(default=None, gt=0, le=100_000)
    installment: float | None = Field(default=None, ge=0, le=100_000)
    term: Literal["36 months", "60 months", "36", "60"] | None = "36 months"
    grade: Literal["A", "B", "C", "D", "E", "F", "G"] | None = None
    emp_length: float | str | None = None
    home_ownership: str | None = None
    purpose: str | None = None
    revol_util: float | None = Field(default=None, ge=0, le=200)
    inq_last_6mths: int | None = Field(default=None, ge=0, le=100)
    delinq_2yrs: int | None = Field(default=None, ge=0, le=100)
    open_acc: int | None = Field(default=None, ge=0, le=500)
    total_acc: int | None = Field(default=None, ge=0, le=1_000)
    verification_status: str | None = None
    application_type: str | None = None
    pub_rec: int | None = Field(default=None, ge=0, le=1_000)
    pub_rec_bankruptcies: int | None = Field(default=None, ge=0, le=100)


class PredictionResponse(BaseModel):
    """Default probability and scorecard result for one application."""
    pd: float = Field(ge=0, le=1, description="Predicted probability of default")
    credit_score: int = Field(ge=300, le=850)
    risk_band: Literal["Low", "Medium", "High"]
    top_3_risk_factors: list[str] = Field(max_length=3)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
