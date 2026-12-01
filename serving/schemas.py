"""Strict transport schemas; predictor-value rules come from the shared pipeline."""

from typing import Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr, field_validator, model_validator

from src.data_pipeline import FEATURE_COLUMNS, validate_features


NumericInput = StrictInt | StrictFloat | StrictStr | None


class CustomerRequest(BaseModel):
    """All 19 predictor keys are required; explicit null values are allowed.

    Numeric strings follow shared preprocessing rules. Empty categorical strings
    mean missing, and unseen string categories are accepted. All-null records
    contain little customer-specific information and may give unreliable scores.
    No historical upper bounds or additional cross-field business rules apply.
    """

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    tenure: NumericInput = Field(description="Nonnegative whole-number months when present; numeric strings accepted.")
    MonthlyCharges: NumericInput = Field(description="Finite nonnegative number or numeric string; blank strings rejected.")
    TotalCharges: NumericInput = Field(description="Finite nonnegative number or numeric string; blank means missing.")
    gender: StrictStr | None
    SeniorCitizen: NumericInput = Field(description="Numeric 0/1 representations, null or blank; booleans rejected.")
    Partner: StrictStr | None
    Dependents: StrictStr | None
    PhoneService: StrictStr | None
    MultipleLines: StrictStr | None
    InternetService: StrictStr | None
    OnlineSecurity: StrictStr | None
    OnlineBackup: StrictStr | None
    DeviceProtection: StrictStr | None
    TechSupport: StrictStr | None
    StreamingTV: StrictStr | None
    StreamingMovies: StrictStr | None
    Contract: StrictStr | None
    PaperlessBilling: StrictStr | None
    PaymentMethod: StrictStr | None
    customerID: StrictStr | None = Field(default=None, description="Optional traceability only; never a model predictor.")

    @field_validator("customerID")
    @classmethod
    def nonblank_identifier(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("customerID must be nonblank when supplied.")
        return value

    @model_validator(mode="after")
    def validate_predictors(self) -> Self:
        # Validate, but do not clean, impute or coerce the original predictors.
        values = self.model_dump(exclude={"customerID"})
        try:
            validate_features(pd.DataFrame([values], columns=FEATURE_COLUMNS, dtype=object))
        except (ValueError, TypeError, OverflowError):
            # Shared validation errors contain offending values. Do not propagate
            # those values into public errors or log records.
            raise ValueError("Predictors must satisfy the documented numerical and categorical rules.") from None
        return self


class PredictionResponse(BaseModel):
    """Scores are uncalibrated estimates, not verified real-world churn risks."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    customerID: str | None
    churn_probability_score: float = Field(ge=0, le=1, description="Uncalibrated class-weighted churn probability score.")
    churn_prediction: Literal[0, 1]
    churn_label: Literal["No", "Yes"]
    decision_threshold: float = Field(ge=0, le=1)
    model_version: str
    probability_calibrated: Literal[False] = False


class HealthResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    model_ready: bool
    model: str | None
    model_version: str | None


class ErrorDetail(BaseModel):
    field: str
    message: str


class ErrorInformation(BaseModel):
    code: str
    message: str
    details: list[ErrorDetail] | None = None


class ErrorResponse(BaseModel):
    error: ErrorInformation
