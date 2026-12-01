"""Single-record inference through the already fitted complete model pipeline."""

import logging
from time import perf_counter

import pandas as pd
from sklearn.pipeline import Pipeline

from serving.schemas import CustomerRequest, PredictionResponse
from src.evaluate import predict_churn_probability


LOGGER = logging.getLogger("telco_api")


def request_to_features(customer: CustomerRequest, feature_columns: list[str]) -> pd.DataFrame:
    values = customer.model_dump(exclude={"customerID"})
    return pd.DataFrame([values], columns=feature_columns, dtype=object)


def predict_customer(customer: CustomerRequest, pipeline: Pipeline, metadata: dict) -> PredictionResponse:
    """Never use predict(): metadata owns the full-precision production threshold."""
    started = perf_counter()
    try:
        features = request_to_features(customer, metadata["feature_columns"])
        score = float(predict_churn_probability(pipeline, features)[0])
        threshold = float(metadata["threshold"])
        prediction = int(score >= threshold)
        return PredictionResponse(
            customerID=customer.customerID, churn_probability_score=score,
            churn_prediction=prediction, churn_label="Yes" if prediction else "No",
            decision_threshold=threshold, model_version=metadata["model_version"],
            probability_calibrated=False,
        )
    finally:
        # Excludes HTTP transport and request-schema validation. Not an API benchmark.
        LOGGER.info("inference_completed inference_ms=%.3f", (perf_counter() - started) * 1000)
