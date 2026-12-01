"""API contract and robustness checks: synthetic records, no training data/fits."""

import copy
import importlib
import json
import logging
import shutil

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from serving.schemas import CustomerRequest
from src.data_pipeline import FEATURE_COLUMNS, FeatureCleaner
from src.evaluate import predict_churn_probability
from src.verify_artifact import load_verified_artifact, sha256_file, synthetic_inference_records


api = importlib.import_module("serving.app")


@pytest.fixture(scope="module")
def production_bundle():
    """Only artifacts and handwritten inputs are read, never customer datasets."""
    folder = api.ROOT / "artifacts"
    return load_verified_artifact(folder / "model_pipeline.joblib", folder / "model_metadata.json")


@pytest.fixture
def customer():
    return {**synthetic_inference_records().iloc[0].to_dict(), "customerID": "synthetic-private-id"}


@pytest.fixture
def client(monkeypatch, production_bundle):
    # Most request tests do not repeat artifact-verification coverage. A separate
    # integration test below exercises actual startup through the real loader.
    monkeypatch.setattr(api, "load_verified_artifact", lambda *args: production_bundle)
    with TestClient(api.create_app()) as active:
        yield active


class FixedScorePipeline:
    classes_ = np.array([0, 1])

    def __init__(self, score=0.5, output=None, failure=False):
        self.score = score
        self.output = output
        self.failure = failure
        self.inputs = []

    def predict_proba(self, features):
        self.inputs.append(features.copy(deep=True))
        if self.failure:
            raise RuntimeError("secret-payload /Users/private/person/customer")
        return np.array([[1 - self.score, self.score]]) if self.output is None else self.output

    def predict(self, features):
        pytest.fail("Production decisions must not use predict()")

    def fit(self, *args, **kwargs):
        pytest.fail("Serving must not fit a model")


def test_health_and_successful_response_schema(client, customer, production_bundle):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ready", "model_ready": True, "model": "logistic_balanced", "model_version": "1.0.0"}
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"customerID", "churn_probability_score", "churn_prediction", "churn_label",
                           "decision_threshold", "model_version", "probability_calibrated"}
    assert result["customerID"] == customer["customerID"]
    assert 0 <= result["churn_probability_score"] <= 1
    assert result["decision_threshold"] == production_bundle[1]["threshold"]
    assert result["probability_calibrated"] is False
    assert result["churn_prediction"] == int(result["churn_probability_score"] >= result["decision_threshold"])
    assert result["churn_label"] == ("Yes" if result["churn_prediction"] else "No")


@pytest.mark.parametrize("position", ["below", "equal", "above"])
def test_metadata_driven_threshold_boundaries_and_version(monkeypatch, production_bundle, customer, position):
    metadata = copy.deepcopy(production_bundle[1])
    # Test-only metadata proves serving does not hardcode the production threshold.
    metadata["threshold"] = 0.8123456789012345
    metadata["model_version"] = "test-only-version"
    threshold = metadata["threshold"]
    score = {"below": np.nextafter(threshold, 0), "equal": threshold, "above": np.nextafter(threshold, 1)}[position]
    pipeline = FixedScorePipeline(score)
    monkeypatch.setattr(api, "load_verified_artifact", lambda *args: (pipeline, metadata))
    with TestClient(api.create_app()) as active:
        result = active.post("/predict", json=customer).json()
    assert result["churn_probability_score"] == score
    assert result["churn_prediction"] == int(position != "below")
    assert result["model_version"] == metadata["model_version"]
    assert result["decision_threshold"] == threshold
    assert pipeline.inputs[0].columns.tolist() == FEATURE_COLUMNS
    assert "customerID" not in pipeline.inputs[0]


@pytest.mark.parametrize("identifier", [None, "absent"])
def test_optional_identifier(client, customer, identifier):
    if identifier == "absent":
        customer.pop("customerID")
    else:
        customer["customerID"] = identifier
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    assert response.json()["customerID"] is None


@pytest.mark.parametrize("identifier", ["", "   ", 42, False])
def test_invalid_identifier(client, customer, identifier):
    customer["customerID"] = identifier
    assert client.post("/predict", json=customer).status_code == 422


def test_missing_predictor_is_not_equivalent_to_null(client, customer):
    customer["tenure"] = None
    assert client.post("/predict", json=customer).status_code == 200
    customer.pop("tenure")
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert response.json()["error"]["details"] == [{"field": "body.tenure", "message": "Field is required."}]


def test_all_null_predictors_remain_technically_scoreable(client):
    response = client.post("/predict", json=dict.fromkeys(FEATURE_COLUMNS))
    assert response.status_code == 200
    assert np.isfinite(response.json()["churn_probability_score"])


@pytest.mark.parametrize("tenure", [12, 12.0, "12", "12.0"])
def test_valid_numerical_representations(client, customer, tenure):
    expected = client.post("/predict", json=customer).json()["churn_probability_score"]
    customer.update(tenure=tenure, MonthlyCharges="65.0", TotalCharges="780.0", SeniorCitizen="0.0")
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    assert response.json()["churn_probability_score"] == expected


@pytest.mark.parametrize("field,value", [
    ("tenure", -1), ("tenure", 12.5), ("tenure", True), ("tenure", "12oops"),
    ("MonthlyCharges", -1), ("MonthlyCharges", False), ("MonthlyCharges", ""),
    ("TotalCharges", "NaN"), ("TotalCharges", "not-a-number"),
    ("SeniorCitizen", 2), ("SeniorCitizen", True), ("gender", 1), ("Partner", False),
])
def test_invalid_predictor_values(client, customer, field, value):
    customer[field] = value
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_json_numbers_rejected(client, customer, value):
    customer["MonthlyCharges"] = value
    # Send raw JSON to test server handling, bypassing httpx's client-side ban.
    response = client.post("/predict", content=json.dumps(customer), headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_unrepresentable_integer_rejected_safely(client, customer):
    customer["tenure"] = 10**400
    assert client.post("/predict", json=customer).status_code == 422


def test_zero_tenure_conditional_cleaning_and_missing_categories(client, customer):
    customer.update(tenure=0, TotalCharges=" ", Partner=" ", SeniorCitizen="")
    blank_score = client.post("/predict", json=customer).json()["churn_probability_score"]
    customer.update(TotalCharges=0, Partner=None, SeniorCitizen=None)
    explicit_score = client.post("/predict", json=customer).json()["churn_probability_score"]
    assert blank_score == explicit_score


def test_positive_tenure_missing_total_charges(client, customer):
    customer["TotalCharges"] = None
    response = client.post("/predict", json=customer)
    assert response.status_code == 200


def test_unseen_categories_large_values_and_no_invented_cross_field_rules(client, customer):
    customer.update(tenure=1000, MonthlyCharges=10000.0, TotalCharges="10000000", Contract="Synthetic unseen contract",
                    PhoneService="No", MultipleLines="Yes")
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    assert np.isfinite(response.json()["churn_probability_score"])


@pytest.mark.parametrize("extra", ["Churn", "unexpected_field"])
def test_unexpected_fields_rejected(client, customer, extra):
    customer[extra] = "private-extra-value"
    assert client.post("/predict", json=customer).status_code == 422


def test_batch_and_malformed_json_rejected(client, customer):
    assert client.post("/predict", json=[customer, customer]).status_code == 422
    response = client.post("/predict", content='{"tenure":', headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["details"] == [{"field": "body", "message": "Malformed JSON body."}]


@pytest.mark.parametrize("failure", ["missing", "corrupted", "incompatible"])
def test_actual_artifact_startup_failures_are_unready(tmp_path, failure, customer):
    folder = api.ROOT / "artifacts"
    if failure != "missing":
        for filename in ["model_pipeline.joblib", "model_metadata.json"]:
            shutil.copyfile(folder / filename, tmp_path / filename)
        if failure == "corrupted":
            path = tmp_path / "model_pipeline.joblib"
            path.write_bytes(path.read_bytes() + b"corruption")
        else:
            path = tmp_path / "model_metadata.json"
            metadata = json.loads(path.read_text())
            metadata["model_version"] = "incompatible"
            path.write_text(json.dumps(metadata))
    with TestClient(api.create_app(tmp_path)) as active:
        health = active.get("/health")
        assert health.status_code == 503
        assert health.json() == {"status": "not_ready", "model_ready": False, "model": None, "model_version": None}
        response = active.post("/predict", json=customer)
        assert response.status_code == 503
        assert response.json() == {"error": {"code": "model_unavailable", "message": "The prediction model is not ready."}}
        assert active.post("/predict", json={}).status_code == 422
        assert active.get("/docs").status_code == 200


@pytest.mark.parametrize("output", [
    np.array([[0.5, np.nan]]), np.array([[0.0, np.inf]]), np.array([[-0.2, 1.2]]),
    np.array([[0.1, 0.1]]), np.array([[0.2, 0.3, 0.5]]),
])
def test_invalid_model_outputs_are_controlled_500(monkeypatch, production_bundle, customer, output):
    pipeline = FixedScorePipeline(output=output)
    monkeypatch.setattr(api, "load_verified_artifact", lambda *args: (pipeline, production_bundle[1]))
    with TestClient(api.create_app()) as active:
        response = active.post("/predict", json=customer)
    assert response.status_code == 500
    assert response.json() == {"error": {"code": "inference_error", "message": "A prediction could not be produced."}}


def test_public_errors_and_operational_logs_are_sanitized(monkeypatch, production_bundle, customer, caplog):
    pipeline = FixedScorePipeline(failure=True)
    monkeypatch.setattr(api, "load_verified_artifact", lambda *args: (pipeline, production_bundle[1]))
    caplog.set_level(logging.INFO, logger="telco_api")
    with TestClient(api.create_app()) as active:
        failed = active.post("/predict?customerID=private-query-value", json=customer)
        invalid = active.post("/predict", json={**customer, "TotalCharges": "private-invalid-numeric"})
    assert failed.status_code == 500 and invalid.status_code == 422
    public = failed.text + invalid.text
    logs = "\n".join(record.getMessage() for record in caplog.records if record.name == "telco_api")
    for private in [customer["customerID"], "private-query-value", "private-invalid-numeric", "secret-payload", "/Users/", "Traceback"]:
        assert private not in logs and private not in public
    for event in ["model_startup status=ready", "model_version=1.0.0", "request_completed", "application_ms=", "inference_ms=", "category=RuntimeError", "status=500", "status=422"]:
        assert event in logs


def test_startup_failure_logs_do_not_expose_exception(monkeypatch, customer, caplog):
    def unavailable(*args):
        raise ValueError("sensitive /Users/private/artifact path")
    monkeypatch.setattr(api, "load_verified_artifact", unavailable)
    caplog.set_level(logging.INFO, logger="telco_api")
    with TestClient(api.create_app()) as active:
        response = active.post("/predict", json=customer)
    logs = "\n".join(record.getMessage() for record in caplog.records if record.name == "telco_api")
    assert response.status_code == 503
    assert "category=ValueError" in logs
    assert "sensitive" not in logs and "/Users/" not in logs


def test_real_artifact_integration_one_load_no_fit_no_datasets(monkeypatch, production_bundle, customer):
    folder = api.ROOT / "artifacts"
    hashes = {path: sha256_file(path) for path in [folder / "model_pipeline.joblib", folder / "model_metadata.json"]}
    real_loader = api.load_verified_artifact
    calls = []
    def counted_loader(*args):
        calls.append(args)
        return real_loader(*args)
    def forbidden(*args, **kwargs):
        pytest.fail("Serving must not read datasets, fit parameters or use ordinary predict()")
    monkeypatch.setattr(api, "load_verified_artifact", counted_loader)
    monkeypatch.setattr(pd, "read_csv", forbidden)
    for estimator in [Pipeline, FeatureCleaner, SimpleImputer, StandardScaler, OneHotEncoder, LogisticRegression]:
        monkeypatch.setattr(estimator, "fit", forbidden)
    monkeypatch.setattr(Pipeline, "predict", forbidden)
    application = api.create_app()
    with TestClient(application) as active:
        loaded = application.state.pipeline
        before = joblib.hash(loaded)
        expected = float(predict_churn_probability(production_bundle[0], pd.DataFrame([customer], columns=FEATURE_COLUMNS))[0])
        for _ in range(3):
            response = active.post("/predict", json=customer)
            assert response.status_code == 200
            assert response.json()["churn_probability_score"] == expected
            assert active.get("/health").status_code == 200
        assert joblib.hash(loaded) == before
        assert len(calls) == 1
    assert application.state.pipeline is None
    assert application.state.model_metadata is None
    for path, expected_hash in hashes.items():
        assert sha256_file(path) == expected_hash
    with TestClient(application) as active:
        assert active.get("/health").status_code == 200
    assert len(calls) == 2  # One verified load per separate lifespan.


def test_openapi_swagger_and_feature_contract(client):
    documentation = client.get("/docs")
    assert documentation.status_code == 200 and "swagger-ui" in documentation.text
    response = client.get("/openapi.json")
    assert response.status_code == 200
    contract = response.json()
    assert set(contract["paths"]) == {"/health", "/predict"}
    schema = contract["components"]["schemas"]["CustomerRequest"]
    assert set(schema["required"]) == set(FEATURE_COLUMNS)
    assert set(schema["properties"]) == set(FEATURE_COLUMNS) | {"customerID"}
    assert schema["additionalProperties"] is False
    assert "customerID" not in schema["required"]
    assert "ErrorResponse" in contract["components"]["schemas"]
    assert "500" in contract["paths"]["/predict"]["post"]["responses"]


def test_schema_preserves_numeric_strings_and_genuine_missing_values(customer):
    customer.update(tenure="12.0", TotalCharges=" ", Partner=None)
    request = CustomerRequest.model_validate(customer)
    assert request.tenure == "12.0" and request.TotalCharges == " " and request.Partner is None
