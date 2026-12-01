"""Trusted-artifact loading and dataset-free, fresh-process inference checks.

Run: conda run -n telco-churn python -m src.verify_artifact
SHA-256 detects changes, not authenticity. Only load joblib from trusted sources.
This module never imports training code, reads customer data, or fits anything.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.data_pipeline import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES, FeatureCleaner
from src.evaluate import predict_churn_probability


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_inference_records() -> pd.DataFrame:
    """Handwritten records, not copies or samples of any customer dataset."""
    ordinary = {
        "tenure": 12, "MonthlyCharges": 65.0, "TotalCharges": "780.0",
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    }
    return pd.DataFrame([
        ordinary,
        {**ordinary, "MonthlyCharges": None, "TotalCharges": None, "Partner": None, "SeniorCitizen": None},
        {**ordinary, "tenure": 0, "TotalCharges": " "},
        {**ordinary, "Contract": "Unseen synthetic contract", "MonthlyCharges": 500.0,
         "TotalCharges": "6000", "SeniorCitizen": "1"},
    ], columns=FEATURE_COLUMNS)


def check_pipeline_contract(pipeline: Pipeline, metadata: dict) -> None:
    """Verify the fitted complete pipeline, not just the classifier type."""
    if not isinstance(pipeline, Pipeline) or list(pipeline.named_steps) != ["preprocessor", "classifier"]:
        raise ValueError("Artifact must contain the complete preprocessing/classifier pipeline.")
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(preprocessor, Pipeline) or list(preprocessor.named_steps) != ["cleaner", "columns"]:
        raise ValueError("Artifact preprocessing steps are incompatible.")
    cleaner, columns = preprocessor.named_steps["cleaner"], preprocessor.named_steps["columns"]
    if not isinstance(cleaner, FeatureCleaner) or not isinstance(columns, ColumnTransformer):
        raise ValueError("Artifact cleaning or column transformation is incompatible.")
    if not isinstance(classifier, LogisticRegression):
        raise ValueError("Artifact classifier must be LogisticRegression.")
    check_is_fitted(classifier)
    check_is_fitted(cleaner, "feature_names_in_")
    if cleaner.feature_names_in_.tolist() != FEATURE_COLUMNS or cleaner.n_features_in_ != 19:
        raise ValueError("Artifact raw feature contract differs from the expected ordered 19 predictors.")
    if columns.remainder != "drop":
        raise ValueError("Unexpected input columns must be dropped.")
    fitted_groups = {name: features for name, _, features in columns.transformers_ if name != "remainder"}
    if fitted_groups != {"numerical": NUMERICAL_FEATURES, "categorical": CATEGORICAL_FEATURES}:
        raise ValueError("Artifact column groups differ from the feature contract.")
    numerical = columns.named_transformers_["numerical"]
    categorical = columns.named_transformers_["categorical"]
    if list(numerical.named_steps) != ["imputer", "scaler"] or list(categorical.named_steps) != ["imputer", "encoder"]:
        raise ValueError("Artifact must include the expected imputers, scaler and encoder.")
    if not isinstance(numerical["imputer"], SimpleImputer) or numerical["imputer"].strategy != "median":
        raise ValueError("Numerical imputation must use the training median.")
    if (not isinstance(numerical["scaler"], StandardScaler)
            or not numerical["scaler"].with_mean or not numerical["scaler"].with_std):
        raise ValueError("Logistic Regression requires the accepted numerical scaling.")
    if not isinstance(categorical["imputer"], SimpleImputer) or categorical["imputer"].strategy != "most_frequent":
        raise ValueError("Categorical imputation must use the training mode.")
    encoder = categorical["encoder"]
    if not isinstance(encoder, OneHotEncoder) or encoder.handle_unknown != "ignore" or encoder.sparse_output:
        raise ValueError("Artifact encoder configuration differs from the accepted configuration.")
    actual = json.loads(json.dumps(classifier.get_params(deep=False)))
    if actual != metadata["model_configuration"]["effective_classifier_parameters"]:
        raise ValueError("Artifact classifier parameters differ from metadata.")
    if classifier.class_weight != "balanced" or metadata["model_configuration"]["scale_numeric"] is not True:
        raise ValueError("Artifact must use balanced learning and numerical scaling.")
    if classifier.classes_.tolist() != [0, 1]:
        raise ValueError("Artifact classes must be retained=0 and churned=1.")
    count = len(preprocessor.get_feature_names_out())
    if count != metadata["transformed_feature_count"] or classifier.n_features_in_ != count:
        raise ValueError("Transformed feature dimensions disagree with metadata or classifier.")
    if int(numerical["scaler"].n_samples_seen_) != metadata["training_record_count"]:
        raise ValueError("Scaler fitting record count disagrees with training metadata.")


def load_verified_artifact(artifact_path: Path, metadata_path: Path) -> tuple[Pipeline, dict]:
    """Verify declared compatibility and bytes before trusted joblib loading.

    Metadata is not a signature. Both files must come from a trusted source.
    """
    artifact_path, metadata_path = Path(artifact_path), Path(metadata_path)
    if not artifact_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("Both model_pipeline.joblib and model_metadata.json are required.")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        threshold = metadata["threshold"]
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not np.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("Metadata threshold must be a finite probability threshold.")
        if (metadata["model"] != "logistic_balanced" or metadata["model_version"] != "1.0.0"
                or type(metadata["positive_class"]) is not int or metadata["positive_class"] != 1
                or metadata["decision_rule"] != "probability >= threshold"):
            raise ValueError("Incompatible production model metadata.")
        if (metadata["feature_columns"] != FEATURE_COLUMNS or metadata["raw_predictor_count"] != 19
                or metadata["numerical_features"] != NUMERICAL_FEATURES
                or metadata["categorical_features"] != CATEGORICAL_FEATURES):
            raise ValueError("Incompatible metadata feature contract.")
        configuration = metadata["model_configuration"]
        if (configuration["classifier"] != "LogisticRegression" or configuration["scale_numeric"] is not True
                or configuration["effective_classifier_parameters"]["class_weight"] != "balanced"
                or type(metadata["training_record_count"]) is not int or metadata["training_record_count"] <= 0
                or type(metadata["transformed_feature_count"]) is not int or metadata["transformed_feature_count"] < 19):
            raise ValueError("Incompatible metadata model/preprocessing configuration.")
        if set(metadata["package_versions"]) != {"numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib", "threadpoolctl"}:
            raise ValueError("Artifact dependency metadata is incomplete or incompatible.")
        if platform.python_version() != metadata["python_version"]:
            raise ValueError("Python version is incompatible with the saved artifact.")
        for package, expected in metadata["package_versions"].items():
            if version(package) != expected:
                raise ValueError(f"Package version is incompatible: {package}")
        for relative in ("src/data_pipeline.py", "src/evaluate.py", "src/verify_artifact.py"):
            if sha256_file(ROOT / relative) != metadata["source_sha256"][relative]:
                raise ValueError(f"Artifact runtime source fingerprint mismatch: {relative}")
        if (sha256_file(artifact_path) != metadata["artifact_sha256"]
                or artifact_path.stat().st_size != metadata["artifact_size_bytes"]):
            raise ValueError("Artifact checksum or file-size mismatch; refusing joblib loading.")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Artifact metadata is incomplete or malformed.") from error
    pipeline = joblib.load(artifact_path)
    try:
        check_pipeline_contract(pipeline, metadata)
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Artifact fitted structure or metadata is incompatible.") from error
    return pipeline, metadata


def verify_artifact_inference(artifact_path: Path, metadata_path: Path) -> dict:
    """No data files, fitted-statistic updates or training execution are required."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline, metadata = load_verified_artifact(artifact_path, metadata_path)
        before = joblib.hash(pipeline)
        scores = predict_churn_probability(pipeline, synthetic_inference_records())
        if joblib.hash(pipeline) != before:
            raise ValueError("Inference unexpectedly changed fitted pipeline state.")
    return {
        "status": "passed", "model": metadata["model"], "model_version": metadata["model_version"],
        "artifact_sha256": sha256_file(artifact_path), "checksum_verified_before_loading": True,
        "synthetic_records": len(scores), "probabilities": scores.tolist(),
        "classifications": (scores >= metadata["threshold"]).astype(int).tolist(),
        "threshold": metadata["threshold"], "transformed_feature_count": metadata["transformed_feature_count"],
        "fitted_parameters_unchanged": True, "requires_training_dataset": False,
        "requires_saved_predictions": False, "fitting_performed": False,
        "warnings": [{"category": item.category.__name__, "message": str(item.message)} for item in caught],
        "security_note": "SHA-256 establishes integrity, not authenticity. Only load trusted joblib files.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts/model_pipeline.joblib")
    parser.add_argument("--metadata", type=Path, default=ROOT / "artifacts/model_metadata.json")
    arguments = parser.parse_args()
    print(json.dumps(verify_artifact_inference(arguments.artifact, arguments.metadata), allow_nan=False))


if __name__ == "__main__":
    main()
