"""Focused Phase 7 checks using synthetic customers only.

Run: python -m pytest tests/test_training.py -v
No real IBM test predictors are prepared, transformed or scored by this suite.
"""

import hashlib
import json
from types import SimpleNamespace
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from src.data_pipeline import (
    CATEGORICAL_FEATURES, FEATURE_COLUMNS, IDENTIFIER_COLUMN, TARGET_COLUMN,
    prepare_partition, split_dataset,
)
from src.evaluate import evaluate_predictions, predict_churn_probability
from src import train


@pytest.fixture
def customers():
    """Complete raw fields with enough records for three stratified partitions."""
    count = 40
    data = pd.DataFrame({column: ["Yes", "No"] * (count // 2) for column in CATEGORICAL_FEATURES})
    data["SeniorCitizen"] = [0, 1] * (count // 2)
    data["gender"] = ["Female", "Male"] * (count // 2)
    data["tenure"] = np.arange(count)
    data["MonthlyCharges"] = 20 + np.arange(count) * 2
    data["TotalCharges"] = (data["tenure"] * data["MonthlyCharges"]).astype(str)
    data.loc[0, "TotalCharges"] = " "
    data[IDENTIFIER_COLUMN] = [f"synthetic-{index}" for index in range(count)]
    data[TARGET_COLUMN] = ["No", "Yes"] * (count // 2)
    return data.astype(object)


@pytest.fixture(scope="module")
def model_names():
    return ["dummy_prior", "logistic_unweighted", "logistic_balanced", "forest_unweighted", "forest_balanced"]


def test_complete_independent_pipeline_construction(customers, model_names):
    pipelines = train.build_model_pipelines()
    assert list(pipelines) == model_names
    for name, pipeline in pipelines.items():
        assert list(pipeline.named_steps) == ["preprocessor", "classifier"]
        preprocessor = pipeline.named_steps["preprocessor"]
        assert list(preprocessor.named_steps) == ["cleaner", "columns"]
        numerical = preprocessor.named_steps["columns"].transformers[0][1]
        assert ("scaler" in numerical.named_steps) == name.startswith("logistic_")
        assert not hasattr(preprocessor.named_steps["columns"], "transformers_")
    for component in ("preprocessor", "classifier"):
        assert len({id(pipeline.named_steps[component]) for pipeline in pipelines.values()}) == 5
    cleaners = [pipeline.named_steps["preprocessor"].named_steps["cleaner"] for pipeline in pipelines.values()]
    assert len({id(cleaner) for cleaner in cleaners}) == 5
    columns = [pipeline.named_steps["preprocessor"].named_steps["columns"] for pipeline in pipelines.values()]
    assert len({id(column.transformers[0][1].named_steps["imputer"]) for column in columns}) == 5
    assert len({id(column.transformers[1][1].named_steps["encoder"]) for column in columns}) == 5
    X, y, _ = prepare_partition(customers.iloc[:28])
    pipelines["logistic_unweighted"].fit(X, y)
    assert not hasattr(pipelines["logistic_balanced"].named_steps["preprocessor"].named_steps["columns"], "transformers_")


@pytest.mark.parametrize("family", ["logistic", "forest"])
def test_weighted_pairs_differ_only_in_class_weight(family):
    pipelines = train.build_model_pipelines()
    unweighted = pipelines[f"{family}_unweighted"].named_steps["classifier"].get_params()
    balanced = pipelines[f"{family}_balanced"].named_steps["classifier"].get_params()
    assert unweighted.pop("class_weight") is None
    assert balanced.pop("class_weight") == "balanced"
    assert unweighted == balanced
    assert unweighted["random_state"] == 42
    if family == "forest":
        assert unweighted["n_estimators"] == 300
        assert unweighted["min_samples_leaf"] == 5
        assert unweighted["n_jobs"] == 1
    else:
        assert unweighted["solver"] == "lbfgs" and unweighted["max_iter"] == 2000
        assert unweighted["C"] == 1.0 and unweighted["l1_ratio"] == 0.0


def test_positive_class_extraction_uses_class_label():
    reversed_classes = SimpleNamespace(classes_=np.array([1, 0]),
        predict_proba=lambda features: np.array([[0.2, 0.8], [0.7, 0.3]]))
    np.testing.assert_array_equal(predict_churn_probability(reversed_classes, [1, 2]), [0.2, 0.7])


def test_missing_positive_class_rejected():
    model = SimpleNamespace(classes_=np.array([0]), predict_proba=lambda features: np.ones((2, 1)))
    with pytest.raises(ValueError, match="positive class 1"):
        predict_churn_probability(model, [1, 2])


@pytest.mark.parametrize("bad_probabilities", [
    [[1.1, -0.1], [0.5, 0.5]], [[np.nan, np.nan], [0.5, 0.5]],
    [[0.2, 0.2], [0.4, 0.4]], [[0.5, 0.5]],
])
def test_invalid_classifier_probability_outputs_rejected(bad_probabilities):
    model = SimpleNamespace(classes_=np.array([0, 1]), predict_proba=lambda features: bad_probabilities)
    with pytest.raises(ValueError):
        predict_churn_probability(model, [1, 2])


def test_hand_calculated_metrics_including_brier():
    result = evaluate_predictions([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["precision"] == 1.0
    assert result["recall"] == 0.5
    assert result["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)
    assert result["accuracy"] == 0.75
    # ((0-.1)^2 + (0-.4)^2 + (1-.35)^2 + (1-.8)^2) / 4
    assert result["brier_score"] == pytest.approx(0.158125)
    assert result["confusion_matrix"] == [[2, 0], [1, 1]]


def test_threshold_equality_is_positive():
    result = evaluate_predictions([0, 1], [0.49, 0.5])
    assert result["confusion_matrix"] == [[1, 0], [0, 1]]


def test_no_positive_predictions_is_explicitly_supported():
    result = evaluate_predictions([0, 0, 1, 1], [0.25] * 4)
    assert result["precision"] == result["recall"] == 0
    assert result["average_precision"] == 0.5
    assert result["confusion_matrix"] == [[2, 0], [2, 0]]


@pytest.mark.parametrize("target,probabilities,threshold", [
    ([0, 1], [0.1], 0.5), ([0, 0], [0.1, 0.2], 0.5),
    ([0, 1], [np.nan, 0.8], 0.5), ([0, 1], [-0.1, 0.8], 0.5),
    ([0, 1], [0.1, 1.2], 0.5), ([0, 1], [0.1, 0.8], 1.1),
])
def test_invalid_metric_inputs_rejected(target, probabilities, threshold):
    with pytest.raises(ValueError):
        evaluate_predictions(target, probabilities, threshold)


@pytest.mark.parametrize("name", ["dummy_prior", "logistic_unweighted", "logistic_balanced", "forest_unweighted", "forest_balanced"])
def test_fitted_models_are_reproducible_and_training_only(customers, name):
    training, validation, _ = split_dataset(customers)
    X_train, y_train, _ = prepare_partition(training)
    X_validation, y_validation, _ = prepare_partition(validation)
    # Validation-only values must not enter learned medians or categories.
    X_validation = X_validation.copy()
    X_validation["MonthlyCharges"] = 1000000
    X_validation["Contract"] = "Unseen validation contract"
    pipeline = train.build_model_pipelines()[name]
    repeated = clone(pipeline)
    result, first = train.fit_and_validate(name, pipeline, X_train, y_train, X_validation, y_validation)
    _, second = train.fit_and_validate(name, repeated, X_train, y_train, X_validation, y_validation)
    np.testing.assert_allclose(first, second, rtol=0, atol=1e-12)
    assert np.isfinite(first).all() and ((0 <= first) & (first <= 1)).all()
    preprocessor = pipeline.named_steps["preprocessor"]
    columns = preprocessor.named_steps["columns"]
    numerical = columns.named_transformers_["numerical"]
    assert numerical.named_steps["imputer"].statistics_[1] == X_train["MonthlyCharges"].astype(float).median()
    encoder = columns.named_transformers_["categorical"].named_steps["encoder"]
    assert "Unseen validation contract" not in encoder.categories_[CATEGORICAL_FEATURES.index("Contract")]
    before = joblib.hash(pipeline)
    predict_churn_probability(pipeline, X_validation)
    assert joblib.hash(pipeline) == before
    assert result["training_seconds"] >= 0 and result["validation_prediction_seconds"] >= 0
    assert result["warnings"] == [] and result["converged"]
    # Additional raw metadata cannot reach the classifier.
    extra = X_validation.copy()
    extra[IDENTIFIER_COLUMN] = "not-a-feature"
    extra[TARGET_COLUMN] = "Yes"
    extra["ChurnFlag"] = 999
    extra["Unexpected"] = 1000000
    np.testing.assert_array_equal(first, predict_churn_probability(pipeline, extra))
    assert not any("customerID" in feature or "Churn" in feature or "Unexpected" in feature
                   for feature in preprocessor.get_feature_names_out())


def test_balanced_weights_use_supplied_training_counts():
    weights = train.calculate_class_weights(pd.Series([0, 0, 0, 1]))
    assert weights == {0: 2 / 3, 1: 2}


def test_convergence_warning_is_recorded_and_excludes_candidate(customers, monkeypatch):
    X, y, _ = prepare_partition(customers)
    pipeline = train.build_model_pipelines()["logistic_unweighted"]
    original_fit = pipeline.fit
    def fit_with_warning(features, labels):
        warnings.warn("Synthetic convergence warning", ConvergenceWarning)
        return original_fit(features, labels)
    monkeypatch.setattr(pipeline, "fit", fit_with_warning)
    result, _ = train.fit_and_validate("logistic_unweighted", pipeline, X.iloc[:28], y.iloc[:28], X.iloc[28:], y.iloc[28:])
    assert not result["converged"]
    assert result["warnings"] == [{"category": "ConvergenceWarning", "message": "Synthetic convergence warning"}]


def _synthetic_comparison():
    """Illustrative selection inputs, not experimental performance claims."""
    rows = []
    for name, ap, f1 in [
        ("dummy_prior", 0.25, 0.4), ("logistic_unweighted", 0.645, 0.72),
        ("logistic_balanced", 0.647, 0.70), ("forest_unweighted", 0.65, 0.74),
        ("forest_balanced", 0.64, 0.71),
    ]:
        rows.append({"model": name, "average_precision": ap, "macro_f1": f1,
            "roc_auc": 0.8, "precision": 0.7, "recall": 0.6, "accuracy": 0.8,
            "brier_score": 0.15, "converged": True,
            "training_seconds": 0.1, "validation_prediction_seconds": 0.01})
    return pd.DataFrame(rows)


def test_provisional_selection_ap_tolerance_and_simplicity():
    result = train.recommend_candidate(_synthetic_comparison())
    assert result["model"] == "logistic_unweighted"
    assert result["ap_gap_from_best"] == pytest.approx(0.005)
    assert result["ap_tolerance"] == 0.01
    assert not result["production_model_finalized"] and not result["threshold_optimized"]


def test_ap_gap_above_tolerance_retains_stronger_family():
    table = _synthetic_comparison()
    table.loc[table["model"].eq("forest_unweighted"), "average_precision"] = 0.68
    assert train.recommend_candidate(table)["model"] == "forest_unweighted"


def test_no_candidate_when_learned_models_do_not_beat_dummy():
    table = _synthetic_comparison()
    table.loc[table["model"].eq("dummy_prior"), "average_precision"] = 0.9
    assert train.recommend_candidate(table)["model"] is None


def test_nonconverged_model_not_recommended():
    table = _synthetic_comparison()
    table.loc[table["model"].str.startswith("logistic"), "converged"] = False
    assert train.recommend_candidate(table)["model"] == "forest_unweighted"


def test_weighting_differences_include_brier_with_correct_sign():
    table = _synthetic_comparison()
    difference = train.compare_class_weighting(table).set_index("family")
    for family in ("logistic", "forest"):
        indexed = table.set_index("model")
        for metric in train.COMPARISON_METRICS:
            assert difference.loc[family, f"delta_{metric}"] == pytest.approx(
                indexed.loc[f"{family}_balanced", metric] - indexed.loc[f"{family}_unweighted", metric])


def test_runner_outputs_and_test_partition_guard(customers, tmp_path, monkeypatch):
    """Exercise orchestration offline; fitting/prediction can see only train/val."""
    data_path = tmp_path / "synthetic.csv"
    customers.to_csv(data_path, index=False)
    reference = train.load_dataset(data_path)
    partitions = split_dataset(reference)
    expected = {}
    for name, partition in zip(["training", "validation", "test"], partitions):
        counts = partition[TARGET_COLUMN].map({"No": 0, "Yes": 1}).value_counts().to_dict()
        fingerprint = hashlib.sha256("\n".join(partition[IDENTIFIER_COLUMN]).encode()).hexdigest()
        expected[name] = (len(partition), counts, fingerprint)
    monkeypatch.setattr(train, "EXPECTED_DATASET_SHA256", hashlib.sha256(data_path.read_bytes()).hexdigest())
    monkeypatch.setattr(train, "EXPECTED_PARTITIONS", expected)
    real_prepare = train.prepare_partition
    prepared_ids = []
    def guarded_prepare(data):
        assert not set(data[IDENTIFIER_COLUMN]) & set(partitions[2][IDENTIFIER_COLUMN])
        prepared_ids.append(data[IDENTIFIER_COLUMN].tolist())
        return real_prepare(data)
    monkeypatch.setattr(train, "prepare_partition", guarded_prepare)
    real_fit_validate = train.fit_and_validate
    def guarded_fit_validate(name, pipeline, X_train, y_train, X_validation, y_validation):
        assert X_train.index.tolist() == partitions[0].index.tolist()
        assert X_validation.index.tolist() == partitions[1].index.tolist()
        assert X_train.columns.tolist() == X_validation.columns.tolist() == FEATURE_COLUMNS
        return real_fit_validate(name, pipeline, X_train, y_train, X_validation, y_validation)
    monkeypatch.setattr(train, "fit_and_validate", guarded_fit_validate)
    output = tmp_path / "results"
    pipelines, comparison = train.run_experiments(data_path, output)
    assert len(pipelines) == len(comparison) == 5
    assert prepared_ids == [partition[IDENTIFIER_COLUMN].tolist() for partition in partitions[:2]]
    assert comparison["average_precision"].is_monotonic_decreasing
    # Python float conversion preserves CSV round trips without pandas' deprecated
    # float_precision option.
    saved = pd.read_csv(output / "validation_predictions.csv", converters={name: float for name in pipelines})
    assert saved[IDENTIFIER_COLUMN].tolist() == partitions[1][IDENTIFIER_COLUMN].tolist()
    X_validation, _, _ = real_prepare(partitions[1])
    for name, pipeline in pipelines.items():
        np.testing.assert_array_equal(saved[name].to_numpy(), predict_churn_probability(pipeline, X_validation))
    metadata_text = (output / "training_run.json").read_text()
    assert str(tmp_path) not in metadata_text and str(train.ROOT) not in metadata_text
    metadata = json.loads(metadata_text)
    assert metadata["provenance"]["dataset_sha256"] == train.EXPECTED_DATASET_SHA256
    assert not metadata["safeguards"]["test_predictors_prepared"]
    assert metadata["evaluation"]["threshold"] == 0.5
    assert metadata["environment"]["python"]
    for result in metadata["validation_results"]:
        assert result["average_precision"] == comparison.set_index("model").loc[result["model"], "average_precision"]
    assert (output / "validation_comparison.csv").is_file()
    assert (output / "class_weight_comparison.csv").is_file()
    figures = sorted((output / "figures").glob("*.png"))
    assert len(figures) == 3
    for path in figures:
        with Image.open(path) as figure:
            assert all(abs(value - 300) < 0.1 for value in figure.info["dpi"])
    assert not list(output.rglob("*.joblib"))
    # Reference mismatch must stop before preparing/fitting any model.
    monkeypatch.setattr(train, "EXPECTED_DATASET_SHA256", "wrong-fingerprint")
    with pytest.raises(ValueError, match="Dataset fingerprint"):
        train.run_experiments(data_path, tmp_path / "should-not-exist")
    assert not (tmp_path / "should-not-exist").exists()
