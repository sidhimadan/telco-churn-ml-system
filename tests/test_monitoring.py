"""Focused monitoring tests: synthetic windows, temporary outputs, no fitting."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import monitoring.drift_check as monitoring
from src.data_pipeline import FEATURE_COLUMNS, FeatureCleaner, clean_features
from src.verify_artifact import load_verified_artifact, sha256_file, synthetic_inference_records


class SyntheticScores:
    classes_ = np.array([0, 1])

    def __init__(self, scores=None):
        self.scores = scores
        self.received_counts = []

    def predict_proba(self, features):
        self.received_counts.append(len(features))
        scores = np.full(len(features), .4) if self.scores is None else np.asarray(self.scores)
        return np.column_stack([1 - scores, scores])


@pytest.fixture
def training():
    ordinary = synthetic_inference_records().iloc[0].to_dict()
    frame = pd.DataFrame([ordinary.copy() for _ in range(1200)], columns=FEATURE_COLUMNS, dtype=object)
    frame["tenure"] = np.arange(1200) % 73
    frame["MonthlyCharges"] = np.linspace(20, 120, 1200)
    frame["TotalCharges"] = frame["tenure"] * frame["MonthlyCharges"]
    frame["Contract"] = np.where(np.arange(1200) % 2 == 0, "Month-to-month", "Two year")
    return frame


@pytest.fixture
def metadata(training):
    metadata = json.loads((monitoring.ROOT / "artifacts/model_metadata.json").read_text())
    metadata["training_record_count"] = len(training)
    return metadata


@pytest.fixture
def reference(training, metadata):
    return monitoring.build_reference(training, SyntheticScores(), metadata)


def test_psi_identical_shifted_and_hand_calculated_smoothing():
    assert monitoring.calculate_psi([.2, .8], [.2, .8]) == 0
    assert monitoring.calculate_psi([.2, .8], [.8, .2]) > .25
    left = (np.array([1., 0.]) + 1e-6) / (1 + 2e-6)
    right = (np.array([0., 1.]) + 1e-6) / (1 + 2e-6)
    assert monitoring.calculate_psi([1, 0], [0, 1]) == pytest.approx(np.sum((right - left) * np.log(right / left)))
    assert np.isfinite(monitoring.calculate_psi([1, 0, 0], [0, .5, .5]))


@pytest.mark.parametrize("left,right", [([], []), ([0, 0], [1, 0]), ([1], [1, 0]), ([-1, 2], [1, 0]), ([np.nan], [1])])
def test_invalid_psi_inputs(left, right):
    with pytest.raises(ValueError):
        monitoring.calculate_psi(left, right)


def test_fixed_bins_duplicate_quantiles_and_open_outer_boundaries():
    bins = monitoring.build_numerical_bins(pd.Series([1] * 90 + [2] * 10))
    original = json.loads(json.dumps(bins))
    assert len(bins["cut_points"]) == len(set(bins["cut_points"]))
    observed = monitoring._distribution(pd.Series([-100, 1, 10000, np.nan]), bins)
    assert sum(observed["counts"]) == 4
    assert observed["counts"][0] >= 2 and observed["counts"][-2] >= 1
    assert observed["counts"][-1] == 1
    assert bins == original


def test_constant_bins_distinguish_below_equal_above_missing():
    bins = monitoring.build_numerical_bins(pd.Series([5, 5, 5]))
    assert monitoring._distribution(pd.Series([4, 5, 6, np.nan]), bins)["counts"] == [1, 1, 1, 1]
    with pytest.raises(ValueError):
        monitoring.build_numerical_bins(pd.Series([np.nan]))


def test_categorical_missing_and_unseen_are_never_discarded():
    definition = {"kind": "categorical", "categories": ["No", "Yes"]}
    distribution = monitoring._distribution(pd.Series(["Yes", None, "Novel", "No"]), definition)
    assert distribution["counts"] == [1, 1, 1, 1]
    assert sum(distribution["proportions"]) == 1


@pytest.mark.parametrize("value,warning,critical,strict,expected", [
    (.099999, .1, .25, False, "stable"), (.1, .1, .25, False, "warning"),
    (.25, .1, .25, False, "critical"), (5, 5, 10, False, "warning"),
    (10, 5, 10, False, "critical"), (.01, .01, .05, False, "warning"),
    (.05, .01, .05, False, "critical"), (450, 450, 750, True, "stable"),
    (750, 450, 750, True, "warning"), (750.001, 450, 750, True, "critical"),
    (.01, .01, .05, True, "stable"), (.05, .01, .05, True, "warning"),
    (.050001, .01, .05, True, "critical"), (None, .1, .25, False, "unavailable"),
])
def test_exact_alert_boundaries(value, warning, critical, strict, expected):
    assert monitoring.alert_severity(value, warning, critical, strict=strict) == expected


def test_scenarios_reproducible_disjoint_and_original_unchanged(training):
    before = training.copy(deep=True)
    first, descriptions = monitoring.make_monitoring_scenarios(training)
    second, second_descriptions = monitoring.make_monitoring_scenarios(training)
    pd.testing.assert_frame_equal(training, before)
    assert descriptions == second_descriptions
    for name in first:
        assert len(first[name]) == 1000
        pd.testing.assert_frame_equal(first[name], second[name])
    assert first["A"].index.is_unique
    assert first["C"]["Contract"].eq("Month-to-month").sum() == 700
    a, d = first["A"].astype(object), first["D"]
    differences = ~(a.eq(d) | (a.isna() & d.isna()))
    assert differences.any(axis=1).sum() == 400
    assert (differences.sum(axis=1) <= 1).all()
    assert descriptions["D"]["distinct_modified_records"] == 400
    for feature in ["MonthlyCharges", "TotalCharges"]:
        np.testing.assert_allclose(first["B"][feature].astype(float), first["A"][feature].astype(float) * 1.25)


def test_injected_and_preexisting_missingness_are_distinct(training):
    training["TotalCharges"] = None
    scenarios, descriptions = monitoring.make_monitoring_scenarios(training)
    injection = descriptions["D"]["injections"][1]
    assert injection["assigned_records"] == 100
    assert injection["preexisting_missing_in_group"] == 100
    assert injection["new_missing_records"] == 0
    assert scenarios["B"]["TotalCharges"].isna().all()


def test_reference_and_quality_separate_raw_cleaned_and_unseen(training, metadata):
    training.loc[0, "tenure"] = 0
    training["TotalCharges"] = training["TotalCharges"].astype(object)
    training.loc[0, "TotalCharges"] = " "
    original = training.copy(deep=True)
    reference = monitoring.build_reference(training, SyntheticScores(), metadata)
    assert reference["features"]["TotalCharges"]["raw_missing_count"] == 1
    assert reference["features"]["TotalCharges"]["cleaned_missing_count"] == 0
    assert reference["conditional_totalcharges_fills"] == 1
    scenarios, _ = monitoring.make_monitoring_scenarios(training)
    result = monitoring.evaluate_window(scenarios["D"], reference, SyntheticScores(), metadata,
                                        ks_reference=clean_features(training))
    assert result["features"]["Contract"]["unseen_count"] == 50
    assert result["features"]["Contract"]["unseen_candidate_severity"] == "critical"
    assert result["features"]["MonthlyCharges"]["raw_missing_count"] == 100
    assert result["features"]["MonthlyCharges"]["missing_candidate_severity"] == "critical"
    assert result["features"]["MonthlyCharges"]["observed_value_psi"] is not None
    assert "pvalue" not in str(result)
    pd.testing.assert_frame_equal(training, original)


def test_invalid_records_excluded_and_small_window_not_stable(training, metadata, reference):
    features = training.iloc[:6].copy(deep=True).astype(object)
    features.loc[1, "tenure"] = -1
    features.loc[2, "tenure"] = 1.5
    features.loc[3, "MonthlyCharges"] = True
    features.loc[4, "TotalCharges"] = "malformed"
    model = SyntheticScores()
    result = monitoring.evaluate_window(features, reference, model, metadata, ks_reference=clean_features(training))
    assert result["attempted_records"] == 6 and result["invalid_records"] == 4
    assert result["scored_records"] == 2 and model.received_counts == [2]
    assert result["status"] == result["candidate_severity"] == "insufficient_evidence"


def test_all_invalid_missing_schema_and_empty_windows_never_score(training, metadata, reference):
    model = SyntheticScores()
    invalid = training.iloc[:5].copy()
    invalid["tenure"] = -1
    for features, status in [(invalid, "insufficient_evidence"), (training.drop(columns="tenure"), "unavailable"), (training.iloc[:0], "insufficient_evidence")]:
        result = monitoring.evaluate_window(features, reference, model, metadata, ks_reference=clean_features(training))
        assert result["status"] == status and result["scored_records"] == 0
    assert model.received_counts == []


@pytest.mark.parametrize("invalid_count,severity", [(0, "stable"), (1, "warning"), (12, "critical")])
def test_invalid_rate_zero_positive_and_one_percent(training, metadata, reference, invalid_count, severity):
    features = training.copy(deep=True)
    if invalid_count:
        features.loc[features.index[:invalid_count], "tenure"] = -1
    model = SyntheticScores()
    result = monitoring.evaluate_window(features, reference, model, metadata, ks_reference=clean_features(training))
    assert result["invalid_candidate_severity"] == severity
    assert model.received_counts == [len(features) - invalid_count]


def test_missing_observed_values_have_no_ks_or_observed_psi(training, metadata, reference):
    features = training.iloc[:1000].copy()
    features["MonthlyCharges"] = np.nan
    result = monitoring.evaluate_window(features, reference, SyntheticScores(), metadata, ks_reference=clean_features(training))
    monthly = result["features"]["MonthlyCharges"]
    assert monthly["ks_statistic"] is None and monthly["observed_value_psi"] is None
    assert monthly["observed_status"] == "insufficient_evidence"
    assert monthly["candidate_severity"] == "critical"


def test_metadata_threshold_equality_without_rounding(training, metadata, reference):
    metadata["threshold"] = .4
    scores = [.399999999999, .4, .400000000001]
    model = SyntheticScores(scores)
    result = monitoring.evaluate_window(training.iloc[:3], reference, model, metadata, ks_reference=clean_features(training))
    assert result["predictions"]["flagged_count"] == 2
    assert result["predictions"]["threshold"] == .4


def test_system_rules_samples_strict_boundaries_immediate_and_context():
    base = {"attempts": 1000, "successes": 1000, "p95_ms": 450, "p99_ms": 600,
            "failure_rate": .01, "concurrency": 5, "model_ready": True, "artifact_integrity": True}
    result = monitoring.evaluate_system_health(base)
    assert result["candidate_severity"] == "stable"
    assert monitoring.evaluate_system_health({**base, "failure_rate": 0, "http_422_count": 50})["checks"]["failure_rate"] == "stable"
    result = monitoring.evaluate_system_health({**base, "p95_ms": 750, "p99_ms": 1000, "failure_rate": .05})
    assert result["candidate_severity"] == "warning"
    result = monitoring.evaluate_system_health({**base, "successes": 999, "model_ready": False, "concurrency": 10})
    assert result["checks"]["p95_ms"] == "insufficient_evidence"
    assert result["immediate_escalation_reasons"] == ["model_ready"]
    assert not result["comparable_to_concurrency_5"]


def test_training_only_preparation_and_provenance_guard(monkeypatch, training, metadata, tmp_path):
    labelled = training.copy()
    labelled["customerID"] = [f"synthetic-{index}" for index in range(len(training))]
    labelled["Churn"] = "No"
    path = tmp_path / "synthetic.csv"
    path.write_bytes(b"synthetic provenance only")
    expected = metadata["training_provenance"]
    expected["dataset_sha256"] = sha256_file(path)
    expected["partitions"]["training"]["records"] = len(training)
    expected["partitions"]["training"]["ordered_customer_id_sha256"] = hashlib.sha256("\n".join(labelled["customerID"]).encode()).hexdigest()
    monkeypatch.setattr(monitoring, "load_dataset", lambda _: labelled)
    monkeypatch.setattr(monitoring, "split_dataset", lambda _: (labelled, object(), object()))
    original_prepare = monitoring.prepare_partition
    seen = []
    def only_training(frame):
        assert frame is labelled
        seen.append(len(frame))
        return original_prepare(frame)
    monkeypatch.setattr(monitoring, "prepare_partition", only_training)
    result = monitoring.load_training_population(path, metadata)
    assert seen == [len(training)] and result.columns.tolist() == FEATURE_COLUMNS
    expected["partitions"]["training"]["ordered_customer_id_sha256"] = "wrong"
    with pytest.raises(ValueError, match="membership"):
        monitoring.load_training_population(path, metadata)
    expected["dataset_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Dataset fingerprint"):
        monitoring.load_training_population(path, metadata)


def test_accepted_artifact_no_fitting_or_state_modification(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Monitoring must never fit any estimator.")
    for estimator in [Pipeline, FeatureCleaner, SimpleImputer, StandardScaler, OneHotEncoder, LogisticRegression]:
        monkeypatch.setattr(estimator, "fit", forbidden)
    artifact = monitoring.ROOT / "artifacts/model_pipeline.joblib"
    checksum = sha256_file(artifact)
    pipeline, metadata = load_verified_artifact(artifact, monitoring.ROOT / "artifacts/model_metadata.json")
    before = joblib.hash(pipeline)
    features = synthetic_inference_records()
    local_metadata = {**metadata, "training_record_count": len(features)}
    monitoring.build_reference(features, pipeline, local_metadata)
    assert joblib.hash(pipeline) == before
    assert sha256_file(artifact) == checksum


def test_output_overwrite_guard(tmp_path):
    (tmp_path / "monitoring_reference.json").write_text("preserve")
    with pytest.raises(FileExistsError):
        monitoring.run_monitoring_demo(tmp_path)
    assert (tmp_path / "monitoring_reference.json").read_text() == "preserve"
