"""Phase 9 safeguards using synthetic customers and temporary artifacts only."""

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

import src.final_evaluation as final
import src.verify_artifact as verifier
from src.data_pipeline import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES, prepare_partition, split_dataset
from src.evaluate import predict_churn_probability
from src.train import build_model_pipelines, calculate_class_weights


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch):
    """Generate a small accepted-run analogue; never load the IBM dataset."""
    records = pd.concat([verifier.synthetic_inference_records().iloc[[0]]] * 60, ignore_index=True)
    records["tenure"] = np.arange(60)
    records["MonthlyCharges"] = 25 + np.arange(60) % 15
    records["TotalCharges"] = (records.tenure * records.MonthlyCharges).astype(str)
    records["Partner"] = ["No", "Yes"] * 30
    records["SeniorCitizen"] = [0, 1] * 30
    records["customerID"] = [f"synthetic-{number}" for number in range(60)]
    records["Churn"] = ["No", "Yes"] * 30
    data_path = tmp_path / "synthetic.csv"
    records.to_csv(data_path, index=False)
    partitions = split_dataset(records)
    X_train, y_train, _ = prepare_partition(partitions[0])
    X_validation, y_validation, ids = prepare_partition(partitions[1])
    pipeline = build_model_pipelines()["logistic_balanced"].fit(X_train, y_train)
    scores = predict_churn_probability(pipeline, X_validation)
    selected = json.loads((final.ROOT / "results/selected_configuration.json").read_text())
    training = json.loads((final.ROOT / "results/training_run.json").read_text())
    provenance = {"dataset_file": data_path.name, "dataset_sha256": verifier.sha256_file(data_path), "partitions": {}}
    for name, partition in zip(["training", "validation", "test"], partitions):
        counts = partition.Churn.map({"No": 0, "Yes": 1}).value_counts()
        provenance["partitions"][name] = {
            "records": len(partition), "class_counts": {str(label): int(count) for label, count in counts.items()},
            "ordered_customer_id_sha256": hashlib.sha256("\n".join(partition.customerID).encode()).hexdigest(),
        }
    training["provenance"] = provenance
    training["balanced_class_weights"] = {str(label): value for label, value in calculate_class_weights(y_train).items()}
    selected["training_provenance"] = provenance
    selected["validation_operating_point"] = final.evaluate_operating_points(y_validation, scores, selected).iloc[0].to_dict()
    results = tmp_path / "results"
    results.mkdir()
    saved = pd.DataFrame({"customerID": ids.to_numpy(), "churn_true": y_validation.to_numpy(), "logistic_balanced": scores})
    saved.to_csv(results / "validation_predictions.csv", index=False)
    (results / "training_run.json").write_text(json.dumps(training))
    selected["input_sha256"] = {f"results/{name}": verifier.sha256_file(results / name)
                                for name in ["validation_predictions.csv", "training_run.json"]}
    (results / "selected_configuration.json").write_text(json.dumps(selected))
    for name in ["validation_comparison.csv", "class_weight_comparison.csv", "threshold_search.csv", "threshold_comparison.csv", "cost_sensitivity.csv"]:
        (results / name).write_text("synthetic_reference\n")
    monkeypatch.setattr(final, "ACCEPTED_SELECTION_SHA256", verifier.sha256_file(results / "selected_configuration.json"))
    monkeypatch.setattr(final, "verify_experiment_data", lambda path, parts: provenance)
    return SimpleNamespace(results=results, data_path=data_path, partitions=partitions, selected=selected,
                           training=training, pipeline=pipeline, X_train=X_train, X_validation=X_validation,
                           y_validation=y_validation, ids=ids, scores=scores, saved=saved)


def artifact_metadata(run):
    return {
        "model": run.selected["model"], "model_version": "1.0.0", "threshold": run.selected["threshold"],
        "positive_class": 1, "decision_rule": "probability >= threshold", "raw_predictor_count": 19,
        "feature_columns": FEATURE_COLUMNS, "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "model_configuration": run.selected["model_configuration"],
        "transformed_feature_count": len(run.pipeline["preprocessor"].get_feature_names_out()),
        "training_record_count": len(run.X_train), "python_version": run.selected["python_version"],
        "package_versions": run.selected["package_versions"],
        "source_sha256": {f"src/{name}": verifier.sha256_file(final.ROOT / "src" / name)
                          for name in ["data_pipeline.py", "evaluate.py", "verify_artifact.py"]},
    }


@pytest.fixture
def serialized(synthetic_run, tmp_path):
    folder = tmp_path / "staging"
    metadata = final.serialize_evaluated_pipeline(synthetic_run.pipeline, artifact_metadata(synthetic_run), folder)
    return folder / "model_pipeline.joblib", folder / "model_metadata.json", metadata


def test_locked_configuration_and_full_precision(synthetic_run):
    selected, _ = final.load_locked_configuration(synthetic_run.results / "selected_configuration.json", synthetic_run.results / "training_run.json")
    assert selected["threshold"] == synthetic_run.selected["threshold"]
    assert repr(selected["threshold"]) == "0.3740078870345785"
    assert selected["model_configuration"]["scale_numeric"] is True
    assert final.reconstruct_selected_pipeline(selected, synthetic_run.training)["classifier"].class_weight == "balanced"


def test_changed_selection_record_rejected(synthetic_run):
    path = synthetic_run.results / "selected_configuration.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="selection fingerprint"):
        final.load_locked_configuration(path, synthetic_run.results / "training_run.json")


def test_missing_configuration_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="selection and training"):
        final.load_locked_configuration(tmp_path / "missing.json", tmp_path / "missing2.json")


def test_changed_saved_predictions_rejected(synthetic_run):
    path = synthetic_run.results / "validation_predictions.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="input fingerprint"):
        final.load_locked_configuration(synthetic_run.results / "selected_configuration.json", synthetic_run.results / "training_run.json")


def test_reconstructed_parameter_mismatch_rejected(synthetic_run):
    selected = copy.deepcopy(synthetic_run.selected)
    selected["model_configuration"]["effective_classifier_parameters"]["C"] = 2.0
    with pytest.raises(ValueError, match="model parameters"):
        final.reconstruct_selected_pipeline(selected, synthetic_run.training)


def test_provenance_and_class_weight_check(synthetic_run):
    run = synthetic_run
    actual = final.verify_run_provenance(run.selected, run.training, run.results, run.data_path, run.partitions)
    assert actual["status"] == "passed"
    run.training["balanced_class_weights"]["1"] += 0.01
    with pytest.raises(ValueError, match="class weights"):
        final.verify_run_provenance(run.selected, run.training, run.results, run.data_path, run.partitions)


def test_incompatible_environment_rejected(synthetic_run, monkeypatch):
    monkeypatch.setattr(final, "version", lambda package: "incompatible")
    run = synthetic_run
    with pytest.raises(ValueError, match="Package version"):
        final.verify_run_provenance(run.selected, run.training, run.results, run.data_path, run.partitions)


def test_validation_alignment_and_probability_agreement(synthetic_run):
    run = synthetic_run
    report = final.verify_validation_reproduction(run.ids, run.y_validation, run.scores,
                                                  run.saved.iloc[::-1], run.selected)
    assert report["maximum_absolute_probability_difference"] == 0
    assert report["mean_absolute_probability_difference"] == 0
    assert report["classifications_changed"] == 0
    assert report["rtol"] == 0 and report["atol"] == 1e-12


@pytest.mark.parametrize("fault", ["labels", "ids", "probabilities"])
def test_validation_reproduction_rejects_mismatches(synthetic_run, fault):
    run = synthetic_run
    saved = run.saved.copy()
    probabilities = run.scores.copy()
    if fault == "labels":
        saved.loc[0, "churn_true"] = 1 - saved.loc[0, "churn_true"]
    elif fault == "ids":
        saved.loc[0, "customerID"] = "different-customer"
    else:
        probabilities[0] += 1e-7
    with pytest.raises(ValueError, match="Validation reproduction failed"):
        final.verify_validation_reproduction(run.ids, run.y_validation, probabilities, saved, run.selected)


def test_boundary_decision_change_rejected_despite_tiny_difference(synthetic_run):
    run = synthetic_run
    selected = copy.deepcopy(run.selected)
    saved = run.saved.copy()
    saved.loc[0, "logistic_balanced"] = selected["threshold"]
    probabilities = saved.logistic_balanced.to_numpy().copy()
    probabilities[0] = np.nextafter(selected["threshold"], 0)
    assert abs(probabilities[0] - selected["threshold"]) < 1e-12
    with pytest.raises(ValueError, match="classifications changed"):
        final.verify_validation_reproduction(run.ids, run.y_validation, probabilities, saved, selected)


def test_accepted_confusion_counts_are_required(synthetic_run):
    run = synthetic_run
    run.selected["validation_operating_point"]["fp"] += 1
    with pytest.raises(ValueError, match="accepted fp"):
        final.verify_validation_reproduction(run.ids, run.y_validation, run.scores, run.saved, run.selected)


def test_failed_gate_prevents_test_preparation_and_serialization(synthetic_run, monkeypatch, tmp_path):
    run = synthetic_run
    prepared = []
    def guarded_prepare(partition):
        assert set(partition.customerID) != set(run.partitions[2].customerID), "Test preparation crossed failed gate"
        prepared.append(partition)
        return prepare_partition(partition)
    def fail_gate(*args, **kwargs):
        raise ValueError("Validation reproduction failed: synthetic gate failure")
    def forbidden_serialization(*args, **kwargs):
        pytest.fail("Serialization must not occur after a failed gate")
    monkeypatch.setattr(final, "prepare_partition", guarded_prepare)
    monkeypatch.setattr(final, "verify_validation_reproduction", fail_gate)
    monkeypatch.setattr(final, "serialize_evaluated_pipeline", forbidden_serialization)
    with pytest.raises(ValueError, match="synthetic gate failure"):
        final.run_final_evaluation(run.data_path, run.results, tmp_path / "artifacts")
    assert len(prepared) == 2
    assert not (run.results / "test_predictions.csv").exists()
    assert not (tmp_path / "artifacts/model_pipeline.joblib").exists()


def test_serialization_and_inference_never_refit(synthetic_run, tmp_path, monkeypatch):
    run = synthetic_run
    def forbidden_fit(*args, **kwargs):
        pytest.fail("No additional fit is permitted for serialization or inference")
    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)
    folder = tmp_path / "artifact"
    metadata = final.serialize_evaluated_pipeline(run.pipeline, artifact_metadata(run), folder)
    restored, read_metadata = verifier.load_verified_artifact(folder / "model_pipeline.joblib", folder / "model_metadata.json")
    report = final._verify_round_trip(run.pipeline, restored, {"synthetic": verifier.synthetic_inference_records()}, metadata["threshold"])
    assert report["synthetic"]["maximum_absolute_probability_difference"] == 0
    assert report["synthetic"]["classifications_changed"] == 0
    assert read_metadata["threshold"] == run.selected["threshold"]
    assert metadata["artifact_size_bytes"] > 0


def test_checksum_mismatch_rejected_before_joblib_loading(serialized, monkeypatch):
    artifact, metadata, _ = serialized
    artifact.write_bytes(artifact.read_bytes() + b"corrupted")
    monkeypatch.setattr(verifier.joblib, "load", lambda path: pytest.fail("Do not load corrupt artifacts"))
    with pytest.raises(ValueError, match="checksum or file-size"):
        verifier.load_verified_artifact(artifact, metadata)


@pytest.mark.parametrize("fault", ["threshold", "features", "parameters", "version"])
def test_artifact_metadata_inconsistency_rejected(serialized, fault):
    artifact, metadata_path, metadata = serialized
    if fault == "threshold":
        metadata["threshold"] = float("nan")
    elif fault == "features":
        metadata["feature_columns"] = metadata["feature_columns"][::-1]
    elif fault == "parameters":
        metadata["model_configuration"]["effective_classifier_parameters"]["C"] = 7.0
    else:
        metadata["model_version"] = "different-version"
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        verifier.load_verified_artifact(artifact, metadata_path)


def test_missing_artifact_has_meaningful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Both model_pipeline"):
        verifier.load_verified_artifact(tmp_path / "missing.joblib", tmp_path / "missing.json")


def test_predefined_operating_points_share_ranking_metrics(synthetic_run):
    run = synthetic_run
    points = final.evaluate_operating_points(run.y_validation, run.scores, run.selected)
    assert points.threshold.tolist() == [run.selected["threshold"], 0.5]
    for metric in ["average_precision", "roc_auc", "brier_score"]:
        assert points[metric].nunique() == 1
    for _, point in points.iterrows():
        assert point.total_cost_inr == point.fp * 100 + point.fn * 500


def test_failed_fresh_verification_does_not_publish(synthetic_run, monkeypatch, tmp_path):
    monkeypatch.setattr(final.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="synthetic failure"))
    run = synthetic_run
    with pytest.raises(ValueError, match="Fresh-process artifact verification failed"):
        final.run_final_evaluation(run.data_path, run.results, tmp_path / "artifacts")
    assert not (tmp_path / "artifacts/model_pipeline.joblib").exists()
    assert not (tmp_path / "artifacts/model_metadata.json").exists()
    assert not (run.results / "final_test_metrics.json").exists()


def test_publication_rolls_back_partial_copy(tmp_path, monkeypatch):
    source1, source2 = tmp_path / "stage1", tmp_path / "stage2"
    source1.write_bytes(b"first")
    source2.write_bytes(b"second")
    destination1, destination2 = tmp_path / "output1", tmp_path / "output2"
    original_open = Path.open
    def fail_second(path, *args, **kwargs):
        if path == destination2:
            raise OSError("synthetic publication failure")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", fail_second)
    with pytest.raises(OSError, match="publication failure"):
        final._publish_staged_files([(source1, destination1), (source2, destination2)])
    assert not destination1.exists() and not destination2.exists()


def test_successful_end_to_end_one_fit_and_fresh_process(synthetic_run, monkeypatch, tmp_path):
    run = synthetic_run
    original_fit = Pipeline.fit
    fitted = []
    def counted_fit(pipeline, features, target, **kwargs):
        # Outer pipeline is the only fit initiated by the runner. The nested
        # preprocessing Pipeline is fitted through sklearn's fit_transform.
        fitted.append(features.index.tolist())
        assert features.columns.tolist() == FEATURE_COLUMNS
        assert features.index.tolist() == run.partitions[0].index.tolist()
        return original_fit(pipeline, features, target, **kwargs)
    monkeypatch.setattr(Pipeline, "fit", counted_fit)
    before = {path: verifier.sha256_file(path) for path in run.results.iterdir()}
    report = final.run_final_evaluation(run.data_path, run.results, tmp_path / "artifacts")
    assert len(fitted) == 1
    assert report["artifact_verification"]["status"] == "passed"
    assert report["artifact_verification"]["fresh_process_synthetic"]["requires_training_dataset"] is False
    assert report["artifact_verification"]["fresh_process_maximum_absolute_probability_difference"] == 0
    assert report["artifact_metadata"]["training_record_count"] == len(run.partitions[0])
    assert report["artifact_metadata"]["raw_predictor_count"] == 19
    for path, expected in before.items():
        assert verifier.sha256_file(path) == expected
    for filename in final.RESULT_FILES:
        assert (run.results / filename).is_file()
    from PIL import Image
    for filename in final.FIGURE_FILES:
        with Image.open(run.results / "figures" / filename) as figure:
            assert all(abs(dpi - 300) < .1 for dpi in figure.info["dpi"])
    metadata = (tmp_path / "artifacts/model_metadata.json").read_text()
    assert "/Users/" not in metadata and "synthetic-" not in metadata
    assert json.loads(metadata)["threshold"] == run.selected["threshold"]
    with pytest.raises(FileExistsError, match="No fitting/test evaluation was started"):
        final.run_final_evaluation(run.data_path, run.results, tmp_path / "artifacts")
    assert len(fitted) == 1
