"""Gated, training-only reconstruction, final test evaluation and publication.

Run once from the project root:
    conda run -n telco-churn python -m src.final_evaluation
Existing final outputs are never overwritten. No model/threshold search occurs.
"""

from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    CATEGORICAL_FEATURES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, IDENTIFIER_COLUMN,
    NUMERICAL_FEATURES, TARGET_COLUMN, load_dataset, prepare_partition, split_dataset,
)
from src.evaluate import evaluate_predictions, predict_churn_probability
from src.train import build_model_pipelines, calculate_class_weights, fit_and_validate, verify_experiment_data
from src.verify_artifact import (
    check_pipeline_contract, load_verified_artifact, sha256_file,
    synthetic_inference_records, verify_artifact_inference,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "1.0.0"
PROBABILITY_ATOL = 1e-12
# Pin the accepted historical record, not a second copy of its threshold.
ACCEPTED_SELECTION_SHA256 = "61229b1be27e5f2c4a5bb1c4557179a6458deda4e4f46c01b8d5eb4bdce106d4"
RESULT_FILES = ["validation_reproduction.json", "final_test_metrics.json", "test_predictions.csv",
                "test_threshold_comparison.csv", "artifact_verification.json"]
FIGURE_FILES = ["test_precision_recall_roc_curves.png", "test_confusion_matrices.png"]


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_locked_configuration(selection_path: Path, training_run_path: Path) -> tuple[dict, dict]:
    """The historical approval status is preserved; this run uses user approval."""
    if not Path(selection_path).is_file() or not Path(training_run_path).is_file():
        raise FileNotFoundError("Accepted selection and training records are required.")
    if sha256_file(selection_path) != ACCEPTED_SELECTION_SHA256:
        raise ValueError("Accepted selection fingerprint mismatch; do not modify or reselect the configuration.")
    try:
        selected = json.loads(Path(selection_path).read_text())
        training = json.loads(Path(training_run_path).read_text())
        if (selected["model"] != "logistic_balanced" or selected["decision_policy"] != "threshold"
                or selected["positive_class"] != 1 or selected["comparison_rule"] != "probability >= threshold"):
            raise ValueError("The accepted production decision policy is inconsistent.")
        threshold = selected["threshold"]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("The accepted threshold is invalid.")
        if selected["model_configuration"] != training["configurations"][selected["model"]]:
            raise ValueError("Selected model parameters differ from the accepted training record.")
        if (selected["feature_columns"] != FEATURE_COLUMNS or selected["preprocessing"] != training["preprocessing"]
                or selected["feature_columns"] != training["feature_columns"]):
            raise ValueError("Selected feature/preprocessing configuration differs from training.")
        costs = selected["primary_cost_assumptions"]
        if (costs["false_positive"], costs["false_negative"], costs["true_positive"], costs["true_negative"]) != (100, 500, 0, 0):
            raise ValueError("The accepted business cost assumptions have changed.")
        if selected["random_state"] != training["random_state"] or selected["random_state"] != 42:
            raise ValueError("Random-state configuration differs from the accepted experiment.")
        if selected["training_provenance"] != training["provenance"]:
            raise ValueError("Selected partition provenance differs from the training record.")
        if selected["package_versions"] != training["environment"]["packages"] or selected["python_version"] != training["environment"]["python"]:
            raise ValueError("Accepted environment records disagree.")
        for relative, path in [("results/training_run.json", training_run_path),
                               ("results/validation_predictions.csv", Path(selection_path).parent / "validation_predictions.csv")]:
            if sha256_file(path) != selected["input_sha256"][relative]:
                raise ValueError(f"Accepted input fingerprint mismatch: {relative}")
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Accepted configuration records are incomplete or malformed.") from error
    return selected, training


def verify_run_provenance(configuration: dict, training_metadata: dict, results_dir: Path,
                          data_path: Path, partitions: tuple) -> dict:
    if platform.python_version() != configuration["python_version"]:
        raise ValueError("Python version differs from the accepted training environment.")
    for package, expected in configuration["package_versions"].items():
        if version(package) != expected:
            raise ValueError(f"Package version differs from training: {package}")
    for relative, expected in training_metadata["source_sha256"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Accepted source fingerprint mismatch: {relative}")
    if sha256_file(ROOT / "src/threshold_analysis.py") != configuration["analysis_source_sha256"]:
        raise ValueError("Accepted threshold-analysis source fingerprint mismatch.")
    actual = json.loads(json.dumps(verify_experiment_data(data_path, partitions)))
    if actual != configuration["training_provenance"]:
        raise ValueError("Dataset or ordered partition provenance differs from the accepted experiment.")
    labels = partitions[0][TARGET_COLUMN].map({"No": 0, "Yes": 1})
    weights = {str(label): weight for label, weight in calculate_class_weights(labels).items()}
    if weights != training_metadata["balanced_class_weights"]:
        raise ValueError("Training-derived class weights disagree with the accepted weights.")
    reference_files = ["selected_configuration.json", "training_run.json", "validation_predictions.csv",
                       "validation_comparison.csv", "class_weight_comparison.csv", "threshold_search.csv",
                       "threshold_comparison.csv", "cost_sensitivity.csv"]
    return {
        "status": "passed", "dataset_and_partitions": actual, "balanced_class_weights": weights,
        "accepted_input_sha256": {f"results/{name}": sha256_file(results_dir / name) for name in reference_files},
        "environment_matched": True, "accepted_sources_matched": True,
        "hash_note": "Selection pins the training record and prediction CSV. Other reference-file hashes are captured for this run, not retroactive Phase 7 hashes.",
    }


def reconstruct_selected_pipeline(configuration: dict, training_metadata: dict) -> Pipeline:
    """Reuse the accepted factory; only the selected unfitted template is retained."""
    pipeline = build_model_pipelines()[configuration["model"]]
    classifier = pipeline.named_steps["classifier"]
    actual = {"classifier": type(classifier).__name__,
              "effective_classifier_parameters": classifier.get_params(deep=False),
              "scale_numeric": "scaler" in pipeline["preprocessor"]["columns"].transformers[0][1].named_steps}
    if actual != configuration["model_configuration"] or actual != training_metadata["configurations"][configuration["model"]]:
        raise ValueError("Reconstructed unfitted pipeline differs from the accepted model parameters.")
    if classifier.class_weight != "balanced" or not actual["scale_numeric"]:
        raise ValueError("The locked pipeline requires balanced weights and numerical scaling.")
    return pipeline


def evaluate_operating_points(y_true: pd.Series, probabilities: np.ndarray, configuration: dict) -> pd.DataFrame:
    """Two predefined points only; no optimization on the supplied labels."""
    costs = configuration["primary_cost_assumptions"]
    rows = []
    for name, threshold in [("locked_threshold", configuration["threshold"]), ("reference_0.5", 0.5)]:
        point = evaluate_predictions(y_true, probabilities, threshold)
        flagged = point["tp"] + point["fp"]
        cost = point["fp"] * costs["false_positive"] + point["fn"] * costs["false_negative"]
        rows.append({**point, "operating_point": name, "customers": len(y_true),
                     "flagged_customers": flagged, "flagged_percent": 100 * flagged / len(y_true),
                     "total_cost_inr": cost, "cost_per_customer_inr": cost / len(y_true)})
    return pd.DataFrame(rows)


def verify_validation_reproduction(customer_ids: pd.Series, y_true: pd.Series, probabilities: np.ndarray,
                                  saved_predictions: pd.DataFrame, configuration: dict,
                                  atol: float = PROBABILITY_ATOL) -> dict:
    """A near-equal probability is insufficient when it changes a boundary decision."""
    ids = pd.Series(customer_ids).reset_index(drop=True)
    saved_ids = saved_predictions[IDENTIFIER_COLUMN]
    if ids.isna().any() or not ids.is_unique or saved_ids.isna().any() or not saved_ids.is_unique or set(ids) != set(saved_ids):
        raise ValueError("Validation reproduction failed: customer membership or uniqueness differs.")
    aligned = saved_predictions.set_index(IDENTIFIER_COLUMN).loc[ids]
    if not np.array_equal(np.asarray(y_true), aligned["churn_true"].to_numpy()):
        raise ValueError("Validation reproduction failed: labels do not match customer IDs.")
    expected = aligned[configuration["model"]].to_numpy(dtype=float)
    # Both vectors must satisfy the same metric input validation.
    expected_metrics = evaluate_operating_points(y_true, expected, configuration).iloc[0].to_dict()
    actual = evaluate_operating_points(y_true, probabilities, configuration).iloc[0].to_dict()
    differences = np.abs(np.asarray(probabilities) - expected)
    maximum, mean = float(differences.max()), float(differences.mean())
    changed = int(np.sum((np.asarray(probabilities) >= configuration["threshold"]) != (expected >= configuration["threshold"])))
    if not np.allclose(probabilities, expected, rtol=0, atol=atol):
        raise ValueError(f"Validation reproduction failed: maximum probability difference {maximum!r} exceeds {atol!r}.")
    if changed:
        raise ValueError(f"Validation reproduction failed: {changed} classifications changed despite the probability tolerance.")
    accepted = configuration["validation_operating_point"]
    for key in ["tn", "fp", "fn", "tp", "flagged_customers", "total_cost_inr"]:
        if actual[key] != expected_metrics[key] or actual[key] != accepted[key]:
            raise ValueError(f"Validation reproduction failed: accepted {key} differs.")
    for key in ["average_precision", "roc_auc", "brier_score", "precision", "recall", "macro_f1", "accuracy"]:
        if not np.isclose(actual[key], accepted[key], rtol=0, atol=atol):
            raise ValueError(f"Validation reproduction failed: accepted {key} differs.")
    return {
        "status": "passed", "customers": len(ids), "customer_ids_aligned": True, "labels_matched": True,
        "rtol": 0, "atol": atol, "maximum_absolute_probability_difference": maximum,
        "mean_absolute_probability_difference": mean, "classifications_changed": changed,
        "threshold": configuration["threshold"], "reproduced_metrics": actual,
        "test_predictors_prepared_before_gate": False,
    }


def serialize_evaluated_pipeline(pipeline: Pipeline, metadata: dict, artifact_dir: Path) -> dict:
    """Write only into staging; serialize the caller's evaluated fitted object."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "model_pipeline.joblib"
    if path.exists() or (artifact_dir / "model_metadata.json").exists():
        raise FileExistsError("Refusing to overwrite an existing model artifact or metadata.")
    joblib.dump(pipeline, path, compress=3)
    metadata = {**metadata, "artifact_sha256": sha256_file(path), "artifact_size_bytes": path.stat().st_size,
                "artifact_created_at_utc": datetime.now(timezone.utc).isoformat()}
    _write_json(artifact_dir / "model_metadata.json", metadata)
    return metadata


def _save_test_figures(target, probabilities, points: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 10, "axes.grid": True}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        precision, recall, _ = precision_recall_curve(target, probabilities, pos_label=1)
        axes[0].step(recall, precision, where="post", label=f"AP={points.iloc[0]['average_precision']:.3f}")
        axes[0].axhline(np.mean(target), color="grey", linestyle="--", label="Test churn prevalence")
        axes[0].set(xlabel="Churn recall", ylabel="Churn precision", title="Precision–recall (AP, not trapezoidal PR-AUC)")
        fpr, tpr, _ = roc_curve(target, probabilities, pos_label=1)
        axes[1].plot(fpr, tpr, label=f"ROC-AUC={points.iloc[0]['roc_auc']:.3f}")
        axes[1].plot([0, 1], [0, 1], color="grey", linestyle="--", label="Chance reference")
        axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
        for axis in axes:
            axis.set(xlim=(0, 1), ylim=(0, 1.03))
            axis.legend(fontsize=9)
        fig.suptitle("Held-out test — locked balanced Logistic Regression")
        fig.savefig(output_dir / FIGURE_FILES[0], dpi=300, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        vmax = max(max(point) for matrix in points.confusion_matrix for point in matrix)
        for axis, (_, point) in zip(axes, points.iterrows()):
            ConfusionMatrixDisplay(np.asarray(point.confusion_matrix), display_labels=["Retained", "Churned"]).plot(
                ax=axis, colorbar=False, cmap="Blues", values_format="d", im_kw={"vmin": 0, "vmax": vmax})
            axis.grid(False)
            label = "Locked production threshold" if point.operating_point == "locked_threshold" else "Predefined default reference"
            axis.set_title(f"{label}: {point.threshold:.6f}\nFlagged {point.flagged_customers}; hypothetical INR {point.total_cost_inr:,.0f}")
        fig.suptitle("Held-out test confusion matrices — FP INR 100, FN INR 500")
        fig.savefig(output_dir / FIGURE_FILES[1], dpi=300, bbox_inches="tight")
        plt.close(fig)


def _verify_round_trip(pipeline: Pipeline, restored: Pipeline, batches: dict, threshold: float) -> dict:
    reports = {}
    before = joblib.hash(restored)
    for name, features in batches.items():
        original = predict_churn_probability(pipeline, features)
        reloaded = predict_churn_probability(restored, features)
        difference = np.abs(original - reloaded)
        changed = int(np.sum((original >= threshold) != (reloaded >= threshold)))
        if not np.allclose(original, reloaded, rtol=0, atol=PROBABILITY_ATOL) or changed:
            raise ValueError(f"Artifact reload verification failed for {name}.")
        reports[name] = {"records": len(features), "maximum_absolute_probability_difference": float(difference.max()),
                         "mean_absolute_probability_difference": float(difference.mean()), "classifications_changed": changed}
    if joblib.hash(restored) != before:
        raise ValueError("Reloaded inference changed fitted pipeline parameters.")
    return reports


def _publish_staged_files(pairs: list[tuple[Path, Path]]) -> None:
    """Publish verified files only; roll back this run's partial publication."""
    if any(destination.exists() for _, destination in pairs):
        raise FileExistsError("Final outputs already exist; refusing to overwrite production or evaluation files.")
    published = []
    try:
        for source, destination in pairs:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation also protects against a destination appearing mid-run.
            with destination.open("xb") as output:
                published.append(destination)
                output.write(source.read_bytes())
    except Exception:
        for destination in reversed(published):
            destination.unlink()
        raise


def run_final_evaluation(data_path: Path | None = None, results_dir: Path | None = None,
                         artifact_dir: Path | None = None) -> dict:
    data_path = DEFAULT_DATA_PATH if data_path is None else Path(data_path)
    results_dir = ROOT / "results" if results_dir is None else Path(results_dir)
    artifact_dir = ROOT / "artifacts" if artifact_dir is None else Path(artifact_dir)
    destinations = [results_dir / name for name in RESULT_FILES]
    destinations += [results_dir / "figures" / name for name in FIGURE_FILES]
    destinations += [artifact_dir / name for name in ["model_pipeline.joblib", "model_metadata.json"]]
    if any(path.exists() for path in destinations):
        raise FileExistsError("Final outputs already exist. No fitting/test evaluation was started; overwriting is not permitted.")
    configuration, training = load_locked_configuration(results_dir / "selected_configuration.json", results_dir / "training_run.json")
    data = load_dataset(data_path)
    partitions = split_dataset(data)
    provenance = verify_run_provenance(configuration, training, results_dir, data_path, partitions)
    X_train, y_train, _ = prepare_partition(partitions[0])
    X_validation, y_validation, validation_ids = prepare_partition(partitions[1])
    pipeline = reconstruct_selected_pipeline(configuration, training)
    print("Fitting the locked pipeline on training only; real test predictors remain unprepared.", flush=True)
    fit_result, validation_scores = fit_and_validate(configuration["model"], pipeline, X_train, y_train, X_validation, y_validation)
    if not fit_result["converged"]:
        raise ValueError("Reconstruction did not converge; stopping before test preparation.")
    fitted_state = joblib.hash(pipeline)
    predictions = pd.read_csv(results_dir / "validation_predictions.csv", dtype={IDENTIFIER_COLUMN: str},
                              converters={configuration["model"]: float})
    reproduction = verify_validation_reproduction(validation_ids, y_validation, validation_scores, predictions, configuration)
    reproduction["reconstruction"] = {key: fit_result[key] for key in ["training_seconds", "validation_prediction_seconds", "converged", "warnings"]}
    print("Validation reproduction passed, including exact classifications. Preparing test predictors now.", flush=True)
    # This is the first point where real test predictors are prepared or scored.
    X_test, y_test, test_ids = prepare_partition(partitions[2])
    test_scores = predict_churn_probability(pipeline, X_test)
    points = evaluate_operating_points(y_test, test_scores, configuration)
    locked, default = points.iloc[0].to_dict(), points.iloc[1].to_dict()
    difference = locked["total_cost_inr"] - default["total_cost_inr"]
    cost_comparison = {
        "definition": "Signed changes are locked minus default; reductions are default minus locked. All costs are hypothetical.",
        "cost_difference_inr": difference,
        "cost_difference_percent_of_default": 100 * difference / default["total_cost_inr"] if default["total_cost_inr"] else (0.0 if not difference else None),
        "estimated_cost_reduction_inr": -difference,
        "estimated_cost_reduction_percent": -100 * difference / default["total_cost_inr"] if default["total_cost_inr"] else (0.0 if not difference else None),
        "change_missed_churners": locked["fn"] - default["fn"],
        "change_unnecessary_alerts": locked["fp"] - default["fp"],
        "change_flagged_customers": locked["flagged_customers"] - default["flagged_customers"],
        "change_flagged_percentage_points": locked["flagged_percent"] - default["flagged_percent"],
    }
    validation_point = reproduction["reproduced_metrics"]
    comparison_metrics = ["average_precision", "roc_auc", "brier_score", "precision", "recall", "macro_f1",
                          "accuracy", "flagged_percent", "cost_per_customer_inr"]
    final_metrics = {
        "model": configuration["model"], "model_version": MODEL_VERSION,
        "threshold_fixed_before_test": True, "operating_points": points.to_dict(orient="records"),
        "cost_and_workload_comparison": cost_comparison,
        "validation_vs_test": {name: {"validation": validation_point[name], "test": locked[name],
                                      "test_minus_validation": locked[name] - validation_point[name]} for name in comparison_metrics},
        "provenance": provenance, "warnings": fit_result["warnings"],
        "interpretation": "Descriptive single-split comparison with sampling variability; no test-driven selection or statistical superiority claim.",
        "cost_limitation": "Illustrative misclassification costs, not measured savings, intervention effectiveness or ROI.",
        "probability_limitation": "Uncalibrated class-weighted churn probability scores, not verified individual real-world risks.",
    }
    runtime_sources = ["data_pipeline.py", "train.py", "evaluate.py", "threshold_analysis.py", "final_evaluation.py", "verify_artifact.py"]
    metadata = {
        "schema_version": 1, "model": configuration["model"], "model_version": MODEL_VERSION,
        "status": "approved_production_configuration", "threshold": configuration["threshold"],
        "positive_class": configuration["positive_class"], "decision_rule": configuration["comparison_rule"],
        "inference_instruction": "Use class-1 predict_proba scores and this metadata threshold, never classifier.predict() for production decisions.",
        "feature_columns": FEATURE_COLUMNS, "raw_predictor_count": len(FEATURE_COLUMNS),
        "numerical_features": NUMERICAL_FEATURES, "categorical_features": CATEGORICAL_FEATURES,
        "transformed_feature_count": len(pipeline["preprocessor"].get_feature_names_out()),
        "model_configuration": configuration["model_configuration"], "preprocessing": configuration["preprocessing"],
        "training_record_count": len(X_train), "balanced_class_weights": provenance["balanced_class_weights"],
        "training_provenance": configuration["training_provenance"], "random_state": configuration["random_state"],
        "python_version": platform.python_version(), "package_versions": configuration["package_versions"],
        "operating_system": {"system": platform.system(), "release": platform.release()},
        "processor": platform.processor() or platform.machine(),
        "source_sha256": {f"src/{name}": sha256_file(ROOT / "src" / name) for name in runtime_sources},
        "accepted_input_sha256": provenance["accepted_input_sha256"],
        "business_cost_assumptions": configuration["primary_cost_assumptions"],
        "evaluation_references": {"validation": "results/validation_reproduction.json", "test": "results/final_test_metrics.json",
                                  "artifact_verification": "results/artifact_verification.json"},
        "probability_calibration": "Not calibrated. Class-weighted estimated churn probabilities need not match observed real-world frequencies.",
        "dataset_temporal_limitation": "Cross-sectional data without timestamps; temporal leakage and future-period predictive performance cannot be verified.",
        "trusted_loading": "Only load trusted joblib files. SHA-256 verifies integrity, not authenticity.",
        "fit_scope": "Original training partition only; no refit after validation or final test evaluation.",
    }
    check_pipeline_contract(pipeline, metadata)
    if joblib.hash(pipeline) != fitted_state:
        raise ValueError("Evaluation changed the fitted pipeline; refusing serialization.")
    with TemporaryDirectory(prefix="telco-final-") as temporary:
        stage = Path(temporary)
        staged_artifacts = stage / "artifacts"
        metadata = serialize_evaluated_pipeline(pipeline, metadata, staged_artifacts)
        artifact_path, metadata_path = staged_artifacts / "model_pipeline.joblib", staged_artifacts / "model_metadata.json"
        restored, _ = load_verified_artifact(artifact_path, metadata_path)
        round_trip = _verify_round_trip(pipeline, restored, {"validation": X_validation, "test": X_test,
                                                           "synthetic": synthetic_inference_records()}, configuration["threshold"])
        current = verify_artifact_inference(artifact_path, metadata_path)
        worker = subprocess.run([sys.executable, "-m", "src.verify_artifact", "--artifact", str(artifact_path),
                                 "--metadata", str(metadata_path)], cwd=ROOT, capture_output=True, text=True, timeout=60)
        if worker.returncode:
            raise ValueError(f"Fresh-process artifact verification failed (exit status {worker.returncode}); nothing was published.")
        fresh = json.loads(worker.stdout)
        original_synthetic = predict_churn_probability(pipeline, synthetic_inference_records())
        fresh_scores = np.asarray(fresh["probabilities"])
        if (not np.allclose(original_synthetic, fresh_scores, rtol=0, atol=PROBABILITY_ATOL)
                or fresh["classifications"] != (original_synthetic >= configuration["threshold"]).astype(int).tolist()
                or fresh["artifact_sha256"] != metadata["artifact_sha256"]):
            raise ValueError("Fresh-process scores, decisions or checksum differ; nothing was published.")
        artifact_report = {"status": "passed", "artifact_sha256": metadata["artifact_sha256"],
                           "artifact_size_bytes": metadata["artifact_size_bytes"], "metadata_sha256": sha256_file(metadata_path),
                           "rtol": 0, "atol": PROBABILITY_ATOL, "current_process_round_trip": round_trip,
                           "current_process_synthetic": current, "fresh_process_synthetic": fresh,
                           "fresh_process_maximum_absolute_probability_difference": float(np.abs(original_synthetic - fresh_scores).max()),
                           "fresh_process_mean_absolute_probability_difference": float(np.abs(original_synthetic - fresh_scores).mean()),
                           "fitted_pipeline_state_unchanged": joblib.hash(pipeline) == fitted_state,
                           "serialized_without_additional_fit": True,
                           "verification_command": "conda run -n telco-churn python -m src.verify_artifact"}
        if not artifact_report["fitted_pipeline_state_unchanged"]:
            raise ValueError("Artifact verification changed the original fitted pipeline; nothing was published.")
        staged_results = stage / "results"
        staged_results.mkdir()
        _write_json(staged_results / RESULT_FILES[0], reproduction)
        _write_json(staged_results / RESULT_FILES[1], final_metrics)
        pd.DataFrame({IDENTIFIER_COLUMN: test_ids.to_numpy(), "churn_true": y_test.to_numpy(),
                      "churn_probability_score": test_scores,
                      "prediction_locked_threshold": (test_scores >= configuration["threshold"]).astype(int),
                      "prediction_default_0_5": (test_scores >= 0.5).astype(int)}).to_csv(staged_results / RESULT_FILES[2], index=False)
        points.drop(columns="confusion_matrix").to_csv(staged_results / RESULT_FILES[3], index=False)
        _write_json(staged_results / RESULT_FILES[4], artifact_report)
        _save_test_figures(y_test, test_scores, points, staged_results / "figures")
        for relative, expected in provenance["accepted_input_sha256"].items():
            if sha256_file(results_dir / Path(relative).name) != expected:
                raise ValueError("An accepted input changed during this run; nothing was published.")
        pairs = [(staged_results / name, results_dir / name) for name in RESULT_FILES]
        pairs += [(staged_results / "figures" / name, results_dir / "figures" / name) for name in FIGURE_FILES]
        # Publish metadata last: a partially copied artifact is never a loadable pair.
        pairs += [(artifact_path, artifact_dir / artifact_path.name), (metadata_path, artifact_dir / metadata_path.name)]
        _publish_staged_files(pairs)
    print(points.drop(columns="confusion_matrix").round(8).to_string(index=False))
    print("Verified production artifact:", metadata["artifact_sha256"], "bytes:", metadata["artifact_size_bytes"])
    return {"validation_reproduction": reproduction, "test_metrics": final_metrics,
            "artifact_metadata": metadata, "artifact_verification": artifact_report}


if __name__ == "__main__":
    run_final_evaluation()
