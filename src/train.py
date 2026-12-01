"""Five fixed, validation-only churn experiments. No model artifacts are saved.

Reproduce from the project root:
    conda run -n telco-churn python -m src.train

AP is Average Precision, not trapezoidal PR-AUC. The test partition is used only
for identity, coverage, class-distribution and integrity checks. It is never
prepared into predictors or passed to a model. Future reproduction must use the
same data, partition order, versions and parameters, refit on training only, and
align validation predictions by customerID before comparing probabilities.
"""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_info

from src.data_pipeline import (
    CATEGORICAL_FEATURES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, IDENTIFIER_COLUMN,
    NUMERICAL_FEATURES, RANDOM_STATE, TARGET_COLUMN, build_preprocessor,
    load_dataset, prepare_partition, split_dataset, validate_partition_integrity,
)
from src.evaluate import evaluate_predictions, predict_churn_probability, save_validation_figures


ROOT = Path(__file__).resolve().parents[1]
AP_TOLERANCE = 0.01
EVALUATION_THRESHOLD = 0.5
# These expectations belong to this fixed experiment, not the reusable pipeline.
EXPECTED_DATASET_SHA256 = "a0ea74c48c1063be89a73ce3fb868593604c0129f2bf581934f04983d728b3b5"
EXPECTED_PARTITIONS = {
    "training": (4930, {0: 3622, 1: 1308}, "357b39753dbed13f954725e78d5992ad5c92ac060900793217becbb04d6d8cd4"),
    "validation": (1056, {0: 776, 1: 280}, "8054b0609b46f180971ca6dfd30176f7a466a95f90cdb9604edad143345c23c2"),
    "test": (1057, {0: 776, 1: 281}, "d5e32f5ec6361c0727bc7cf979df5e4480b1e86c42279ace42c4fb113d959f23"),
}
COMPARISON_METRICS = [
    "average_precision", "roc_auc", "precision", "recall", "macro_f1", "accuracy", "brier_score",
]


def build_model_pipelines() -> dict[str, Pipeline]:
    """Build independent complete pipelines; pairs differ only in class_weight.

    LR: L2 regularization (l1_ratio=0.0, C=1), scaled numeric inputs, and a
    generous iteration limit. Do not use the deprecated penalty parameter.
    RF: 300 trees and minimum leaf size 5 provide a moderately regularized initial
    configuration; n_jobs=1 makes the execution resource setting explicit.
    No parameters here are selected by a search or validation-driven tuning.
    """
    classifiers = {
        "dummy_prior": DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
    }
    for name, weight in [("unweighted", None), ("balanced", "balanced")]:
        classifiers[f"logistic_{name}"] = LogisticRegression(
            solver="lbfgs", C=1.0, l1_ratio=0.0, fit_intercept=True,
            max_iter=2000, tol=1e-4, random_state=RANDOM_STATE, class_weight=weight,
        )
    for name, weight in [("unweighted", None), ("balanced", "balanced")]:
        classifiers[f"forest_{name}"] = RandomForestClassifier(
            n_estimators=300, criterion="gini", max_depth=None,
            min_samples_split=2, min_samples_leaf=5, max_features="sqrt",
            bootstrap=True, n_jobs=1, random_state=RANDOM_STATE, class_weight=weight,
        )
    return {
        name: Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=name.startswith("logistic_"))),
            ("classifier", classifier),
        ])
        for name, classifier in classifiers.items()
    }


def verify_experiment_data(data_path: Path, partitions: tuple) -> dict:
    """Fail closed if fixed EDA data or ordered customer memberships differ.

    The public record contains a filename, not a local absolute path. Existing
    split_dataset() already verifies original record contents and indices.
    """
    dataset_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    if dataset_hash != EXPECTED_DATASET_SHA256:
        raise ValueError("Dataset fingerprint differs from the accepted EDA checkpoint.")
    if len(partitions) != 3:
        raise ValueError("Expected training, validation and test partitions.")
    metadata = {"dataset_file": Path(data_path).name, "dataset_sha256": dataset_hash, "partitions": {}}
    for (name, (size, counts, fingerprint)), partition in zip(EXPECTED_PARTITIONS.items(), partitions):
        labels = partition[TARGET_COLUMN].map({"No": 0, "Yes": 1})
        actual_counts = {int(label): int(count) for label, count in labels.value_counts().items()}
        id_hash = hashlib.sha256("\n".join(partition[IDENTIFIER_COLUMN]).encode()).hexdigest()
        if len(partition) != size or actual_counts != counts or id_hash != fingerprint:
            raise ValueError(f"{name} partition differs from the accepted EDA checkpoint.")
        metadata["partitions"][name] = {
            "records": len(partition), "class_counts": actual_counts,
            "ordered_customer_id_sha256": id_hash,
        }
    return metadata


def calculate_class_weights(y_train: pd.Series) -> dict[int, float]:
    """Balanced weight w_c = N / (2 * n_c), calculated only from training labels."""
    counts = pd.Series(y_train).value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError("Balanced weights require both training classes 0 and 1.")
    return {label: float(len(y_train) / (2 * counts[label])) for label in (0, 1)}


def fit_and_validate(
    name: str, pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
    X_validation: pd.DataFrame, y_validation: pd.Series,
) -> tuple[dict, np.ndarray]:
    """Fit training only and time one complete validation probability batch.

    Timings include cleaning and preprocessing, but exclude metrics/plots/I/O.
    This is a single preliminary batch timing, not an API latency benchmark.
    Warnings are recorded verbatim by category/message, without local filenames.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        started = perf_counter()
        pipeline.fit(X_train, y_train)
        training_seconds = perf_counter() - started
        started = perf_counter()
        probabilities = predict_churn_probability(pipeline, X_validation)
        prediction_seconds = perf_counter() - started
    result = evaluate_predictions(y_validation, probabilities, EVALUATION_THRESHOLD)
    result.update(
        model=name, training_seconds=training_seconds,
        validation_prediction_seconds=prediction_seconds,
        validation_batch_size=len(X_validation),
        converged=not any(issubclass(item.category, ConvergenceWarning) for item in caught),
        warnings=[{"category": item.category.__name__, "message": str(item.message)} for item in caught],
    )
    return result, probabilities


def compare_class_weighting(comparison: pd.DataFrame) -> pd.DataFrame:
    """Balanced minus unweighted differences; lower Brier score is better."""
    indexed = comparison.set_index("model")
    rows = []
    for family in ("logistic", "forest"):
        difference = indexed.loc[f"{family}_balanced", COMPARISON_METRICS] - indexed.loc[f"{family}_unweighted", COMPARISON_METRICS]
        rows.append({"family": family, **{f"delta_{metric}": float(difference[metric]) for metric in COMPARISON_METRICS}})
    return pd.DataFrame(rows)


def recommend_candidate(comparison: pd.DataFrame) -> dict:
    """AP-first, provisional selection with a predefined engineering tolerance.

    Exclude the dummy and non-converged configurations. Require improvement over
    dummy AP. Among learned models within 0.01 of the best eligible AP, prefer
    the simpler logistic family if available, then macro F1, recall, precision,
    AP and model name. Timings are reported as context, not unstable tie-breakers
    from a single batch. This convention is not statistical significance.
    """
    dummy_ap = float(comparison.loc[comparison["model"].eq("dummy_prior"), "average_precision"].iloc[0])
    learned = comparison.loc[
        ~comparison["model"].eq("dummy_prior") & comparison["converged"]
        & comparison["average_precision"].gt(dummy_ap)
    ].copy()
    result = {
        "status": "provisional_only", "ap_tolerance": AP_TOLERANCE,
        "tolerance_meaning": "Engineering convention; not a statistical significance threshold.",
        "threshold_optimized": False, "production_model_finalized": False,
    }
    if learned.empty:
        return {**result, "model": None, "reason": "No converged learned configuration improves on dummy AP."}
    best_ap = float(learned["average_precision"].max())
    comparable = learned.loc[learned["average_precision"] >= best_ap - AP_TOLERANCE]
    logistic = comparable.loc[comparable["model"].str.startswith("logistic_")]
    shortlist = logistic if not logistic.empty else comparable
    chosen = shortlist.sort_values(
        ["macro_f1", "recall", "precision", "average_precision", "model"],
        ascending=[False, False, False, False, True], kind="stable",
    ).iloc[0]
    return {
        **result, "model": chosen["model"], "best_learned_ap": best_ap,
        "ap_gap_from_best": float(best_ap - chosen["average_precision"]),
        "comparable_models": comparable["model"].tolist(),
        "reason": "Within 0.01 AP of the best eligible learned model; prefer the simpler logistic family when available, then macro F1, recall and precision. Review trade-offs before final selection.",
        "candidate_metrics": {metric: float(chosen[metric]) for metric in COMPARISON_METRICS},
        "candidate_training_seconds": float(chosen["training_seconds"]),
        "candidate_validation_prediction_seconds": float(chosen["validation_prediction_seconds"]),
        "timing_note": "Single-batch timings are contextual, not deterministic selection tie-breakers.",
    }


def _environment_metadata() -> dict:
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib", "threadpoolctl"]
    return {
        "python": platform.python_version(),
        "packages": {package: version(package) for package in packages},
        "operating_system": {"system": platform.system(), "release": platform.release()},
        "processor": platform.processor() or platform.machine(),
        "machine": platform.machine(), "logical_cpu_count": os.cpu_count(),
        # Omit threadpoolctl's filepath field: it can expose local usernames.
        "threadpools": [
            {key: info[key] for key in ("internal_api", "num_threads", "version", "threading_layer", "architecture") if key in info}
            for info in threadpool_info()
        ],
    }


def run_experiments(
    data_path: Path | None = None, output_dir: Path | None = None
) -> tuple[dict, pd.DataFrame]:
    """Run five fixed training/validation experiments and save portable reports.

    Return fitted pipelines in memory only. Never prepare test predictors. The
    saved validation predictions allow later reproduction checks by customer ID;
    do not refit on training+validation before such checks or threshold selection.
    """
    data_path = DEFAULT_DATA_PATH if data_path is None else Path(data_path)
    output_dir = ROOT / "results" if output_dir is None else Path(output_dir)
    data = load_dataset(data_path)
    partitions = split_dataset(data)
    validate_partition_integrity(data, *partitions)
    provenance = verify_experiment_data(data_path, partitions)
    X_train, y_train, _ = prepare_partition(partitions[0])
    X_validation, y_validation, validation_ids = prepare_partition(partitions[1])
    # partitions[2] deliberately has no prepare_partition or prediction call.
    class_weights = calculate_class_weights(y_train)
    pipelines = build_model_pipelines()
    results, probabilities_by_model, configurations = [], {}, {}
    for name, pipeline in pipelines.items():
        print(f"Fitting {name} on training only...", flush=True)
        configurations[name] = {
            "classifier": type(pipeline.named_steps["classifier"]).__name__,
            "effective_classifier_parameters": pipeline.named_steps["classifier"].get_params(deep=False),
            "scale_numeric": name.startswith("logistic_"),
        }
        result, probabilities = fit_and_validate(name, pipeline, X_train, y_train, X_validation, y_validation)
        results.append(result)
        probabilities_by_model[name] = probabilities
        for warning in result["warnings"]:
            print(f"{name}: {warning['category']}: {warning['message']}", flush=True)
    comparison = pd.DataFrame([
        {key: value for key, value in result.items() if key not in {"warnings", "confusion_matrix"}}
        for result in results
    ]).sort_values("average_precision", ascending=False, kind="stable").reset_index(drop=True)
    comparison.insert(0, "ap_rank", np.arange(1, len(comparison) + 1))
    weighting_comparison = compare_class_weighting(comparison)
    recommendation = recommend_candidate(comparison)
    predictions = pd.DataFrame({
        IDENTIFIER_COLUMN: validation_ids.to_numpy(), "churn_true": y_validation.to_numpy(),
        **probabilities_by_model,
    })
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": "conda run -n telco-churn python -m src.train",
        "test_command": "conda run -n telco-churn python -m pytest tests/test_training.py -v",
        "environment": _environment_metadata(), "random_state": RANDOM_STATE,
        "provenance": provenance, "balanced_class_weights": class_weights,
        "class_weight_formula": "N_training / (2 * class_count_training)",
        "feature_columns": FEATURE_COLUMNS,
        "preprocessing": {
            "cleaning": "Shared FeatureCleaner inside every pipeline; conditional zero-tenure TotalCharges fill.",
            "numerical_features": NUMERICAL_FEATURES, "numerical_imputation": "training median",
            "categorical_features": CATEGORICAL_FEATURES, "categorical_imputation": "training most frequent",
            "encoding": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
            "scaling": "StandardScaler for logistic regression only", "remainder": "drop",
        },
        "evaluation": {
            "positive_class": 1, "threshold": EVALUATION_THRESHOLD,
            "prediction_rule": "probability >= 0.5",
            "average_precision": "sklearn.average_precision_score; recall-increment-weighted precision, not trapezoidal PR-AUC",
            "brier_score": "Mean squared error of churn probabilities; lower is better.",
            "confusion_matrix_order": "rows actual, columns predicted; labels [0, 1]; [[TN, FP], [FN, TP]]",
            "zero_division": 0,
        },
        "configurations": configurations, "validation_results": results,
        "class_weight_comparison": weighting_comparison.to_dict(orient="records"),
        "provisional_recommendation": recommendation,
        "timing": {
            "method": "perf_counter; one fit and one validation probability batch per configuration, no warm-up",
            "fit_includes": "cleaning, learned preprocessing and classifier fitting",
            "prediction_includes": "full raw-input pipeline.predict_proba and probability checks",
            "excludes": "metrics, plotting and file I/O",
            "interpretation": "Preliminary local batch measurements, not per-request or final API latency benchmarks.",
        },
        "safeguards": {
            "test_predictors_prepared": False, "test_predictors_transformed": False,
            "test_scored": False, "validation_used_for_fitting": False,
            "threshold_optimized": False, "probabilities_calibrated": False,
            "serialized_models_created": False,
        },
        "limitations": [
            "AP tolerance 0.01 is an engineering convention, not statistical significance.",
            "Class-weighted probabilities may not be calibrated real-world churn probabilities; no calibration performed.",
            "Brier score measures overall probability quality, not calibration alone.",
            "Single validation split; no confidence intervals, hyperparameter search or threshold optimization.",
            "Cross-sectional data cannot verify future-period performance or prediction-time feature availability.",
            "Do not refit on training+validation when reproducing this fitted training-only candidate.",
        ],
        "source_sha256": {
            f"src/{name}": hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
            for name in ["data_pipeline.py", "train.py", "evaluate.py"]
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    # No rounding: CSV round-trip precision and JSON's float representation retain
    # the calculated values. Only console summaries and plot labels are rounded.
    comparison.to_csv(output_dir / "validation_comparison.csv", index=False)
    weighting_comparison.to_csv(output_dir / "class_weight_comparison.csv", index=False)
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    save_validation_figures(y_validation, probabilities_by_model, output_dir / "figures")
    with (output_dir / "training_run.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, allow_nan=False)
        file.write("\n")
    print(comparison.round(6).to_string(index=False))
    print("Balanced training class weights:", class_weights)
    print("Provisional recommendation:", recommendation["model"])
    return pipelines, comparison


def main() -> None:
    run_experiments()


if __name__ == "__main__":
    main()
