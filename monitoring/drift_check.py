"""Offline training-reference monitoring; no fitting, HTTP requests or scheduling.

Run from the repository root: conda run -n telco-churn python -m monitoring.drift_check
Exact KS observations remain in memory. Reload the verified training population
for subsequent exact KS comparisons; saved PSI histograms alone are insufficient.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import tempfile
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    CATEGORICAL_FEATURES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, IDENTIFIER_COLUMN,
    NUMERICAL_FEATURES, clean_features, load_dataset, prepare_partition,
    split_dataset, validate_features,
)
from src.evaluate import predict_churn_probability
from src.verify_artifact import load_verified_artifact, sha256_file


ROOT = Path(__file__).resolve().parents[1]
EPSILON = 1e-6
MIN_VALID_RECORDS = 1000
OUTPUT_NAMES = [
    "monitoring_reference.json", "drift_summary.csv", "monitoring_report.json",
    "figures/monitoring_feature_psi.png", "figures/monitoring_prediction_distributions.png",
]
RULES = {
    "psi": {"warning": 0.10, "critical": 0.25, "comparison": ">="},
    "missing_increase_pp": {"warning": 5.0, "critical": 10.0, "comparison": ">="},
    "unseen_rate": {"warning": 0.01, "critical": 0.05, "comparison": ">="},
    "invalid_rate": {"warning": 0.0, "critical": 0.01,
                     "warning_comparison": ">", "critical_comparison": ">="},
    "absolute_flagged_change_pp": {"warning": 5.0, "critical": 10.0, "comparison": ">="},
    "system": {
        "p95_ms": {"warning": 450.0, "critical": 750.0, "comparison": ">"},
        "p99_ms": {"warning": 600.0, "critical": 1000.0, "comparison": ">"},
        "failure_rate": {"warning": 0.01, "critical": 0.05, "comparison": ">"},
    },
    "windows": {
        "system_minutes": 5, "minimum_attempts": 1000, "minimum_latency_successes": 1000,
        "data_and_prediction": "daily", "minimum_valid_records": MIN_VALID_RECORDS,
        "escalation": "Two consecutive eligible breached windows; independent scenarios are not consecutive windows.",
        "immediate": ["model_not_ready", "artifact_integrity_failure"],
        "recovery": "Two consecutive eligible normal windows.",
        "insufficient_samples": "Insufficient evidence, never stable; do not count as an eligible window.",
    },
    "scope": "Provisional engineering targets, not SLAs or statistically guaranteed drift boundaries.",
}


def alert_severity(value: float | None, warning: float, critical: float,
                   *, strict: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "unavailable"
    if (value > critical) if strict else (value >= critical):
        return "critical"
    if (value > warning) if strict else (value >= warning):
        return "warning"
    return "stable"


def _combined(severities) -> str:
    for severity in ("critical", "warning", "insufficient_evidence", "unavailable", "stable"):
        if severity in severities:
            return severity
    return "unavailable"


def calculate_psi(reference_proportions, current_proportions,
                  epsilon: float = EPSILON) -> float:
    """Add epsilon to every aligned proportion, renormalize, then calculate PSI."""
    reference = np.asarray(reference_proportions, dtype=float)
    current = np.asarray(current_proportions, dtype=float)
    if (reference.ndim != 1 or reference.size == 0 or reference.shape != current.shape
            or not np.isfinite(reference).all() or not np.isfinite(current).all()
            or (reference < 0).any() or (current < 0).any()
            or reference.sum() <= 0 or current.sum() <= 0
            or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("PSI requires aligned, finite, nonnegative, nonempty distributions and positive epsilon.")
    reference = reference / reference.sum() + epsilon
    current = current / current.sum() + epsilon
    reference /= reference.sum()
    current /= current.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))


def build_numerical_bins(values: pd.Series, bins: int = 10) -> dict:
    observed = values.dropna().to_numpy(dtype=float)
    if type(bins) is not int or bins < 2 or not len(observed) or not np.isfinite(observed).all():
        raise ValueError("Numerical reference needs finite observed values and at least two requested bins.")
    unique = np.unique(observed)
    if len(unique) == 1:
        return {"kind": "constant", "value": float(unique[0]),
                "observed_buckets": ["below", "equal", "above"], "missing_bucket": True}
    cuts = np.unique(np.quantile(observed, np.arange(1, bins) / bins, method="linear"))
    return {"kind": "quantile", "cut_points": cuts.tolist(),
            "outer_boundaries": [None, None], "outer_meaning": "negative and positive infinity",
            "intervals": "right-closed: values equal to a cut point enter the lower bin",
            "quantile_method": "linear", "missing_bucket": True}


def _distribution(values: pd.Series, definition: dict) -> dict:
    observed = values.dropna()
    if definition["kind"] == "categorical":
        categories = definition["categories"]
        counts = [int(observed.eq(category).sum()) for category in categories]
        counts += [int(values.isna().sum()), int((~observed.isin(categories)).sum())]
    else:
        numeric = observed.to_numpy(dtype=float)
        if definition["kind"] == "constant":
            constant = definition["value"]
            counts = [int((numeric < constant).sum()), int((numeric == constant).sum()),
                      int((numeric > constant).sum())]
        else:
            cuts = definition["cut_points"]
            indices = np.searchsorted(cuts, numeric, side="left")
            counts = np.bincount(indices, minlength=len(cuts) + 1).tolist()
        counts += [int(values.isna().sum())]
    total = sum(counts)
    return {"counts": counts, "proportions": [count / total for count in counts] if total else None,
            "denominator": total}


def _raw_missing_counts(features: pd.DataFrame) -> dict:
    """Recognize only the blank-as-missing fields already accepted by cleaning."""
    counts = {}
    for feature in FEATURE_COLUMNS:
        values = features[feature]
        missing = values.isna()
        if feature in CATEGORICAL_FEATURES or feature == "TotalCharges":
            missing = missing | values.map(lambda value: isinstance(value, str) and not value.strip())
        counts[feature] = int(missing.sum())
    return counts


def load_training_population(data_path: Path, metadata: dict) -> pd.DataFrame:
    """Verify raw CSV bytes and ordered membership, then return ONLY training X."""
    provenance = metadata["training_provenance"]
    if sha256_file(data_path) != provenance["dataset_sha256"]:
        raise ValueError("Dataset fingerprint differs from the accepted production reference.")
    data = load_dataset(data_path)
    training, _, _ = split_dataset(data)
    expected = provenance["partitions"]["training"]
    fingerprint = hashlib.sha256("\n".join(training[IDENTIFIER_COLUMN]).encode()).hexdigest()
    if (len(training) != expected["records"] or len(training) != metadata["training_record_count"]
            or fingerprint != expected["ordered_customer_id_sha256"]):
        raise ValueError("Training size or ordered customer membership differs from metadata.")
    features, _, _ = prepare_partition(training)
    return features


def build_reference(training_features: pd.DataFrame, pipeline: Pipeline, metadata: dict) -> dict:
    if len(training_features) != metadata["training_record_count"]:
        raise ValueError("Monitoring reference must use the complete original training population.")
    cleaned = clean_features(training_features)
    raw_missing = _raw_missing_counts(training_features)
    feature_reference = {}
    for feature in FEATURE_COLUMNS:
        definition = (build_numerical_bins(cleaned[feature]) if feature in NUMERICAL_FEATURES
                      else {"kind": "categorical", "categories": sorted(cleaned[feature].dropna().unique().tolist()),
                            "extra_buckets": ["missing", "unseen"]})
        feature_reference[feature] = {
            "definition": definition, **_distribution(cleaned[feature], definition),
            "raw_missing_count": raw_missing[feature],
            "raw_missing_rate": raw_missing[feature] / len(cleaned),
            "cleaned_missing_count": int(cleaned[feature].isna().sum()),
            "cleaned_missing_rate": float(cleaned[feature].isna().mean()),
        }
    scores = predict_churn_probability(pipeline, training_features)
    score_definition = {"kind": "quantile", "cut_points": np.linspace(0, 1, 11)[1:-1].tolist(),
                        "outer_boundaries": [0.0, 1.0], "intervals": "right-closed", "missing_bucket": True}
    flagged = int((scores >= metadata["threshold"]).sum())
    conditional_fills = raw_missing["TotalCharges"] - int(cleaned["TotalCharges"].isna().sum())
    return {
        "schema_version": 1, "sample_size": len(cleaned), "model": metadata["model"],
        "model_version": metadata["model_version"], "artifact_sha256": metadata["artifact_sha256"],
        "threshold": metadata["threshold"], "feature_columns": FEATURE_COLUMNS,
        "dataset_sha256": metadata["training_provenance"]["dataset_sha256"],
        "training_partition": metadata["training_provenance"]["partitions"]["training"],
        "features": feature_reference, "conditional_totalcharges_fills": conditional_fills,
        "predictions": {"definition": score_definition, **_distribution(pd.Series(scores), score_definition),
                        "mean_score": float(scores.mean()), "median_score": float(np.median(scores)),
                        "flagged_count": flagged, "flagged_rate": flagged / len(scores)},
        "method": {"psi_epsilon": EPSILON, "smoothing": "Add epsilon to aligned proportions and renormalize.",
                   "feature_view": "Deterministic cleaning only, before learned imputation or scaling.",
                   "ks": "Two-sided descriptive statistic only; exact reference observations remain in memory.",
                   "later_ks": "Reload the verified original training population; histogram bins cannot recover exact KS.",
                   "score_bins": "Fixed deciles across [0, 1], defined before examining scenarios."},
    }


def make_monitoring_scenarios(training_features: pd.DataFrame,
                             sample_size: int = 1000) -> tuple[dict[str, pd.DataFrame], dict]:
    if sample_size != 1000 or len(training_features) < sample_size:
        raise ValueError("The approved demonstration requires exactly 1000 records per scenario.")
    stable = training_features.sample(n=sample_size, replace=False, random_state=42).copy(deep=True)
    numerical = stable.copy(deep=True)
    for feature in ["MonthlyCharges", "TotalCharges"]:
        # Preserve existing missing/blank entries, including zero-tenure blanks.
        present = ~numerical[feature].isna()
        present &= ~numerical[feature].map(lambda value: isinstance(value, str) and not value.strip())
        numerical[feature] = numerical[feature].astype(object)
        numerical.loc[present, feature] = pd.to_numeric(numerical.loc[present, feature]) * 1.25
    month_to_month = training_features["Contract"].eq("Month-to-month")
    categorical = pd.concat([
        training_features.loc[month_to_month].sample(n=700, replace=True, random_state=43),
        training_features.loc[~month_to_month].sample(n=300, replace=True, random_state=43),
    ]).sample(frac=1, random_state=43).copy(deep=True)
    quality = stable.copy(deep=True).astype(object)
    order = np.random.default_rng(44).permutation(sample_size)
    changes = [
        ("MonthlyCharges", 0, 100, None), ("TotalCharges", 100, 200, None),
        ("TechSupport", 200, 300, None), ("PaymentMethod", 300, 350, "Synthetic unseen payment"),
        ("Contract", 350, 400, "Synthetic unseen contract"),
    ]
    injections = []
    before_missing = _raw_missing_counts(stable)
    for feature, start, stop, value in changes:
        positions = order[start:stop]
        before = _raw_missing_counts(stable.iloc[positions])[feature]
        quality.iloc[positions, quality.columns.get_loc(feature)] = value
        injections.append({"feature": feature, "assigned_records": len(positions),
                           "assigned_percent": len(positions) / sample_size * 100,
                           "preexisting_missing_in_group": before,
                           "new_missing_records": len(positions) - before if value is None else 0,
                           "change": "missing" if value is None else "unseen category"})
    descriptions = {
        "A": {"records": 1000, "seed": 42, "method": "Training sample without replacement."},
        "B": {"records": 1000, "source": "A", "billing_multiplier": 1.25,
              "affected_features": ["MonthlyCharges", "TotalCharges"], "affected_records": 1000,
              "method": "Multiply present billing values only; preserve tenure and missing entries."},
        "C": {"records": 1000, "seed": 43, "month_to_month_count": 700, "other_contract_count": 300,
              "month_to_month_rate": float(categorical["Contract"].eq("Month-to-month").mean()),
              "method": "Separate whole-row samples with replacement, both seed 43; concatenate and shuffle with seed 43."},
        "D": {"records": 1000, "source": "A", "seed": 44, "injections": injections,
              "distinct_modified_records": int(len(np.unique(order[:400]))),
              "preexisting_raw_missing_counts": before_missing,
              "achieved_raw_missing_counts": _raw_missing_counts(quality),
              "method": "default_rng(44) permutation; disjoint positional slices 0:100, 100:200, 200:300, 300:350, 350:400."},
    }
    return {"A": stable, "B": numerical, "C": categorical, "D": quality}, descriptions


def _valid_rows(features: pd.DataFrame) -> pd.DataFrame:
    try:
        validate_features(features)
        return features.copy(deep=True)
    except (ValueError, TypeError, OverflowError):
        valid_positions = []
        for position in range(len(features)):
            try:
                validate_features(features.iloc[[position]])
            except (ValueError, TypeError, OverflowError):
                continue
            valid_positions.append(position)
        return features.iloc[valid_positions].copy(deep=True)


def evaluate_window(features: pd.DataFrame, reference: dict, pipeline: Pipeline, metadata: dict,
                    *, ks_reference: pd.DataFrame) -> dict:
    """Reject/count invalid rows, never score them, and keep sample eligibility explicit."""
    if (not features.columns.is_unique or any(feature not in features for feature in FEATURE_COLUMNS)
            or any(feature not in FEATURE_COLUMNS for feature in features.columns)):
        return {"status": "unavailable", "reason": "schema_mismatch", "attempted_records": len(features),
                "valid_records": None, "invalid_records": None, "scored_records": 0, "rows": []}
    if features.empty:
        return {"status": "insufficient_evidence", "attempted_records": 0, "valid_records": 0,
                "invalid_records": 0, "scored_records": 0, "rows": []}
    valid = _valid_rows(features)
    attempted, count = len(features), len(valid)
    invalid = attempted - count
    invalid_rate = invalid / attempted
    invalid_severity = ("critical" if invalid_rate >= 0.01 else "warning" if invalid else "stable")
    if attempted < MIN_VALID_RECORDS:
        invalid_severity = "insufficient_evidence"
    result = {"status": "complete" if count >= MIN_VALID_RECORDS else "insufficient_evidence",
              "attempted_records": attempted, "valid_records": count, "invalid_records": invalid,
              "invalid_rate": invalid_rate, "scored_records": count, "eligible": count >= MIN_VALID_RECORDS,
              "invalid_candidate_severity": invalid_severity, "features": {}, "rows": []}
    if not count:
        result["candidate_severity"] = _combined([invalid_severity, "insufficient_evidence"])
        return result
    cleaned = clean_features(valid)
    raw_missing = _raw_missing_counts(features)
    valid_raw_missing = _raw_missing_counts(valid)
    severities = [invalid_severity]
    for feature in FEATURE_COLUMNS:
        expected = reference["features"][feature]
        distribution = _distribution(cleaned[feature], expected["definition"])
        psi = calculate_psi(expected["proportions"], distribution["proportions"])
        raw_rate = raw_missing[feature] / attempted
        cleaned_rate = float(cleaned[feature].isna().mean())
        raw_change = 100 * (raw_rate - expected["raw_missing_rate"])
        cleaned_change = 100 * (cleaned_rate - expected["cleaned_missing_rate"])
        missing_severity = alert_severity(max(raw_change, cleaned_change), 5, 10)
        psi_severity = alert_severity(psi, 0.10, 0.25)
        detail = {**distribution, "psi": psi}
        row = {"kind": "numerical" if feature in NUMERICAL_FEATURES else "categorical", "feature": feature,
               "attempted_records": attempted, "valid_records": count, "psi": psi,
               "raw_missing_count": raw_missing[feature], "raw_missing_denominator": attempted,
               "raw_missing_rate": raw_rate, "accepted_raw_missing_count": valid_raw_missing[feature],
               "cleaned_missing_count": int(cleaned[feature].isna().sum()),
               "cleaned_missing_denominator": count, "cleaned_missing_rate": cleaned_rate,
               "raw_missing_increase_pp": raw_change, "cleaned_missing_increase_pp": cleaned_change}
        feature_severities = [psi_severity, missing_severity]
        if feature in NUMERICAL_FEATURES:
            left = np.asarray(expected["counts"][:-1], dtype=float)
            right = np.asarray(distribution["counts"][:-1], dtype=float)
            row["observed_value_psi"] = calculate_psi(left, right) if left.sum() and right.sum() else None
            observed = cleaned[feature].dropna()
            ks_values = ks_reference[feature].dropna()
            row["ks_statistic"] = float(ks_2samp(ks_values, observed).statistic) if len(observed) and len(ks_values) else None
            row["observed_records"] = len(observed)
            row["observed_status"] = "available_descriptive" if len(observed) else "insufficient_evidence"
        else:
            unseen_count = distribution["counts"][-1]
            row["unseen_count"], row["unseen_rate"] = unseen_count, unseen_count / count
            unseen_severity = alert_severity(unseen_count / count, 0.01, 0.05)
            row["unseen_candidate_severity"] = unseen_severity if result["eligible"] else "insufficient_evidence"
            feature_severities.append(unseen_severity)
            # Known-category composition excludes missing and unseen buckets.
            left, right = np.asarray(expected["counts"][:-2]), np.asarray(distribution["counts"][:-2])
            row["observed_value_psi"] = calculate_psi(left, right) if left.sum() and right.sum() else None
        row["psi_severity"] = psi_severity if result["eligible"] else "insufficient_evidence"
        row["missing_candidate_severity"] = missing_severity if result["eligible"] else "insufficient_evidence"
        row["candidate_severity"] = _combined(feature_severities) if result["eligible"] else "insufficient_evidence"
        detail.update(row)
        result["features"][feature] = detail
        result["rows"].append(row)
        severities.append(row["candidate_severity"])
    scores = predict_churn_probability(pipeline, valid)
    prediction_reference = reference["predictions"]
    prediction_distribution = _distribution(pd.Series(scores), prediction_reference["definition"])
    score_psi = calculate_psi(prediction_reference["proportions"], prediction_distribution["proportions"])
    flagged = int((scores >= metadata["threshold"]).sum())
    change = 100 * (flagged / count - prediction_reference["flagged_rate"])
    prediction_severity = _combined([alert_severity(score_psi, .10, .25), alert_severity(abs(change), 5, 10)])
    result["predictions"] = {
        **prediction_distribution, "psi": score_psi, "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)), "flagged_count": flagged, "flagged_rate": flagged / count,
        "flagged_rate_change_pp": change, "absolute_flagged_rate_change_pp": abs(change),
        "threshold": metadata["threshold"],
        "candidate_severity": prediction_severity if result["eligible"] else "insufficient_evidence",
    }
    result["conditional_totalcharges_fills"] = valid_raw_missing["TotalCharges"] - int(cleaned["TotalCharges"].isna().sum())
    result["rows"].append({"kind": "prediction", "feature": "score", "valid_records": count,
                           **{key: value for key, value in result["predictions"].items() if key not in {"counts", "proportions"}}})
    result["rows"].append({"kind": "input_quality", "feature": "invalid_records",
                           "attempted_records": attempted, "valid_records": count,
                           "invalid_records": invalid, "invalid_rate": invalid_rate,
                           "candidate_severity": invalid_severity})
    result["candidate_severity"] = _combined(severities + [result["predictions"]["candidate_severity"]])
    result["rows"].append({"kind": "scenario", "feature": "overall", "valid_records": count,
                           "candidate_severity": result["candidate_severity"]})
    return result


def evaluate_system_health(metrics: dict, rules: dict = RULES) -> dict:
    """Strict boundaries, per-metric sample eligibility; no actual persistence engine."""
    attempts, successes = metrics.get("attempts", 0), metrics.get("successes", 0)
    checks = {}
    for field, thresholds in rules["system"].items():
        eligible = successes >= 1000 if field != "failure_rate" else attempts >= 1000
        checks[field] = (alert_severity(metrics.get(field), thresholds["warning"], thresholds["critical"], strict=True)
                         if eligible else "insufficient_evidence")
    immediate = []
    for field in ["model_ready", "artifact_integrity"]:
        checks[field] = "critical" if metrics.get(field) is False else "stable" if metrics.get(field) is True else "unavailable"
        if checks[field] == "critical":
            immediate.append(field)
    comparable = metrics.get("concurrency") == 5
    return {"metrics": metrics, "checks": checks, "candidate_severity": _combined(list(checks.values())),
            "comparable_to_concurrency_5": comparable, "immediate_escalation_reasons": immediate,
            "ordinary_escalation": "Not established: historical/synthetic snapshots, not consecutive eligible windows.",
            "interpretation": "Comparable-workload candidate" if comparable else "Diagnostic comparison only; different concurrency is not a concurrency-5 incident."}


def _system_demonstration() -> list[dict]:
    results = []
    for row in pd.read_csv(ROOT / "results/benchmark_summary.csv").to_dict("records"):
        statuses = json.loads(row["http_status_distribution_json"])
        client_errors = statuses.get("422", 0)
        operational_failures = row["failed_requests"] - client_errors
        results.append(evaluate_system_health({
            "source": "accepted_benchmark", "scenario": row["scenario"], "concurrency": row["concurrency"],
            "attempts": row["attempted_requests"], "successes": row["successful_requests"],
            "p95_ms": row["latency_p95_ms"], "p99_ms": row["latency_p99_ms"],
            "successful_predictions_per_second": row["successful_predictions_per_second"],
            "failure_rate": operational_failures / row["attempted_requests"],
            "operational_failure_count": operational_failures, "http_422_count": client_errors,
            "model_ready": True, "artifact_integrity": True,
            "context": "Accepted benchmark snapshot, not a five-minute production window."}))
    base = {"source": "hypothetical_not_measured", "concurrency": 5, "attempts": 1200, "successes": 1176,
            "p95_ms": 500, "p99_ms": 650, "failure_rate": .02, "http_422_count": 0,
            "model_ready": True, "artifact_integrity": True}
    examples = [
        {**base, "scenario": "hypothetical_warning"},
        {**base, "scenario": "hypothetical_critical", "successes": 1128, "p95_ms": 800, "p99_ms": 1100, "failure_rate": .06},
        {**base, "scenario": "hypothetical_not_ready", "model_ready": False},
        {**base, "scenario": "hypothetical_integrity_failure", "artifact_integrity": False},
    ]
    results.extend(evaluate_system_health(example) for example in examples)
    return results


def _policies() -> dict:
    return {
        "concept_drift": {
            "status": "Strategy only: no actual concept drift measured.",
            "prospective_outcome": "Proposed service cancellation within 30 days after prediction; agree business definition first.",
            "alignment": "Securely join prediction timestamp, model version, score, threshold and decision to matured outcomes; do not export customer identifiers to this repository.",
            "incomplete_labels": "Not-yet-matured or incomplete outcomes remain unknown, never assumed retained.",
            "cohorts": "Monthly matured cohorts; at least 1000 labels and 100 examples of each class.",
            "coverage": "Track label coverage, delays, selection bias, churn prevalence and retention-intervention exposure.",
            "metrics": ["average_precision", "roc_auc", "precision", "recall", "estimated_cost_per_customer"],
            "triggers": {"ap_or_roc_auc_absolute_drop": .05, "precision_or_recall_drop_pp": 10,
                         "estimated_cost_per_customer_relative_increase": .20, "eligible_cohorts_required": 2},
            "baseline": "Establish a comparable prospective outcome/horizon baseline first. Historical validation/test metrics are descriptive context only.",
            "investigation": "Separate concept drift from prevalence shifts, data quality, incomplete labels, intervention effects and sampling variability before approved retraining.",
            "costs": "Illustrative INR 100 per FP and INR 500 per FN; not measured financial savings or ROI.",
        },
        "response_policy": {
            "stable": "Continue operation; retain aggregate monitoring results.",
            "warning": "Investigate affected features, upstream sources, sample sizes and recent changes.",
            "critical_data_or_prediction": "Investigate promptly; consider manual review or temporary suspension of automated retention decisions.",
            "latency_or_failure": "Investigate workload and resources; retain controlled errors, never fabricate predictions.",
            "readiness_or_integrity": "Immediate investigation; keep model unavailable until trusted compatible artifacts are verified.",
            "confirmed_performance_degradation": "Investigate labels and interventions, then seek approval for retraining and validation.",
            "api_fallback": "Existing HTTP 422 invalid input, 503 unavailable model, 500 inference failure; no serving modifications.",
            "automation": "No automatic threshold changes, retraining, deployment or rollback.",
            "rollback": "Only a previously validated compatible artifact, if available, following approval.",
        },
        "limitations": [
            "Cross-sectional dataset without timestamps; simulated changes are not actual temporal drift.",
            "Training observations overlap simulated windows; KS is descriptive, with no p-values or independence claims.",
            "PSI depends on bin definitions and epsilon smoothing; thresholds are heuristic.",
            "Prediction drift is not proof of performance degradation or concept drift; scores remain uncalibrated.",
            "Reference scores are in-sample distributional baselines, not unbiased predictive-performance estimates.",
            "Independent scenarios are not persistent production windows; this is not continuous monitoring.",
            "Exact later KS comparisons require reloading verified training observations; only aggregates are saved.",
            "System thresholds apply to comparable concurrency-5 workloads, not SLAs; no additional HTTP measurements.",
            "All-null valid records may score but contain little customer-specific information and may be unreliable.",
        ],
    }


def save_monitoring_figures(reference: dict, results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    names = list(results)
    matrix = np.array([[results[name]["features"][feature]["psi"] for feature in FEATURE_COLUMNS] for name in names])
    with plt.rc_context({"font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(15, 8), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1]})
        image = axes[0].imshow(matrix.T, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(.25, matrix.max()))
        axes[0].set_xticks(range(4), [f"{name}" for name in names])
        axes[0].set_yticks(range(len(FEATURE_COLUMNS)), FEATURE_COLUMNS)
        axes[0].set(title="All feature PSI (missing/unseen included)", xlabel="Scenario")
        fig.colorbar(image, ax=axes[0], label="PSI")
        positions = np.arange(4)
        for offset, (feature, label) in enumerate([( "MonthlyCharges", "Monthly charges"), ("Contract", "Contract"), ("PaymentMethod", "Payment method")]):
            axes[1].bar(positions + (offset - 1) * .24,
                        [results[name]["features"][feature]["psi"] for name in names], width=.24, label=label)
        axes[1].axhline(.10, color="#b8860b", linestyle="--", label="Warning ≥0.10")
        axes[1].axhline(.25, color="firebrick", linestyle=":", label="Critical ≥0.25")
        axes[1].set_xticks(positions, names)
        axes[1].set(title="Selected features and severity boundaries", xlabel="Scenario", ylabel="PSI")
        axes[1].legend(fontsize=9)
        fig.suptitle("Training-reference input drift: A reference-like; B billing; C contract mix; D quality stress")
        fig.savefig(output_dir / "monitoring_feature_psi.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        centers = np.arange(.05, 1, .1)
        baseline = reference["predictions"]["proportions"][:-1]
        for axis, (name, result) in zip(axes.flat, results.items()):
            predictions = result["predictions"]
            axis.plot(centers, baseline, marker="o", label="Training reference")
            axis.plot(centers, predictions["proportions"][:-1], marker="s", label=f"Scenario {name}")
            axis.axvline(reference["threshold"], color="grey", linestyle="--", label="Locked threshold")
            axis.set(xlabel="Uncalibrated churn probability score", ylabel="Proportion",
                     title=f"{name}: score PSI={predictions['psi']:.3f}; flagged={predictions['flagged_rate']:.1%}", xlim=(0, 1))
            axis.legend(fontsize=8)
        fig.suptitle("Prediction distributions — descriptive drift, not measured performance degradation")
        fig.savefig(output_dir / "monitoring_prediction_distributions.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def _protected_hashes() -> dict:
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in ROOT.rglob("*")
            if path.is_file() and not any(part in {".git", "__pycache__", ".pytest_cache"}
                                         for part in path.relative_to(ROOT).parts)}


def run_monitoring_demo(output_dir: Path | None = None) -> dict:
    output_dir = ROOT / "results" if output_dir is None else Path(output_dir)
    if any((output_dir / name).exists() for name in OUTPUT_NAMES):
        raise FileExistsError("Monitoring outputs already exist; use a new --output-dir, never overwrite accepted results.")
    protected = _protected_hashes()
    accepted_verification = json.loads((ROOT / "results/artifact_verification.json").read_text())
    if sha256_file(ROOT / "artifacts/model_metadata.json") != accepted_verification["metadata_sha256"]:
        raise ValueError("Production metadata fingerprint differs from the accepted artifact-verification record.")
    pipeline, metadata = load_verified_artifact(ROOT / "artifacts/model_pipeline.joblib", ROOT / "artifacts/model_metadata.json")
    state_before = joblib.hash(pipeline)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        training = load_training_population(DEFAULT_DATA_PATH, metadata)
        training_before = joblib.hash(training)
        reference = build_reference(training, pipeline, metadata)
        reference["environment"] = {"python": platform.python_version(),
                                    "packages": {package: version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib"]}}
        scenarios, descriptions = make_monitoring_scenarios(training)
        ks_reference = clean_features(training).loc[:, NUMERICAL_FEATURES]
        results = {name: evaluate_window(features, reference, pipeline, metadata, ks_reference=ks_reference)
                   for name, features in scenarios.items()}
        # Six handwritten records: two valid, four invalid. No new 1000-row scenario.
        from src.verify_artifact import synthetic_inference_records
        ordinary = synthetic_inference_records().iloc[0].to_dict()
        invalid_demo = pd.DataFrame([
            ordinary, {**ordinary, "MonthlyCharges": None}, {**ordinary, "tenure": -1},
            {**ordinary, "tenure": 1.5}, {**ordinary, "MonthlyCharges": True},
            {**ordinary, "TotalCharges": "malformed"},
        ], columns=FEATURE_COLUMNS, dtype=object)
        invalid_result = evaluate_window(invalid_demo, reference, pipeline, metadata, ks_reference=ks_reference)
        if invalid_result["invalid_records"] != 4 or invalid_result["scored_records"] != 2:
            raise ValueError("Invalid-record demonstration did not exclude the four invalid records.")
        if joblib.hash(training) != training_before or joblib.hash(pipeline) != state_before:
            raise ValueError("Monitoring unexpectedly changed the training data or fitted model state.")
        report = {
            "execution_status": "complete", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "reproduction_command": "conda run -n telco-churn python -m monitoring.drift_check",
            "reference_provenance": {key: reference[key] for key in ["model", "model_version", "artifact_sha256", "dataset_sha256", "training_partition", "threshold", "feature_columns", "sample_size"]},
            "input_sha256": {relative: protected[relative] for relative in [
                "monitoring/drift_check.py", "src/data_pipeline.py", "src/evaluate.py", "src/verify_artifact.py",
                "artifacts/model_metadata.json", "artifacts/model_pipeline.joblib", "results/benchmark_summary.csv",
                "results/benchmark_metadata.json", "results/validation_reproduction.json", "results/final_test_metrics.json"]},
            "rules": RULES, "scenarios": descriptions, "results": results,
            "synthetic_validation_demo": {"description": "Six handwritten rows, two valid and four invalid; no HTTP requests.", **invalid_result},
            "system_health": _system_demonstration(), **_policies(),
            "historical_performance_context": {
                "validation": json.loads((ROOT / "results/validation_reproduction.json").read_text())["reproduced_metrics"],
                "test": json.loads((ROOT / "results/final_test_metrics.json").read_text())["operating_points"][0],
                "use": "Previously accepted aggregates only, not reevaluation or a valid prospective temporal baseline."},
            "verification": {"training_data_unchanged": True, "fitted_model_state_unchanged": True,
                             "fitting_performed": False, "validation_or_test_predictors_scored": False,
                             "protected_files_checked": len(protected)},
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        published = []
        with tempfile.TemporaryDirectory(prefix="telco-monitoring-") as temporary:
            stage = Path(temporary)
            save_monitoring_figures(reference, results, stage / "figures")
            rows = [{"scenario": name, **row} for name, result in results.items() for row in result["rows"]]
            pd.DataFrame(rows).to_csv(stage / "drift_summary.csv", index=False)
            changed = [name for name, fingerprint in protected.items() if not (ROOT / name).is_file() or sha256_file(ROOT / name) != fingerprint]
            if changed:
                raise ValueError("Protected files changed; refusing monitoring output publication.")
            report["verification"].update({"all_protected_files_unchanged": True,
                                           "artifact_sha256_after": sha256_file(ROOT / "artifacts/model_pipeline.joblib")})
            report["warnings"] = [{"category": item.category.__name__} for item in caught]
            for name, value in [("monitoring_reference.json", reference), ("monitoring_report.json", report)]:
                (stage / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            try:
                for name in OUTPUT_NAMES:
                    destination = output_dir / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as target:
                        published.append(destination)
                        with (stage / name).open("rb") as source:
                            shutil.copyfileobj(source, target)
            except Exception:
                for path in published:
                    path.unlink()
                raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    arguments = parser.parse_args()
    report = run_monitoring_demo(arguments.output_dir)
    print(json.dumps({"status": report["execution_status"], "reference": report["reference_provenance"],
                      "scenarios": {name: {"candidate_severity": result["candidate_severity"], "predictions": result["predictions"]}
                                    for name, result in report["results"].items()},
                      "verification": report["verification"], "warnings": report["warnings"]}, allow_nan=False))


if __name__ == "__main__":
    main()
