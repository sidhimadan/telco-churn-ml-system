"""Validation-only threshold and illustrative misclassification-cost analysis.

Run from the project root: conda run -n telco-churn python -m src.threshold_analysis
No classifiers are reconstructed or fitted. Financial values are hypothetical
estimated misclassification costs, never measured savings, revenue or ROI.
"""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from numbers import Real
from pathlib import Path
import platform

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from src.data_pipeline import DEFAULT_DATA_PATH, IDENTIFIER_COLUMN, TARGET_COLUMN, load_dataset, split_dataset
from src.evaluate import MODEL_LABELS, evaluate_predictions
from src.train import AP_TOLERANCE, verify_experiment_data


ROOT = Path(__file__).resolve().parents[1]
PRIMARY_COSTS = (100, 500)
COST_SCENARIOS = [(100, 100), (100, 200), (100, 500), (100, 1000)]
MIN_PRECISION = 0.50
METRIC_TIE_ATOL = 1e-12
LEARNED_MODELS = [name for name in MODEL_LABELS if name != "dummy_prior"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_costs(fp_cost: float, fn_cost: float) -> None:
    for cost in (fp_cost, fn_cost):
        if isinstance(cost, (bool, np.bool_)) or not isinstance(cost, Real) or not np.isfinite(cost) or cost < 0:
            raise ValueError("Costs must be finite, nonnegative numbers, not booleans.")
    if not np.isfinite(fp_cost + fn_cost) or fp_cost + fn_cost <= 0:
        raise ValueError("The cost sum must be finite and positive.")


def theoretical_threshold(fp_cost: float, fn_cost: float) -> float:
    """Reference rule FP/(FP+FN), valid under calibrated probabilities and this loss."""
    _validate_costs(fp_cost, fn_cost)
    return float(fp_cost / (fp_cost + fn_cost))


def load_verified_validation_results(results_dir: Path, data_path: Path) -> tuple[pd.DataFrame, dict]:
    """Check CSV identity/alignment, labels and metrics against accepted metadata.

    Raw splitting is used only for identity, class-count and integrity checks.
    No partition is prepared into model predictors. Test records never reach a
    threshold function. Phase 7 did not hash its CSV; new input hashes establish
    Phase 8 input identity, not retroactive proof of an unchanged Phase 7 CSV.
    """
    results_dir, data_path = Path(results_dir), Path(data_path)
    metadata = json.loads((results_dir / "training_run.json").read_text())
    if set(metadata["configurations"]) != set(MODEL_LABELS):
        raise ValueError("Expected exactly the five accepted model configurations.")
    for relative in ("src/data_pipeline.py", "src/train.py", "src/evaluate.py"):
        if _sha256(ROOT / relative) != metadata["source_sha256"].get(relative):
            raise ValueError(f"Accepted source fingerprint mismatch: {relative}")
    if platform.python_version() != metadata["environment"]["python"]:
        raise ValueError("Python version differs from the accepted experiment.")
    for package, expected in metadata["environment"]["packages"].items():
        if version(package) != expected:
            raise ValueError(f"Package version differs from the accepted experiment: {package}")
    data = load_dataset(data_path)
    partitions = split_dataset(data)
    actual_provenance = verify_experiment_data(data_path, partitions)
    # JSON represents integer class-count keys as strings.
    if json.loads(json.dumps(actual_provenance)) != metadata["provenance"]:
        raise ValueError("Partition provenance differs from training_run.json.")
    predictions = pd.read_csv(
        results_dir / "validation_predictions.csv", dtype={IDENTIFIER_COLUMN: str},
        converters={name: float for name in MODEL_LABELS},
    )
    expected_columns = [IDENTIFIER_COLUMN, "churn_true", *MODEL_LABELS]
    if predictions.columns.tolist() != expected_columns:
        raise ValueError("Unexpected or missing validation prediction columns.")
    ids = predictions[IDENTIFIER_COLUMN]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("Validation customer IDs must be present and unique.")
    validation = partitions[1]
    if len(predictions) != len(validation) or set(ids) != set(validation[IDENTIFIER_COLUMN]):
        raise ValueError("Validation customer membership does not match the original partition.")
    fingerprint = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    if fingerprint != metadata["provenance"]["partitions"]["validation"]["ordered_customer_id_sha256"]:
        raise ValueError("Ordered validation customer-ID fingerprint mismatch.")
    expected_labels = validation.set_index(IDENTIFIER_COLUMN)[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    if not np.array_equal(predictions["churn_true"].to_numpy(), expected_labels.loc[ids].to_numpy()):
        raise ValueError("Validation labels do not align with original customer IDs.")
    saved = {result["model"]: result for result in metadata["validation_results"]}
    if len(saved) != 5 or set(saved) != set(MODEL_LABELS):
        raise ValueError("Saved validation metric configurations are incomplete.")
    for name in MODEL_LABELS:
        metrics = evaluate_predictions(predictions["churn_true"], predictions[name], threshold=0.5)
        for key, actual in metrics.items():
            expected = saved[name][key]
            if key == "confusion_matrix":
                matches = actual == expected
            else:
                matches = np.isclose(actual, expected, rtol=0, atol=1e-12)
            if not matches:
                raise ValueError(f"Saved validation metric mismatch: {name}, {key}")
    return predictions, metadata


def _count_metrics(target: np.ndarray, prediction: np.ndarray) -> dict:
    """Compute threshold-dependent metrics from four counts, avoiding repeated AP."""
    tp = int(np.sum((target == 1) & prediction))
    fp = int(np.sum((target == 0) & prediction))
    fn = int(np.sum((target == 1) & ~prediction))
    tn = int(np.sum((target == 0) & ~prediction))
    flagged = tp + fp
    precision = tp / flagged if flagged else 0.0
    recall = tp / (tp + fn)
    f1_positive = 2 * tp / (2 * tp + fp + fn)
    f1_negative = 2 * tn / (2 * tn + fp + fn)
    return {
        "precision": precision, "recall": recall,
        "macro_f1": (f1_positive + f1_negative) / 2,
        "accuracy": (tp + tn) / len(target),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "flagged_customers": flagged, "flagged_percent": 100 * flagged / len(target),
        "validation_customers": len(target),
    }


def _recost(table: pd.DataFrame, fp_cost: float, fn_cost: float) -> pd.DataFrame:
    _validate_costs(fp_cost, fn_cost)
    table = table.copy(deep=True)
    table["fp_cost_inr"] = fp_cost
    table["fn_cost_inr"] = fn_cost
    table["total_cost_inr"] = table["fp"] * fp_cost + table["fn"] * fn_cost
    table["cost_per_customer_inr"] = table["total_cost_inr"] / table["validation_customers"]
    table["theoretical_threshold"] = theoretical_threshold(fp_cost, fn_cost)
    return table


def build_threshold_table(y_true, probabilities, fp_cost: float, fn_cost: float) -> pd.DataFrame:
    """Exhaust every attainable prediction set; never split identical scores.

    Include 0, 0.5, 1 and every distinct score. The upper flag-none boundary is
    represented by policy='flag_none', threshold=None, rather than publishing a
    production threshold above 1. Its internal sort position is above 1 only.
    """
    _validate_costs(fp_cost, fn_cost)
    ranking = evaluate_predictions(y_true, probabilities, threshold=0.5)
    target, probability = np.asarray(y_true), np.asarray(probabilities, dtype=float)
    thresholds = np.unique(np.r_[0.0, 0.5, 1.0, probability])
    rows = []
    for threshold in thresholds:
        row = _count_metrics(target, probability >= threshold)
        row.update(threshold=float(threshold), decision_policy="flag_all" if threshold == 0 else "threshold")
        rows.append(row)
    rows.append({**_count_metrics(target, np.zeros(len(target), dtype=bool)),
                 "threshold": None, "decision_policy": "flag_none"})
    table = pd.DataFrame(rows)
    for metric in ("average_precision", "roc_auc", "brier_score"):
        table[metric] = ranking[metric]
    return _recost(table, fp_cost, fn_cost)


def _choose(table: pd.DataFrame, criteria: list[tuple[str, bool]]) -> pd.Series:
    """Sequential deterministic ties; metric epsilon is numerical, not practical."""
    remaining = table.copy()
    remaining["threshold_order"] = remaining["threshold"].fillna(np.nextafter(1.0, np.inf))
    for column, maximize in criteria:
        best = remaining[column].max() if maximize else remaining[column].min()
        if column in {"macro_f1", "recall", "precision"}:
            mask = np.isclose(remaining[column], best, rtol=0, atol=METRIC_TIE_ATOL)
        else:
            mask = remaining[column].eq(best)
        remaining = remaining.loc[mask]
    return remaining.iloc[0].drop(labels="threshold_order")


def select_thresholds(table: pd.DataFrame, min_precision: float = MIN_PRECISION) -> pd.DataFrame:
    """Return four operating objectives, explicitly marking infeasible constraints."""
    if (isinstance(min_precision, (bool, np.bool_)) or not isinstance(min_precision, Real)
            or not np.isfinite(min_precision) or not 0 <= min_precision <= 1):
        raise ValueError("Minimum precision must be between 0 and 1.")
    default = table.loc[table["threshold"].eq(0.5)].iloc[0]
    macro = _choose(table, [("macro_f1", True), ("total_cost_inr", False), ("precision", True), ("threshold_order", True)])
    cost = _choose(table, [("total_cost_inr", False), ("macro_f1", True), ("recall", True), ("threshold_order", True)])
    rows = [{**point.to_dict(), "objective": name, "status": "feasible"} for name, point in
            [("default_0.5", default), ("maximum_macro_f1", macro), ("minimum_cost", cost)]]
    feasible = table.loc[table["precision"].ge(min_precision) & table["flagged_customers"].gt(0)]
    if feasible.empty:
        rows.append({"objective": "recall_with_minimum_precision", "status": "infeasible",
                     "reason": "No nonempty flagged group meets the minimum precision."})
    else:
        point = _choose(feasible, [("recall", True), ("total_cost_inr", False), ("precision", True), ("threshold_order", True)])
        rows.append({**point.to_dict(), "objective": "recall_with_minimum_precision", "status": "feasible"})
    result = pd.DataFrame(rows)
    result["minimum_precision_constraint"] = np.where(
        result["objective"].eq("recall_with_minimum_precision"), min_precision, np.nan
    )
    return result


def cost_reduction(default: dict, optimized: dict) -> dict:
    """Hypothetical default-minus-optimized costs; workload/metric deltas reverse.

    A zero-to-zero cost reduction is 0%. With zero baseline and nonzero optimized
    cost, the percentage is undefined (None), never infinite or divided by zero.
    """
    baseline, optimized_cost = float(default["total_cost_inr"]), float(optimized["total_cost_inr"])
    reduction = baseline - optimized_cost
    percentage = 100 * reduction / baseline if baseline else (0.0 if optimized_cost == 0 else None)
    return {
        "default_cost_inr": baseline, "optimized_cost_inr": optimized_cost,
        "estimated_cost_reduction_inr": reduction, "estimated_cost_reduction_percent": percentage,
        **{f"change_{metric}": optimized[metric] - default[metric]
           for metric in ("fp", "fn", "recall", "precision", "flagged_customers", "flagged_percent")},
    }


def _at_theoretical_threshold(table: pd.DataFrame, threshold: float) -> pd.Series:
    # The smallest candidate >= t has exactly the predictions at t: every observed
    # score is already a candidate. Preserve the actual theoretical threshold.
    point = table.loc[table["threshold"].ge(threshold)].sort_values("threshold").iloc[0].copy()
    point["threshold"] = threshold
    point["decision_policy"] = "flag_all" if threshold == 0 else "threshold"
    return point


def analyse_cost_sensitivity(
    threshold_tables: dict, scenarios: list[tuple] = COST_SCENARIOS
) -> pd.DataFrame:
    """Reuse confusion counts for fixed scenarios; no scoring or fitting occurs."""
    rows = []
    for fp_cost, fn_cost in scenarios:
        for name, original in threshold_tables.items():
            table = _recost(original, fp_cost, fn_cost)
            selection = select_thresholds(table)
            optimum = selection.loc[selection["objective"].eq("minimum_cost")].iloc[0].to_dict()
            default = selection.loc[selection["objective"].eq("default_0.5")].iloc[0].to_dict()
            theoretical = _at_theoretical_threshold(table, theoretical_threshold(fp_cost, fn_cost))
            rows.append({
                **optimum, **cost_reduction(default, optimum), "model": name,
                "primary_scenario": (fp_cost, fn_cost) == PRIMARY_COSTS,
                "theoretical_total_cost_inr": theoretical["total_cost_inr"],
                "theoretical_precision": theoretical["precision"],
                "theoretical_recall": theoretical["recall"],
                "theoretical_flagged_customers": theoretical["flagged_customers"],
                "theoretical_flagged_percent": theoretical["flagged_percent"],
                "theoretical_minus_minimum_cost_inr": theoretical["total_cost_inr"] - optimum["total_cost_inr"],
                "empirical_minus_theoretical_threshold": None if pd.isna(optimum["threshold"]) else optimum["threshold"] - theoretical["threshold"],
            })
    return pd.DataFrame(rows)


def _record(point: pd.Series | dict) -> dict:
    """Convert a scalar operating point to strict JSON, including absent thresholds."""
    return {key: None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
            for key, value in dict(point).items()}


def recommend_configuration(comparison: pd.DataFrame, training_metadata: dict) -> dict:
    """AP shortlist, then minimum scenario cost; never automatically select LR.

    Exact cost ties: simpler logistic family, lower Brier score, higher macro F1,
    higher recall, then stable model name. Timing measurements remain contextual.
    No extra cost tolerance or post-hoc change to the primary scenario is used.
    """
    minimum = comparison.loc[comparison["objective"].eq("minimum_cost") & comparison["model"].isin(LEARNED_MODELS)].copy()
    converged = {result["model"] for result in training_metadata["validation_results"] if result["converged"]}
    minimum = minimum.loc[minimum["model"].isin(converged)]
    if minimum.empty:
        raise ValueError("No converged learned configurations are eligible.")
    best_ap = float(minimum["average_precision"].max())
    eligible = minimum.loc[minimum["average_precision"].ge(best_ap - AP_TOLERANCE)].copy()
    eligible["complexity_order"] = (~eligible["model"].str.startswith("logistic_")).astype(int)
    eligible = eligible.sort_values(
        ["total_cost_inr", "complexity_order", "brier_score", "macro_f1", "recall", "model"],
        ascending=[True, True, True, False, False, True], kind="stable",
    )
    chosen = eligible.iloc[0].drop(labels="complexity_order")
    runner_up = eligible.iloc[1] if len(eligible) > 1 else None
    return {
        "status": "recommended_pending_explicit_approval", "model": chosen["model"],
        "threshold": None if pd.isna(chosen["threshold"]) else float(chosen["threshold"]),
        "decision_policy": chosen["decision_policy"], "positive_class": 1,
        "comparison_rule": "probability >= threshold" if chosen["decision_policy"] != "flag_none" else "Never flag a customer; threshold is null.",
        "validation_operating_point": _record(chosen), "best_learned_ap": best_ap,
        "ap_tolerance": AP_TOLERANCE, "eligible_models": eligible["model"].tolist(),
        "runner_up": None if runner_up is None else runner_up["model"],
        "runner_up_cost_gap_inr": None if runner_up is None else float(runner_up["total_cost_inr"] - chosen["total_cost_inr"]),
        "selection_policy": "Exclude dummy/non-converged; AP within 0.01 of best learned; lowest estimated primary cost. Exact cost ties: logistic simplicity, lower Brier, higher macro F1, higher recall, model name.",
        "tolerance_meaning": "Engineering convention, not statistical significance; no additional cost tolerance.",
    }


def save_threshold_figures(tables: dict, comparison: pd.DataFrame, sensitivity: pd.DataFrame,
                           selected: dict, output_dir: Path) -> None:
    """Four nonredundant 300-DPI figures. All INR values are hypothetical costs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = selected["model"]
    with plt.rc_context({"font.size": 10, "axes.grid": True}):
        fig, axis = plt.subplots(figsize=(10, 6), layout="constrained")
        table = tables[name].dropna(subset=["threshold"])
        for metric in ("precision", "recall", "macro_f1"):
            axis.plot(table["threshold"], table[metric], label=metric.replace("_", " ").title())
        points = comparison.loc[comparison["model"].eq(name) & comparison["status"].eq("feasible")]
        for _, point in points.iterrows():
            if pd.notna(point["threshold"]):
                axis.axvline(point["threshold"], linestyle="--", alpha=0.5,
                             label=f"{point['objective']}: {point['threshold']:.4f}")
        axis.set(xlabel="Churn probability threshold (≥)", ylabel="Metric", xlim=(0, 1), ylim=(0, 1.03),
                 title=f"Validation threshold trade-offs — {MODEL_LABELS[name]}")
        axis.legend(fontsize=8, loc="best")
        fig.savefig(output_dir / "validation_threshold_metrics.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(10, 6), layout="constrained")
        for model in LEARNED_MODELS:
            table = tables[model].dropna(subset=["threshold"])
            axis.plot(table["threshold"], table["total_cost_inr"], label=MODEL_LABELS[model])
            point = comparison.loc[comparison["model"].eq(model) & comparison["objective"].eq("minimum_cost")].iloc[0]
            if pd.notna(point["threshold"]):
                axis.scatter(point["threshold"], point["total_cost_inr"], s=35)
        axis.set(xlabel="Churn probability threshold (≥)", ylabel="Hypothetical total misclassification cost (INR)",
                 title="Validation cost curves — assumed FP INR 100, FN INR 500", xlim=(0, 1))
        axis.legend(fontsize=9)
        fig.savefig(output_dir / "validation_business_cost_vs_threshold.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
        labels = ["LR", "LR balanced", "RF", "RF balanced"]
        for axis, (fp_cost, fn_cost) in zip(axes.flat, COST_SCENARIOS):
            subset = sensitivity.loc[sensitivity["fp_cost_inr"].eq(fp_cost) & sensitivity["fn_cost_inr"].eq(fn_cost)].set_index("model").loc[LEARNED_MODELS]
            bars = axis.bar(labels, subset["cost_per_customer_inr"], color=["#4477aa", "#66aacc", "#cc6677", "#ddaa88"])
            axis.bar_label(bars, fmt="%.2f", padding=4)
            axis.set_ylim(0, max(1.0, subset["cost_per_customer_inr"].max() * 1.25))
            axis.set_title(f"FP:FN = {fp_cost}:{fn_cost}" + (" (primary)" if (fp_cost, fn_cost) == PRIMARY_COSTS else ""))
            axis.set_ylabel("Minimum hypothetical cost/customer (INR)")
            axis.tick_params(axis="x", rotation=15)
        fig.suptitle("Cost sensitivity — compare models within each assumed scenario", fontsize=14)
        fig.savefig(output_dir / "validation_cost_sensitivity.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        default = points.loc[points["objective"].eq("default_0.5")].iloc[0]
        optimum = selected["validation_operating_point"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
        vmax = max(max(point[key] for key in ("tn", "fp", "fn", "tp")) for point in (default, optimum))
        for axis, point, label in zip(axes, (default, optimum), ("Default", "Selected minimum cost")):
            matrix = np.array([[point["tn"], point["fp"]], [point["fn"], point["tp"]]], dtype=int)
            display = ConfusionMatrixDisplay(matrix, display_labels=["Retained", "Churned"])
            display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d", im_kw={"vmin": 0, "vmax": vmax})
            threshold_label = "flag none" if point["decision_policy"] == "flag_none" else f"t={point['threshold']:.6f}"
            axis.set_title(f"{label}: {threshold_label}\nFlagged {int(point['flagged_customers'])}; estimated INR {point['total_cost_inr']:,.0f}")
            axis.grid(False)
        fig.suptitle(f"Validation — {MODEL_LABELS[name]} (hypothetical FP/FN costs)")
        fig.savefig(output_dir / "validation_selected_threshold_confusion_matrices.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def run_threshold_analysis(results_dir: Path | None = None, data_path: Path | None = None,
                           output_dir: Path | None = None) -> dict:
    """Analyse accepted probabilities, save decisions, and stop before reconstruction."""
    results_dir = ROOT / "results" if results_dir is None else Path(results_dir)
    data_path = DEFAULT_DATA_PATH if data_path is None else Path(data_path)
    output_dir = results_dir if output_dir is None else Path(output_dir)
    predictions, metadata = load_verified_validation_results(results_dir, data_path)
    tables, comparisons = {}, []
    for name in MODEL_LABELS:
        tables[name] = build_threshold_table(predictions["churn_true"], predictions[name], *PRIMARY_COSTS)
        points = select_thresholds(tables[name])
        default = points.loc[points["objective"].eq("default_0.5")].iloc[0].to_dict()
        optimum = points.loc[points["objective"].eq("minimum_cost")].iloc[0].to_dict()
        if name == "dummy_prior":
            points = points.loc[points["objective"].isin(["default_0.5", "minimum_cost"])]
        points = points.copy()
        points["model"] = name
        for key, value in cost_reduction(default, optimum).items():
            points.loc[points["objective"].eq("minimum_cost"), key] = value
        comparisons.append(points)
    comparison = pd.concat(comparisons, ignore_index=True)
    sensitivity = analyse_cost_sensitivity(tables)
    # Infeasible policy rows need nullable integers, not fractional-looking counts.
    count_columns = ["tn", "fp", "fn", "tp", "flagged_customers", "validation_customers",
                     "change_fp", "change_fn", "change_flagged_customers", "theoretical_flagged_customers"]
    for frame in (comparison, sensitivity):
        for column in count_columns:
            if column in frame:
                frame[column] = frame[column].astype("Int64")
    selected = recommend_configuration(comparison, metadata)
    model = selected["model"]
    scenario_recommendations = []
    for costs in COST_SCENARIOS:
        subset = sensitivity.loc[sensitivity["fp_cost_inr"].eq(costs[0]) & sensitivity["fn_cost_inr"].eq(costs[1])]
        recommendation = recommend_configuration(subset, metadata)
        scenario_recommendations.append({
            "fp_cost_inr": costs[0], "fn_cost_inr": costs[1], "model": recommendation["model"],
            "threshold": recommendation["threshold"], "decision_policy": recommendation["decision_policy"],
            "total_cost_inr": recommendation["validation_operating_point"]["total_cost_inr"],
            "theoretical_threshold": theoretical_threshold(*costs),
        })
    selected.update({
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduction_command": "conda run -n telco-churn python -m src.threshold_analysis",
        "python_version": platform.python_version(),
        "package_versions": metadata["environment"]["packages"],
        "model_configuration": metadata["configurations"][model],
        "preprocessing": metadata["preprocessing"], "feature_columns": metadata["feature_columns"],
        "random_state": metadata["random_state"], "training_provenance": metadata["provenance"],
        "primary_cost_assumptions": {
            "currency": "INR", "false_positive": PRIMARY_COSTS[0], "false_negative": PRIMARY_COSTS[1],
            "true_positive": 0, "true_negative": 0,
            "formula": "Total cost = FP * FP cost + FN * FN cost; per-customer cost = total / validation records.",
            "description": "Illustrative assumptions, not actual IBM/telecom financial data or measured savings/ROI.",
        },
        "workload_definitions": {
            "flagged_customers": "TP + FP", "correctly_identified_churners": "TP",
            "missed_churners": "FN", "unnecessary_retention_alerts": "FP",
        },
        "theoretical_threshold_formula": "FP cost / (FP cost + FN cost)",
        "theoretical_threshold_assumptions": "Calibrated conditional probabilities and the simplified binary cost structure; reference only for these uncalibrated models.",
        "primary_theoretical_threshold": theoretical_threshold(*PRIMARY_COSTS),
        "scenario_recommendations": scenario_recommendations,
        "threshold_rules": {
            "candidates": "All unique scores plus 0, 0.5, 1, explicit flag-none policy; equal scores never separated.",
            "flag_none": "Null threshold and explicit flag_none policy; no out-of-range production threshold.",
            "macro_f1_ties": "Lowest primary cost, highest precision, highest threshold.",
            "cost_ties": "Highest macro F1, highest recall, highest threshold.",
            "constrained_recall_ties": "Lowest primary cost, highest precision, highest threshold.",
            "minimum_precision": MIN_PRECISION, "metric_tie_absolute_tolerance": METRIC_TIE_ATOL,
            "precision_constraint_scope": "Only the recall_with_minimum_precision objective; not a constraint on minimum-cost selection.",
            "cost_ties_are_exact": True,
        },
        "input_sha256": {
            "results/validation_predictions.csv": _sha256(results_dir / "validation_predictions.csv"),
            "results/training_run.json": _sha256(results_dir / "training_run.json"),
        },
        "analysis_source_sha256": _sha256(Path(__file__)),
        "provenance_note": "Phase 7 did not hash its CSV; current input hashes plus ID, label and metric checks establish Phase 8 consistency, not retroactive cryptographic proof.",
        "subsequent_reconstruction": {
            "permitted_in_this_phase": False, "fit_partition": "original training only",
            "verification": "Match saved effective parameters/versions and fingerprints; align validation probabilities by customerID; compare with rtol=0, atol=1e-12 before any final test evaluation.",
            "training_plus_validation_refit": False,
        },
        "safeguards": {
            "models_retrained": False, "test_predictors_prepared": False,
            "test_predictors_transformed_or_scored": False, "probability_calibration": False,
            "production_artifacts_created": False, "final_test_evaluation_requires_approval": True,
        },
        "limitations": [
            "All costs and cost reductions are hypothetical estimated misclassification costs, not measured savings, retention success or ROI.",
            "Validation-selected costs are optimistic; no statistical superiority or deployment effectiveness is established.",
            "Costs omit true-positive intervention cost, retention effectiveness and capacity constraints; none are invented.",
            "No probabilities are calibrated; AP, ROC-AUC and Brier score do not change with threshold.",
            "AP 0.01 tolerance is an engineering convention; the 100:500 primary scenario was fixed before observing results.",
            "Sensitivity compares models within scenarios; costs across different assumptions are not like-for-like performance measures.",
        ],
    })
    search = pd.concat([table.assign(model=name) for name, table in tables.items()], ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    search.to_csv(output_dir / "threshold_search.csv", index=False)
    comparison.to_csv(output_dir / "threshold_comparison.csv", index=False)
    sensitivity.to_csv(output_dir / "cost_sensitivity.csv", index=False)
    save_threshold_figures(tables, comparison, sensitivity, selected, output_dir / "figures")
    with (output_dir / "selected_configuration.json").open("w", encoding="utf-8") as file:
        json.dump(selected, file, indent=2, allow_nan=False)
        file.write("\n")
    summary = comparison.loc[comparison["objective"].eq("minimum_cost")]
    print(summary[["model", "threshold", "precision", "recall", "macro_f1", "accuracy", "tn", "fp", "fn", "tp", "flagged_customers", "total_cost_inr", "estimated_cost_reduction_percent"]].round(8).to_string(index=False))
    print("Recommendation:", model, "policy:", selected["decision_policy"], "exact threshold:", repr(selected["threshold"]))
    return selected


if __name__ == "__main__":
    run_threshold_analysis()
