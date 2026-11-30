"""Synthetic Phase 8 tests: no classifiers fitted and no real test predictors used."""

import json

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from src import threshold_analysis as analysis
from src import train
from src.data_pipeline import CATEGORICAL_FEATURES, split_dataset
from src.evaluate import evaluate_predictions


def _optimum(table):
    selected = analysis.select_thresholds(table)
    return selected.loc[selected["objective"].eq("minimum_cost")].iloc[0]


def test_hand_calculated_costs_metrics_and_reductions():
    table = analysis.build_threshold_table([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8], 100, 500)
    selected = analysis.select_thresholds(table).set_index("objective")
    default, optimum = selected.loc["default_0.5"], selected.loc["minimum_cost"]
    assert (default["tn"], default["fp"], default["fn"], default["tp"]) == (2, 0, 1, 1)
    assert default["total_cost_inr"] == 500
    assert optimum["threshold"] == 0.35
    assert (optimum["tn"], optimum["fp"], optimum["fn"], optimum["tp"]) == (1, 1, 0, 2)
    assert optimum["total_cost_inr"] == 100
    assert optimum["cost_per_customer_inr"] == 25
    assert optimum["precision"] == pytest.approx(2 / 3)
    assert optimum["recall"] == 1
    assert optimum["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert optimum["accuracy"] == 0.75
    reduction = analysis.cost_reduction(default, optimum)
    assert reduction["estimated_cost_reduction_inr"] == 400
    assert reduction["estimated_cost_reduction_percent"] == 80
    assert reduction["change_fp"] == 1 and reduction["change_fn"] == -1
    assert reduction["change_recall"] == 0.5
    assert reduction["change_precision"] == pytest.approx(-1 / 3)
    assert reduction["change_flagged_customers"] == 2
    assert reduction["change_flagged_percent"] == 50
    # Macro-F1 tie is resolved by lower primary cost, then precision/threshold.
    assert selected.loc["maximum_macro_f1", "threshold"] == 0.35
    assert selected.loc["recall_with_minimum_precision", "threshold"] == 0.35


@pytest.mark.parametrize("fp_cost,fn_cost,expected", [(100, 100, 0.5), (100, 200, 1 / 3), (100, 500, 1 / 6), (100, 1000, 1 / 11)])
def test_theoretical_cost_thresholds(fp_cost, fn_cost, expected):
    assert analysis.theoretical_threshold(fp_cost, fn_cost) == expected


def test_zero_baseline_cost_is_safe():
    table = analysis.build_threshold_table([0, 1], [0.1, 0.9], 100, 500)
    point = _optimum(table).to_dict()
    assert analysis.cost_reduction(point, point)["estimated_cost_reduction_percent"] == 0
    worse = {**point, "total_cost_inr": 100}
    assert analysis.cost_reduction(point, worse)["estimated_cost_reduction_percent"] is None


def test_boundaries_and_threshold_equality():
    table = analysis.build_threshold_table([0, 1], [0, 1], 100, 500)
    at_zero = table.loc[table["threshold"].eq(0)].iloc[0]
    at_one = table.loc[table["threshold"].eq(1)].iloc[0]
    none = table.loc[table["decision_policy"].eq("flag_none")].iloc[0]
    assert at_zero["flagged_customers"] == 2 and at_zero["decision_policy"] == "flag_all"
    assert at_one["tp"] == 1 and at_one["fp"] == 0
    assert none["flagged_customers"] == 0 and pd.isna(none["threshold"])
    assert table["threshold"].dropna().between(0, 1).all()


def test_identical_probabilities_are_never_separated():
    table = analysis.build_threshold_table([0, 1, 0, 1], [0.2, 0.2, 0.8, 0.8], 100, 500)
    assert set(table["flagged_customers"]) == {0, 2, 4}


def test_deterministic_highest_threshold_tie_break():
    table = analysis.build_threshold_table([0, 1], [0.2, 0.8], 100, 500)
    first = analysis.select_thresholds(table)
    repeated = analysis.select_thresholds(table.sample(frac=1, random_state=42))
    pd.testing.assert_frame_equal(first, repeated)
    assert _optimum(table)["threshold"] == 0.8


def test_precision_constraint_infeasible_without_fallback():
    table = analysis.build_threshold_table([0, 1], [0.9, 0.1], 100, 500)
    result = analysis.select_thresholds(table, min_precision=0.99)
    constrained = result.loc[result["objective"].eq("recall_with_minimum_precision")].iloc[0]
    assert constrained["status"] == "infeasible"
    assert pd.isna(constrained["threshold"])


def test_full_precision_threshold_survives_json(tmp_path):
    exact = 0.12345678901234568
    table = analysis.build_threshold_table([0, 1], [0.01, exact], 100, 500)
    point = _optimum(table)
    assert point["threshold"] == exact
    path = tmp_path / "point.json"
    path.write_text(json.dumps(analysis._record(point), allow_nan=False))
    restored = json.loads(path.read_text())
    assert restored["threshold"] == exact
    assert restored["tp"] == 1  # Equality at the exact stored threshold remains positive.


@pytest.mark.parametrize("fp_cost,fn_cost", [(-1, 500), (100, -1), (np.inf, 500), (np.nan, 500), (True, 500), (0, 0)])
def test_invalid_cost_inputs(fp_cost, fn_cost):
    with pytest.raises(ValueError):
        analysis.build_threshold_table([0, 1], [0.1, 0.9], fp_cost, fn_cost)


@pytest.mark.parametrize("target,probabilities", [([0, 0], [0.1, 0.9]), ([0, 1], [np.nan, 0.9]), ([0, 1], [0.1, 1.1]), ([0, 1], [0.1])])
def test_invalid_labels_or_probabilities(target, probabilities):
    with pytest.raises(ValueError):
        analysis.build_threshold_table(target, probabilities, 100, 500)


def test_invalid_minimum_precision():
    table = analysis.build_threshold_table([0, 1], [0.1, 0.9], 100, 500)
    with pytest.raises(ValueError):
        analysis.select_thresholds(table, min_precision=1.1)


def test_all_confusion_counts_costs_and_ranking_metrics_agree():
    target, probabilities = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    table = analysis.build_threshold_table(target, probabilities, 100, 500)
    for _, point in table.iterrows():
        assert point["tn"] + point["fp"] + point["fn"] + point["tp"] == 4
        assert point["flagged_customers"] == point["tp"] + point["fp"]
        assert point["flagged_percent"] == 100 * point["flagged_customers"] / 4
        assert point["total_cost_inr"] == 100 * point["fp"] + 500 * point["fn"]
        if pd.notna(point["threshold"]):
            expected = evaluate_predictions(target, probabilities, point["threshold"])
            for key in ("precision", "recall", "macro_f1", "accuracy", "tn", "fp", "fn", "tp"):
                assert point[key] == pytest.approx(expected[key])
    for metric in ("average_precision", "roc_auc", "brier_score"):
        assert table[metric].nunique() == 1


def test_sensitivity_theoretical_and_empirical_points():
    target, probabilities = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    table = analysis.build_threshold_table(target, probabilities, 100, 500)
    sensitivity = analysis.analyse_cost_sensitivity({"logistic_unweighted": table})
    assert len(sensitivity) == 4
    for _, point in sensitivity.iterrows():
        theoretical = evaluate_predictions(target, probabilities, point["theoretical_threshold"])
        assert point["theoretical_total_cost_inr"] == theoretical["fp"] * point["fp_cost_inr"] + theoretical["fn"] * point["fn_cost_inr"]
        assert point["theoretical_recall"] == theoretical["recall"]
        assert point["total_cost_inr"] <= point["theoretical_total_cost_inr"]
        assert point["optimized_cost_inr"] <= point["default_cost_inr"]


def _recommendation_inputs():
    rows = []
    metadata = {"validation_results": []}
    for index, model in enumerate(analysis.MODEL_LABELS):
        probabilities = [0.1, 0.9] if model != "forest_balanced" else [0.9, 0.1]
        table = analysis.build_threshold_table([0, 1], probabilities, 100, 500)
        row = _optimum(table).to_dict()
        row.update(model=model, objective="minimum_cost", average_precision=0.7, brier_score=0.1 + index * 0.01)
        rows.append(row)
        metadata["validation_results"].append({"model": model, "converged": True})
    return pd.DataFrame(rows), metadata


def test_model_selection_cost_before_simplicity_and_dummy_exclusion():
    table, metadata = _recommendation_inputs()
    table.loc[table["model"].str.startswith("logistic"), "total_cost_inr"] = 100
    recommendation = analysis.recommend_configuration(table, metadata)
    assert recommendation["model"] == "forest_unweighted"
    assert recommendation["model"] != "dummy_prior"
    table.loc[table["model"].eq("forest_unweighted"), "average_precision"] = 0.68
    assert analysis.recommend_configuration(table, metadata)["model"] == "logistic_unweighted"


def test_exact_cost_tie_prefers_simpler_family_and_lower_brier():
    table, metadata = _recommendation_inputs()
    assert analysis.recommend_configuration(table, metadata)["model"] == "logistic_unweighted"


def test_selected_flag_none_has_null_production_threshold():
    table, metadata = _recommendation_inputs()
    point = _optimum(analysis.build_threshold_table([0, 0, 1], [1, 1, 0], 1000, 1))
    assert point["decision_policy"] == "flag_none"
    point["average_precision"] = 0.7  # Keep this synthetic selection example in the AP shortlist.
    for key, value in point.items():
        table.loc[table["model"].eq("logistic_unweighted"), key] = value
    # Make the flag-none point uniquely cheapest without changing its actual cost.
    table.loc[~table["model"].eq("logistic_unweighted"), "total_cost_inr"] = 100
    recommendation = analysis.recommend_configuration(table, metadata)
    assert recommendation["decision_policy"] == "flag_none"
    assert recommendation["threshold"] is None
    assert recommendation["validation_operating_point"]["threshold"] is None
    json.dumps(recommendation, allow_nan=False)


@pytest.fixture
def saved_synthetic_run(tmp_path, monkeypatch):
    """Create small saved predictions directly, without constructing/fitting models."""
    count = 40
    data = pd.DataFrame({column: ["Yes", "No"] * 20 for column in CATEGORICAL_FEATURES})
    data["SeniorCitizen"] = [0, 1] * 20
    data["tenure"] = np.arange(count)
    data["MonthlyCharges"] = 20.0
    data["TotalCharges"] = (data["tenure"] * 20).astype(str)
    data["customerID"] = [f"synthetic-{index}" for index in range(count)]
    data["Churn"] = ["No", "Yes"] * 20
    data_path = tmp_path / "synthetic.csv"
    data.to_csv(data_path, index=False)
    raw = analysis.load_dataset(data_path)
    partitions = split_dataset(raw)
    expected = {}
    for name, partition in zip(["training", "validation", "test"], partitions):
        counts = partition["Churn"].map({"No": 0, "Yes": 1}).value_counts().to_dict()
        fingerprint = analysis.hashlib.sha256("\n".join(partition["customerID"]).encode()).hexdigest()
        expected[name] = (len(partition), counts, fingerprint)
    monkeypatch.setattr(train, "EXPECTED_DATASET_SHA256", analysis._sha256(data_path))
    monkeypatch.setattr(train, "EXPECTED_PARTITIONS", expected)
    validation = partitions[1]
    target = validation["Churn"].map({"No": 0, "Yes": 1}).to_numpy()
    predictions = pd.DataFrame({"customerID": validation["customerID"].to_numpy(), "churn_true": target})
    for index, model in enumerate(analysis.MODEL_LABELS):
        predictions[model] = 0.5 if model == "dummy_prior" else np.where(target == 1, 0.9 - index * 0.04, 0.1 + index * 0.04) + np.arange(len(target)) * 0.000123456789012345
    results_dir = tmp_path / "inputs"
    results_dir.mkdir()
    predictions.to_csv(results_dir / "validation_predictions.csv", index=False)
    metadata = json.loads((analysis.ROOT / "results/training_run.json").read_text())
    metadata["provenance"] = json.loads(json.dumps(train.verify_experiment_data(data_path, partitions)))
    metadata["validation_results"] = [
        {**evaluate_predictions(target, predictions[model]), "model": model, "converged": True}
        for model in analysis.MODEL_LABELS
    ]
    (results_dir / "training_run.json").write_text(json.dumps(metadata))
    return results_dir, data_path, partitions


@pytest.mark.parametrize("fault", ["duplicate_ids", "reverse_order", "alter_label", "alter_probability", "source_hash"])
def test_provenance_mismatches_fail_closed(saved_synthetic_run, fault):
    results_dir, data_path, _ = saved_synthetic_run
    path = results_dir / "validation_predictions.csv"
    frame = pd.read_csv(path)
    if fault == "duplicate_ids":
        frame.loc[0, "customerID"] = frame.loc[1, "customerID"]
    elif fault == "reverse_order":
        frame = frame.iloc[::-1]
    elif fault == "alter_label":
        frame.loc[0, "churn_true"] = 1 - frame.loc[0, "churn_true"]
    elif fault == "alter_probability":
        frame.loc[0, "logistic_unweighted"] = 0.01
    else:
        metadata_path = results_dir / "training_run.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["source_sha256"]["src/train.py"] = "changed"
        metadata_path.write_text(json.dumps(metadata))
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        analysis.load_verified_validation_results(results_dir, data_path)


def test_end_to_end_saved_predictions_no_fitting_or_predictor_preparation(saved_synthetic_run, tmp_path, monkeypatch):
    results_dir, data_path, partitions = saved_synthetic_run
    def forbidden(*args, **kwargs):
        raise AssertionError("Model fitting/predictor preparation is forbidden in Phase 8")
    monkeypatch.setattr(train, "build_model_pipelines", forbidden)
    monkeypatch.setattr(train, "prepare_partition", forbidden)
    from src import data_pipeline
    monkeypatch.setattr(data_pipeline, "prepare_partition", forbidden)
    output_dir = tmp_path / "outputs"
    selected = analysis.run_threshold_analysis(results_dir, data_path, output_dir)
    restored = json.loads((output_dir / "selected_configuration.json").read_text())
    assert restored["threshold"] == selected["threshold"]
    assert restored["status"] == "recommended_pending_explicit_approval"
    assert restored["primary_cost_assumptions"]["false_negative"] == 500
    assert restored["ap_tolerance"] == 0.01
    assert not restored["safeguards"]["models_retrained"]
    assert str(tmp_path) not in (output_dir / "selected_configuration.json").read_text()
    predictions = pd.read_csv(results_dir / "validation_predictions.csv", converters={name: float for name in analysis.MODEL_LABELS})
    assert not set(predictions["customerID"]) & set(partitions[2]["customerID"])
    actual = evaluate_predictions(predictions["churn_true"], predictions[selected["model"]], selected["threshold"])
    point = selected["validation_operating_point"]
    assert actual["fp"] * 100 + actual["fn"] * 500 == point["total_cost_inr"]
    assert actual["precision"] == point["precision"]
    assert selected["threshold"] in predictions[selected["model"]].tolist()
    repeated = analysis.run_threshold_analysis(results_dir, data_path, tmp_path / "repeated")
    assert repeated["model"] == selected["model"] and repeated["threshold"] == selected["threshold"]
    assert repeated["validation_operating_point"] == selected["validation_operating_point"]
    assert len(pd.read_csv(output_dir / "threshold_comparison.csv")) == 18
    assert len(pd.read_csv(output_dir / "cost_sensitivity.csv")) == 20
    for path in (output_dir / "figures").glob("*.png"):
        with Image.open(path) as figure:
            assert all(abs(dpi - 300) < 0.1 for dpi in figure.info["dpi"])
    assert len(list((output_dir / "figures").glob("*.png"))) == 4
    assert not list(output_dir.rglob("*.joblib"))
