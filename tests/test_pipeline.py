"""Offline unit tests and local IBM-dataset integration checks.

Run from the repository root: python -m pytest tests/test_pipeline.py -v
Only preprocessors are fitted; no classifier or permanent artifact is created.
"""

import ast
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split

from src.data_pipeline import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMN,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    FeatureCleaner,
    build_preprocessor,
    clean_features,
    load_dataset,
    prepare_partition,
    split_dataset,
    validate_dataset,
    validate_features,
    validate_partition_integrity,
)


@pytest.fixture
def customers():
    """Small raw records, with object dtype to support invalid-input tests."""
    data = pd.DataFrame({
        column: ["Yes", "No", "Yes", "Yes", "No", "Yes", "No", "Yes"]
        for column in CATEGORICAL_FEATURES
    })
    data["gender"] = ["Female", "Male"] * 4
    data["SeniorCitizen"] = [0, 0, 1, 1, 0, 1, 0, 1]
    data["Contract"] = [
        "Month-to-month", "Month-to-month", "One year", "Month-to-month",
        "Two year", "Month-to-month", "Two year", "One year",
    ]
    data["InternetService"] = ["DSL", "Fiber optic"] * 4
    data["tenure"] = [0, 2, 4, 6, 8, 10, 12, 14]
    data["MonthlyCharges"] = [20, 30, 40, 50, 60, 70, 80, 90]
    data["TotalCharges"] = [" ", "60", "160", "300", "480", "700", "960", "1260"]
    data[IDENTIFIER_COLUMN] = [f"customer-{number}" for number in range(len(data))]
    data[TARGET_COLUMN] = ["No", "Yes"] * 4
    data.index = pd.Index(range(100, 108), name="original_row")
    return data.astype(object)


def test_feature_configuration():
    assert TARGET_COLUMN == "Churn"
    assert IDENTIFIER_COLUMN == "customerID"
    assert RANDOM_STATE == 42
    assert NUMERICAL_FEATURES == ["tenure", "MonthlyCharges", "TotalCharges"]
    assert CATEGORICAL_FEATURES == [
        "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
        "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        "Contract", "PaperlessBilling", "PaymentMethod",
    ]
    assert len(set(FEATURE_COLUMNS)) == 19


def test_valid_dataset_and_inference_schema(customers):
    validate_dataset(customers)
    validate_features(customers[FEATURE_COLUMNS])


@pytest.mark.parametrize("column", ["tenure", "SeniorCitizen", "customerID", "Churn"])
def test_missing_required_dataset_column(customers, column):
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataset(customers.drop(columns=column))


def test_missing_required_inference_column(customers):
    with pytest.raises(ValueError, match="TotalCharges"):
        validate_features(customers.drop(columns="TotalCharges"))


def test_empty_dataset(customers):
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(customers.iloc[:0])


def test_duplicate_column_names(customers):
    invalid = pd.concat([customers, customers[["tenure"]]], axis=1)
    with pytest.raises(ValueError, match="duplicate column"):
        validate_dataset(invalid)


def test_non_dataframe_input():
    with pytest.raises(TypeError, match="DataFrame"):
        validate_features([])


@pytest.mark.parametrize("identifier", [None, np.nan, pd.NA, "", "   ", 123])
def test_missing_or_invalid_customer_identifier(customers, identifier):
    customers.loc[100, IDENTIFIER_COLUMN] = identifier
    with pytest.raises(ValueError, match="customerID"):
        validate_dataset(customers)


def test_duplicate_customer_identifiers(customers):
    customers.loc[101, IDENTIFIER_COLUMN] = customers.loc[100, IDENTIFIER_COLUMN]
    with pytest.raises(ValueError, match="duplicate customer"):
        validate_dataset(customers)


@pytest.mark.parametrize("label", [None, pd.NA, "", "yes", "YES", "Maybe", 1, True])
def test_invalid_target_labels(customers, label):
    customers.loc[100, TARGET_COLUMN] = label
    with pytest.raises(ValueError, match="Churn"):
        validate_dataset(customers)


def test_missing_file_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data/fetch_data.py"):
        load_dataset(tmp_path / "missing.csv")


def test_load_explicit_local_csv(customers, tmp_path):
    path = tmp_path / "customers.csv"
    customers.to_csv(path, index=False)
    loaded = load_dataset(path)
    assert loaded[IDENTIFIER_COLUMN].tolist() == customers[IDENTIFIER_COLUMN].tolist()
    assert loaded.loc[0, "TotalCharges"] == " "


def test_empty_csv(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(path)


@pytest.mark.parametrize("bad_value", ["NaN", "null", "not-a-number"])
def test_csv_does_not_hide_malformed_numbers(customers, tmp_path, bad_value):
    customers.loc[101, "TotalCharges"] = bad_value
    path = tmp_path / "malformed.csv"
    customers.to_csv(path, index=False)
    with pytest.raises(ValueError, match="malformed numerical"):
        load_dataset(path)


def test_load_default_path_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loaded = load_dataset()
    assert len(loaded) == 7043


def test_cleaning_is_nonmutating_deterministic_and_idempotent(customers):
    original = customers.copy(deep=True)
    first = clean_features(customers)
    pd.testing.assert_frame_equal(customers, original)
    pd.testing.assert_frame_equal(first, clean_features(customers))
    pd.testing.assert_frame_equal(first, clean_features(first))
    assert first.index.equals(customers.index)
    assert first.columns.tolist() == FEATURE_COLUMNS


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, "", "   "])
def test_zero_tenure_missing_total_charges(customers, missing):
    customers.loc[100, "TotalCharges"] = missing
    assert clean_features(customers).loc[100, "TotalCharges"] == 0.0


@pytest.mark.parametrize("tenure", [2, None, np.nan])
def test_other_missing_total_charges_remain_missing(customers, tenure):
    customers.loc[101, "tenure"] = tenure
    customers.loc[101, "TotalCharges"] = " "
    assert pd.isna(clean_features(customers).loc[101, "TotalCharges"])


@pytest.mark.parametrize("column", NUMERICAL_FEATURES)
@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_genuine_missing_numerical_values(customers, column, missing):
    customers.loc[101, column] = missing
    assert pd.isna(clean_features(customers).loc[101, column])


@pytest.mark.parametrize("tenure", [12, 12.0, "12", "12.0", " 12.0 "])
def test_whole_number_tenure_representations(customers, tenure):
    customers.loc[101, "tenure"] = tenure
    assert clean_features(customers).loc[101, "tenure"] == 12.0


@pytest.mark.parametrize("tenure", [0.5, 12.5, "12.5"])
def test_fractional_tenure_rejected(customers, tenure):
    customers.loc[101, "tenure"] = tenure
    with pytest.raises(ValueError, match="whole number"):
        clean_features(customers)


@pytest.mark.parametrize("column", NUMERICAL_FEATURES)
@pytest.mark.parametrize("bad_value", ["bad", "NaN", "null", True, False, np.inf, -np.inf])
def test_invalid_numerical_values(customers, column, bad_value):
    customers.loc[101, column] = bad_value
    with pytest.raises(ValueError, match=column):
        clean_features(customers)


@pytest.mark.parametrize("column", ["tenure", "MonthlyCharges"])
def test_blank_non_total_numerical_field_is_malformed(customers, column):
    customers.loc[101, column] = " "
    with pytest.raises(ValueError, match="malformed numerical"):
        clean_features(customers)


@pytest.mark.parametrize("column", NUMERICAL_FEATURES)
def test_negative_numerical_values(customers, column):
    customers.loc[101, column] = -1
    with pytest.raises(ValueError, match="negative"):
        clean_features(customers)


def test_no_historical_upper_limits_or_outlier_removal(customers):
    customers.loc[101, NUMERICAL_FEATURES] = [1000, 1000000, 1000000000]
    cleaned = clean_features(customers)
    np.testing.assert_array_equal(cleaned.loc[101, NUMERICAL_FEATURES], [1000, 1000000, 1000000000])
    assert len(cleaned) == len(customers)


@pytest.mark.parametrize("value,expected", [(0, "0"), (1, "1"), (0.0, "0"), (1.0, "1"), ("1.0", "1")])
def test_senior_citizen_normalization(customers, value, expected):
    customers.loc[101, "SeniorCitizen"] = value
    assert clean_features(customers).loc[101, "SeniorCitizen"] == expected


@pytest.mark.parametrize("value", [2, -1, 0.5, True, "Yes", "NaN"])
def test_invalid_senior_citizen(customers, value):
    customers.loc[101, "SeniorCitizen"] = value
    with pytest.raises(ValueError, match="SeniorCitizen"):
        clean_features(customers)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, "", "  "])
def test_categorical_missing_representation(customers, missing):
    customers.loc[101, "Contract"] = missing
    customers.loc[101, "SeniorCitizen"] = missing
    cleaned = clean_features(customers)
    for column in CATEGORICAL_FEATURES:
        assert cleaned[column].dtype == object
        assert all(isinstance(value, str) for value in cleaned[column].dropna())
    assert pd.isna(cleaned.loc[101, "Contract"])
    assert pd.isna(cleaned.loc[101, "SeniorCitizen"])


def test_service_absence_categories_preserved(customers):
    customers.loc[101, "TechSupport"] = "No internet service"
    customers.loc[101, "MultipleLines"] = "No phone service"
    cleaned = clean_features(customers)
    assert cleaned.loc[101, "TechSupport"] == "No internet service"
    assert cleaned.loc[101, "MultipleLines"] == "No phone service"


def test_nonstring_category_rejected(customers):
    customers.loc[101, "Contract"] = 99
    with pytest.raises(ValueError, match="Contract"):
        clean_features(customers)


def test_prepare_features_target_and_traceability(customers):
    customers["ChurnFlag"] = [99] * len(customers)
    features, target, identifiers = prepare_partition(customers)
    assert features.columns.tolist() == FEATURE_COLUMNS
    assert target.tolist() == [0, 1] * 4
    assert identifiers.tolist() == customers[IDENTIFIER_COLUMN].tolist()
    assert features.index.equals(target.index) and target.index.equals(identifiers.index)
    assert not {IDENTIFIER_COLUMN, TARGET_COLUMN, "ChurnFlag"} & set(features.columns)
    features.loc[101, "tenure"] = 123
    assert customers.loc[101, "tenure"] == 2


def test_synthetic_split_reproducibility_and_integrity(customers):
    large = pd.concat([customers] * 20, ignore_index=True)
    large[IDENTIFIER_COLUMN] = [f"synthetic-{index}" for index in range(len(large))]
    before = large.copy(deep=True)
    partitions = split_dataset(large)
    repeated = split_dataset(large)
    for actual, repeat in zip(partitions, repeated):
        pd.testing.assert_frame_equal(actual, repeat)
        assert abs(actual[TARGET_COLUMN].eq("Yes").mean() - 0.5) < 0.05
    assert [len(part) for part in partitions] == [112, 24, 24]
    validate_partition_integrity(large, *partitions)
    pd.testing.assert_frame_equal(large, before)


def test_partition_overlap_detected(customers):
    with pytest.raises(ValueError, match="overlap"):
        validate_partition_integrity(customers, customers.iloc[:4], customers.iloc[3:6], customers.iloc[6:])


def test_partition_missing_record_detected(customers):
    with pytest.raises(ValueError, match="coverage"):
        validate_partition_integrity(customers, customers.iloc[:3], customers.iloc[3:5], customers.iloc[5:7])


def test_partition_changed_value_detected(customers):
    train = customers.iloc[:4].copy()
    train.loc[101, "MonthlyCharges"] = 999
    with pytest.raises(ValueError, match="record contents"):
        validate_partition_integrity(customers, train, customers.iloc[4:6], customers.iloc[6:])


def test_partition_changed_index_detected(customers):
    train = customers.iloc[:4].reset_index(drop=True)
    with pytest.raises(ValueError, match="row indices"):
        validate_partition_integrity(customers, train, customers.iloc[4:6], customers.iloc[6:])


def test_split_requires_both_classes(customers):
    customers[TARGET_COLUMN] = "No"
    with pytest.raises(ValueError, match="both churn classes"):
        split_dataset(customers)


def test_insufficient_stratification_data(customers):
    with pytest.raises(ValueError, match="stratified 70:15:15 split"):
        split_dataset(customers.iloc[:3])


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_constructor_returns_unfitted_preprocessor(customers, scale_numeric):
    pipeline = build_preprocessor(scale_numeric=scale_numeric)
    assert not hasattr(pipeline.named_steps["cleaner"], "n_features_in_")
    assert not hasattr(pipeline.named_steps["columns"], "transformers_")
    with pytest.raises(NotFittedError):
        pipeline.transform(customers[FEATURE_COLUMNS])


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_sklearn_clone_compatibility(customers, scale_numeric):
    cleaner = clone(FeatureCleaner())
    assert isinstance(cleaner, FeatureCleaner)
    original = build_preprocessor(scale_numeric)
    original.fit(customers[FEATURE_COLUMNS])
    cloned = clone(original)
    assert not hasattr(cloned.named_steps["cleaner"], "n_features_in_")
    assert cloned.get_params()["columns__categorical__encoder__handle_unknown"] == "ignore"
    cloned.set_params(columns__numerical__imputer__strategy="mean")
    assert original.get_params()["columns__numerical__imputer__strategy"] == "median"
    assert cloned.fit_transform(customers[FEATURE_COLUMNS]).shape[0] == len(customers)


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_unseen_categories_dimensions_and_missing_inference(customers, scale_numeric):
    training = customers.iloc[:4][FEATURE_COLUMNS].copy()
    pipeline = build_preprocessor(scale_numeric)
    transformed = pipeline.fit_transform(training)
    held_out = customers.iloc[4:6][FEATURE_COLUMNS].copy()
    held_out.loc[104, "Contract"] = "New contract"
    held_out.loc[104, "TotalCharges"] = None
    held_out["MonthlyCharges"] = None
    held_out["Partner"] = None
    held_out["SeniorCitizen"] = None
    result = pipeline.transform(held_out)
    assert result.shape == (2, transformed.shape[1])
    assert np.isfinite(result).all()
    assert len(pipeline.get_feature_names_out()) == transformed.shape[1]
    names = pipeline.get_feature_names_out()
    contract_indices = [index for index, name in enumerate(names) if name.startswith("categorical__Contract_")]
    np.testing.assert_array_equal(result[0, contract_indices], 0)


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_extra_columns_and_reordering_cannot_change_preprocessing(customers, scale_numeric):
    features = customers[FEATURE_COLUMNS]
    extra = customers.copy()
    extra["ChurnFlag"] = [999] * len(extra)
    extra["UnexpectedNumeric"] = [1000000] * len(extra)
    extra = extra[extra.columns[::-1]]
    plain = build_preprocessor(scale_numeric).fit(features)
    augmented = build_preprocessor(scale_numeric).fit(extra)
    np.testing.assert_array_equal(plain.transform(features), augmented.transform(extra))
    np.testing.assert_array_equal(plain.transform(features), plain.transform(extra))
    assert not any("customerID" in name or "Churn" in name or "Unexpected" in name
                   for name in augmented.get_feature_names_out())


def _learned_statistics(pipeline):
    columns = pipeline.named_steps["columns"]
    numerical = columns.named_transformers_["numerical"]
    categorical = columns.named_transformers_["categorical"]
    statistics = {
        "numeric_imputer": numerical.named_steps["imputer"].statistics_,
        "categorical_imputer": categorical.named_steps["imputer"].statistics_,
        "categories": categorical.named_steps["encoder"].categories_,
    }
    if "scaler" in numerical.named_steps:
        scaler = numerical.named_steps["scaler"]
        statistics.update(mean=scaler.mean_, variance=scaler.var_,
                          scale=scaler.scale_, count=scaler.n_samples_seen_)
    return statistics


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_statistics_learned_only_from_training_and_unchanged_on_transform(customers, scale_numeric):
    training = customers.iloc[:4][FEATURE_COLUMNS].copy()
    training.loc[101, "MonthlyCharges"] = None
    training.loc[101, "TotalCharges"] = None
    training.loc[102, "Contract"] = None
    training.loc[101, "Partner"] = None
    cleaned_training = clean_features(training)
    pipeline = build_preprocessor(scale_numeric).fit(training)
    statistics = _learned_statistics(pipeline)
    expected_medians = cleaned_training[NUMERICAL_FEATURES].median().to_numpy()
    np.testing.assert_array_equal(statistics["numeric_imputer"], expected_medians)
    expected_modes = [cleaned_training[column].mode().iloc[0] for column in CATEGORICAL_FEATURES]
    np.testing.assert_array_equal(statistics["categorical_imputer"], expected_modes)
    for column, categories in zip(CATEGORICAL_FEATURES, statistics["categories"]):
        assert set(categories) == set(cleaned_training[column].dropna())
    imputed_training = cleaned_training[NUMERICAL_FEATURES].fillna(
        cleaned_training[NUMERICAL_FEATURES].median()
    ).to_numpy()
    if scale_numeric:
        np.testing.assert_allclose(statistics["mean"], imputed_training.mean(axis=0))
        np.testing.assert_allclose(statistics["variance"], imputed_training.var(axis=0))
    else:
        np.testing.assert_allclose(pipeline.transform(training)[:, :3], imputed_training)
    before = joblib.hash(statistics)
    held_out = customers.iloc[4:][FEATURE_COLUMNS].copy()
    held_out["tenure"] = [10000, None, 20000, 30000]
    held_out["MonthlyCharges"] = 1000000
    held_out["TotalCharges"] = None
    held_out["Contract"] = "Unseen held-out contract"
    held_out["Partner"] = None
    assert np.isfinite(pipeline.transform(held_out)).all()
    assert joblib.hash(_learned_statistics(pipeline)) == before
    assert "Unseen held-out contract" not in statistics["categories"][CATEGORICAL_FEATURES.index("Contract")]


@pytest.mark.parametrize("column", ["MonthlyCharges", "Contract", "SeniorCitizen"])
def test_entirely_missing_training_predictor_rejected(customers, column):
    customers[column] = None
    with pytest.raises(ValueError, match="Entirely missing training predictors"):
        build_preprocessor().fit(customers[FEATURE_COLUMNS])


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_temporary_joblib_round_trip(customers, tmp_path, scale_numeric):
    training = customers.iloc[:4][FEATURE_COLUMNS]
    held_out = customers.iloc[4:][FEATURE_COLUMNS].copy()
    held_out.loc[104, "TotalCharges"] = None
    held_out.loc[105, "Contract"] = "Unseen contract"
    pipeline = build_preprocessor(scale_numeric).fit(training)
    before = pipeline.transform(held_out)
    artifact = tmp_path / "synthetic_preprocessor.joblib"
    joblib.dump(pipeline, artifact)
    restored = joblib.load(artifact)
    np.testing.assert_array_equal(before, restored.transform(held_out))
    np.testing.assert_array_equal(pipeline.get_feature_names_out(), restored.get_feature_names_out())
    assert joblib.hash(_learned_statistics(pipeline)) == joblib.hash(_learned_statistics(restored))


# These fingerprints are specific to the accepted EDA dataset and its saved
# two split assignments, not requirements embedded in the reusable module.
IBM_DATASET_SHA256 = "a0ea74c48c1063be89a73ce3fb868593604c0129f2bf581934f04983d728b3b5"
IBM_ORDERED_ID_SHA256 = [
    "357b39753dbed13f954725e78d5992ad5c92ac060900793217becbb04d6d8cd4",
    "8054b0609b46f180971ca6dfd30176f7a466a95f90cdb9604edad143345c23c2",
    "d5e32f5ec6361c0727bc7cf979df5e4480b1e86c42279ace42c4fb113d959f23",
]


@pytest.fixture(scope="module")
def ibm_partitions():
    # Deliberately fail rather than skip if the integration dataset is missing.
    original = load_dataset()
    return original, split_dataset(original)


def test_ibm_exact_notebook_membership_and_fingerprints(ibm_partitions):
    original, partitions = ibm_partitions
    assert hashlib.sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest() == IBM_DATASET_SHA256
    assert [len(part) for part in partitions] == [4930, 1056, 1057]
    assert [part[TARGET_COLUMN].value_counts().to_dict() for part in partitions] == [
        {"No": 3622, "Yes": 1308}, {"No": 776, "Yes": 280}, {"No": 776, "Yes": 281},
    ]
    for partition, expected_hash in zip(partitions, IBM_ORDERED_ID_SHA256):
        actual_hash = hashlib.sha256("\n".join(partition[IDENTIFIER_COLUMN]).encode()).hexdigest()
        assert actual_hash == expected_hash
    validate_partition_integrity(original, *partitions)

    # Replay ONLY the notebook's first two split assignments. This reads its
    # exact parameters without executing plots, other cells, or any fitting.
    notebook_path = DEFAULT_DATA_PATH.parents[1] / "notebooks/01_exploratory_analysis.ipynb"
    notebook = json.loads(notebook_path.read_text())
    split_cell = next(cell for cell in notebook["cells"] if cell["id"] == "eda_code_02")
    cleaning_cell = next(cell for cell in notebook["cells"] if cell["id"] == "eda_code_01")
    split_source = "".join(split_cell["source"])
    cleaning_source = "".join(cleaning_cell["source"])
    assert RANDOM_STATE == 42
    assert any(IBM_DATASET_SHA256 in "".join(output.get("text", []))
               for output in split_cell["outputs"])
    reference = original.copy(deep=True)
    reference["TotalCharges"] = pd.to_numeric(reference["TotalCharges"], errors="coerce")
    reference.loc[reference["TotalCharges"].isna() & reference["tenure"].eq(0), "TotalCharges"] = 0.0
    reference["ChurnFlag"] = reference[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    namespace = {"df_eda": reference, "RANDOM_STATE": RANDOM_STATE,
                 "target_column": "ChurnFlag", "train_test_split": train_test_split}
    assignments = []
    for node in ast.parse(split_source).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            if isinstance(node.value.func, ast.Name) and node.value.func.id == "train_test_split":
                assignments.append(node)
                if len(assignments) == 2:
                    break
    assert len(assignments) == 2
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(notebook_path), "exec"), namespace)
    for partition, name in zip(partitions, ["train_df", "validation_df", "test_df"]):
        assert partition[IDENTIFIER_COLUMN].tolist() == namespace[name][IDENTIFIER_COLUMN].tolist()
    # Confirm that the label used by the saved EDA is the mapping replayed here.
    assert 'map({"Yes": 1, "No": 0})' in cleaning_source
    for partition, repeat in zip(partitions, split_dataset(original)):
        pd.testing.assert_frame_equal(partition, repeat)


@pytest.mark.parametrize("scale_numeric", [True, False])
def test_ibm_preprocessing_integration(ibm_partitions, scale_numeric):
    _, partitions = ibm_partitions
    training_features, _, _ = prepare_partition(partitions[0])
    pipeline = build_preprocessor(scale_numeric)
    training_output = pipeline.fit_transform(training_features)
    expected_width = 3 + sum(
        clean_features(training_features)[column].nunique()
        for column in CATEGORICAL_FEATURES
    )
    assert training_output.shape == (4930, expected_width)
    assert len(pipeline.get_feature_names_out()) == expected_width
    before = joblib.hash(_learned_statistics(pipeline))
    for partition in partitions[1:]:
        features, _, _ = prepare_partition(partition)
        transformed = pipeline.transform(features)
        assert transformed.shape == (len(partition), expected_width)
        assert np.isfinite(transformed).all()
    assert joblib.hash(_learned_statistics(pipeline)) == before
    print(f"IBM preprocessing, scale_numeric={scale_numeric}: {expected_width} transformed features")
