"""Validated data preparation and shared, unfitted churn preprocessing.

The eventual model pipeline should contain ``build_preprocessor()`` followed by
the classifier. It then accepts the original 19 predictor fields and applies the
same deterministic cleaning and training-fitted transformations at inference.
Customer IDs are returned separately for traceability; labels are never features.
"""

from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"
RANDOM_STATE = 42
NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "telco_churn.csv"


def _validate_structure(data: pd.DataFrame, required_columns: list[str]) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if data.empty:
        raise ValueError("Input dataset must not be empty.")
    if not data.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def _invalid_values(column: str, values: pd.Series, mask: pd.Series, reason: str) -> None:
    """Report a few offending rows without discarding or silently fixing them."""
    if mask.any():
        examples = values.loc[mask].head(5)
        raise ValueError(
            f"{column}: {reason}; row indices {examples.index.tolist()}, "
            f"values {examples.tolist()}"
        )


def _numeric_values(values: pd.Series, column: str, allow_blank: bool = False) -> pd.Series:
    """Parse genuine missing values separately from malformed numeric inputs."""
    values = values.copy(deep=True).astype(object)
    if allow_blank:
        blank = values.map(lambda value: isinstance(value, str) and not value.strip())
        values.loc[blank] = np.nan

    supported = values.map(
        lambda value: isinstance(value, (str, Real))
        and not isinstance(value, (bool, np.bool_))
    )
    _invalid_values(column, values, values.notna() & ~supported,
                    "expected a number or numeric string, not a boolean or other object")
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    _invalid_values(column, values, values.notna() & numeric.isna(),
                    "malformed numerical value")
    _invalid_values(column, values, numeric.notna() & ~np.isfinite(numeric),
                    "nonfinite numerical value")
    _invalid_values(column, values, numeric < 0, "negative values are not allowed")
    if column == "tenure":
        _invalid_values(column, values, numeric.notna() & (numeric % 1 != 0),
                        "tenure must be a whole number of months")
    return numeric


def _categorical_values(values: pd.Series, column: str) -> pd.Series:
    if column == "SeniorCitizen":
        numeric = _numeric_values(values, column, allow_blank=True)
        _invalid_values(column, values, numeric.notna() & ~numeric.isin([0, 1]),
                        "SeniorCitizen must be 0 or 1 when present")
        return numeric.map(
            lambda value: np.nan if pd.isna(value) else str(int(value))
        ).astype(object)

    _invalid_values(column, values,
                    values.notna() & ~values.map(lambda value: isinstance(value, str)),
                    "categorical values must be strings when present")
    return values.map(
        lambda value: value.strip() if isinstance(value, str) and value.strip() else np.nan
    ).astype(object)


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the labelled CSV without reordering rows or applying cleaning.

    Empty CSV fields are missing, but strings such as 'NaN' or 'null' remain
    strings so malformed numeric values cannot disappear during CSV parsing.
    """
    dataset_path = DEFAULT_DATA_PATH if path is None else Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Run python data/fetch_data.py from the project root first."
        )
    try:
        data = pd.read_csv(dataset_path, keep_default_na=False, na_values=[""])
    except pd.errors.EmptyDataError as error:
        raise ValueError("Dataset CSV must not be empty.") from error
    validate_dataset(data)
    return data


def validate_features(features: pd.DataFrame) -> None:
    """Validate predictors only; neither Churn nor customerID is required.

    Unknown string categories are allowed for preprocessing resilience. A future
    API may additionally enforce business-level category validation. All 19
    columns are required, but individual values may genuinely be missing.
    """
    _validate_structure(features, FEATURE_COLUMNS)
    for column in NUMERICAL_FEATURES:
        _numeric_values(features[column], column, allow_blank=column == "TotalCharges")
    for column in CATEGORICAL_FEATURES:
        _categorical_values(features[column], column)


def validate_dataset(data: pd.DataFrame) -> None:
    """Validate labelled customer data without modifying any values."""
    _validate_structure(data, FEATURE_COLUMNS + [IDENTIFIER_COLUMN, TARGET_COLUMN])
    identifiers = data[IDENTIFIER_COLUMN]
    valid_ids = identifiers.map(lambda value: isinstance(value, str) and bool(value.strip()))
    _invalid_values(IDENTIFIER_COLUMN, identifiers, ~valid_ids,
                    "customer identifiers must be present, nonblank strings")
    _invalid_values(IDENTIFIER_COLUMN, identifiers, identifiers.duplicated(keep=False),
                    "duplicate customer identifiers")
    target = data[TARGET_COLUMN]
    _invalid_values(TARGET_COLUMN, target, ~target.isin(["No", "Yes"]),
                    "target labels must be exactly 'No' or 'Yes' and cannot be missing")
    validate_features(data)


def clean_features(features: pd.DataFrame) -> pd.DataFrame:
    """Copy and clean the ordered predictors, without learning statistics.

    Missing TotalCharges at zero tenure is assumed to mean no accrued charges.
    Other missing numbers remain missing for a training-fitted median imputer.
    No valid record is removed and no historical maximum is used as a hard limit.
    """
    validate_features(features)
    cleaned = features.loc[:, FEATURE_COLUMNS].copy(deep=True)
    for column in NUMERICAL_FEATURES:
        cleaned[column] = _numeric_values(
            features[column], column, allow_blank=column == "TotalCharges"
        )
    zero_tenure_missing = cleaned["tenure"].eq(0) & cleaned["TotalCharges"].isna()
    cleaned.loc[zero_tenure_missing, "TotalCharges"] = 0.0
    for column in CATEGORICAL_FEATURES:
        cleaned[column] = _categorical_values(features[column], column)
    return cleaned


def prepare_partition(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return raw X, binary y and customer IDs, with matching original indices.

    Cleaning stays inside the preprocessing pipeline, not at individual callers.
    Extra columns (including notebook-derived labels) are never selected into X.
    """
    validate_dataset(data)
    features = data.loc[:, FEATURE_COLUMNS].copy(deep=True)
    target = data[TARGET_COLUMN].map({"No": 0, "Yes": 1}).astype("int64")
    customer_ids = data[IDENTIFIER_COLUMN].copy(deep=True)
    return features, target, customer_ids


def validate_partition_integrity(
    original: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Check unique, disjoint IDs, full coverage and unchanged record contents."""
    validate_dataset(original)
    partitions = [train, validation, test]
    for partition in partitions:
        validate_dataset(partition)
    id_sets = [set(partition[IDENTIFIER_COLUMN]) for partition in partitions]
    if any(id_sets[left] & id_sets[right] for left, right in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Customer IDs overlap between partitions.")
    if set.union(*id_sets) != set(original[IDENTIFIER_COLUMN]):
        raise ValueError("Partitions do not provide complete original customer coverage.")
    combined = pd.concat(partitions)
    if len(combined) != len(original):
        raise ValueError("Partition record count does not match the original dataset.")
    try:
        pd.testing.assert_frame_equal(
            combined.set_index(IDENTIFIER_COLUMN).sort_index(),
            original.set_index(IDENTIFIER_COLUMN).sort_index(),
        )
        # Check original row-index labels separately, matched through unique IDs.
        original_indices = pd.Series(original.index.tolist(), index=original[IDENTIFIER_COLUMN])
        combined_indices = pd.Series(combined.index.tolist(), index=combined[IDENTIFIER_COLUMN])
        pd.testing.assert_series_equal(original_indices.sort_index(), combined_indices.sort_index())
    except AssertionError as error:
        raise ValueError("Partitions changed original record contents or row indices.") from error


def split_dataset(
    data: pd.DataFrame, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reproduce the EDA's two-stage, shuffled, stratified 70:15:15 split.

    Preserve CSV row order. First split 70:30, then split the temporary 30% with
    test_size=0.50: the first return is validation, the second is test. Both calls
    use the same random state and their own mapped labels for stratification.
    Splitting raw rows gives exactly the notebook's cleaned-row memberships,
    because cleaning changes neither row order nor labels. No learned transform
    is fitted here. Exact memberships depend on data order and library versions.
    """
    validate_dataset(data)
    if set(data[TARGET_COLUMN]) != {"Yes", "No"}:
        raise ValueError("Stratified splitting requires both churn classes.")
    try:
        train, temporary = train_test_split(
            data, test_size=0.30, random_state=random_state, shuffle=True,
            stratify=data[TARGET_COLUMN].map({"No": 0, "Yes": 1}),
        )
        validation, test = train_test_split(
            temporary, test_size=0.50, random_state=random_state, shuffle=True,
            stratify=temporary[TARGET_COLUMN].map({"No": 0, "Yes": 1}),
        )
    except ValueError as error:
        raise ValueError(f"Cannot make a stratified 70:15:15 split: {error}") from error
    partitions = tuple(partition.copy(deep=True) for partition in (train, validation, test))
    validate_partition_integrity(data, *partitions)
    return partitions


class FeatureCleaner(TransformerMixin, BaseEstimator):
    """Scikit-learn adapter for deterministic, dataframe-based feature cleaning.

    No constructor parameters or data-derived cleaning statistics are needed.
    fit() rejects entirely missing training predictors, since a median/mode
    cannot be estimated. transform() allows missing inference batches and uses
    the same clean_features() function, without learning anything from them.
    """

    def fit(self, X: pd.DataFrame, y=None):
        cleaned = clean_features(X)
        empty_columns = cleaned.columns[cleaned.isna().all()].tolist()
        if empty_columns:
            raise ValueError(f"Entirely missing training predictors: {empty_columns}")
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "n_features_in_")
        return clean_features(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "n_features_in_")
        if input_features is not None and not np.array_equal(input_features, self.feature_names_in_):
            raise ValueError("input_features must match the fitted input column names.")
        return np.asarray(FEATURE_COLUMNS, dtype=object)


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Return unfitted cleaning and preprocessing, ready for a future classifier.

    Fit only on training X. Transform validation, test and production X without
    refitting. Scaling is useful for logistic regression and optional for trees.
    Dense one-hot output keeps this small, low-cardinality dataset easy to inspect.
    Unknown categories encode to zeros in that feature's one-hot block; this is
    preprocessing resilience, not a guarantee of valid business input or accuracy.
    """
    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))
    numerical_pipeline = Pipeline(numerical_steps)
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ], remainder="drop")
    return Pipeline([("cleaner", FeatureCleaner()), ("columns", columns)])
