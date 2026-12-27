
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# --------------------------------------------------
# TARGET TYPE DETECTION
# --------------------------------------------------

def detect_target_type(target):

    if (
        pd.api.types.is_object_dtype(target)
        or isinstance(target.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(target)
    ):
        return "Classification"

    unique_count = target.nunique()

    if unique_count <= 20:
        return "Possible Classification"

    return "Regression"


# --------------------------------------------------
# MAIN ML PREPROCESSING FUNCTION
# --------------------------------------------------

def prepare_ml_data(
    df,
    target_column,
    test_size=0.2,
    random_state=42
):

    if df is None or df.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist.")

    if not 0 < test_size < 1:
        raise ValueError("Test size must be between 0 and 1.")

    if df.shape[1] < 2:
        raise ValueError(
            "Dataset must contain at least one feature and one target."
        )

    # Work on a copy. Never modify the original dataset.
    working_df = df.copy()

    original_rows = len(working_df)

    # --------------------------------------------------
    # STEP 1: HANDLE MISSING TARGET VALUES
    # --------------------------------------------------

    missing_target_rows = int(
        working_df[target_column].isnull().sum()
    )

    working_df = working_df.dropna(
        subset=[target_column]
    ).copy()

    removed_target_rows = original_rows - len(working_df)

    if len(working_df) < 5:
        raise ValueError(
            "At least 5 rows with valid target values are required."
        )

    if working_df[target_column].nunique() < 2:
        raise ValueError(
            "The target column must contain at least two distinct values."
        )

    # --------------------------------------------------
    # STEP 2: SEPARATE FEATURES AND TARGET
    # --------------------------------------------------

    X = working_df.drop(
        columns=[target_column]
    ).copy()

    y = working_df[target_column].copy()

    # --------------------------------------------------
    # STEP 3: IDENTIFY FEATURE TYPES
    # --------------------------------------------------

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    # Remove columns containing only missing values.
    all_missing_columns = [
        column
        for column in X.columns
        if X[column].isnull().all()
    ]

    usable_numeric_columns = [
        column
        for column in numeric_columns
        if column not in all_missing_columns
    ]

    usable_categorical_columns = [
        column
        for column in categorical_columns
        if column not in all_missing_columns
    ]

    supported_columns = (
        usable_numeric_columns
        + usable_categorical_columns
    )

    excluded_columns = [
        column
        for column in X.columns
        if column not in supported_columns
    ]

    if not supported_columns:
        raise ValueError(
            "No usable numerical or categorical feature columns found."
        )

    X = X[supported_columns].copy()

    # --------------------------------------------------
    # STEP 4: CREATE NUMERICAL PREPROCESSING PIPELINE
    # --------------------------------------------------

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # --------------------------------------------------
    # STEP 5: CREATE CATEGORICAL PREPROCESSING PIPELINE
    # --------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # --------------------------------------------------
    # STEP 6: COMBINE PREPROCESSING PIPELINES
    # --------------------------------------------------

    transformers = []

    if usable_numeric_columns:

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                usable_numeric_columns
            )
        )

    if usable_categorical_columns:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                usable_categorical_columns
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    # --------------------------------------------------
    # STEP 7: DETERMINE TARGET TYPE
    # --------------------------------------------------

    target_type = detect_target_type(y)

    # --------------------------------------------------
    # STEP 8: TRAIN-TEST SPLIT
    # --------------------------------------------------

    stratify_values = None

    if target_type in [
        "Classification",
        "Possible Classification"
    ]:

        class_counts = y.value_counts()

        number_of_classes = len(class_counts)

        test_rows = int(np.ceil(len(y) * test_size))
        train_rows = len(y) - test_rows

        if (
            class_counts.min() >= 2
            and test_rows >= number_of_classes
            and train_rows >= number_of_classes
        ):

            stratify_values = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values
    )

    # --------------------------------------------------
    # STEP 9: FIT ONLY ON TRAINING DATA
    # --------------------------------------------------

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Transform test data using training-fitted transformations.
    X_test_processed = preprocessor.transform(
        X_test
    )

    # --------------------------------------------------
    # STEP 10: GENERATE FEATURE NAMES
    # --------------------------------------------------

    feature_names = preprocessor.get_feature_names_out().tolist()

    # --------------------------------------------------
    # STEP 11: GENERATE PREPROCESSING REPORT
    # --------------------------------------------------

    report_rows = []

    for column in usable_numeric_columns:

        report_rows.append({
            "Feature": column,
            "Data Type": str(df[column].dtype),
            "Preprocessing": "Median Imputation + Standard Scaling",
            "Reason": "Numerical feature preparation",
            "Status": "Completed"
        })

    for column in usable_categorical_columns:

        report_rows.append({
            "Feature": column,
            "Data Type": str(df[column].dtype),
            "Preprocessing": "Mode Imputation + One-Hot Encoding",
            "Reason": "Categorical feature preparation",
            "Status": "Completed"
        })

    for column in excluded_columns:

        reason = (
            "Entire column contains missing values"
            if column in all_missing_columns
            else "Unsupported data type"
        )

        report_rows.append({
            "Feature": column,
            "Data Type": str(df[column].dtype),
            "Preprocessing": "Excluded",
            "Reason": reason,
            "Status": "Needs Review"
        })

    report = pd.DataFrame(report_rows)

    # --------------------------------------------------
    # STEP 12: SUMMARY
    # --------------------------------------------------

    summary = {
        "original_rows": original_rows,
        "processed_rows": len(working_df),
        "removed_target_rows": removed_target_rows,
        "missing_target_rows": missing_target_rows,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "numeric_features": len(usable_numeric_columns),
        "categorical_features": len(usable_categorical_columns),
        "excluded_features": len(excluded_columns),
        "generated_features": len(feature_names),
        "target_column": target_column,
        "target_type": target_type,
        "train_test_ratio": (
            f"{len(X_train)} / {len(X_test)}"
        )
    }

    # --------------------------------------------------
    # STEP 13: RETURN RESULTS
    # --------------------------------------------------

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "report": report,
        "summary": summary
    }
