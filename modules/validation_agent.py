
"""
CleanFlow AI - Data Validation Agent

Validates the final cleaned dataset.

Allows:
- Removal of entirely empty rows.
- Removal of entirely empty columns.
- Safe text normalization.
- Documented unresolved missing values.

Does not:
- Require every missing value to be filled.
- Delete duplicate records automatically.
- Compare repaired cells byte-for-byte with original cells.
"""

import pandas as pd
import numpy as np


def _normalize_for_validation(df):
    """Treat blank and whitespace-only strings as missing."""

    result = df.copy(deep=True)

    for position in range(len(result.columns)):

        series = result.iloc[:, position]

        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):

            result.isetitem(
                position,
                series.map(
                    lambda value: (
                        pd.NA
                        if isinstance(value, str) and not value.strip()
                        else value.strip()
                        if isinstance(value, str)
                        else value
                    )
                )
            )

    return result


def _validation_result(
    name,
    original_result,
    cleaned_result,
    status,
    explanation
):
    return {
        "Validation": name,
        "Original Result": original_result,
        "Cleaned Result": cleaned_result,
        "Status": status,
        "Explanation": explanation
    }


def validate_cleaned_dataset(original_df, cleaned_df):

    if not isinstance(original_df, pd.DataFrame):
        raise TypeError("original_df must be a pandas DataFrame.")

    if not isinstance(cleaned_df, pd.DataFrame):
        raise TypeError("cleaned_df must be a pandas DataFrame.")

    if not original_df.columns.is_unique:
        raise ValueError("Original dataset has duplicate column names.")

    if not cleaned_df.columns.is_unique:
        raise ValueError("Cleaned dataset has duplicate column names.")

    original = _normalize_for_validation(original_df)
    cleaned = _normalize_for_validation(cleaned_df)

    results = []

    # --------------------------------------------------
    # 1. MISSING VALUE VALIDATION
    # --------------------------------------------------

    original_missing = int(original.isna().sum().sum())
    cleaned_missing = int(cleaned.isna().sum().sum())

    if cleaned_missing < original_missing:
        missing_status = "Improved"
    elif cleaned_missing == original_missing:
        missing_status = "Unchanged"
    else:
        missing_status = "Needs Attention"

    results.append(
        _validation_result(
            "Missing Values",
            original_missing,
            cleaned_missing,
            missing_status,
            (
                "Measures missing cells before and after cleaning. "
                "Unresolved missing values are allowed when documented "
                "as exceptions."
            )
        )
    )

    # --------------------------------------------------
    # 2. DUPLICATE ROW VALIDATION
    # --------------------------------------------------

    original_duplicates = int(original.duplicated().sum())
    cleaned_duplicates = int(cleaned.duplicated().sum())

    if cleaned_duplicates < original_duplicates:
        duplicate_status = "Improved"
    elif cleaned_duplicates == original_duplicates:
        duplicate_status = "Unchanged"
    else:
        duplicate_status = "Needs Attention"

    results.append(
        _validation_result(
            "Duplicate Rows",
            original_duplicates,
            cleaned_duplicates,
            duplicate_status,
            (
                "Checks duplicate records. Duplicate rows are not "
                "automatically deleted by this cleaning agent."
            )
        )
    )

    # --------------------------------------------------
    # 3. DATA TYPE VALIDATION
    # --------------------------------------------------

    common_columns = [
        column
        for column in original.columns
        if column in cleaned.columns
    ]

    changed_columns = [
        column
        for column in common_columns
        if str(original[column].dtype) != str(cleaned[column].dtype)
    ]

    results.append(
        _validation_result(
            "Data Types",
            "Original types",
            (
                ", ".join(map(str, changed_columns))
                if changed_columns
                else "No changes"
            ),
            "Needs Attention" if changed_columns else "Passed",
            (
                "Checks data type changes in columns retained "
                "after cleaning."
            )
        )
    )

    # --------------------------------------------------
    # 4. NEGATIVE AGE VALIDATION
    # --------------------------------------------------

    age_columns = [
        column
        for column in cleaned.columns
        if str(column).strip().lower()
        in ["age", "customer_age", "patient_age"]
    ]

    for column in age_columns:

        original_age = pd.to_numeric(
            original[column],
            errors="coerce"
        )

        cleaned_age = pd.to_numeric(
            cleaned[column],
            errors="coerce"
        )

        original_negative = int((original_age < 0).sum())
        cleaned_negative = int((cleaned_age < 0).sum())

        if cleaned_negative < original_negative:
            age_status = "Improved"
        elif cleaned_negative == original_negative:
            age_status = (
                "Passed"
                if cleaned_negative == 0
                else "Needs Attention"
            )
        else:
            age_status = "Needs Attention"

        results.append(
            _validation_result(
                f"Negative Age - {column}",
                original_negative,
                cleaned_negative,
                age_status,
                "Checks whether negative age values remain."
            )
        )

    # --------------------------------------------------
    # 5. INFINITE NUMERICAL VALUES
    # --------------------------------------------------

    original_numeric = original.select_dtypes(include=np.number)
    cleaned_numeric = cleaned.select_dtypes(include=np.number)

    original_infinite = sum(
        int(np.isinf(original_numeric[column].dropna()).sum())
        for column in original_numeric.columns
    )

    cleaned_infinite = sum(
        int(np.isinf(cleaned_numeric[column].dropna()).sum())
        for column in cleaned_numeric.columns
    )

    infinite_status = (
        "Passed"
        if cleaned_infinite == 0
        else "Needs Attention"
    )

    results.append(
        _validation_result(
            "Infinite Numerical Values",
            original_infinite,
            cleaned_infinite,
            infinite_status,
            (
                "Checks retained numerical columns for positive "
                "and negative infinity."
            )
        )
    )

    # --------------------------------------------------
    # 6. DATASET STRUCTURE VALIDATION
    # --------------------------------------------------

    # Identify original columns that contain information.
    original_empty_columns = original.isna().all(axis=0)

    expected_columns = [
        column
        for column in original.columns
        if not original_empty_columns[column]
    ]

    unexpected_removed_columns = [
        column
        for column in expected_columns
        if column not in cleaned.columns
    ]

    unexpected_added_columns = [
        column
        for column in cleaned.columns
        if column not in original.columns
    ]

    expected_column_order = [
        column
        for column in original.columns
        if column in expected_columns
    ]

    same_column_order = (
        list(cleaned.columns) == expected_column_order
    )

    # Identify rows containing information in the retained columns.
    if expected_columns:

        expected_rows_mask = ~original[expected_columns].isna().all(axis=1)

    else:

        expected_rows_mask = pd.Series(
            False,
            index=original.index
        )

    expected_row_count = int(expected_rows_mask.sum())

    actual_row_count = len(cleaned)

    # Do not compare every cell here.
    # Legitimate formatting repairs may change cell values.
    # The repair agent preserves row order and removes only
    # completely empty rows.

    row_count_matches = expected_row_count == actual_row_count

    structure_passed = (
        not unexpected_removed_columns
        and not unexpected_added_columns
        and same_column_order
        and row_count_matches
    )

    results.append(
        _validation_result(
            "Dataset Structure",
            str(original.shape),
            str(cleaned.shape),
            "Passed" if structure_passed else "Needs Attention",
            (
                "Checks column order, unexpected column changes, "
                "and expected row count. Removing entirely empty "
                "rows and columns is allowed. Partially populated "
                "rows and columns must be preserved. "
                f"Empty columns eligible for removal: "
                f"{int(original_empty_columns.sum())}. "
                f"Empty rows eligible for removal: "
                f"{int((~expected_rows_mask).sum())}. "
                f"Unexpected removed columns: "
                f"{len(unexpected_removed_columns)}. "
                f"Unexpected added columns: "
                f"{len(unexpected_added_columns)}. "
                f"Expected rows: {expected_row_count}. "
                f"Actual rows: {actual_row_count}."
            )
        )
    )

    return pd.DataFrame(results)


def calculate_quality_summary(original_df, cleaned_df):

    if not isinstance(original_df, pd.DataFrame):
        raise TypeError("original_df must be a pandas DataFrame.")

    if not isinstance(cleaned_df, pd.DataFrame):
        raise TypeError("cleaned_df must be a pandas DataFrame.")

    original = _normalize_for_validation(original_df)
    cleaned = _normalize_for_validation(cleaned_df)

    original_missing = int(original.isna().sum().sum())
    cleaned_missing = int(cleaned.isna().sum().sum())

    original_duplicates = int(original.duplicated().sum())
    cleaned_duplicates = int(cleaned.duplicated().sum())

    original_empty_rows = int(original.isna().all(axis=1).sum())
    original_empty_columns = int(original.isna().all(axis=0).sum())

    return {

        "Original Missing Cells": original_missing,

        "Cleaned Missing Cells": cleaned_missing,

        "Original Duplicate Rows": original_duplicates,

        "Cleaned Duplicate Rows": cleaned_duplicates,

        "Missing Values Reduced": (
            original_missing - cleaned_missing
        ),

        "Duplicate Rows Reduced": (
            original_duplicates - cleaned_duplicates
        ),

        "Original Rows": len(original),

        "Cleaned Rows": len(cleaned),

        "Original Columns": len(original.columns),

        "Cleaned Columns": len(cleaned.columns),

        "Empty Rows Eligible for Removal": original_empty_rows,

        "Empty Columns Eligible for Removal": original_empty_columns
    }
