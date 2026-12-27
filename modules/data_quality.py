
import pandas as pd
import numpy as np


def detect_data_issues(df):

    issues = []

    # 1. Missing value detection
    for column in df.columns:

        missing_count = int(df[column].isnull().sum())

        if missing_count > 0:

            issues.append({
                "Column": column,
                "Issue": "Missing Values",
                "Count": missing_count,
                "Severity": "Medium",
                "Recommendation": (
                    "Evaluate suitable imputation methods "
                    "or request missing information."
                )
            })

    # 2. Exact duplicate detection
    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:

        issues.append({
            "Column": "All Columns",
            "Issue": "Exact Duplicate Rows",
            "Count": duplicate_count,
            "Severity": "Medium",
            "Recommendation": (
                "Review duplicate records before removing them."
            )
        })

    # 3. Invalid negative age detection
    for column in df.columns:

        if str(column).strip().lower() in [
            "age", "customer_age", "patient_age"
        ]:

            numeric_values = pd.to_numeric(
                df[column], errors="coerce"
            )

            invalid_count = int(
                (numeric_values < 0).sum()
            )

            if invalid_count > 0:

                issues.append({
                    "Column": column,
                    "Issue": "Invalid Negative Age",
                    "Count": invalid_count,
                    "Severity": "High",
                    "Recommendation": (
                        "Review negative age values. "
                        "Do not replace them automatically."
                    )
                })

    # 4. Inconsistent categorical formatting
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in categorical_columns:

        values = df[column].dropna()

        groups = {}

        for value in values:

            if isinstance(value, str):

                normalized = value.strip().casefold()

                if normalized:
                    groups.setdefault(
                        normalized, set()
                    ).add(value)

        inconsistent_groups = {
            key: variants
            for key, variants in groups.items()
            if len(variants) > 1
        }

        if inconsistent_groups:

            issues.append({
                "Column": column,
                "Issue": "Inconsistent Text Formatting",
                "Count": sum(
                    len(v) - 1
                    for v in inconsistent_groups.values()
                ),
                "Severity": "Low",
                "Recommendation": (
                    "Review capitalization and whitespace "
                    "differences before standardizing values."
                )
            })

    # 5. Numerical outlier detection using IQR
    numerical_columns = df.select_dtypes(
        include=np.number
    ).columns

    for column in numerical_columns:

        values = df[column].dropna()

        if len(values) < 4 or values.nunique() < 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (values < lower_limit) |
                (values > upper_limit)
            ).sum()
        )

        if outlier_count > 0:

            issues.append({
                "Column": column,
                "Issue": "Potential Statistical Outliers",
                "Count": outlier_count,
                "Severity": "Medium",
                "Recommendation": (
                    "Review unusual values before deciding "
                    "whether they are errors or valid observations."
                )
            })

    return pd.DataFrame(issues)
