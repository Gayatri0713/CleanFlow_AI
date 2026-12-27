
import pandas as pd
import numpy as np


def generate_cleaning_strategies(df):

    strategies = []

    for column in df.columns:

        # 1. Missing value strategies
        missing_count = int(df[column].isnull().sum())

        if missing_count > 0:

            if pd.api.types.is_numeric_dtype(df[column]):

                values = df[column].dropna()

                mean_value = round(float(values.mean()), 2) if len(values) else None
                median_value = round(float(values.median()), 2) if len(values) else None

                strategies.append({
                    "Column": column,
                    "Problem": "Missing Values",
                    "Available Strategies": (
                        "Mean Imputation, Median Imputation, "
                        "Remove Rows, Manual Review"
                    ),
                    "Recommended Strategy": (
                        "Median Imputation"
                        if len(values) and abs(values.skew()) > 1
                        else "Mean Imputation"
                        if len(values)
                        else "Manual Review"
                    ),
                    "Reason": (
                        "Median is more resistant to extreme values."
                        if len(values) and abs(values.skew()) > 1
                        else "Mean can be suitable when the numeric data "
                             "is reasonably balanced."
                        if len(values)
                        else "No available values to calculate an imputation."
                    ),
                    "Alternative Values": (
                        f"Mean: {mean_value}, Median: {median_value}"
                    ),
                    "Risk": "Imputation may change the original data distribution."
                })

            else:

                strategies.append({
                    "Column": column,
                    "Problem": "Missing Values",
                    "Available Strategies": (
                        "Mode Imputation, Constant Value, "
                        "Remove Rows, Manual Review"
                    ),
                    "Recommended Strategy": "Mode Imputation",
                    "Reason": (
                        "The most frequent category can be used, "
                        "provided it makes sense for the dataset."
                    ),
                    "Alternative Values": (
                        f"Mode: {df[column].mode().iloc[0]}"
                        if not df[column].mode().empty
                        else "No available mode"
                    ),
                    "Risk": "Mode imputation may overrepresent common categories."
                })

        # 2. Inconsistent text formatting
        if (
            df[column].dtype == "object"
            or isinstance(df[column].dtype, pd.CategoricalDtype)
        ):

            values = df[column].dropna()

            variants = {}

            for value in values:

                if isinstance(value, str):

                    normalized = value.strip().casefold()

                    variants.setdefault(normalized, set()).add(value)

            inconsistent = any(
                len(group) > 1 for group in variants.values()
            )

            if inconsistent:

                strategies.append({
                    "Column": column,
                    "Problem": "Inconsistent Text Formatting",
                    "Available Strategies": (
                        "Trim Whitespace, Standardize Capitalization, "
                        "Lowercase, Manual Review"
                    ),
                    "Recommended Strategy": "Standardize Capitalization",
                    "Reason": (
                        "Values with different capitalization can represent "
                        "the same category."
                    ),
                    "Alternative Values": (
                        "Example: Hyderabad, hyderabad, HYDERABAD"
                    ),
                    "Risk": (
                        "Capitalization changes may be inappropriate "
                        "for names or case-sensitive identifiers."
                    )
                })

        # 3. Negative age values
        if str(column).strip().lower() in [
            "age", "customer_age", "patient_age"
        ]:

            numeric_values = pd.to_numeric(
                df[column], errors="coerce"
            )

            if (numeric_values < 0).any():

                strategies.append({
                    "Column": column,
                    "Problem": "Invalid Negative Age",
                    "Available Strategies": (
                        "Manual Review, Convert to Missing, "
                        "Request Correct Value"
                    ),
                    "Recommended Strategy": "Manual Review",
                    "Reason": (
                        "A negative age is invalid, but the correct age "
                        "cannot be inferred safely."
                    ),
                    "Alternative Values": (
                        "No automatic replacement recommended"
                    ),
                    "Risk": (
                        "Automatic replacement could introduce false information."
                    )
                })

        # 4. Potential statistical outliers
        if pd.api.types.is_numeric_dtype(df[column]):

            values = df[column].dropna()

            if len(values) >= 4 and values.nunique() >= 2:

                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                if iqr > 0:

                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr

                    outlier_count = int(
                        ((values < lower) | (values > upper)).sum()
                    )

                    if outlier_count > 0:

                        strategies.append({
                            "Column": column,
                            "Problem": "Potential Statistical Outliers",
                            "Available Strategies": (
                                "Keep Values, Capping, "
                                "Remove Rows, Manual Review"
                            ),
                            "Recommended Strategy": "Manual Review",
                            "Reason": (
                                "Unusual values may be valid observations "
                                "or data-entry errors."
                            ),
                            "Alternative Values": (
                                f"Suggested IQR limits: {lower:.2f} to {upper:.2f}"
                            ),
                            "Risk": (
                                "Removing or capping valid observations "
                                "may distort the dataset."
                            )
                        })

    return pd.DataFrame(strategies)
