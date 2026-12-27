
import pandas as pd
import numpy as np


def analyze_ml_readiness(df, target_column=None):
    """
    Analyze a dataset's readiness for machine learning.

    This function only reports issues and recommendations.
    It does not modify the original dataset.
    """

    report = []

    total_rows, total_columns = df.shape

    # 1. Dataset size
    if total_rows < 50:
        report.append({
            "Area": "Dataset Size",
            "Finding": f"Only {total_rows} rows are available.",
            "Status": "Warning",
            "Recommendation": "Collect more representative data if possible."
        })
    else:
        report.append({
            "Area": "Dataset Size",
            "Finding": f"Dataset contains {total_rows} rows.",
            "Status": "Passed",
            "Recommendation": "Check whether the dataset represents the real-world problem."
        })

    # 2. Missing values
    missing_cells = int(df.isnull().sum().sum())

    if missing_cells > 0:
        report.append({
            "Area": "Missing Values",
            "Finding": f"{missing_cells} missing cells detected.",
            "Status": "Warning",
            "Recommendation": "Handle missing values using an appropriate strategy."
        })
    else:
        report.append({
            "Area": "Missing Values",
            "Finding": "No missing values detected.",
            "Status": "Passed",
            "Recommendation": "No missing-value treatment is currently required."
        })

    # 3. Duplicate rows
    duplicate_count = int(df.duplicated().sum())

    report.append({
        "Area": "Duplicate Rows",
        "Finding": f"{duplicate_count} duplicate rows detected.",
        "Status": "Warning" if duplicate_count > 0 else "Passed",
        "Recommendation": (
            "Review duplicate records before model training."
            if duplicate_count > 0
            else "No exact duplicate rows detected."
        )
    })

    # 4. Feature types
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    report.append({
        "Area": "Feature Types",
        "Finding": (
            f"{len(numeric_columns)} numeric and "
            f"{len(categorical_columns)} categorical columns found."
        ),
        "Status": "Passed",
        "Recommendation": "Encode categorical features and scale numeric features when appropriate."
    })

    # 5. Constant columns
    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    report.append({
        "Area": "Constant Columns",
        "Finding": (
            ", ".join(map(str, constant_columns))
            if constant_columns
            else "No constant columns detected."
        ),
        "Status": "Warning" if constant_columns else "Passed",
        "Recommendation": (
            "Review constant columns because they provide little predictive information."
            if constant_columns
            else "No constant-column issue detected."
        )
    })

    # 6. Possible identifier columns
    identifier_columns = []

    for col in df.columns:
        name = str(col).lower()

        if any(word in name for word in ["id", "uuid", "identifier", "record_key"]):
            identifier_columns.append(col)
        elif total_rows > 0 and df[col].nunique(dropna=True) / total_rows > 0.95:
            identifier_columns.append(col)

    report.append({
        "Area": "Possible Identifier Columns",
        "Finding": (
            ", ".join(map(str, identifier_columns))
            if identifier_columns
            else "No obvious identifier columns detected."
        ),
        "Status": "Warning" if identifier_columns else "Passed",
        "Recommendation": (
            "Review these columns. Identifiers may cause memorization or misleading model results."
            if identifier_columns
            else "No obvious identifier issue detected."
        )
    })

    # 7. Infinite numeric values
    infinite_count = 0

    if len(numeric_columns) > 0:
        infinite_count = int(
            np.isinf(df[numeric_columns].to_numpy(dtype=float)).sum()
        )

    report.append({
        "Area": "Infinite Values",
        "Finding": f"{infinite_count} infinite numeric values detected.",
        "Status": "Warning" if infinite_count > 0 else "Passed",
        "Recommendation": (
            "Replace or investigate infinite values before training."
            if infinite_count > 0
            else "No infinite numeric values detected."
        )
    })

    # 8. Target column analysis
    if target_column is None or target_column not in df.columns:
        report.append({
            "Area": "Target Column",
            "Finding": "No valid target column selected.",
            "Status": "Not Checked",
            "Recommendation": "Select the column the model should predict."
        })

        report.append({
            "Area": "Target Leakage",
            "Finding": "Leakage analysis could not be completed without a target.",
            "Status": "Not Checked",
            "Recommendation": "Select a target and review suspicious features using domain knowledge."
        })

    else:
        target_missing = int(df[target_column].isnull().sum())
        target_unique = int(df[target_column].nunique(dropna=True))

        report.append({
            "Area": "Target Column",
            "Finding": (
                f"Target: {target_column}; "
                f"{target_unique} unique values; "
                f"{target_missing} missing values."
            ),
            "Status": (
                "Warning"
                if target_missing > 0 or target_unique <= 1
                else "Passed"
            ),
            "Recommendation": (
                "Review missing target values and ensure the target has meaningful variation."
                if target_missing > 0 or target_unique <= 1
                else "Target column is available for further assessment."
            )
        })

        # Possible leakage based on names and exact copies
        suspicious_columns = []

        leakage_terms = [
            "future", "after", "final_result",
            "outcome", "post_event", "prediction"
        ]

        for col in df.columns:
            if col == target_column:
                continue

            col_name = str(col).lower()

            if any(term in col_name for term in leakage_terms):
                suspicious_columns.append(str(col))

            elif df[col].equals(df[target_column]):
                suspicious_columns.append(str(col))

        report.append({
            "Area": "Target Leakage",
            "Finding": (
                ", ".join(suspicious_columns)
                if suspicious_columns
                else "No obvious leakage indicators detected by basic checks."
            ),
            "Status": "Warning" if suspicious_columns else "Needs Review",
            "Recommendation": (
                "Investigate these columns to confirm whether they contain information unavailable at prediction time."
                if suspicious_columns
                else "Review feature timing and business meaning. Basic checks cannot prove that leakage is absent."
            )
        })

    report_df = pd.DataFrame(report)

    summary = {
        "rows": total_rows,
        "columns": total_columns,
        "numeric_columns": len(numeric_columns),
        "categorical_columns": len(categorical_columns),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_count,
        "constant_columns": len(constant_columns),
        "possible_identifier_columns": len(identifier_columns),
        "infinite_values": infinite_count,
        "target_selected": (
            target_column is not None and target_column in df.columns
        )
    }

    return report_df, summary
