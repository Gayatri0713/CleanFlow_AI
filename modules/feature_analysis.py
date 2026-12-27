
import pandas as pd
import numpy as np


def analyze_features(df, target_column):
    """
    Analyze individual features in relation to a selected target.

    This is a screening tool. Correlation and association do not
    prove that a feature is useful or that leakage exists.
    """

    results = []

    if target_column not in df.columns:
        raise ValueError("Please select a valid target column.")

    target = df[target_column]
    total_rows = len(df)

    if total_rows == 0:
        raise ValueError("The dataset is empty.")

    # Determine whether the target looks like classification or regression.
    target_unique = target.nunique(dropna=True)

    if target_unique <= 1:
        target_type = "Insufficient target variation"
    elif (
        target.dtype == "object"
        or str(target.dtype) == "category"
        or target.dtype == "bool"
        or target_unique <= 20
    ):
        target_type = "Possible classification"
    else:
        target_type = "Possible regression"

    for column in df.columns:

        if column == target_column:
            continue

        feature = df[column]

        missing_count = int(feature.isnull().sum())
        unique_count = int(feature.nunique(dropna=True))

        unique_ratio = (
            unique_count / total_rows
            if total_rows > 0 else 0
        )

        risk_reasons = []
        recommendations = []
        association = "Not calculated"

        # ------------------------------------------
        # 1. Identify possible identifier columns
        # ------------------------------------------

        column_name = str(column).lower()

        identifier_words = [
            "id", "uuid", "identifier",
            "record_key", "customer_number"
        ]

        if (
            any(word in column_name for word in identifier_words)
            or unique_ratio >= 0.95
        ):
            risk_reasons.append(
                "This column may contain unique identifiers."
            )

            recommendations.append(
                "Check whether this column identifies records rather "
                "than describing meaningful patterns."
            )

        # ------------------------------------------
        # 2. Missing values
        # ------------------------------------------

        if missing_count > 0:
            risk_reasons.append(
                f"{missing_count} missing values detected."
            )

            recommendations.append(
                "Choose an appropriate missing-value treatment."
            )

        # ------------------------------------------
        # 3. Constant features
        # ------------------------------------------

        if unique_count <= 1:
            risk_reasons.append(
                "This feature has only one distinct non-missing value."
            )

            recommendations.append(
                "Review whether this feature provides useful information."
            )

        # ------------------------------------------
        # 4. Feature and target association
        # ------------------------------------------

        comparison = pd.DataFrame({
            "feature": feature,
            "target": target
        }).dropna()

        if len(comparison) >= 3 and unique_count > 1:

            # Numeric feature against numeric target
            if (
                pd.api.types.is_numeric_dtype(feature)
                and pd.api.types.is_numeric_dtype(target)
            ):

                correlation = comparison["feature"].corr(
                    comparison["target"]
                )

                if pd.notna(correlation):

                    association = (
                        f"Pearson correlation: {correlation:.3f}"
                    )

                    if abs(correlation) >= 0.95:
                        risk_reasons.append(
                            "Very strong linear association with the target."
                        )

                        recommendations.append(
                            "Investigate whether this feature is derived "
                            "from the target or contains future information."
                        )

            # Categorical feature against categorical target
            elif (
                not pd.api.types.is_numeric_dtype(feature)
                and not pd.api.types.is_numeric_dtype(target)
            ):

                grouped = comparison.groupby(
                    "feature",
                    dropna=False
                )["target"].nunique()

                if len(grouped) > 0:

                    pure_groups = int((grouped == 1).sum())

                    association = (
                        f"{pure_groups} feature groups map to only "
                        "one observed target value."
                    )

                    if pure_groups == len(grouped):
                        risk_reasons.append(
                            "Each observed feature group maps to one "
                            "target value in this dataset."
                        )

                        recommendations.append(
                            "Investigate whether this feature directly "
                            "encodes the target. Small datasets can make "
                            "this pattern misleading."
                        )

            # Categorical feature against numeric target
            elif (
                not pd.api.types.is_numeric_dtype(feature)
                and pd.api.types.is_numeric_dtype(target)
            ):

                group_means = comparison.groupby(
                    "feature"
                )["target"].mean()

                association = (
                    f"{len(group_means)} distinct feature groups "
                    "have target averages."
                )

                if len(group_means) == len(comparison):
                    risk_reasons.append(
                        "Feature values are nearly unique in the "
                        "available observations."
                    )

                    recommendations.append(
                        "Check whether this is an identifier rather "
                        "than a meaningful category."
                    )

        # ------------------------------------------
        # 5. Possible target leakage by column name
        # ------------------------------------------

        leakage_terms = [
            "future",
            "final_result",
            "post_event",
            "after_event",
            "outcome",
            "target_value",
            "actual_result",
            "prediction"
        ]

        if any(term in column_name for term in leakage_terms):
            risk_reasons.append(
                "Column name suggests possible future or outcome information."
            )

            recommendations.append(
                "Verify whether this information would genuinely be "
                "available when making a prediction."
            )

        # ------------------------------------------
        # 6. Exact target copy
        # ------------------------------------------

        if feature.equals(target):
            risk_reasons.append(
                "Feature values exactly match the target."
            )

            recommendations.append(
                "Investigate possible direct target leakage."
            )

        # ------------------------------------------
        # 7. Final feature assessment
        # ------------------------------------------

        if len(risk_reasons) == 0:

            status = "No obvious issue detected"

            recommendations.append(
                "Review this feature's meaning and usefulness "
                "before including it in a model."
            )

        elif any(
            "exactly match" in reason
            or "future or outcome" in reason
            for reason in risk_reasons
        ):

            status = "High Risk - Investigate"

        elif any(
            "identifier" in reason.lower()
            or "Very strong linear" in reason
            or "directly encodes" in reason
            for reason in risk_reasons
        ):

            status = "Medium Risk - Review"

        else:
            status = "Needs Preprocessing"

        results.append({
            "Feature": column,
            "Data Type": str(feature.dtype),
            "Unique Values": unique_count,
            "Missing Values": missing_count,
            "Unique Ratio": round(unique_ratio, 3),
            "Target Association": association,
            "Feature Status": status,
            "Risk Explanation": " ".join(risk_reasons)
            if risk_reasons else "No obvious issue detected.",
            "Recommendation": " ".join(recommendations)
        })

    report = pd.DataFrame(results)

    summary = {
        "target_column": target_column,
        "target_type": target_type,
        "total_features": len(results),
        "high_risk": (
            int((report["Feature Status"] == "High Risk - Investigate").sum())
            if not report.empty else 0
        ),
        "medium_risk": (
            int((report["Feature Status"] == "Medium Risk - Review").sum())
            if not report.empty else 0
        ),
        "needs_preprocessing": (
            int((report["Feature Status"] == "Needs Preprocessing").sum())
            if not report.empty else 0
        ),
        "no_obvious_issue": (
            int((report["Feature Status"] == "No obvious issue detected").sum())
            if not report.empty else 0
        )
    }

    return report, summary
