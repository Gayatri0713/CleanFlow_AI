
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def explain_model(
    model,
    X_train,
    y_train,
    feature_names,
    X_test=None,
    y_test=None
):
    """
    Generate model explainability information using:
    1. Native feature importance
    2. Model coefficients
    3. Permutation importance

    Explanations are diagnostic, not causal.
    """

    if model is None:
        raise ValueError("No trained model was provided.")

    if X_train is None or len(X_train) == 0:
        raise ValueError("Training data is empty.")

    feature_names = list(feature_names)

    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            "Feature names do not match the number of training features."
        )

    if len(feature_names) == 0:
        raise ValueError("No features are available for explanation.")

    estimator = model

    if isinstance(model, Pipeline):
        estimator = model.steps[-1][1]

    importance_values = np.zeros(len(feature_names))
    explanation_method = "No supported native importance method"

    # --------------------------------------------------
    # 1. TREE-BASED FEATURE IMPORTANCE
    # --------------------------------------------------

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_).ravel()

        if len(values) == len(feature_names):
            importance_values = values
            explanation_method = "Model-based feature importance"

    # --------------------------------------------------
    # 2. LINEAR MODEL COEFFICIENTS
    # --------------------------------------------------

    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_)

        if coefficients.ndim == 1:
            importance_values = np.abs(coefficients)

        elif coefficients.ndim == 2:
            importance_values = np.mean(
                np.abs(coefficients),
                axis=0
            )

        if len(importance_values) == len(feature_names):
            explanation_method = "Absolute model coefficients"

    # --------------------------------------------------
    # 3. PERMUTATION IMPORTANCE
    # --------------------------------------------------

    permutation_df = pd.DataFrame()

    evaluation_note = (
        "Native importance or coefficients are diagnostic "
        "and do not establish causation."
    )

    if X_test is not None and y_test is not None and len(X_test) >= 5:
        try:
            result = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=5,
                random_state=42,
                scoring=None
            )

            permutation_df = pd.DataFrame({
                "Feature": feature_names,
                "Permutation Importance": result.importances_mean,
                "Importance Std": result.importances_std
            })

            permutation_df = permutation_df.sort_values(
                "Permutation Importance",
                ascending=False
            ).reset_index(drop=True)

            evaluation_note = (
                "Permutation importance was calculated on the test data. "
                "Interpret cautiously, especially with small datasets."
            )

        except Exception as error:
            evaluation_note = (
                "Permutation importance could not be calculated: "
                + str(error)
            )

    else:
        evaluation_note = (
            "Permutation importance skipped because fewer than "
            "5 test rows were available."
        )

    # --------------------------------------------------
    # 4. FEATURE IMPORTANCE REPORT
    # --------------------------------------------------

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    total_importance = importance_df["Importance"].sum()

    if total_importance > 0:
        importance_df["Importance Percentage"] = (
            importance_df["Importance"] / total_importance
        ) * 100
    else:
        importance_df["Importance Percentage"] = 0.0

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Rank"] = (
        np.arange(len(importance_df)) + 1
    )

    # --------------------------------------------------
    # 5. FEATURE INTERPRETATION
    # --------------------------------------------------

    if total_importance > 0:
        importance_df["Interpretation"] = np.where(
            importance_df["Importance Percentage"] >= 30,
            "High influence",
            np.where(
                importance_df["Importance Percentage"] >= 10,
                "Moderate influence",
                "Low influence"
            )
        )
    else:
        importance_df["Interpretation"] = (
            "Importance unavailable or zero"
        )

    # --------------------------------------------------
    # 6. RELIABILITY WARNINGS
    # --------------------------------------------------

    warnings = []

    if len(X_train) < 50:
        warnings.append(
            "Very small training dataset. Explanations may be unstable."
        )

    if X_test is not None and len(X_test) < 20:
        warnings.append(
            "Small test dataset. Test-based explanations are unreliable."
        )

    if total_importance == 0:
        warnings.append(
            "The selected model does not provide usable native "
            "feature importance or coefficients."
        )

    if not hasattr(estimator, "feature_importances_") and not hasattr(
        estimator, "coef_"
    ):
        warnings.append(
            "Native feature importance is unavailable for this model."
        )

    # --------------------------------------------------
    # 7. SUMMARY
    # --------------------------------------------------

    summary = {
        "total_features": len(feature_names),
        "explained_features": int(
            (importance_df["Importance"] > 0).sum()
        ),
        "top_feature": (
            importance_df.iloc[0]["Feature"]
            if len(importance_df) > 0
            else "Not available"
        ),
        "explanation_method": explanation_method,
        "training_rows": len(X_train),
        "testing_rows": (
            len(X_test) if X_test is not None else 0
        ),
        "reliability": (
            "Low" if len(X_train) < 50 else "Review required"
        )
    }

    return {
        "summary": summary,
        "importance": importance_df,
        "permutation_importance": permutation_df,
        "warnings": warnings,
        "evaluation_note": evaluation_note
    }
