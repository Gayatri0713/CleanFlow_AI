
import pandas as pd
import numpy as np

from sklearn.base import clone
from sklearn.pipeline import Pipeline

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# Regression models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor

# Evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_and_evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    task_type="Classification"
):
    """
    Train multiple machine learning models and compare their performance.

    Parameters
    ----------
    X_train : DataFrame
        Preprocessed training features.

    X_test : DataFrame
        Preprocessed testing features.

    y_train : DataFrame or Series
        Training target values.

    y_test : DataFrame or Series
        Testing target values.

    task_type : str
        Classification or Regression.

    Returns
    -------
    Dictionary containing model results, best model,
    predictions, and evaluation information.
    """

    # ---------------------------------------------
    # STEP 1: Validate input data
    # ---------------------------------------------

    if X_train is None or X_test is None:
        raise ValueError("Training and testing features are required.")

    if y_train is None or y_test is None:
        raise ValueError("Training and testing target values are required.")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    if len(X_train) != len(y_train):
        raise ValueError("Training features and target rows do not match.")

    if len(X_test) != len(y_test):
        raise ValueError("Testing features and target rows do not match.")

    # Convert target data into Series
    if isinstance(y_train, pd.DataFrame):
        if y_train.shape[1] != 1:
            raise ValueError("Only one target column is supported.")
        y_train = y_train.iloc[:, 0]

    if isinstance(y_test, pd.DataFrame):
        if y_test.shape[1] != 1:
            raise ValueError("Only one target column is supported.")
        y_test = y_test.iloc[:, 0]

    y_train = pd.Series(y_train).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    # ---------------------------------------------
    # STEP 2: Check missing and infinite values
    # ---------------------------------------------

    if pd.isna(y_train).any() or pd.isna(y_test).any():
        raise ValueError("Target values contain missing values.")

    X_train = pd.DataFrame(X_train).reset_index(drop=True)
    X_test = pd.DataFrame(X_test).reset_index(drop=True)

    if not np.isfinite(X_train.select_dtypes(include=[np.number])).all().all():
        raise ValueError("Training features contain infinite values.")

    if not np.isfinite(X_test.select_dtypes(include=[np.number])).all().all():
        raise ValueError("Testing features contain infinite values.")

    # ---------------------------------------------
    # STEP 3: Define algorithms
    # ---------------------------------------------

    if task_type == "Classification":

        if y_train.nunique() < 2:
            raise ValueError(
                "Classification requires at least two different classes "
                "in the training dataset. Add more representative data."
            )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Decision Tree": DecisionTreeClassifier(
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=100,
                random_state=42
            ),

            "K-Nearest Neighbors": KNeighborsClassifier(
                n_neighbors=min(3, len(X_train))
            ),

            "Naive Bayes": GaussianNB()
        }

    elif task_type == "Regression":

        models = {
            "Linear Regression": LinearRegression(),

            "Ridge Regression": Ridge(),

            "Decision Tree": DecisionTreeRegressor(
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),

            "Extra Trees": ExtraTreesRegressor(
                n_estimators=100,
                random_state=42
            ),

            "K-Nearest Neighbors": KNeighborsRegressor(
                n_neighbors=min(3, len(X_train))
            )
        }

    else:
        raise ValueError(
            "Invalid task type. Choose Classification or Regression."
        )

    # ---------------------------------------------
    # STEP 4: Train and evaluate models
    # ---------------------------------------------

    results = []
    trained_models = {}
    predictions = {}
    errors = {}

    for model_name, model in models.items():

        try:
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            if task_type == "Classification":

                accuracy = accuracy_score(y_test, y_pred)

                precision = precision_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )

                recall = recall_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )

                f1 = f1_score(
                    y_test,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )

                results.append({
                    "Model": model_name,
                    "Accuracy": round(accuracy, 4),
                    "Precision": round(precision, 4),
                    "Recall": round(recall, 4),
                    "F1 Score": round(f1, 4),
                    "Status": "Successful"
                })

            else:

                mae = mean_absolute_error(y_test, y_pred)

                mse = mean_squared_error(y_test, y_pred)

                rmse = np.sqrt(mse)

                r2 = (
                    r2_score(y_test, y_pred)
                    if len(y_test) >= 2
                    else np.nan
                )

                results.append({
                    "Model": model_name,
                    "MAE": round(mae, 4),
                    "MSE": round(mse, 4),
                    "RMSE": round(rmse, 4),
                    "R2 Score": round(r2, 4)
                    if np.isfinite(r2) else np.nan,
                    "Status": "Successful"
                })

            trained_models[model_name] = model
            predictions[model_name] = y_pred

        except Exception as error:
            errors[model_name] = str(error)

    # ---------------------------------------------
    # STEP 5: Check whether models were trained
    # ---------------------------------------------

    if not results:
        raise ValueError(
            "None of the models could be trained successfully. "
            "Check your dataset and target column."
        )

    results_df = pd.DataFrame(results)

    # ---------------------------------------------
    # STEP 6: Select the best model
    # ---------------------------------------------

    if task_type == "Classification":

        results_df = results_df.sort_values(
            by="F1 Score",
            ascending=False
        ).reset_index(drop=True)

        best_model_name = results_df.iloc[0]["Model"]

        best_score = results_df.iloc[0]["F1 Score"]

        best_metric = "F1 Score"

    else:

        results_df = results_df.sort_values(
            by="RMSE",
            ascending=True
        ).reset_index(drop=True)

        best_model_name = results_df.iloc[0]["Model"]

        best_score = results_df.iloc[0]["RMSE"]

        best_metric = "RMSE"

    best_model = trained_models[best_model_name]

    best_predictions = predictions[best_model_name]

    # ---------------------------------------------
    # STEP 7: Prepare prediction comparison
    # ---------------------------------------------

    prediction_comparison = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": best_predictions
    })

    # ---------------------------------------------
    # STEP 8: Prepare summary
    # ---------------------------------------------

    summary = {
        "Task Type": task_type,
        "Models Attempted": len(models),
        "Models Trained Successfully": len(trained_models),
        "Models Failed": len(errors),
        "Best Model": best_model_name,
        "Best Metric": best_metric,
        "Best Score": best_score,
        "Training Rows": len(X_train),
        "Testing Rows": len(X_test)
    }

    return {
        "summary": summary,
        "results": results_df,
        "best_model": best_model,
        "best_model_name": best_model_name,
        "predictions": prediction_comparison,
        "all_predictions": predictions,
        "trained_models": trained_models,
        "errors": errors
    }
