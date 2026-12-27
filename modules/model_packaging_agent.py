
import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd


def package_trained_model(
    model,
    preprocessor,
    feature_names,
    target_column,
    model_name,
    task_type
):
    """Create a reusable model and preprocessing package."""

    try:
        if model is None:
            raise ValueError("No trained model was provided.")

        if preprocessor is None:
            raise ValueError("No fitted preprocessing pipeline was provided.")

        if not feature_names:
            raise ValueError("Feature names are missing.")

        # Recover the ORIGINAL columns used before preprocessing.
        original_columns = getattr(
            preprocessor,
            "feature_names_in_",
            None
        )

        if original_columns is None:
            raise ValueError(
                "Could not identify original input columns from the "
                "fitted preprocessing pipeline."
            )

        package = {
            "model": model,
            "preprocessor": preprocessor,
            "feature_names": list(feature_names),
            "input_feature_names": list(original_columns),
            "target_column": target_column,
            "model_name": model_name,
            "task_type": task_type,
            "created_at": datetime.now().isoformat(),
            "package_version": "2.0"
        }

        return {
            "success": True,
            "package": package,
            "message": "Model package created successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "package": None,
            "message": str(e)
        }


def save_model_package(package, output_dir="models"):
    """Save the model package."""

    try:
        if not package:
            raise ValueError("Model package is empty.")

        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(
            output_dir,
            f"cleanflow_model_{timestamp}.pkl"
        )

        with open(file_path, "wb") as file:
            pickle.dump(package, file)

        return {
            "success": True,
            "file_path": file_path,
            "message": "Model package saved successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "file_path": None,
            "message": str(e)
        }


def load_model_package(file_path):
    """Load a previously saved model package."""

    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError("Model package file was not found.")

        with open(file_path, "rb") as file:
            package = pickle.load(file)

        required_keys = [
            "model",
            "preprocessor",
            "feature_names",
            "input_feature_names",
            "target_column",
            "model_name",
            "task_type"
        ]

        for key in required_keys:
            if key not in package:
                raise ValueError(
                    f"Invalid model package: missing {key}"
                )

        return {
            "success": True,
            "package": package,
            "message": "Model package loaded successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "package": None,
            "message": str(e)
        }


def predict_with_package(package, new_data):
    """Transform original input columns and generate predictions."""

    try:
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if new_data.empty:
            raise ValueError("Input dataset is empty.")

        required_columns = package["input_feature_names"]

        missing_columns = [
            column for column in required_columns
            if column not in new_data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required original input columns: "
                f"{missing_columns}"
            )

        # Select original columns in the exact training order.
        input_data = new_data[required_columns].copy()

        numeric_data = input_data.select_dtypes(
            include=np.number
        )

        if np.isinf(numeric_data).any().any():
            raise ValueError(
                "Input contains infinite numerical values."
            )

        # Apply the SAME fitted preprocessing pipeline.
        processed_data = package["preprocessor"].transform(
            input_data
        )

        # Generate predictions using the trained model.
        predictions = package["model"].predict(
            processed_data
        )

        result = new_data.copy()

        result[
            "Predicted_" + package["target_column"]
        ] = predictions

        return {
            "success": True,
            "predictions": result,
            "message": "Predictions generated successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "predictions": None,
            "message": str(e)
        }
