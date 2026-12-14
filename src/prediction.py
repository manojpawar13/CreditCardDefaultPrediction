
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import generate_features


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = (
    MODELS_DIR / "credit_card_default_pipeline.pkl"
)

METADATA_PATH = (
    MODELS_DIR / "model_metadata.json"
)


# ==========================================
# 2. Load model and metadata
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    # Load only the trusted, locally trained model
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    # Basic model compatibility check
    if list(model.feature_names_in_) != metadata["model_features"]:
        raise ValueError(
            "Model and metadata feature schemas do not match."
        )

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "Model does not support probability prediction."
        )

    if set(model.classes_) != {0, 1}:
        raise ValueError(
            "Unexpected model classes."
        )

    return model, metadata


# ==========================================
# 3. Prepare model input
# ==========================================

def prepare_input(input_data, metadata):

    # Convert dictionary into DataFrame
    if isinstance(input_data, dict):

        raw_df = pd.DataFrame([input_data])

    elif isinstance(input_data, pd.DataFrame):

        raw_df = input_data.copy()

    else:

        raise TypeError(
            "Input must be a dictionary or DataFrame."
        )

    original_features = metadata["original_features"]

    model_features = metadata["model_features"]

    # Check required input columns
    missing_features = [
        feature
        for feature in original_features
        if feature not in raw_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing input features: {missing_features}"
        )

    # Select original financial features
    raw_df = raw_df[original_features]

    # Generate all 67 model features
    model_input = generate_features(
        raw_data=raw_df,
        model_features=model_features
    )

    return model_input


# ==========================================
# 4. Generate predictions
# ==========================================

def predict_default(input_data, model, metadata):

    model_input = prepare_input(
        input_data,
        metadata
    )

    predictions = model.predict(model_input)

    scores = model.predict_proba(model_input)

    classes = list(model.classes_)

    non_default_index = classes.index(0)

    default_index = classes.index(1)

    results = pd.DataFrame({

        "Prediction": predictions.astype(int),

        "Predicted_Class": np.where(
            predictions == 1,
            "Default",
            "Non-Default"
        ),

        "Non_Default_Score": scores[
            :, non_default_index
        ],

        "Default_Score": scores[
            :, default_index
        ]

    }, index=model_input.index)

    return results


# ==========================================
# 5. Single record prediction
# ==========================================

def predict_single(input_data, model, metadata):

    results = predict_default(
        input_data=input_data,
        model=model,
        metadata=metadata
    )

    if len(results) != 1:
        raise ValueError(
            "Expected exactly one input record."
        )

    result = results.iloc[0]

    return {

        "prediction": int(
            result["Prediction"]
        ),

        "predicted_class": str(
            result["Predicted_Class"]
        ),

        "non_default_score": float(
            result["Non_Default_Score"]
        ),

        "default_score": float(
            result["Default_Score"]
        )

    }
