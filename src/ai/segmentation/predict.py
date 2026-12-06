
import joblib
import pandas as pd

from .config import MODEL_PATH, FEATURES
from .preprocessing import validate_rfm


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    return model


# ============================================================
# PREDICT CUSTOMER SEGMENTS
# ============================================================

def predict_customers(data, model=None):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    # Load model if not provided
    if model is None:
        model = load_model()

    # Validate and select RFM features
    X = validate_rfm(data)

    # Predict cluster labels
    predictions = model.predict(X)

    # Build prediction output
    result_columns = [
        col for col in ["CustomerID"] + FEATURES
        if col in data.columns
    ]

    results = data[result_columns].copy()

    results["cluster"] = predictions

    return results


# ============================================================
# EXAMPLE EXECUTION
# ============================================================

if __name__ == "__main__":

    sample_data = pd.DataFrame({
        "CustomerID": [900001, 900002, 900003],
        "recency": [10, 180, 30],
        "frequency": [12, 1, 3],
        "monetary": [5000.00, 100.00, 750.00],
    })

    predictions = predict_customers(sample_data)

    print("\nCUSTOMER SEGMENT PREDICTIONS")
    print(predictions.to_string(index=False))
