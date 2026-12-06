
from src.ai.segmentation.inference import predict, get_model_metadata


def segment_customers(payload):
    """
    Standard service interface for customer segmentation.

    Expected payload:
    {
        "customers": [
            {
                "CustomerID": "12345",
                "recency": 10,
                "frequency": 5,
                "monetary": 1200.50
            }
        ]
    }
    """

    if not isinstance(payload, dict):
        raise ValueError("Payload must be a dictionary.")

    customers = payload.get("customers")

    if not isinstance(customers, list) or not customers:
        raise ValueError("'customers' must be a non-empty list.")

    import pandas as pd

    data = pd.DataFrame(customers)

    required_features = ["recency", "frequency", "monetary"]
    missing_features = [
        feature for feature in required_features
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    results = predict(data)

    metadata = get_model_metadata()

    recommendations = []

    for _, row in results.iterrows():
        recommendations.append({
            "customer_id": str(row["CustomerID"])
            if "CustomerID" in row.index else None,
            "cluster": int(row["cluster"]),
            "recency": float(row["recency"]),
            "frequency": float(row["frequency"]),
            "monetary": float(row["monetary"])
        })

    return {
        "status": "success",
        "model": metadata.get("model_name", "customer_segmentation"),
        "total_customers": len(recommendations),
        "segments": recommendations
    }
