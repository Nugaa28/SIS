import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models" / "segmentation"
AI_REPORT_DIR = PROJECT_ROOT / "reports" / "ai_ml" / "segmentation"
CLUSTER_DIR = PROJECT_ROOT / "reports" / "eda" / "customer" / "clustering"

router = APIRouter(
    prefix="/api/v1/segmentation",
    tags=["Customer Segmentation Dashboard"],
)


def read_json(path: Path):
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Required file not found: {path.name}",
        )

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path):
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Required file not found: {path.name}",
        )

    return pd.read_csv(path)


def records(df: pd.DataFrame):
    clean = df.astype(object).where(pd.notna(df), None)
    return clean.to_dict(orient="records")


@router.get("/overview")
def get_segmentation_overview():
    metadata = read_json(MODEL_DIR / "metadata.json")
    revenue = read_csv(
        CLUSTER_DIR / "business_intelligence"
        / "customer_segment_revenue_summary.csv"
    )

    return {
        "model_name": metadata.get("model_name"),
        "algorithm": metadata.get("algorithm"),
        "created_at": metadata.get("created_at"),
        "total_customers": metadata.get("total_customers"),
        "total_clusters": metadata.get("model_config", {}).get("n_clusters"),
        "features": metadata.get("features", []),
        "model_config": metadata.get("model_config", {}),
        "preprocessing_config": metadata.get("preprocessing_config", {}),
        "evaluation_metrics": metadata.get("evaluation_metrics", {}),
        "total_revenue": float(revenue["total_revenue"].sum()),
        "revenue_share_sum": float(revenue["revenue_percentage"].sum()),
    }


@router.get("/profiles")
def get_segmentation_profiles():
    profiles = read_csv(
        AI_REPORT_DIR / "customer_segment_profiles.csv"
    )
    business = read_csv(
        CLUSTER_DIR / "validation" / "customer_segment_business_summary.csv"
    )
    revenue = read_csv(
        CLUSTER_DIR / "business_intelligence"
        / "customer_segment_revenue_summary.csv"
    )
    behavior = read_csv(
        CLUSTER_DIR / "business_intelligence"
        / "customer_segment_transaction_behavior.csv"
    )

    result = profiles.merge(
        business[
            ["cluster", "recency_level", "frequency_level", "monetary_level"]
        ],
        on="cluster",
        how="left",
    )

    revenue_columns = [
        "cluster",
        "total_revenue",
        "invoice_count",
        "revenue_percentage",
        "revenue_per_customer",
        "revenue_share_vs_customer_share",
    ]

    result = result.merge(
        revenue[revenue_columns],
        on="cluster",
        how="left",
    )

    behavior_columns = [
        "cluster",
        "mean_invoice_value",
        "median_invoice_value",
        "mean_products_per_invoice",
        "median_products_per_invoice",
    ]

    result = result.merge(
        behavior[behavior_columns],
        on="cluster",
        how="left",
    )

    result = result.sort_values("cluster")

    return {
        "count": len(result),
        "data": records(result),
    }


@router.get("/distribution")
def get_segmentation_distribution():
    profiles = read_csv(
        AI_REPORT_DIR / "customer_segment_profiles.csv"
    )
    revenue = read_csv(
        CLUSTER_DIR / "business_intelligence"
        / "customer_segment_revenue_summary.csv"
    )

    result = profiles[
        ["cluster", "customer_count", "customer_percentage"]
    ].merge(
        revenue[["cluster", "total_revenue", "revenue_percentage"]],
        on="cluster",
        how="left",
    )

    result = result.sort_values("cluster")

    return {
        "count": len(result),
        "data": records(result),
    }
