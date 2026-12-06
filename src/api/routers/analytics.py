from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

router = APIRouter(
    prefix="/api/v1/analytics",
    tags=["Analytics"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EDA_DIR = PROJECT_ROOT / "reports" / "eda"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_csv(base_dir: Path, relative_path: str) -> pd.DataFrame:
    file_path = base_dir / relative_path

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Analytics data not found: {relative_path}",
        )

    try:
        return pd.read_csv(file_path)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load analytics data: {str(exc)}",
        )


def clean_records(data: pd.DataFrame) -> list[dict]:
    records = data.astype(object).where(pd.notna(data), None)
    return records.to_dict(orient="records")


def get_metric_map(data: pd.DataFrame) -> dict:
    return {
        row["metric"]: float(row["value"])
        for _, row in data.iterrows()
    }


@router.get("/overview")
def get_analytics_overview():
    transaction_stats = load_csv(
        EDA_DIR,
        "tables/transaction_statistics.csv",
    )

    daily_sales = load_csv(
        PROCESSED_DIR,
        "daily_sales_v3.csv",
    )

    daily_product_sales = load_csv(
        PROCESSED_DIR,
        "daily_product_sales.csv",
    )

    stats = get_metric_map(transaction_stats)

    return {
        # Overall transaction metrics
        "total_transaction_lines": int(
            stats["total_transaction_lines"]
        ),
        "eligible_product_sales_lines": int(
            stats["eligible_product_sales_lines"]
        ),
        "unique_invoices": int(
            stats["unique_invoices"]
        ),
        "unique_products": int(
            stats["unique_products"]
        ),
        "unique_customers": int(
            stats["unique_customers"]
        ),

        # Overall temporal financial metrics
        "temporal_gross_revenue": float(
            daily_sales["gross_revenue"].sum()
        ),
        "temporal_net_revenue": float(
            daily_sales["net_revenue"].sum()
        ),
        "temporal_net_revenue_after_bad_debt": float(
            daily_sales[
                "net_revenue_after_bad_debt_adjustment"
            ].sum()
        ),
        "total_cancellation_value": float(
            daily_sales["cancellation_value"].sum()
        ),
        "total_bad_debt_adjustment": float(
            daily_sales["bad_debt_adjustment_value"].sum()
        ),
        "total_gross_quantity": int(
            daily_sales["gross_quantity"].sum()
        ),
        "total_sales_transactions": int(
            daily_sales["transaction_count"].sum()
        ),

        # Product-specific financial metrics
        "eligible_product_gross_revenue": float(
            daily_product_sales[
                "gross_product_revenue"
            ].sum()
        ),
        "eligible_product_net_revenue": float(
            daily_product_sales[
                "net_product_revenue"
            ].sum()
        ),
        "product_cancellation_value": float(
            daily_product_sales[
                "product_cancellation_value"
            ].sum()
        ),
        "product_gross_quantity": int(
            daily_product_sales[
                "gross_product_quantity"
            ].sum()
        ),
        "product_sales_lines": int(
            daily_product_sales[
                "product_sales_line_count"
            ].sum()
        ),
        "product_transactions": int(
            daily_product_sales[
                "product_transaction_count"
            ].sum()
        ),
    }


@router.get("/revenue/daily")
def get_daily_revenue():
    data = load_csv(
        EDA_DIR,
        "temporal/tables/daily_revenue.csv",
    )
    return {"data": clean_records(data)}


@router.get("/revenue/monthly")
def get_monthly_revenue():
    data = load_csv(
        EDA_DIR,
        "temporal/tables/monthly_revenue.csv",
    )
    return {"data": clean_records(data)}


@router.get("/sales/weekday")
def get_weekday_sales():
    data = load_csv(
        EDA_DIR,
        "temporal/tables/weekday_sales_summary.csv",
    )
    return {"data": clean_records(data)}


@router.get("/revenue/distribution")
def get_revenue_distribution():
    data = load_csv(
        EDA_DIR,
        "tables/revenue_distribution.csv",
    )
    return {"data": clean_records(data)}
