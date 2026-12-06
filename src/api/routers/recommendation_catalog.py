from fastapi import APIRouter, HTTPException, Query
from src.ai.recommendation.inference import load_model

router = APIRouter(
    prefix="/api/v1/recommendations",
    tags=["Product Recommendation Catalog"],
)


@router.get("/catalog")
def search_product_catalog(
    q: str = Query(..., min_length=2),
    limit: int = Query(default=20, ge=1, le=50),
):
    try:
        model = load_model()
        catalog = model["catalog"]

        query = q.strip().casefold()

        if not query:
            return {"count": 0, "data": []}

        searchable = catalog.copy()
        searchable["StockCode"] = searchable["StockCode"].astype(str)
        searchable["ProductName"] = searchable["ProductName"].astype(str)

        mask = (
            searchable["StockCode"].str.casefold().str.contains(query, regex=False)
            | searchable["ProductName"].str.casefold().str.contains(query, regex=False)
        )

        results = searchable.loc[mask].head(limit)

        data = [
            {
                "stock_code": row["StockCode"],
                "product_name": row["ProductName"],
            }
            for _, row in results.iterrows()
        ]

        return {"count": len(data), "data": data}

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Unable to search product catalog.",
        ) from error
