
from src.ai.recommendation.data_loader import (
    load_eligible_transactions
)

from src.ai.recommendation.product_catalog import (
    build_product_catalog,
    attach_product_metadata
)


def main():

    print("\n[1] LOADING DATA")

    df = load_eligible_transactions()

    print("Eligible rows:", len(df))

    print("\n[2] BUILDING PRODUCT CATALOG")

    catalog = build_product_catalog(df)

    print("Unique products in catalog:", len(catalog))

    print("\n[3] TESTING METADATA MAPPING")

    # Sample recommendation data
    sample_recommendations = catalog.head(5).copy()

    sample_recommendations["confidence"] = 0.50
    sample_recommendations["lift"] = 10.0
    sample_recommendations["support"] = 0.01

    enriched = attach_product_metadata(
        sample_recommendations[
            [
                "StockCode",
                "confidence",
                "lift",
                "support"
            ]
        ],
        catalog
    )

    print("\nEnriched recommendations:")
    print(enriched.to_string(index=False))

    # Validation
    assert enriched["ProductName"].notna().all(), (
        "Some product codes have no product description."
    )

    assert len(catalog) == catalog["StockCode"].nunique(), (
        "Duplicate StockCode found in catalog."
    )

    print("\nProduct catalog test passed!")


if __name__ == "__main__":
    main()
