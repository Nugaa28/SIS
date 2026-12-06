
import pandas as pd


def build_product_catalog(df):
    """
    Build a product catalog using StockCode and Description.

    If one StockCode has multiple descriptions,
    select the most frequently occurring description.
    """

    required_columns = {"StockCode", "Description"}

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    catalog_data = df[
        ["StockCode", "Description"]
    ].copy()

    # Normalize product identifiers and descriptions
    catalog_data["StockCode"] = (
        catalog_data["StockCode"]
        .astype("string")
        .str.strip()
    )

    catalog_data["Description"] = (
        catalog_data["Description"]
        .astype("string")
        .str.strip()
    )

    # Remove missing or empty values
    catalog_data = catalog_data.dropna(
        subset=["StockCode", "Description"]
    )

    catalog_data = catalog_data[
        (catalog_data["StockCode"] != "")
        & (catalog_data["Description"] != "")
    ]

    if catalog_data.empty:
        raise ValueError("No valid product metadata found.")

    # Count description frequency per product
    catalog = (
        catalog_data
        .groupby(
            ["StockCode", "Description"],
            as_index=False
        )
        .size()
        .rename(columns={"size": "description_frequency"})
    )

    # Select the most frequently occurring description
    catalog = catalog.sort_values(
        by=[
            "StockCode",
            "description_frequency",
            "Description"
        ],
        ascending=[True, False, True]
    )

    catalog = catalog.drop_duplicates(
        subset=["StockCode"],
        keep="first"
    )

    catalog = catalog.rename(
        columns={"Description": "ProductName"}
    )

    return catalog[
        ["StockCode", "ProductName"]
    ].reset_index(drop=True)


def attach_product_metadata(recommendations, catalog):
    """
    Attach product names to recommendation results.
    """

    if recommendations.empty:
        result = recommendations.copy()
        result["ProductName"] = pd.Series(dtype="object")
        return result

    result = recommendations.copy()

    result["StockCode"] = (
        result["StockCode"].astype("string").str.strip()
    )

    result = result.merge(
        catalog,
        on="StockCode",
        how="left",
        validate="many_to_one"
    )

    return result
