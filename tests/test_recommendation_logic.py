
import pandas as pd
import pytest

from src.ai.recommendation.recommender import recommend_products


def make_rules():
    return pd.DataFrame([
        {
            "antecedents": frozenset(["A"]),
            "consequents": frozenset(["B"]),
            "confidence": 0.80,
            "lift": 5.0,
            "support": 0.10,
        },
        {
            "antecedents": frozenset(["A"]),
            "consequents": frozenset(["C"]),
            "confidence": 0.70,
            "lift": 4.0,
            "support": 0.08,
        },
        {
            "antecedents": frozenset(["A", "B"]),
            "consequents": frozenset(["D"]),
            "confidence": 0.90,
            "lift": 8.0,
            "support": 0.05,
        },
        {
            "antecedents": frozenset(["A"]),
            "consequents": frozenset(["B"]),
            "confidence": 0.85,
            "lift": 6.0,
            "support": 0.12,
        },
    ])


def test_recommend_products_returns_matching_candidates():
    result = recommend_products(
        input_products=["A"],
        rules=make_rules(),
        top_n=5,
    )

    assert set(result["StockCode"]) == {"B", "C"}

    assert "confidence" in result.columns
    assert "lift" in result.columns
    assert "support" in result.columns


def test_recommend_products_excludes_existing_products():
    result = recommend_products(
        input_products=["A", "B"],
        rules=make_rules(),
        top_n=5,
    )

    assert "A" not in result["StockCode"].tolist()
    assert "B" not in result["StockCode"].tolist()


def test_recommend_products_requires_full_antecedent():
    result = recommend_products(
        input_products=["A"],
        rules=make_rules(),
        top_n=5,
    )

    # Rule {A, B} -> {D} must not match input {A}.
    assert "D" not in result["StockCode"].tolist()


def test_recommend_products_keeps_strongest_rule():
    result = recommend_products(
        input_products=["A"],
        rules=make_rules(),
        top_n=5,
    )

    product_b = result[result["StockCode"] == "B"].iloc[0]

    assert product_b["confidence"] == 0.85
    assert product_b["lift"] == 6.0
    assert product_b["support"] == 0.12


def test_recommend_products_sorts_by_confidence_lift_support():
    result = recommend_products(
        input_products=["A"],
        rules=make_rules(),
        top_n=5,
    )

    assert result.iloc[0]["StockCode"] == "B"
    assert result.iloc[1]["StockCode"] == "C"


def test_recommend_products_respects_top_n():
    result = recommend_products(
        input_products=["A"],
        rules=make_rules(),
        top_n=1,
    )

    assert len(result) == 1
    assert result.iloc[0]["StockCode"] == "B"


def test_recommend_products_empty_input():
    result = recommend_products(
        input_products=[],
        rules=make_rules(),
    )

    assert result.empty
    assert "StockCode" in result.columns


def test_recommend_products_returns_empty_when_no_match():
    result = recommend_products(
        input_products=["UNKNOWN"],
        rules=make_rules(),
    )

    assert result.empty


def test_recommend_products_rejects_missing_rule_columns():
    invalid_rules = pd.DataFrame([
        {
            "antecedents": frozenset(["A"]),
            "consequents": frozenset(["B"]),
        }
    ])

    with pytest.raises(ValueError, match="Missing required rule columns"):
        recommend_products(
            input_products=["A"],
            rules=invalid_rules,
        )
