
import pytest

from src.ai.integration import run_ai_service


def test_real_forecasting_integration():
    result = run_ai_service(
        "forecasting",
        {"horizon": 7},
    )

    assert result["status"] == "success"
    assert result["horizon"] == 7
    assert len(result["forecasts"]) == 7


def test_real_recommendation_integration():
    result = run_ai_service(
        "recommendation",
        {
            "products": [
                "21846",
                "21934",
                "22467",
                "22502",
                "22571",
            ],
            "top_n": 5,
        },
    )

    assert result["status"] == "success"
    assert result["recommendation_count"] >= 0
    assert isinstance(result["recommendations"], list)

    for recommendation in result["recommendations"]:
        assert "stock_code" in recommendation
        assert "product_name" in recommendation
        assert "confidence" in recommendation
        assert "lift" in recommendation
        assert "support" in recommendation


def test_real_segmentation_integration():
    result = run_ai_service(
        "segmentation",
        {
            "customers": [
                {
                    "CustomerID": "TEST001",
                    "recency": 10,
                    "frequency": 10,
                    "monetary": 3500.0,
                },
                {
                    "CustomerID": "TEST002",
                    "recency": 180,
                    "frequency": 1,
                    "monetary": 250.0,
                },
                {
                    "CustomerID": "TEST003",
                    "recency": 19,
                    "frequency": 2,
                    "monetary": 491.02,
                },
            ]
        },
    )

    assert result["status"] == "success"
    assert result["total_customers"] == 3
    assert len(result["segments"]) == 3

    for segment in result["segments"]:
        assert segment["cluster"] in range(4)
