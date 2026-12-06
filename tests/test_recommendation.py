
import pandas as pd
import pytest

from src.ai.recommendation import service
from src.ai.recommendation import inference


# ============================================================
# RECOMMENDATION SERVICE TESTS
# ============================================================

def test_recommend_service_success(monkeypatch):
    """Service returns recommendations in the expected format."""

    fake_result = pd.DataFrame([
        {
            "StockCode": "21935",
            "ProductName": "SUKI SHOULDER BAG",
            "confidence": 0.45,
            "lift": 27.86,
            "support": 0.0058,
        },
        {
            "StockCode": "22501",
            "ProductName": "PICNIC BASKET",
            "confidence": 0.31,
            "lift": 21.13,
            "support": 0.0060,
        },
    ])

    def fake_get_recommendations(input_products, top_n):
        assert input_products == ["21846", "21934"]
        assert top_n == 2
        return fake_result

    monkeypatch.setattr(
        service,
        "get_recommendations",
        fake_get_recommendations
    )

    result = service.recommend({
        "products": ["21846", "21934"],
        "top_n": 2,
    })

    assert result["status"] == "success"
    assert result["model"] == "FP-Growth Recommendation"
    assert result["input_products"] == ["21846", "21934"]
    assert result["recommendation_count"] == 2

    assert len(result["recommendations"]) == 2

    first = result["recommendations"][0]

    assert first["stock_code"] == "21935"
    assert first["product_name"] == "SUKI SHOULDER BAG"
    assert first["confidence"] == 0.45
    assert first["lift"] == 27.86
    assert first["support"] == 0.0058


def test_recommend_service_default_top_n(monkeypatch):
    """Default top_n should be 5."""

    captured = {}

    def fake_get_recommendations(input_products, top_n):
        captured["top_n"] = top_n
        return pd.DataFrame(
            columns=[
                "StockCode",
                "ProductName",
                "confidence",
                "lift",
                "support",
            ]
        )

    monkeypatch.setattr(
        service,
        "get_recommendations",
        fake_get_recommendations
    )

    result = service.recommend({
        "products": ["21846"]
    })

    assert captured["top_n"] == 5
    assert result["recommendation_count"] == 0
    assert result["recommendations"] == []


def test_recommend_service_removes_duplicates(monkeypatch):
    """Duplicate product codes are removed while preserving order."""

    captured = {}

    def fake_get_recommendations(input_products, top_n):
        captured["products"] = input_products

        return pd.DataFrame(
            columns=[
                "StockCode",
                "ProductName",
                "confidence",
                "lift",
                "support",
            ]
        )

    monkeypatch.setattr(
        service,
        "get_recommendations",
        fake_get_recommendations
    )

    service.recommend({
        "products": ["21846", "21934", "21846", "22571"]
    })

    assert captured["products"] == [
        "21846",
        "21934",
        "22571",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "invalid",
        123,
    ]
)
def test_recommend_service_rejects_invalid_payload(payload):
    with pytest.raises(
        ValueError,
        match="Payload must be a dictionary"
    ):
        service.recommend(payload)


@pytest.mark.parametrize(
    "products",
    [
        None,
        [],
        "21846",
        123,
    ]
)
def test_recommend_service_rejects_invalid_products(products):
    with pytest.raises(
        ValueError,
        match="Products must be a non-empty list"
    ):
        service.recommend({
            "products": products
        })


@pytest.mark.parametrize(
    "products",
    [
        ["21846", ""],
        ["21846", "   "],
        ["21846", None],
        ["21846", 123],
    ]
)
def test_recommend_service_rejects_invalid_product_codes(products):
    with pytest.raises(
        ValueError,
        match="Every product code must be a non-empty string"
    ):
        service.recommend({
            "products": products
        })


@pytest.mark.parametrize(
    "top_n",
    [
        True,
        False,
        1.5,
        "5",
        None,
    ]
)
def test_recommend_service_rejects_invalid_top_n_type(top_n):
    with pytest.raises(
        ValueError,
        match="top_n must be an integer"
    ):
        service.recommend({
            "products": ["21846"],
            "top_n": top_n,
        })


@pytest.mark.parametrize(
    "top_n",
    [
        0,
        -1,
        21,
        100,
    ]
)
def test_recommend_service_rejects_out_of_range_top_n(top_n):
    with pytest.raises(
        ValueError,
        match="top_n must be between 1 and 20"
    ):
        service.recommend({
            "products": ["21846"],
            "top_n": top_n,
        })


# ============================================================
# RECOMMENDATION INFERENCE TESTS
# ============================================================

def test_recommendation_inference_rejects_empty_input():
    with pytest.raises(
        ValueError,
        match="Input basket cannot be empty"
    ):
        inference.get_recommendations([])


def test_recommendation_inference_generates_recommendations(monkeypatch):
    """Inference passes rules and catalog to the recommendation pipeline."""

    fake_model = {
        "rules": "fake_rules",
        "catalog": "fake_catalog",
        "metadata": {"model_name": "FP-Growth"},
    }

    fake_recommendations = pd.DataFrame([
        {"StockCode": "21935"}
    ])

    fake_enriched = pd.DataFrame([
        {
            "StockCode": "21935",
            "ProductName": "SUKI SHOULDER BAG",
        }
    ])

    monkeypatch.setattr(
        inference,
        "load_model",
        lambda: fake_model
    )

    def fake_recommend_products(input_products, rules, top_n):
        assert input_products == ["21846"]
        assert rules == "fake_rules"
        assert top_n == 3
        return fake_recommendations

    def fake_attach_metadata(recommendations, catalog):
        assert recommendations is fake_recommendations
        assert catalog == "fake_catalog"
        return fake_enriched

    monkeypatch.setattr(
        inference,
        "recommend_products",
        fake_recommend_products
    )

    monkeypatch.setattr(
        inference,
        "attach_product_metadata",
        fake_attach_metadata
    )

    result = inference.get_recommendations(
        input_products=["21846"],
        top_n=3
    )

    assert result.equals(fake_enriched)


def test_recommendation_model_cache(monkeypatch):
    """Model artifacts should only be loaded once."""

    inference._LOADED_MODEL = None

    fake_model = {
        "rules": "fake_rules",
        "catalog": "fake_catalog",
        "metadata": {},
    }

    calls = {"count": 0}

    def fake_load_pipeline_artifacts():
        calls["count"] += 1
        return fake_model

    monkeypatch.setattr(
        inference,
        "load_pipeline_artifacts",
        fake_load_pipeline_artifacts
    )

    first = inference.load_model()
    second = inference.load_model()

    assert first is fake_model
    assert second is fake_model
    assert calls["count"] == 1


def test_recommendation_get_model_metadata(monkeypatch):
    """Metadata should be retrieved from loaded artifacts."""

    fake_metadata = {
        "model_name": "FP-Growth Recommendation",
        "support": 0.005,
    }

    monkeypatch.setattr(
        inference,
        "load_model",
        lambda: {
            "metadata": fake_metadata
        }
    )

    result = inference.get_model_metadata()

    assert result == fake_metadata
