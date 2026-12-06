
import pandas as pd
import pytest

from src.ai.segmentation import service
from src.ai.segmentation import inference


# ============================================================
# SEGMENTATION SERVICE TESTS
# ============================================================

def test_segmentation_service_success(monkeypatch):
    fake_results = pd.DataFrame([
        {
            "CustomerID": "TEST001",
            "recency": 10,
            "frequency": 10,
            "monetary": 3500.0,
            "cluster": 2,
        },
        {
            "CustomerID": "TEST002",
            "recency": 180,
            "frequency": 1,
            "monetary": 250.0,
            "cluster": 0,
        },
    ])

    monkeypatch.setattr(
        service,
        "predict",
        lambda data: fake_results
    )

    monkeypatch.setattr(
        service,
        "get_model_metadata",
        lambda: {"model_name": "Customer Segmentation"}
    )

    result = service.segment_customers({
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
        ]
    })

    assert result["status"] == "success"
    assert result["model"] == "Customer Segmentation"
    assert result["total_customers"] == 2
    assert len(result["segments"]) == 2

    assert result["segments"][0]["customer_id"] == "TEST001"
    assert result["segments"][0]["cluster"] == 2
    assert result["segments"][1]["cluster"] == 0


def test_segmentation_service_optional_customer_id(monkeypatch):
    fake_results = pd.DataFrame([
        {
            "recency": 10,
            "frequency": 5,
            "monetary": 1200.0,
            "cluster": 1,
        }
    ])

    monkeypatch.setattr(
        service,
        "predict",
        lambda data: fake_results
    )

    monkeypatch.setattr(
        service,
        "get_model_metadata",
        lambda: {}
    )

    result = service.segment_customers({
        "customers": [
            {
                "recency": 10,
                "frequency": 5,
                "monetary": 1200.0,
            }
        ]
    })

    assert result["segments"][0]["customer_id"] is None
    assert result["model"] == "customer_segmentation"


@pytest.mark.parametrize(
    "payload",
    [None, [], "invalid", 123]
)
def test_segmentation_service_rejects_invalid_payload(payload):
    with pytest.raises(
        ValueError,
        match="Payload must be a dictionary"
    ):
        service.segment_customers(payload)


@pytest.mark.parametrize(
    "customers",
    [None, [], "invalid", 123]
)
def test_segmentation_service_rejects_invalid_customers(customers):
    with pytest.raises(
        ValueError,
        match="customers.*non-empty list"
    ):
        service.segment_customers({
            "customers": customers
        })


def test_segmentation_service_rejects_missing_features():
    with pytest.raises(
        ValueError,
        match="Missing required features"
    ):
        service.segment_customers({
            "customers": [
                {
                    "CustomerID": "TEST001",
                    "recency": 10,
                    "frequency": 5,
                }
            ]
        })


# ============================================================
# SEGMENTATION INFERENCE TESTS
# ============================================================

def test_segmentation_inference_prediction(monkeypatch):
    fake_model = object()

    expected = pd.DataFrame([
        {
            "CustomerID": "TEST001",
            "recency": 10,
            "frequency": 5,
            "monetary": 1200.0,
            "cluster": 1,
        }
    ])

    monkeypatch.setattr(
        inference,
        "get_loaded_model",
        lambda: fake_model
    )

    def fake_predict_customers(data, model):
        assert model is fake_model
        assert len(data) == 1
        return expected

    monkeypatch.setattr(
        inference,
        "predict_customers",
        fake_predict_customers
    )

    data = pd.DataFrame([
        {
            "CustomerID": "TEST001",
            "recency": 10,
            "frequency": 5,
            "monetary": 1200.0,
        }
    ])

    result = inference.predict(data)

    assert result.equals(expected)


def test_segmentation_model_cache(monkeypatch):
    inference._LOADED_MODEL = None

    fake_model = object()
    calls = {"count": 0}

    def fake_load_model():
        calls["count"] += 1
        return fake_model

    monkeypatch.setattr(
        inference,
        "load_model",
        fake_load_model
    )

    first = inference.get_loaded_model()
    second = inference.get_loaded_model()

    assert first is fake_model
    assert second is fake_model
    assert calls["count"] == 1


def test_segmentation_get_model_metadata(monkeypatch, tmp_path):
    import json
    from src.ai.segmentation import config

    metadata_path = tmp_path / "metadata.json"

    expected = {
        "model_name": "Customer Segmentation",
        "n_clusters": 4,
    }

    metadata_path.write_text(
        json.dumps(expected),
        encoding="utf-8"
    )

    monkeypatch.setattr(
        config,
        "METADATA_PATH",
        metadata_path
    )

    result = inference.get_model_metadata()

    assert result == expected


# ============================================================
# SEGMENTATION RFM VALIDATION TESTS
# ============================================================
