
import pytest

from src.ai.segmentation import inference
from src.ai.segmentation.service import segment_customers


def test_segmentation_service_with_real_model(monkeypatch):
    # Pastikan integration test menggunakan model asli,
    # bukan model mock yang mungkin tersimpan di cache.
    monkeypatch.setattr(inference, "_LOADED_MODEL", None)

    payload = {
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
    }

    result = segment_customers(payload)

    assert result["status"] == "success"
    assert result["total_customers"] == 3
    assert len(result["segments"]) == 3

    for segment in result["segments"]:
        assert segment["customer_id"] is not None
        assert isinstance(segment["cluster"], int)
        assert segment["cluster"] in range(4)

        assert segment["recency"] >= 0
        assert segment["frequency"] > 0
        assert segment["monetary"] > 0
