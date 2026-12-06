
import pytest
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.routers import forecasting, segmentation, recommendation


client = TestClient(app)


# ==========================================
# HEALTH ENDPOINTS
# ==========================================

def test_general_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["application"] == "Sales Intelligence System API"


def test_ai_health_endpoint():
    response = client.get("/api/v1/ai/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["application"] == "SIS AI Services"


# ==========================================
# AI ENDPOINT SUCCESS TESTS
# ==========================================

@pytest.mark.parametrize(
    "router_module, endpoint, service_name, payload",
    [
        (
            forecasting,
            "/api/v1/ai/forecasting",
            "forecasting",
            {"horizon": 14},
        ),
        (
            segmentation,
            "/api/v1/ai/segmentation",
            "segmentation",
            {
                "customers": [
                    {
                        "CustomerID": "12345",
                        "recency": 10,
                        "frequency": 5,
                        "monetary": 250.0,
                    }
                ]
            },
        ),
        (
            recommendation,
            "/api/v1/ai/recommendation",
            "recommendation",
            {
                "products": ["21846", "21934"],
                "top_n": 3,
            },
        ),
    ],
)
def test_ai_endpoint_success(
    monkeypatch,
    router_module,
    endpoint,
    service_name,
    payload,
):
    captured = {}

    def mock_run_ai_service(name, service_payload):
        captured["name"] = name
        captured["payload"] = service_payload

        if name == "forecasting":
            return {
                "status": "success",
                "model": "Sales Forecasting",
                "target": "net_product_revenue",
                "horizon": 14,
                "forecast_start": "2010-12-10",
                "forecast_end": "2010-12-23",
                "forecasts": [
                    {
                        "date": "2010-12-10",
                        "predicted_revenue": 1250.50,
                    }
                ],
            }

        if name == "segmentation":
            return {
                "status": "success",
                "model": "customer_segmentation",
                "total_customers": 1,
                "segments": [
                    {
                        "customer_id": "12345",
                        "cluster": 2,
                        "recency": 10.0,
                        "frequency": 5.0,
                        "monetary": 250.0,
                    }
                ],
            }

        if name == "recommendation":
            return {
                "status": "success",
                "model": "FP-Growth Recommendation",
                "input_products": ["21846", "21934"],
                "recommendation_count": 1,
                "recommendations": [
                    {
                        "stock_code": "21935",
                        "product_name": "SUKI SHOULDER BAG",
                        "confidence": 0.45,
                        "lift": 27.86,
                        "support": 0.0058,
                    }
                ],
            }

        raise ValueError(f"Unknown service: {name}")

    monkeypatch.setattr(
        router_module,
        "run_ai_service",
        mock_run_ai_service,
    )

    response = client.post(endpoint, json=payload)

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert captured["name"] == service_name
    assert captured["payload"] is not None


# ==========================================
# VALIDATION TESTS (422)
# ==========================================

@pytest.mark.parametrize(
    "endpoint, payload",
    [
        (
            "/api/v1/ai/forecasting",
            {"horizon": 120},
        ),
        (
            "/api/v1/ai/segmentation",
            {"customers": []},
        ),
        (
            "/api/v1/ai/recommendation",
            {"products": []},
        ),
    ],
)
def test_ai_endpoint_rejects_invalid_payload(endpoint, payload):
    response = client.post(endpoint, json=payload)

    assert response.status_code == 422


# ==========================================
# VALUE ERROR TESTS (400)
# ==========================================

@pytest.mark.parametrize(
    "router_module, endpoint, payload",
    [
        (
            forecasting,
            "/api/v1/ai/forecasting",
            {"horizon": 7},
        ),
        (
            segmentation,
            "/api/v1/ai/segmentation",
            {
                "customers": [
                    {
                        "recency": 10,
                        "frequency": 5,
                        "monetary": 250,
                    }
                ]
            },
        ),
        (
            recommendation,
            "/api/v1/ai/recommendation",
            {"products": ["21846"]},
        ),
    ],
)
def test_ai_endpoint_handles_value_error(
    monkeypatch,
    router_module,
    endpoint,
    payload,
):
    def mock_run_ai_service(name, service_payload):
        raise ValueError("Invalid service input.")

    monkeypatch.setattr(
        router_module,
        "run_ai_service",
        mock_run_ai_service,
    )

    response = client.post(endpoint, json=payload)

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid service input."


# ==========================================
# INTERNAL ERROR TESTS (500)
# ==========================================

@pytest.mark.parametrize(
    "router_module, endpoint, payload",
    [
        (
            forecasting,
            "/api/v1/ai/forecasting",
            {"horizon": 7},
        ),
        (
            segmentation,
            "/api/v1/ai/segmentation",
            {
                "customers": [
                    {
                        "recency": 10,
                        "frequency": 5,
                        "monetary": 250,
                    }
                ]
            },
        ),
        (
            recommendation,
            "/api/v1/ai/recommendation",
            {"products": ["21846"]},
        ),
    ],
)
def test_ai_endpoint_handles_internal_error(
    monkeypatch,
    router_module,
    endpoint,
    payload,
):
    def mock_run_ai_service(name, service_payload):
        raise RuntimeError("Unexpected internal failure.")

    monkeypatch.setattr(
        router_module,
        "run_ai_service",
        mock_run_ai_service,
    )

    response = client.post(endpoint, json=payload)

    assert response.status_code == 500
    assert "Internal" in response.json()["detail"]
