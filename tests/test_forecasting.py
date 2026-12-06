
import pytest

from src.ai.forecasting import service
from src.ai.forecasting import inference
from src.ai.forecasting.config import MAX_FORECAST_HORIZON


# ============================================================
# FORECASTING SERVICE TESTS
# ============================================================

def test_forecast_service_success(monkeypatch):
    """Service returns the expected forecast response."""

    metadata = {
        "training_end": "2010-12-09",
        "model_name": "Holt-Winters Additive",
        "target": "net_product_revenue",
    }

    predictions = [100.123, 200.456, 300.789]

    monkeypatch.setattr(
        service,
        "get_model_metadata",
        lambda: metadata
    )

    monkeypatch.setattr(
        service,
        "forecast_sales",
        lambda horizon: predictions
    )

    result = service.forecast({"horizon": 3})

    assert result["status"] == "success"
    assert result["model"] == "Holt-Winters Additive"
    assert result["target"] == "net_product_revenue"
    assert result["horizon"] == 3

    assert result["forecast_start"] == "2010-12-10"
    assert result["forecast_end"] == "2010-12-12"

    assert len(result["forecasts"]) == 3

    assert result["forecasts"][0] == {
        "date": "2010-12-10",
        "predicted_revenue": 100.12,
    }


def test_forecast_service_default_horizon(monkeypatch):
    """Default horizon should be 7 days."""

    monkeypatch.setattr(
        service,
        "get_model_metadata",
        lambda: {"training_end": "2010-12-09"}
    )

    monkeypatch.setattr(
        service,
        "forecast_sales",
        lambda horizon: [100.0] * horizon
    )

    result = service.forecast({})

    assert result["horizon"] == 7
    assert len(result["forecasts"]) == 7


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "7",
        7,
    ]
)
def test_forecast_service_rejects_invalid_payload(payload):
    with pytest.raises(ValueError, match="Payload must be a dictionary"):
        service.forecast(payload)


@pytest.mark.parametrize(
    "horizon",
    [
        True,
        False,
        1.5,
        "7",
        None,
    ]
)
def test_forecast_service_rejects_invalid_horizon_type(horizon):
    with pytest.raises(ValueError, match="Horizon must be an integer"):
        service.forecast({"horizon": horizon})


def test_forecast_service_rejects_missing_training_end(monkeypatch):
    monkeypatch.setattr(
        service,
        "get_model_metadata",
        lambda: {"model_name": "Test Model"}
    )

    with pytest.raises(
        ValueError,
        match="Training end date is missing"
    ):
        service.forecast({"horizon": 2})


# ============================================================
# FORECASTING INFERENCE TESTS
# ============================================================

@pytest.mark.parametrize(
    "horizon",
    [
        0,
        -1,
        MAX_FORECAST_HORIZON + 1,
    ]
)
def test_forecast_inference_rejects_out_of_range_horizon(horizon):
    with pytest.raises(ValueError, match="between 1 and"):
        inference.forecast_sales(horizon)


@pytest.mark.parametrize(
    "horizon",
    [
        True,
        False,
        1.5,
        "7",
        None,
    ]
)
def test_forecast_inference_rejects_invalid_horizon_type(horizon):
    with pytest.raises(ValueError, match="must be an integer"):
        inference.forecast_sales(horizon)


def test_forecast_inference_generates_forecast(monkeypatch):
    """Inference passes the loaded model and horizon to the model function."""

    fake_model = object()
    expected_predictions = [100.0, 200.0, 300.0]

    monkeypatch.setattr(
        inference,
        "load_model",
        lambda: fake_model
    )

    def fake_generate_forecast(fitted_model, horizon):
        assert fitted_model is fake_model
        assert horizon == 3
        return expected_predictions

    monkeypatch.setattr(
        inference,
        "generate_forecast",
        fake_generate_forecast
    )

    result = inference.forecast_sales(3)

    assert result == expected_predictions
    assert len(result) == 3


def test_forecast_service_with_real_model():
    """Test forecasting service using the actual saved model."""

    result = service.forecast({"horizon": 7})

    assert result["status"] == "success"
    assert result["horizon"] == 7
    assert len(result["forecasts"]) == 7

    assert result["forecast_start"] == "2010-12-10"
    assert result["forecast_end"] == "2010-12-16"

    for forecast_item in result["forecasts"]:
        assert "date" in forecast_item
        assert "predicted_revenue" in forecast_item

        assert isinstance(forecast_item["predicted_revenue"], float)
        assert forecast_item["predicted_revenue"] >= 0

    print("\nREAL FORECASTING INTEGRATION TEST")
    print("Model:", result["model"])
    print("Forecast period:",
          result["forecast_start"],
          "to",
          result["forecast_end"])
