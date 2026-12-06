
import pytest

from src.ai import integration


@pytest.mark.parametrize(
    "service_name,function_name",
    [
        ("segmentation", "run_segmentation"),
        ("recommendation", "run_recommendation"),
        ("forecasting", "run_forecasting"),
    ],
)
def test_run_ai_service_routes_correctly(
    monkeypatch,
    service_name,
    function_name,
):
    payload = {"test": "data"}
    expected_result = {"status": "success"}

    called = {}

    def mock_service(received_payload):
        called["payload"] = received_payload
        return expected_result

    monkeypatch.setattr(
        integration,
        function_name,
        mock_service,
    )

    result = integration.run_ai_service(
        service_name,
        payload,
    )

    assert result == expected_result
    assert called["payload"] is payload


@pytest.mark.parametrize(
    "function_name",
    [
        "run_segmentation",
        "run_recommendation",
        "run_forecasting",
    ],
)
def test_service_wrapper_forwards_payload(
    monkeypatch,
    function_name,
):
    payload = {"test": "payload"}
    expected_result = {"status": "success"}

    called = {}

    def mock_service(received_payload):
        called["payload"] = received_payload
        return expected_result

    # Tentukan fungsi service asli yang dipanggil wrapper.
    service_mapping = {
        "run_segmentation": "segment_customers",
        "run_recommendation": "recommend",
        "run_forecasting": "forecast",
    }

    monkeypatch.setattr(
        integration,
        service_mapping[function_name],
        mock_service,
    )

    wrapper = getattr(integration, function_name)
    result = wrapper(payload)

    assert result == expected_result
    assert called["payload"] is payload


@pytest.mark.parametrize(
    "service_name",
    [
        "unknown",
        "",
        None,
        "Forecasting",
    ],
)
def test_run_ai_service_rejects_unknown_service(service_name):
    with pytest.raises(
        ValueError,
        match="Unknown AI service",
    ):
        integration.run_ai_service(
            service_name,
            {"test": "data"},
        )
