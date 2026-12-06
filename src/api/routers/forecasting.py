
import logging

from fastapi import APIRouter, HTTPException

from src.ai.integration import run_ai_service
from src.api.schemas import ForecastRequest, ForecastResponse


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/ai",
    tags=["AI - Forecasting"],
)


@router.post(
    "/forecasting",
    response_model=ForecastResponse,
)
def create_forecast(payload: ForecastRequest):
    """
    Generate sales revenue forecasts.
    """

    try:
        result = run_ai_service(
            "forecasting",
            payload.model_dump(),
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Forecasting service failed.")

        raise HTTPException(
            status_code=500,
            detail="Internal forecasting service error.",
        ) from error
