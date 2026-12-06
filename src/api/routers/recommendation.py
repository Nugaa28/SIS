
import logging

from fastapi import APIRouter, HTTPException

from src.ai.integration import run_ai_service
from src.api.schemas import RecommendationRequest, RecommendationResponse


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/ai",
    tags=["AI - Recommendation"],
)


@router.post(
    "/recommendation",
    response_model=RecommendationResponse,
)
def create_recommendation(payload: RecommendationRequest):
    """
    Generate product recommendations using FP-Growth.
    """

    try:
        result = run_ai_service(
            "recommendation",
            payload.model_dump(),
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Recommendation service failed.")

        raise HTTPException(
            status_code=500,
            detail="Internal recommendation service error.",
        ) from error
