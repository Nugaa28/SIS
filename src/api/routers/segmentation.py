
import logging

from fastapi import APIRouter, HTTPException

from src.ai.integration import run_ai_service
from src.api.schemas import SegmentationRequest, SegmentationResponse


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/ai",
    tags=["AI - Segmentation"],
)


@router.post(
    "/segmentation",
    response_model=SegmentationResponse,
)
def create_segmentation(payload: SegmentationRequest):
    """
    Perform customer segmentation using RFM features.
    """

    try:
        result = run_ai_service(
            "segmentation",
            payload.model_dump(),
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Segmentation service failed.")

        raise HTTPException(
            status_code=500,
            detail="Internal segmentation service error.",
        ) from error
