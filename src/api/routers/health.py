
from fastapi import APIRouter, Depends

from src.api.dependencies import get_application_settings
from src.api.schemas import HealthResponse


router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
)
def health_check(
    settings: dict = Depends(get_application_settings),
):
    return {
        "status": "healthy",
        "application": settings["application_name"],
        "version": settings["version"],
    }


@router.get(
    "/api/v1/ai/health",
    response_model=HealthResponse,
)
def ai_health_check():
    return {
        "status": "healthy",
        "application": "SIS AI Services",
        "version": "1.0.0",
    }
