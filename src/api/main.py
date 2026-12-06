
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.config import APP_SETTINGS
from src.api.routers import (
    health,
    forecasting,
    segmentation,
    recommendation,
    analytics,
    recommendation_catalog,
    customer_segments,
)


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title=APP_SETTINGS["application_name"],
    description=APP_SETTINGS["description"],
    version=APP_SETTINGS["version"],
)


# ==========================================
# APPLICATION SETTINGS
# ==========================================

app.state.settings = APP_SETTINGS


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# API ROUTERS
# ==========================================

app.include_router(health.router)
app.include_router(forecasting.router)
app.include_router(segmentation.router)
app.include_router(recommendation.router)
app.include_router(analytics.router)
app.include_router(recommendation_catalog.router)
app.include_router(customer_segments.router)
