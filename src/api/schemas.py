
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ==========================================
# FORECASTING REQUEST
# ==========================================

class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon: int = Field(
        default=7,
        ge=1,
        le=90,
        description="Number of days to forecast (1-90).",
    )


# ==========================================
# CUSTOMER SEGMENTATION REQUEST
# ==========================================

class CustomerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    CustomerID: str | int | None = None

    recency: float = Field(ge=0)
    frequency: float = Field(ge=0)
    monetary: float = Field(ge=0)


class SegmentationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: list[CustomerInput] = Field(
        min_length=1,
        description="List of customers with RFM features.",
    )


# ==========================================
# PRODUCT RECOMMENDATION REQUEST
# ==========================================

class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    products: list[str] = Field(
        min_length=1,
        description="List of input product codes.",
    )

    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    @field_validator("products")
    @classmethod
    def validate_products(cls, products):
        cleaned = [product.strip() for product in products]

        if any(not product for product in cleaned):
            raise ValueError(
                "Product codes must not be empty."
            )

        # Remove duplicates while preserving order.
        return list(dict.fromkeys(cleaned))


# ==========================================
# COMMON API RESPONSE
# ==========================================

class HealthResponse(BaseModel):
    status: Literal["healthy"]
    application: str
    version: str


# ==========================================
# FORECASTING RESPONSE
# ==========================================

class ForecastPoint(BaseModel):
    date: str
    predicted_revenue: float


class ForecastResponse(BaseModel):
    status: Literal["success"]
    model: str
    target: str | None = None
    horizon: int
    forecast_start: str
    forecast_end: str
    forecasts: list[ForecastPoint]


# ==========================================
# CUSTOMER SEGMENTATION RESPONSE
# ==========================================

class CustomerSegment(BaseModel):
    customer_id: str | None = None
    cluster: int
    recency: float
    frequency: float
    monetary: float


class SegmentationResponse(BaseModel):
    status: Literal["success"]
    model: str
    total_customers: int
    segments: list[CustomerSegment]


# ==========================================
# PRODUCT RECOMMENDATION RESPONSE
# ==========================================

class ProductRecommendation(BaseModel):
    stock_code: str
    product_name: str
    confidence: float
    lift: float
    support: float


class RecommendationResponse(BaseModel):
    status: Literal["success"]
    model: str
    input_products: list[str]
    recommendation_count: int
    recommendations: list[ProductRecommendation]
