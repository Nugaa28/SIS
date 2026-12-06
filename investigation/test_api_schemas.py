
from pydantic import ValidationError

from src.api.schemas import (
    ForecastRequest,
    SegmentationRequest,
    RecommendationRequest,
)


def main():
    print("\n[1] FORECASTING")

    forecast = ForecastRequest()
    print(forecast.model_dump())

    print("\n[2] SEGMENTATION")

    segmentation = SegmentationRequest(
        customers=[
            {
                "CustomerID": "12345",
                "recency": 10,
                "frequency": 5,
                "monetary": 1200.50,
            }
        ]
    )

    print(segmentation.model_dump())

    print("\n[3] RECOMMENDATION")

    recommendation = RecommendationRequest(
        products=["21846", "21934", "21846"],
        top_n=5,
    )

    print(recommendation.model_dump())

    print("\n[4] INVALID FORECASTING")

    try:
        ForecastRequest(horizon=120)
    except ValidationError as error:
        print("Validation correctly rejected:")
        print(error)

    print("\n[5] INVALID SEGMENTATION")

    try:
        SegmentationRequest(
            customers=[
                {
                    "CustomerID": "12345",
                    "recency": -10,
                    "frequency": 5,
                    "monetary": 1200,
                }
            ]
        )
    except ValidationError as error:
        print("Validation correctly rejected:")
        print(error)

    print("\nSCHEMA TEST COMPLETED")


if __name__ == "__main__":
    main()
