
import numpy as np
import pandas as pd

from src.ai.forecasting.config import (
    DATA_PATH,
    DATE_COLUMN,
    TARGET,
    MIN_TRAINING_OBSERVATIONS,
)


def load_daily_sales(path=DATA_PATH):
    """
    Load and validate daily product sales data.

    Returns
    -------
    pandas.Series
        Daily net product revenue with an explicit daily frequency.
    """

    # 1. Check dataset availability
    if not path.exists():
        raise FileNotFoundError(
            f"Forecasting dataset not found: {path}"
        )

    # 2. Load dataset
    data = pd.read_csv(path)

    # 3. Validate required columns
    required_columns = [DATE_COLUMN, TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 4. Select required columns
    data = data[required_columns].copy()

    # 5. Convert data types
    data[DATE_COLUMN] = pd.to_datetime(
        data[DATE_COLUMN],
        errors="raise"
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="raise"
    )

    # 6. Sort chronologically
    data = (
        data
        .sort_values(DATE_COLUMN)
        .reset_index(drop=True)
    )

    # 7. Validate dataset is not empty
    if data.empty:
        raise ValueError(
            "Forecasting dataset is empty."
        )

    # 8. Validate dates
    if data[DATE_COLUMN].isna().any():
        raise ValueError(
            "Missing dates detected."
        )

    if data[DATE_COLUMN].duplicated().any():
        raise ValueError(
            "Duplicate dates detected."
        )

    # 9. Validate target values
    if data[TARGET].isna().any():
        raise ValueError(
            "Missing target values detected."
        )

    if not np.isfinite(
        data[TARGET].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Target contains invalid numeric values."
        )

    if (data[TARGET] < 0).any():
        raise ValueError(
            "Negative target values detected."
        )

    # 10. Validate continuous daily observations
    expected_dates = pd.date_range(
        start=data[DATE_COLUMN].min(),
        end=data[DATE_COLUMN].max(),
        freq="D"
    )

    actual_dates = pd.DatetimeIndex(
        data[DATE_COLUMN]
    )

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Missing or irregular calendar dates detected."
        )

    # 11. Validate minimum observations
    if len(data) < MIN_TRAINING_OBSERVATIONS:
        raise ValueError(
            "Insufficient observations for weekly seasonality."
        )

    # 12. Build daily time series with explicit frequency
    series = (
        data
        .set_index(DATE_COLUMN)[TARGET]
        .astype(float)
        .asfreq("D")
    )

    series.name = TARGET

    return series
