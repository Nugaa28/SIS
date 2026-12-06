
import numpy as np
import pandas as pd
import pytest

from src.ai.segmentation.preprocessing import validate_rfm


def valid_rfm():
    return pd.DataFrame({
        "recency": [10, 30, 180],
        "frequency": [5, 3, 1],
        "monetary": [1200.0, 750.0, 250.0],
    })


def test_validate_rfm_success():
    result = validate_rfm(valid_rfm())

    assert list(result.columns) == [
        "recency",
        "frequency",
        "monetary",
    ]

    assert result.shape == (3, 3)
    assert all(dtype == float for dtype in result.dtypes)


def test_validate_rfm_accepts_numeric_strings():
    data = pd.DataFrame({
        "recency": ["10", "30"],
        "frequency": ["5", "3"],
        "monetary": ["1200.50", "750.25"],
    })

    result = validate_rfm(data)

    assert result["recency"].tolist() == [10.0, 30.0]
    assert result["frequency"].tolist() == [5.0, 3.0]


@pytest.mark.parametrize(
    "data",
    [None, [], "invalid"]
)
def test_validate_rfm_rejects_invalid_input_type(data):
    with pytest.raises(TypeError):
        validate_rfm(data)


def test_validate_rfm_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="empty"):
        validate_rfm(pd.DataFrame())


def test_validate_rfm_rejects_missing_features():
    data = pd.DataFrame({
        "recency": [10],
        "frequency": [5],
    })

    with pytest.raises(
        ValueError,
        match="Missing RFM features"
    ):
        validate_rfm(data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("recency", np.nan),
        ("frequency", np.nan),
        ("monetary", np.nan),
        ("recency", "invalid"),
        ("frequency", "invalid"),
        ("monetary", "invalid"),
    ]
)
def test_validate_rfm_rejects_missing_or_non_numeric(column, value):
    data = valid_rfm().astype(object)
    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match="Missing or non-numeric values"
    ):
        validate_rfm(data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("recency", np.inf),
        ("frequency", -np.inf),
        ("monetary", np.inf),
    ]
)
def test_validate_rfm_rejects_infinite_values(column, value):
    data = valid_rfm().astype(object)
    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match="Infinite values"
    ):
        validate_rfm(data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("recency", -1),
        ("frequency", -1),
        ("monetary", -100),
    ]
)
def test_validate_rfm_rejects_negative_values(column, value):
    data = valid_rfm()
    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match="non-negative"
    ):
        validate_rfm(data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("recency", 10.5),
        ("frequency", 2.5),
    ]
)
def test_validate_rfm_rejects_non_integer_features(column, value):
    data = valid_rfm().astype(object)
    data.loc[0, column] = value

    with pytest.raises(
        ValueError,
        match=f"{column} must contain integer values"
    ):
        validate_rfm(data)


def test_validate_rfm_rejects_zero_frequency():
    data = valid_rfm()
    data.loc[0, "frequency"] = 0

    with pytest.raises(
        ValueError,
        match="Frequency must be greater than zero"
    ):
        validate_rfm(data)


def test_validate_rfm_rejects_zero_monetary():
    data = valid_rfm()
    data.loc[0, "monetary"] = 0

    with pytest.raises(
        ValueError,
        match="Monetary must be greater than zero"
    ):
        validate_rfm(data)
