
import pandas as pd
import pytest

from src.ai.recommendation.artifact_store import (
    save_pipeline_artifacts,
    load_pipeline_artifacts,
)


def make_pipeline():
    return {
        "itemsets": pd.DataFrame([
            {"itemsets": frozenset(["A"]), "support": 0.1}
        ]),
        "rules": pd.DataFrame([
            {
                "antecedents": frozenset(["A"]),
                "consequents": frozenset(["B"]),
                "confidence": 0.8,
                "lift": 5.0,
                "support": 0.1,
            }
        ]),
        "catalog": pd.DataFrame([
            {
                "StockCode": "B",
                "ProductName": "TEST PRODUCT",
            }
        ]),
    }


def test_save_and_load_recommendation_artifacts(tmp_path):
    artifact_path = tmp_path / "recommendation_model.joblib"

    pipeline = make_pipeline()

    saved_path = save_pipeline_artifacts(
        pipeline,
        path=artifact_path,
    )

    assert saved_path.exists()

    loaded = load_pipeline_artifacts(
        path=artifact_path
    )

    assert set(loaded.keys()) == {
        "metadata",
        "itemsets",
        "rules",
        "catalog",
    }

    assert len(loaded["rules"]) == 1
    assert len(loaded["catalog"]) == 1

    assert loaded["metadata"]["model_name"] == (
        "FP-Growth Recommendation"
    )


@pytest.mark.parametrize(
    "pipeline",
    [
        {},
        {"itemsets": pd.DataFrame()},
        {
            "itemsets": pd.DataFrame([{"x": 1}]),
            "rules": pd.DataFrame(),
            "catalog": pd.DataFrame([{"x": 1}]),
        },
        {
            "itemsets": pd.DataFrame([{"x": 1}]),
            "rules": pd.DataFrame([{"x": 1}]),
            "catalog": pd.DataFrame(),
        },
    ]
)
def test_save_rejects_invalid_pipeline(pipeline, tmp_path):
    with pytest.raises(ValueError):
        save_pipeline_artifacts(
            pipeline,
            path=tmp_path / "invalid.joblib",
        )


def test_load_rejects_missing_artifact(tmp_path):
    missing_path = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError):
        load_pipeline_artifacts(path=missing_path)


def test_load_rejects_invalid_artifact_structure(tmp_path):
    import joblib

    invalid_path = tmp_path / "invalid.joblib"

    joblib.dump(
        {"metadata": {}},
        invalid_path,
    )

    with pytest.raises(ValueError, match="Invalid artifact"):
        load_pipeline_artifacts(path=invalid_path)


def test_load_rejects_empty_rules(tmp_path):
    import joblib

    invalid_path = tmp_path / "empty_rules.joblib"

    joblib.dump(
        {
            "metadata": {},
            "itemsets": pd.DataFrame(),
            "rules": pd.DataFrame(),
            "catalog": pd.DataFrame([{"x": 1}]),
        },
        invalid_path,
    )

    with pytest.raises(ValueError, match="rules are empty"):
        load_pipeline_artifacts(path=invalid_path)


def test_load_rejects_empty_catalog(tmp_path):
    import joblib

    invalid_path = tmp_path / "empty_catalog.joblib"

    joblib.dump(
        {
            "metadata": {},
            "itemsets": pd.DataFrame(),
            "rules": pd.DataFrame([{"x": 1}]),
            "catalog": pd.DataFrame(),
        },
        invalid_path,
    )

    with pytest.raises(ValueError, match="catalog is empty"):
        load_pipeline_artifacts(path=invalid_path)
