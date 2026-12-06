
from src.ai.segmentation.predict import load_model, predict_customers

_LOADED_MODEL = None


def get_loaded_model():
    """
    Load segmentation model once per process.
    Subsequent calls reuse the cached model.
    """
    global _LOADED_MODEL

    if _LOADED_MODEL is None:
        _LOADED_MODEL = load_model()

    return _LOADED_MODEL


def predict(data):
    """
    Predict customer segments using the saved model.
    """
    model = get_loaded_model()
    return predict_customers(data, model=model)


def get_model_metadata():
    """
    Return metadata of the trained segmentation model.
    """
    import json
    from src.ai.segmentation.config import METADATA_PATH

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Segmentation metadata not found: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)
