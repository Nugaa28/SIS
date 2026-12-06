
from fastapi import Request


def get_application_settings(request: Request):
    """
    Retrieve application settings from FastAPI app state.
    """
    return request.app.state.settings
