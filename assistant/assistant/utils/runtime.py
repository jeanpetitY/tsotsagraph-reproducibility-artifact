import uvicorn

from assistant.config import get_settings


def run_server() -> None:
    """Start the FastAPI server using resolved assistant settings."""
    settings = get_settings()
    uvicorn.run(
        "assistant.app:get_application",
        host=settings.host,
        port=settings.port,
        factory=True,
        reload=False,
    )
