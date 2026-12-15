from dotenv import load_dotenv
import uvicorn

from src.app import get_application
from src.core import Settings


def run_server() -> None:
    load_dotenv()
    settings = Settings.from_env()
    app = get_application(settings)
    uvicorn.run(app, host=settings.host, port=settings.port)
