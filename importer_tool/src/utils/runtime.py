import logging
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from src.core.config import Settings
from src.app import get_application


def run_server() -> None:
    from dotenv import load_dotenv
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    load_dotenv()
    settings = Settings.from_env()
    app = get_application(settings)
    ui_static_dir = Path(__file__).parents[2] / "static"
    app.mount("/assets", StaticFiles(directory=ui_static_dir), name="ui-assets")

    @app.get("/")
    def root():
        return FileResponse(ui_static_dir / "index.html")

    @app.get("/test")
    def test_routes():
        return FileResponse(ui_static_dir / "test-routes.html")

    @app.get("/test-routes.html")
    def test_routes_direct():
        return FileResponse(ui_static_dir / "test-routes.html")

    uvicorn.run(app, host=settings.host, port=settings.port)
