import json
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.core import Settings
from src.routers import graph


def get_application(settings: Settings) -> FastAPI:
    app = FastAPI(
        title=settings.server_name,
        description="API for downloading the Tsotsa Food KG mini-dump from ORKG.",
        version=settings.server_version,
    )
    _configure_routers(app)
    _configure_cors_policy(app)
    _configure_staticfiles(app)
    _save_openapi_specification(app)
    return app


def _configure_routers(app: FastAPI) -> None:
    app.include_router(graph.router, tags=["Graph"])


def _configure_cors_policy(app: FastAPI) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _configure_staticfiles(app: FastAPI) -> None:
    app.mount("/data", StaticFiles(directory="data"), name="data")


def _save_openapi_specification(app: FastAPI) -> None:
    app_dir = os.path.dirname(os.path.realpath(__file__))
    _write_json(app.openapi(), os.path.join(app_dir, "..", "openapi.json"))


def _write_json(data, input_path: str) -> None:
    with open(input_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
