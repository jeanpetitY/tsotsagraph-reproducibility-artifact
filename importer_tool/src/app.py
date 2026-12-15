import os
import json
from src.routers import resource
from src.core import Settings
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware


def get_application(settings: Settings) -> FastAPI:
    _app = FastAPI(
        title=settings.server_name,
        description="An API for managing users, foods, and their components.",
        version=settings.server_version,
    )
    _configure_routers(_app)
    _configure_cors_policy(_app)
    _configure_staticfiles(_app)
    _save_openapi_specification(_app)
    return _app


def _configure_cors_policy(app: FastAPI):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def _configure_routers(app: FastAPI):
    app.include_router(resource.router, tags=["Resource"])


def _configure_staticfiles(app: FastAPI):
    app.mount("/data", StaticFiles(directory="data"), name="data")


def _save_openapi_specification(app: FastAPI):
    app_dir = os.path.dirname(os.path.realpath(__file__))
    _write_json(app.openapi(), os.path.join(app_dir, "..", "openapi.json"))


def _write_json(data, input_path):
    with open(input_path, "w") as f:
        json.dump(data, f, indent=4)
