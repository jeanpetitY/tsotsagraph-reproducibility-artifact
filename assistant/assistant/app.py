from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from assistant.config import get_settings
from assistant.routes import assistant


def get_application() -> FastAPI:
    """Create the API used for grounded QA runs and interactive inspection."""
    settings = get_settings()
    app = FastAPI(
        title=settings.server_name,
        version=settings.server_version,
        description=(
            "Grounded nutritional QA over the immutable TSOTSAGraph v2.1.0 release, "
            "with explicit evidence and release identity."
        ),
    )
    app.include_router(assistant.router)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        """Report process health without parsing the full graph."""
        return {
            "message": "ok",
            "release_version": settings.release_version,
            "graph_file": settings.graph_file.name,
        }

    _save_openapi_specification(app)
    return app


def _save_openapi_specification(app: FastAPI) -> None:
    """Write a deterministic OpenAPI snapshot for API review."""
    output_file = Path(__file__).resolve().parents[1] / "openapi.json"
    output_file.write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
