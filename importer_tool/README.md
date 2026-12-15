# TSOTSAGraph Importer Tool

A [FastAPI](https://fastapi.tiangolo.com/) service for importing food data into the Open Research Knowledge Graph (ORKG). The importer creates or reuses ORKG resources, predicates, literals, and statements from structured JSON datasets and template definitions.

The service is used to populate the Food Knowledge Graph behind TSOTSAGraph with resources such as foods, food components, sources, samples, and dataset-level metadata.

## Prerequisites

- **Python 3.14+** - the project includes a `.python-version` file for tool compatibility.
- **[uv](https://docs.astral.sh/uv/)** - used as the package manager, build system, and script runner.
- **ORKG account credentials** - required for real imports. Use `dry_run=true` to preview an import without writing to ORKG.

## Quick Start

Run commands from the `importer_tool` directory.

```bash
# Create your local environment file
cp .env.example .env

# Install all dependencies
uv sync

# Start the API server
uv run python main.py
```

By default, the API starts on:

```text
http://localhost:8000
```

Interactive API documentation is available at:

```text
http://localhost:8000/docs
```

## Configuration

Runtime configuration is done through environment variables. A `.env` file in the module directory is automatically loaded on startup via `python-dotenv`.

| Variable | Description | Default | Valid Values |
|---|---|---|---|
| `API_SERVER_NAME` | FastAPI application name | `ORKG Importer Tool` | Any string |
| `SERVER_VERSION` | API version exposed in OpenAPI | `0.1.0` | Any version string |
| `API_HOST` | Bind address | `0.0.0.0` | Any valid host/IP |
| `API_PORT` | Port number | `8000` | Any valid port |

## Running the API

```bash
uv run python main.py
```

The application exposes:

- `/docs` - Swagger UI
- `/openapi.json` - OpenAPI specification
- `/resources/import/food` - food dataset import endpoint

The root page and test pages are served from the `static/` directory when the server starts.

## Food Import Endpoint

```http
POST /resources/import/food
```

This endpoint imports a food dataset into one of the supported ORKG environments.

Form fields:

| Field | Type | Required | Description |
|---|---|---:|---|
| `email` | string | yes | ORKG account email |
| `password` | string | yes | ORKG account password |
| `host` | string | no | Target ORKG host: `sandbox`, `orkg`, or `incubating` |
| `is_from_dataset` | boolean | no | Set to `true` when imported resources belong to a named dataset |
| `dataset_name` | string | conditional | Required when `is_from_dataset=true` and no dataset info is provided in the template |
| `data_file` | file | yes | Input JSON dataset |
| `template_file` | file | yes | Template JSON file for classes and predicates |
| `start` | integer | no | First item index to import |
| `end` | integer | no | Exclusive end index; leave empty to import all selected items |
| `dry_run` | boolean | no | Preview the import without writing to ORKG |
| `delay_seconds` | number | no | Delay between imported items |

Example preview request:

```bash
curl -X POST "http://localhost:8000/resources/import/food" \
  -F "email=user@example.org" \
  -F "password=secret" \
  -F "host=sandbox" \
  -F "dry_run=true" \
  -F "data_file=@data/foods.json" \
  -F "template_file=@data/template.json"
```

Example import:

```bash
curl -X POST "http://localhost:8000/resources/import/food" \
  -F "email=user@example.org" \
  -F "password=secret" \
  -F "host=sandbox" \
  -F "is_from_dataset=true" \
  -F "dataset_name=USDA" \
  -F "data_file=@data/foods.json" \
  -F "template_file=@data/template.json" \
  -F "delay_seconds=0.5"
```

The response is an import summary containing processed items, created or reused resource IDs, unmatched properties, and failed items when applicable.

## Import Progress And Resume

The browser UI starts imports as background jobs and polls:

- `POST /resources/import/food/jobs` - start an import job
- `GET /resources/import/food/jobs/{job_id}` - inspect progress

Each job reports `processed_items`, `skipped_items`, `failed_items`, `percent`, the
current item, and `resume_start`. If an import stops or fails, use `resume_start`
as the next `start` value to continue from the last known position.

The server also logs a tqdm-style progress line for each item, including the
dataset index, resource label, status, and current `resume_start`.

## Supported ORKG Hosts

| Host Name | URL |
|---|---|
| `sandbox` | `https://sandbox.orkg.org` |
| `orkg` | `https://orkg.org` |
| `incubating` | `https://incubating.orkg.org` |

Use `sandbox` for testing before writing to production ORKG.

## Project Structure

```text
importer_tool/
  main.py                  # Entry point - calls src.utils.run_server()
  pyproject.toml           # Project metadata and dependencies
  uv.lock                  # Deterministic dependency lock file
  openapi.json             # Generated OpenAPI specification
  static/                  # Small browser UI and test pages
  src/
    app.py                 # FastAPI application factory
    errors.py              # Error helpers
    core/
      config.py            # Settings dataclass and environment loading
    models/
      importer.py          # Pydantic request/response and template models
    routers/
      resource.py          # Import API routes
    services/
      importer.py          # ORKG client wrapper and import business logic
    utils/
      runtime.py           # Server bootstrap helper
  tests/                   # Test package
```

## Architecture

The codebase follows a layered architecture:

```text
routers (FastAPI interface) -> services (business logic) -> core/config (settings)
```

- `src/core/config.py` defines runtime settings and loads environment variables.
- `src/models/importer.py` defines the import templates, dataset metadata, and response schemas.
- `src/services/importer.py` contains the ORKG API wrapper and food import logic.
- `src/routers/resource.py` exposes the HTTP endpoint and validates uploaded files/form fields.
- `src/utils/runtime.py` loads `.env`, creates the FastAPI app, mounts static files, and starts Uvicorn.

## Development

Compile the API files:

```bash
uv run python -m py_compile main.py src/app.py src/routers/resource.py src/services/importer.py
```

Run tests when available:

```bash
uv run pytest
```

Install pre-commit hooks:

```bash
uv run pre-commit install
```

Run pre-commit manually:

```bash
uv run pre-commit run --all-files
```
