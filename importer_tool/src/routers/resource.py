import json
from datetime import UTC, datetime
from threading import Lock, Thread
from typing import Annotated, Any
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from src.models.importer import (
    FoodTemplate,
    ImportJobState,
    ImportSummary,
    ORKGHostName,
)
from src.services import HOSTS, ORKGClient, ORKGImporter


router = APIRouter(prefix="/resources", tags=["Resource"])
_IMPORT_JOBS: dict[str, ImportJobState] = {}
_IMPORT_JOBS_LOCK = Lock()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _store_job(job: ImportJobState) -> None:
    with _IMPORT_JOBS_LOCK:
        _IMPORT_JOBS[job.job_id] = job


def _get_job(job_id: str) -> ImportJobState:
    with _IMPORT_JOBS_LOCK:
        job = _IMPORT_JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Import job not found.")
    return job


def _update_job(job_id: str, **updates: Any) -> None:
    with _IMPORT_JOBS_LOCK:
        job = _IMPORT_JOBS[job_id]
        for key, value in updates.items():
            if value is not None or key in {"current_index", "current_label", "error"}:
                setattr(job, key, value)
        job.updated_at = _now()


def _run_import_job(
    job_id: str,
    dataset: list[dict[str, Any]],
    template: FoodTemplate,
    email: str,
    password: str,
    host: ORKGHostName,
    is_from_dataset: bool,
    dataset_name: str | None,
    start: int,
    end: int | None,
    dry_run: bool,
    delay_seconds: float,
) -> None:
    def update_progress(progress: dict[str, Any]) -> None:
        updates = {
            key: progress.get(key)
            for key in (
                "processed_items",
                "skipped_items",
                "failed_items",
                "resume_start",
                "current_index",
                "current_label",
                "percent",
                "message",
                "summary",
            )
            if key in progress
        }
        if progress.get("phase") == "start":
            updates["status"] = "running"
        _update_job(job_id, **updates)

    try:
        _update_job(job_id, status="running", message="Starting import request.")
        client = None
        if not dry_run:
            client = ORKGClient(host=HOSTS[host], email=email, password=password)

        importer = ORKGImporter(orkg=client, template=template)
        summary = importer.import_food_dataset(
            dataset=dataset,
            dataset_name=dataset_name,
            host=host,
            is_from_dataset=is_from_dataset,
            start=start,
            end=end,
            dry_run=dry_run,
            delay_seconds=delay_seconds,
            progress_callback=update_progress,
        )

        failed_items = [item for item in summary.items if item.status == "failed"]
        if failed_items and not dry_run:
            _update_job(
                job_id,
                status="failed",
                summary=summary,
                error="Import failed for one or more resources.",
                message=(
                    "Import failed. Resume with start="
                    f"{summary.resume_start} after checking the failed item."
                ),
                percent=100 if summary.selected_items else 0,
            )
            return

        _update_job(
            job_id,
            status="completed",
            summary=summary,
            message=f"Import complete. Next start={summary.resume_start}.",
            percent=100 if summary.selected_items else 0,
        )
    except Exception as exc:
        job = _get_job(job_id)
        _update_job(
            job_id,
            status="failed",
            error=str(exc),
            message=f"Import stopped. Resume with start={job.resume_start}.",
        )


async def _data_from_input(data_file: UploadFile) -> list[dict[str, Any]]:
    if data_file is None:
        raise HTTPException(
            status_code=400,
            detail="Upload the input JSON file with data_file.",
        )

    try:
        content = await data_file.read()
        return ORKGImporter.validate_dataset(json.loads(content))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid data_file: {exc}"
        ) from exc


async def _template_from_input(template_file: UploadFile) -> FoodTemplate:
    if template_file is None:
        raise HTTPException(
            status_code=400,
            detail="Upload the template JSON file with template_file.",
        )

    try:
        content = await template_file.read()
        return ORKGImporter.parse_template(json.loads(content))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid template_file: {exc}"
        ) from exc


@router.post("/import/food/jobs", response_model=ImportJobState, status_code=202)
async def start_food_import_job(
    email: Annotated[str, Form(description="ORKG account email.")],
    password: Annotated[str, Form(description="ORKG account password.")],
    data_file: Annotated[
        UploadFile,
        File(description="Input JSON file upload."),
    ],
    template_file: Annotated[
        UploadFile,
        File(description="Template JSON file upload."),
    ],
    host: Annotated[ORKGHostName, Form(description="Target ORKG host.")] = "sandbox",
    is_from_dataset: Annotated[
        bool,
        Form(
            description="Set to true when imported resources belong to a named dataset."
        ),
    ] = False,
    dataset_name: Annotated[
        str | None,
        Form(description="Dataset name, required only when is_from_dataset is true."),
    ] = None,
    start: Annotated[int, Form(ge=0, description="First item index to import.")] = 0,
    end: Annotated[
        int | None,
        Form(
            ge=0,
            description="Exclusive end index. Leave empty to import all selected items.",
        ),
    ] = None,
    dry_run: Annotated[bool, Form()] = False,
    delay_seconds: Annotated[float, Form(ge=0)] = 0.5,
) -> ImportJobState:
    if end is not None and end <= start:
        raise HTTPException(status_code=400, detail="end must be greater than start.")

    dataset = await _data_from_input(data_file)
    template = await _template_from_input(template_file)

    if is_from_dataset and template.dataset_info is None and not dataset_name:
        raise HTTPException(
            status_code=400,
            detail="dataset_name is required when is_from_dataset is true.",
        )

    selected_items = len(dataset[start:end])
    created_at = _now()
    job = ImportJobState(
        job_id=uuid4().hex,
        status="queued",
        total_items=len(dataset),
        selected_items=selected_items,
        start=start,
        end=end,
        resume_start=start,
        message="Queued import job.",
        created_at=created_at,
        updated_at=created_at,
    )
    _store_job(job)

    thread = Thread(
        target=_run_import_job,
        args=(
            job.job_id,
            dataset,
            template,
            email,
            password,
            host,
            is_from_dataset,
            dataset_name,
            start,
            end,
            dry_run,
            delay_seconds,
        ),
        daemon=True,
    )
    thread.start()
    return job


@router.get("/import/food/jobs/{job_id}", response_model=ImportJobState)
async def get_food_import_job(job_id: str) -> ImportJobState:
    return _get_job(job_id)


@router.post("/import/food", response_model=ImportSummary)
async def import_food_dataset(
    email: Annotated[str, Form(description="ORKG account email.")],
    password: Annotated[str, Form(description="ORKG account password.")],
    data_file: Annotated[
        UploadFile,
        File(description="Input JSON file upload."),
    ],
    template_file: Annotated[
        UploadFile,
        File(description="Template JSON file upload."),
    ],
    host: Annotated[ORKGHostName, Form(description="Target ORKG host.")] = "sandbox",
    is_from_dataset: Annotated[
        bool,
        Form(
            description="Set to true when imported resources belong to a named dataset."
        ),
    ] = False,
    dataset_name: Annotated[
        str | None,
        Form(description="Dataset name, required only when is_from_dataset is true."),
    ] = None,
    start: Annotated[int, Form(ge=0, description="First item index to import.")] = 0,
    end: Annotated[
        int | None,
        Form(
            ge=0,
            description="Exclusive end index. Leave empty to import all selected items.",
        ),
    ] = None,
    dry_run: Annotated[bool, Form()] = False,
    delay_seconds: Annotated[float, Form(ge=0)] = 0.5,
) -> ImportSummary:
    """
    Import a food dataset into ORKG.

    Provide the input JSON through `data_file` upload.
    `dataset_name` is required only when `is_from_dataset` is true and the template
    does not contain `dataset_info`.
    Send `template_file` to provide resource/component templates.
    """
    if end is not None and end <= start:
        raise HTTPException(status_code=400, detail="end must be greater than start.")

    dataset = await _data_from_input(data_file)
    template = await _template_from_input(template_file)

    if is_from_dataset and template.dataset_info is None and not dataset_name:
        raise HTTPException(
            status_code=400,
            detail="dataset_name is required when is_from_dataset is true.",
        )

    client = None
    if not dry_run:
        client = ORKGClient(host=HOSTS[host], email=email, password=password)

    importer = ORKGImporter(orkg=client, template=template)
    summary = importer.import_food_dataset(
        dataset=dataset,
        dataset_name=dataset_name,
        host=host,
        is_from_dataset=is_from_dataset,
        start=start,
        end=end,
        dry_run=dry_run,
        delay_seconds=delay_seconds,
    )

    failed_items = [item for item in summary.items if item.status == "failed"]
    if failed_items and not dry_run:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Import failed for one or more resources.",
                "summary": summary.model_dump(),
                "errors": [
                    {
                        "index": item.index,
                        "label": item.label,
                        "error": item.error,
                    }
                    for item in failed_items
                ],
            },
        )

    return summary
