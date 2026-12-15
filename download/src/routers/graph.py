import json
import re
from enum import Enum
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from release import RELEASES_DIR, build_release, normalize_version
from retrieve import DEFAULT_OUTPUT_FILE, RDF_FORMATS, RetrieveService


router = APIRouter(prefix="/graphs", tags=["Graph"])

SAFE_DOWNLOAD_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,179}$")


class RDFFormat(str, Enum):
    ttl = "ttl"
    turtle = "turtle"
    nt = "nt"
    rdf = "rdf"
    rdfxml = "rdfxml"
    xml = "xml"
    owl = "owl"
    jsonld = "jsonld"


def get_format_config(rdf_format_value: str) -> dict:
    """
    Return RDF format configuration or raise a client error.
    """
    format_config = RDF_FORMATS.get(rdf_format_value)
    if format_config is None:
        supported_formats = ", ".join(sorted(RDF_FORMATS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported RDF format '{rdf_format_value}'. Use one of: {supported_formats}",
        )
    return format_config


def get_media_type(rdf_format_value: str, format_config: dict) -> str:
    """
    Return the HTTP media type for a generated RDF serialization.
    """
    if rdf_format_value in {"ttl", "turtle"}:
        return "text/turtle"
    if rdf_format_value == "nt":
        return "application/n-triples"
    return format_config["accept"]


def get_download_output_path(
    filename: str | None,
    format_config: dict,
    default_name: str,
) -> Path:
    """Resolve a safe graph output path inside the download data directory.

    Args:
        filename: Optional client-provided file name without directory components.
        format_config: RDF format configuration containing the output extension.
        default_name: File name used when the client does not provide one.

    Returns:
        Validated output path located in the module's data directory.

    Raises:
        HTTPException: If the supplied name is empty, unsafe, or contains a path.
    """
    requested_name = filename or default_name
    if (
        Path(requested_name).name != requested_name
        or not SAFE_DOWNLOAD_FILENAME.fullmatch(requested_name)
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid filename. Use only letters, numbers, dots, hyphens, and "
                "underscores, without a directory path."
            ),
        )

    normalized_name = Path(requested_name).with_suffix(format_config["extension"])
    return DEFAULT_OUTPUT_FILE.parent / normalized_name


def get_release_file(version: str, filename: str) -> Path:
    """
    Return a file path inside an immutable release directory.
    """
    release_dir = RELEASES_DIR / normalize_version(version)
    file_path = release_dir / filename
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Release file not found: {file_path}",
        )
    return file_path


@router.post("/tsotsa/foods/stats")
async def get_uploaded_tsotsa_food_stats(
    graph_file: Annotated[
        UploadFile,
        File(description="RDF graph file to analyze."),
    ],
    rdf_format: Annotated[
        RDFFormat,
        Query(
            alias="format",
            description="RDF serialization format of the uploaded graph.",
        ),
    ] = RDFFormat.ttl,
):
    """
    Upload an RDF graph file and return food statistics.
    """
    graph_content = await graph_file.read()
    if not graph_content:
        raise HTTPException(status_code=400, detail="Uploaded graph file is empty.")

    try:
        stats = RetrieveService().get_uploaded_food_stats(
            graph_content=graph_content,
            rdf_format=rdf_format.value,
            source_name=graph_file.filename or "uploaded_graph",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Tsotsa food statistics failed: {exc}",
        ) from exc

    return stats


@router.post("/tsotsa/stats")
async def get_uploaded_tsotsa_graph_stats(
    graph_file: Annotated[
        UploadFile,
        File(description="RDF graph file to analyze."),
    ],
    rdf_format: Annotated[
        RDFFormat,
        Query(
            alias="format",
            description="RDF serialization format of the uploaded graph.",
        ),
    ] = RDFFormat.ttl,
):
    """
    Upload an RDF graph file and return graph statistics.
    """
    graph_content = await graph_file.read()
    if not graph_content:
        raise HTTPException(status_code=400, detail="Uploaded graph file is empty.")

    try:
        stats = RetrieveService().get_uploaded_graph_stats(
            graph_content=graph_content,
            rdf_format=rdf_format.value,
            source_name=graph_file.filename or "uploaded_graph",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded graph statistics failed: {exc}",
        ) from exc

    return stats


@router.get("/tsotsa/source/download")
def download_tsotsa_source_graph(
    rdf_format: Annotated[
        RDFFormat,
        Query(
            alias="format",
            description="RDF serialization format.",
        ),
    ] = RDFFormat.ttl,
    filename: Annotated[
        str | None,
        Query(
            description=(
                "Optional server-side snapshot name saved inside download/data. "
                "Its extension is adjusted to the selected RDF format."
            ),
        ),
    ] = None,
):
    """
    Build and download the source-only ORKG subgraph without TSOTSA enrichment.
    """
    rdf_format_value = rdf_format.value
    format_config = get_format_config(rdf_format_value)
    output_path = get_download_output_path(
        filename=filename,
        format_config=format_config,
        default_name="food_graph.source.orkg.ttl",
    )

    try:
        generated_path = RetrieveService().export_orkg_source_graph(
            output_file=output_path,
            rdf_format=rdf_format_value,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tsotsa source graph export failed: {exc}",
        ) from exc

    return FileResponse(
        path=Path(generated_path),
        filename=Path(generated_path).name,
        media_type=get_media_type(rdf_format_value, format_config),
    )


@router.get("/tsotsa/download")
def download_tsotsa_graph(
    rdf_format: Annotated[
        RDFFormat,
        Query(
            alias="format",
            description="RDF serialization format.",
        ),
    ] = RDFFormat.ttl,
    filename: Annotated[
        str | None,
        Query(
            description=(
                "Optional server-side snapshot name saved inside download/data. "
                "Its extension is adjusted to the selected RDF format."
            ),
        ),
    ] = None,
):
    """
    Build and download the Tsotsa Food KG mini-dump.

    The file is regenerated on each call so the response reflects the current ORKG
    data around the Food knowledge graph.
    """
    rdf_format_value = rdf_format.value
    format_config = get_format_config(rdf_format_value)
    output_path = get_download_output_path(
        filename=filename,
        format_config=format_config,
        default_name="food_graph.ttl",
    )
    try:
        generated_path = RetrieveService().export_knowledge_graph(
            output_file=output_path,
            rdf_format=rdf_format_value,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tsotsa graph export failed: {exc}",
        ) from exc

    return FileResponse(
        path=Path(generated_path),
        filename=Path(generated_path).name,
        media_type=get_media_type(rdf_format_value, format_config),
    )


@router.post("/tsotsa/releases")
def create_tsotsa_release(
    version: Annotated[
        str,
        Query(description="Immutable release version, for example 2.0.0."),
    ],
    snapshot_file: Annotated[
        Path | None,
        Query(description="Optional local RDF snapshot file to release instead of live ORKG."),
    ] = None,
    foodon_mappings_file: Annotated[
        Path | None,
        Query(description="Deprecated optional single reviewed FoodOn mapping RDF file."),
    ] = None,
    mappings_dir: Annotated[
        Path | None,
        Query(description="Optional directory containing reviewed RDF mapping files."),
    ] = None,
    provenance_file: Annotated[
        Path | None,
        Query(description="Optional frozen RDF supplement containing ORKG source links."),
    ] = None,
    fao_source_dir: Annotated[
        Path | None,
        Query(
            description=(
                "Optional grouped FAO JSON directory used to generate "
                "row-level food-composition observations."
            )
        ),
    ] = None,
    all_formats: Annotated[
        bool,
        Query(description="Generate every RDF serialization instead of only Turtle artifacts."),
    ] = False,
):
    """
    Create an immutable TSOTSA Food KG release.
    """
    try:
        release_dir = build_release(
            version=version,
            snapshot_file=snapshot_file,
            foodon_mappings_file=foodon_mappings_file,
            mappings_dir=mappings_dir,
            provenance_file=provenance_file,
            fao_source_dir=fao_source_dir,
            all_formats=all_formats,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Tsotsa release creation failed: {exc}",
        ) from exc

    return {
        "version": normalize_version(version),
        "release_dir": str(release_dir),
        "manifest": str(release_dir / "manifest.json"),
        "stats": str(release_dir / "stats.json"),
    }


@router.get("/tsotsa/releases/{version}/manifest")
def get_tsotsa_release_manifest(version: str):
    """
    Return the manifest of an immutable TSOTSA Food KG release.
    """
    manifest_path = get_release_file(version, "manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@router.get("/tsotsa/releases/{version}/stats")
def get_tsotsa_release_stats(version: str):
    """
    Return the statistics of an immutable TSOTSA Food KG release.
    """
    stats_path = get_release_file(version, "stats.json")
    return json.loads(stats_path.read_text(encoding="utf-8"))
