import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY_ROOT = PROJECT_ROOT.parent

DEFAULT_TSOTSA_GRAPH_FILE = REPOSITORY_ROOT / "download" / "data" / "food_graph.ttl"
DEFAULT_FOODON_REPO = PROJECT_ROOT / "source" / "foodon"
DEFAULT_FOODON_ONTOLOGY_FILE = DEFAULT_FOODON_REPO / "foodon.owl"
DEFAULT_FOODON_SYNONYMS_FILE = DEFAULT_FOODON_REPO / "foodon-synonyms.tsv"

DEFAULT_FDC_NUTRIENTS_FILE = PROJECT_ROOT / "source" / "fdc" / "nutrients.csv"
DEFAULT_FDC_RELEASE_FILE = (
    PROJECT_ROOT
    / "source"
    / "fdc"
    / "releases"
    / "FoodData_Central_foundation_food_csv_2026-04-30.zip"
)
DEFAULT_FDC_DOWNLOAD_DIR = PROJECT_ROOT / "source" / "fdc" / "fdc_downloads"

DEFAULT_FOODKG_REPO = REPOSITORY_ROOT.parent / "foodkg.github.io"
DEFAULT_FOODKG_ENDPOINT = "https://inciteprojects.idea.rpi.edu/foodkg/namespace/kb"
DEFAULT_FOODKG_TERMS_FILE = PROJECT_ROOT / "source" / "foodkg" / "foodkg_terms.jsonl"
DEFAULT_FOODKG_CONTEXT_FILE = PROJECT_ROOT / "source" / "foodkg" / "foodkg_context.jsonl"

DEFAULT_CHEBI_ONTOLOGY_FILE = PROJECT_ROOT / "source" / "chebi" / "chebi.owl"
DEFAULT_CHEBI_TERMS_FILE = PROJECT_ROOT / "source" / "chebi" / "chebi_terms.jsonl"
DEFAULT_CHEBI_CONTEXT_FILE = PROJECT_ROOT / "source" / "chebi" / "chebi_context.jsonl"
DEFAULT_CHEBI_DOWNLOAD_URL = "http://purl.obolibrary.org/obo/chebi.owl"

DEFAULT_NCIT_ONTOLOGY_FILE = PROJECT_ROOT / "source" / "ncit" / "ncit.owl"
DEFAULT_NCIT_TERMS_FILE = PROJECT_ROOT / "source" / "ncit" / "ncit_terms.jsonl"
DEFAULT_NCIT_CONTEXT_FILE = PROJECT_ROOT / "source" / "ncit" / "ncit_context.jsonl"
DEFAULT_NCIT_DOWNLOAD_URL = "http://purl.obolibrary.org/obo/ncit.owl"

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data"


def _path_from_env(name: str, default: Path) -> Path:
    """Resolve a path from an environment variable.

    Role:
        Interpret absolute paths as-is and relative paths as paths inside the
        alignment module directory.

    Args:
        name: Environment variable name to read.
        default: Fallback path used when the variable is unset or empty.

    Returns:
        Resolved ``Path`` object.
    """
    raw_value = os.getenv(name)
    if not raw_value:
        return default

    path = Path(raw_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class AlignmentSettings:
    """Runtime settings for local TSOTSA alignment workflows."""

    tsotsa_graph_file: Path = DEFAULT_TSOTSA_GRAPH_FILE
    tsotsa_graph_format: str = "ttl"
    foodon_repo: Path = DEFAULT_FOODON_REPO
    foodon_ontology_file: Path = DEFAULT_FOODON_ONTOLOGY_FILE
    foodon_synonyms_file: Path = DEFAULT_FOODON_SYNONYMS_FILE
    fdc_nutrients_file: Path = DEFAULT_FDC_NUTRIENTS_FILE
    fdc_download_source: str | None = str(DEFAULT_FDC_RELEASE_FILE)
    fdc_download_dir: Path = DEFAULT_FDC_DOWNLOAD_DIR
    foodkg_repo: Path = DEFAULT_FOODKG_REPO
    foodkg_endpoint: str = DEFAULT_FOODKG_ENDPOINT
    foodkg_terms_file: Path = DEFAULT_FOODKG_TERMS_FILE
    foodkg_context_file: Path = DEFAULT_FOODKG_CONTEXT_FILE
    chebi_ontology_file: Path = DEFAULT_CHEBI_ONTOLOGY_FILE
    chebi_terms_file: Path = DEFAULT_CHEBI_TERMS_FILE
    chebi_context_file: Path = DEFAULT_CHEBI_CONTEXT_FILE
    chebi_download_url: str = DEFAULT_CHEBI_DOWNLOAD_URL
    ncit_ontology_file: Path = DEFAULT_NCIT_ONTOLOGY_FILE
    ncit_terms_file: Path = DEFAULT_NCIT_TERMS_FILE
    ncit_context_file: Path = DEFAULT_NCIT_CONTEXT_FILE
    ncit_download_url: str = DEFAULT_NCIT_DOWNLOAD_URL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    min_lexical_score: int = 90
    candidate_limit: int = 5

    @classmethod
    def from_env(cls) -> "AlignmentSettings":
        """Build runtime settings from ``alignment/.env`` and the environment.

        Role:
            Centralize all file paths, endpoints, matching thresholds, and
            output locations used by the alignment CLI.

        Returns:
            Fully populated immutable ``AlignmentSettings`` instance.
        """
        load_dotenv(PROJECT_ROOT / ".env")

        return cls(
            tsotsa_graph_file=_path_from_env(
                "ALIGNMENT_TSOTSA_GRAPH_FILE",
                cls.tsotsa_graph_file,
            ),
            tsotsa_graph_format=os.getenv(
                "ALIGNMENT_TSOTSA_GRAPH_FORMAT",
                cls.tsotsa_graph_format,
            ),
            foodon_repo=_path_from_env("ALIGNMENT_FOODON_REPO", cls.foodon_repo),
            foodon_ontology_file=_path_from_env(
                "ALIGNMENT_FOODON_ONTOLOGY_FILE",
                cls.foodon_ontology_file,
            ),
            foodon_synonyms_file=_path_from_env(
                "ALIGNMENT_FOODON_SYNONYMS_FILE",
                cls.foodon_synonyms_file,
            ),
            fdc_nutrients_file=_path_from_env(
                "ALIGNMENT_FDC_NUTRIENTS_FILE",
                cls.fdc_nutrients_file,
            ),
            fdc_download_source=(
                os.getenv("ALIGNMENT_FDC_DOWNLOAD_SOURCE")
                or cls.fdc_download_source
            ),
            fdc_download_dir=_path_from_env(
                "ALIGNMENT_FDC_DOWNLOAD_DIR",
                cls.fdc_download_dir,
            ),
            foodkg_repo=_path_from_env("ALIGNMENT_FOODKG_REPO", cls.foodkg_repo),
            foodkg_endpoint=os.getenv(
                "ALIGNMENT_FOODKG_ENDPOINT",
                cls.foodkg_endpoint,
            ),
            foodkg_terms_file=_path_from_env(
                "ALIGNMENT_FOODKG_TERMS_FILE",
                cls.foodkg_terms_file,
            ),
            foodkg_context_file=_path_from_env(
                "ALIGNMENT_FOODKG_CONTEXT_FILE",
                cls.foodkg_context_file,
            ),
            chebi_ontology_file=_path_from_env(
                "ALIGNMENT_CHEBI_ONTOLOGY_FILE",
                cls.chebi_ontology_file,
            ),
            chebi_terms_file=_path_from_env(
                "ALIGNMENT_CHEBI_TERMS_FILE",
                cls.chebi_terms_file,
            ),
            chebi_context_file=_path_from_env(
                "ALIGNMENT_CHEBI_CONTEXT_FILE",
                cls.chebi_context_file,
            ),
            chebi_download_url=os.getenv(
                "ALIGNMENT_CHEBI_DOWNLOAD_URL",
                cls.chebi_download_url,
            ),
            ncit_ontology_file=_path_from_env(
                "ALIGNMENT_NCIT_ONTOLOGY_FILE",
                cls.ncit_ontology_file,
            ),
            ncit_terms_file=_path_from_env(
                "ALIGNMENT_NCIT_TERMS_FILE",
                cls.ncit_terms_file,
            ),
            ncit_context_file=_path_from_env(
                "ALIGNMENT_NCIT_CONTEXT_FILE",
                cls.ncit_context_file,
            ),
            ncit_download_url=os.getenv(
                "ALIGNMENT_NCIT_DOWNLOAD_URL",
                cls.ncit_download_url,
            ),
            output_dir=_path_from_env("ALIGNMENT_OUTPUT_DIR", cls.output_dir),
            min_lexical_score=int(
                os.getenv("ALIGNMENT_MIN_LEXICAL_SCORE", str(cls.min_lexical_score))
            ),
            candidate_limit=int(
                os.getenv("ALIGNMENT_CANDIDATE_LIMIT", str(cls.candidate_limit))
            ),
        )

    def redacted(self) -> dict[str, Any]:
        """Return settings as JSON-safe values for CLI display.

        Role:
            Convert ``Path`` objects to strings so configuration can be printed
            with ``json.dumps``.

        Returns:
            Dictionary representation of the current settings.
        """
        values = asdict(self)
        for key, value in values.items():
            if isinstance(value, Path):
                values[key] = str(value)
        return values


@lru_cache
def get_settings() -> AlignmentSettings:
    """Return cached runtime settings.

    Role:
        Avoid re-reading ``.env`` and re-resolving paths for every CLI branch.

    Returns:
        Cached ``AlignmentSettings`` instance.
    """
    return AlignmentSettings.from_env()
