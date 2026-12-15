import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent

DEFAULT_RELEASE_DIR = REPOSITORY_ROOT / "download" / "releases" / "v2.1.0"
DEFAULT_GRAPH_FILE = DEFAULT_RELEASE_DIR / "tsotsa_food_kg_v2.1.0.ttl"
DEFAULT_RELEASE_MANIFEST_FILE = DEFAULT_RELEASE_DIR / "manifest.json"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MANIFEST_FILE = DEFAULT_DATA_DIR / "qdrant_indexation_manifest.json"


def _path_from_env(name: str, default: Path) -> Path:
    raw_value = os.getenv(name)
    if not raw_value:
        return default

    path = Path(raw_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class IndexationSettings:
    release_version: str = "v2.1.0"
    graph_file: Path = DEFAULT_GRAPH_FILE
    graph_format: str = "ttl"
    release_manifest_file: Path = DEFAULT_RELEASE_MANIFEST_FILE
    manifest_file: Path = DEFAULT_MANIFEST_FILE

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "tsotsa-food-kg-v2-1-0"
    qdrant_distance: str = "cosine"
    qdrant_indexing_threshold: int = 1000
    qdrant_prefer_grpc: bool = False
    qdrant_timeout: float = 60.0

    embedding_provider: str = "local"
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_revision: str | None = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
    embedding_dimension: int = 1024
    embedding_device: str | None = None

    upsert_batch_size: int = 100
    query_top_k: int = 10

    @classmethod
    def from_env(cls) -> "IndexationSettings":
        load_dotenv(PROJECT_ROOT / ".env")

        return cls(
            release_version=os.getenv(
                "INDEXATION_RELEASE_VERSION", cls.release_version
            ),
            graph_file=_path_from_env("INDEXATION_GRAPH_FILE", cls.graph_file),
            graph_format=os.getenv("INDEXATION_GRAPH_FORMAT", cls.graph_format),
            release_manifest_file=_path_from_env(
                "INDEXATION_RELEASE_MANIFEST_FILE", cls.release_manifest_file
            ),
            manifest_file=_path_from_env("INDEXATION_MANIFEST_FILE", cls.manifest_file),
            qdrant_url=os.getenv("QDRANT_URL", cls.qdrant_url),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            qdrant_collection=os.getenv(
                "QDRANT_COLLECTION", cls.qdrant_collection
            ),
            qdrant_distance=os.getenv("QDRANT_DISTANCE", cls.qdrant_distance),
            qdrant_indexing_threshold=int(
                os.getenv(
                    "QDRANT_INDEXING_THRESHOLD",
                    str(cls.qdrant_indexing_threshold),
                )
            ),
            qdrant_prefer_grpc=os.getenv("QDRANT_PREFER_GRPC", "false").casefold()
            in {"1", "true", "yes", "on"},
            qdrant_timeout=float(
                os.getenv("QDRANT_TIMEOUT", str(cls.qdrant_timeout))
            ),
            embedding_provider=os.getenv(
                "INDEXATION_EMBEDDING_PROVIDER", cls.embedding_provider
            ),
            embedding_model=os.getenv("INDEXATION_EMBEDDING_MODEL", cls.embedding_model),
            embedding_revision=os.getenv("INDEXATION_EMBEDDING_REVISION")
            or cls.embedding_revision,
            embedding_dimension=int(
                os.getenv("INDEXATION_EMBEDDING_DIMENSION", str(cls.embedding_dimension))
            ),
            embedding_device=os.getenv("INDEXATION_EMBEDDING_DEVICE") or None,
            upsert_batch_size=int(
                os.getenv("INDEXATION_UPSERT_BATCH_SIZE", str(cls.upsert_batch_size))
            ),
            query_top_k=int(os.getenv("INDEXATION_QUERY_TOP_K", str(cls.query_top_k))),
        )

    def redacted(self) -> dict[str, Any]:
        values = asdict(self)
        values["graph_file"] = str(self.graph_file)
        values["release_manifest_file"] = str(self.release_manifest_file)
        values["manifest_file"] = str(self.manifest_file)
        if values["qdrant_api_key"]:
            values["qdrant_api_key"] = "***"
        return values


@lru_cache
def get_settings() -> IndexationSettings:
    return IndexationSettings.from_env()
