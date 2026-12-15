"""Configuration for the grounded TSOTSAGraph assistant experiments."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
DEFAULT_RELEASE_DIR = REPOSITORY_ROOT / "download" / "releases" / "v2.1.0"


def _path_from_env(name: str, default: Path) -> Path:
    """Resolve a path environment variable relative to the assistant module.

    Args:
        name: Name of the environment variable to read.
        default: Path returned when the variable is absent.

    Returns:
        An absolute path or a path rooted at the assistant module.
    """
    raw_value = os.getenv(name)
    if not raw_value:
        return default
    path = Path(raw_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class AssistantSettings:
    """Runtime and experiment settings for the assistant module."""

    server_name: str = "TSOTSAGraph Grounded QA"
    server_version: str = "0.2.0"
    host: str = "0.0.0.0"
    port: int = 8004

    release_version: str = "v2.1.0"
    graph_file: Path = DEFAULT_RELEASE_DIR / "tsotsa_food_kg_v2.1.0.ttl"
    manifest_file: Path = DEFAULT_RELEASE_DIR / "manifest.json"
    graph_format: str = "ttl"
    verify_release: bool = True

    benchmark_dir: Path = PROJECT_ROOT / "data" / "benchmark"
    runs_dir: Path = PROJECT_ROOT / "data" / "runs"
    feedback_file: Path = PROJECT_ROOT / "data" / "feedback.jsonl"
    conversations_file: Path = PROJECT_ROOT / "data" / "conversations.jsonl"

    default_top_k: int = 10
    max_evidence: int = 12

    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None
    qdrant_collection: str = "tsotsa-food-kg-v2-1-0"
    qdrant_prefer_grpc: bool = False
    qdrant_timeout: float = 60.0
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_revision: str = "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
    embedding_dimension: int = 1024
    embedding_device: str | None = None

    llm_endpoint: str = "http://127.0.0.1:8765/v1/chat/completions"
    llm_model: str = "Qwen/Qwen3-8B"
    llm_api_key: str | None = None
    llm_timeout: float = 120.0

    @classmethod
    def from_env(cls) -> "AssistantSettings":
        """Build settings from ``assistant/.env`` and process variables.

        Returns:
            A validated immutable settings object.
        """
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            server_name=os.getenv("ASSISTANT_SERVER_NAME", cls.server_name),
            server_version=os.getenv("ASSISTANT_SERVER_VERSION", cls.server_version),
            host=os.getenv("ASSISTANT_HOST", cls.host),
            port=int(os.getenv("ASSISTANT_PORT", str(cls.port))),
            release_version=os.getenv("ASSISTANT_RELEASE_VERSION", cls.release_version),
            graph_file=_path_from_env("ASSISTANT_GRAPH_FILE", cls.graph_file),
            manifest_file=_path_from_env("ASSISTANT_MANIFEST_FILE", cls.manifest_file),
            graph_format=os.getenv("ASSISTANT_GRAPH_FORMAT", cls.graph_format),
            verify_release=os.getenv("ASSISTANT_VERIFY_RELEASE", "true").casefold()
            in {"1", "true", "yes", "on"},
            benchmark_dir=_path_from_env("ASSISTANT_BENCHMARK_DIR", cls.benchmark_dir),
            runs_dir=_path_from_env("ASSISTANT_RUNS_DIR", cls.runs_dir),
            feedback_file=_path_from_env("ASSISTANT_FEEDBACK_FILE", cls.feedback_file),
            conversations_file=_path_from_env(
                "ASSISTANT_CONVERSATIONS_FILE", cls.conversations_file
            ),
            default_top_k=int(os.getenv("ASSISTANT_DEFAULT_TOP_K", str(cls.default_top_k))),
            max_evidence=int(os.getenv("ASSISTANT_MAX_EVIDENCE", str(cls.max_evidence))),
            qdrant_url=os.getenv("QDRANT_URL", cls.qdrant_url),
            qdrant_api_key=os.getenv("QDRANT_API_KEY") or None,
            qdrant_collection=os.getenv("QDRANT_COLLECTION", cls.qdrant_collection),
            qdrant_prefer_grpc=os.getenv("QDRANT_PREFER_GRPC", "false").casefold()
            in {"1", "true", "yes", "on"},
            qdrant_timeout=float(os.getenv("QDRANT_TIMEOUT", str(cls.qdrant_timeout))),
            embedding_model=os.getenv(
                "ASSISTANT_EMBEDDING_MODEL", cls.embedding_model
            ),
            embedding_revision=os.getenv(
                "ASSISTANT_EMBEDDING_REVISION", cls.embedding_revision
            ),
            embedding_dimension=int(
                os.getenv(
                    "ASSISTANT_EMBEDDING_DIMENSION",
                    str(cls.embedding_dimension),
                )
            ),
            embedding_device=os.getenv("ASSISTANT_EMBEDDING_DEVICE") or None,
            llm_endpoint=os.getenv("ASSISTANT_LLM_ENDPOINT", cls.llm_endpoint),
            llm_model=os.getenv("ASSISTANT_LLM_MODEL", cls.llm_model),
            llm_api_key=(
                os.getenv("ASSISTANT_LLM_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or None
            ),
            llm_timeout=float(
                os.getenv("ASSISTANT_LLM_TIMEOUT", str(cls.llm_timeout))
            ),
        )

    def redacted(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the configuration.

        Returns:
            Configuration values with filesystem paths converted to strings.
        """
        values = asdict(self)
        for key, value in values.items():
            if isinstance(value, Path):
                values[key] = str(value)
        if values["qdrant_api_key"]:
            values["qdrant_api_key"] = "***"
        if values["llm_api_key"]:
            values["llm_api_key"] = "***"
        return values


@lru_cache
def get_settings() -> AssistantSettings:
    """Return the process-wide cached assistant configuration.

    Returns:
        Settings loaded once from the environment.
    """
    return AssistantSettings.from_env()
