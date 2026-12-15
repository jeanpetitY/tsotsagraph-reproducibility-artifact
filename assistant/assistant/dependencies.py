from __future__ import annotations

from functools import lru_cache

from assistant.agent.resolver import EntityResolver
from assistant.agent.service import GroundedAssistantService
from assistant.agent.tools import GroundedTools
from assistant.benchmark.integrity import ReleaseIntegrity, verify_release_integrity
from assistant.config import get_settings
from assistant.kg.store import KnowledgeGraphStore
from assistant.memory.jsonl_store import JsonlStore


@lru_cache
def get_kg_store() -> KnowledgeGraphStore:
    """Load and cache the verified frozen TSOTSAGraph release."""
    settings = get_settings()
    if settings.verify_release:
        get_release_integrity()
    return KnowledgeGraphStore(
        graph_file=settings.graph_file,
        graph_format=settings.graph_format,
    )


@lru_cache
def get_agent_service() -> GroundedAssistantService:
    """Build and cache the deterministic grounded retrieval baseline."""
    settings = get_settings()
    kg = get_kg_store()
    resolver = EntityResolver(kg=kg)
    tools = GroundedTools(settings=settings, kg=kg, resolver=resolver)
    return GroundedAssistantService(
        settings=settings,
        tools=tools,
        conversation_store=JsonlStore(settings.conversations_file),
    )


def get_feedback_store() -> JsonlStore:
    """Return the append-only human feedback store."""
    return JsonlStore(get_settings().feedback_file)


@lru_cache
def get_release_integrity() -> ReleaseIntegrity:
    """Verify and cache release version, file size, and SHA-256 checksum."""
    settings = get_settings()
    return verify_release_integrity(
        graph_file=settings.graph_file,
        manifest_file=settings.manifest_file,
        expected_version=settings.release_version,
    )
