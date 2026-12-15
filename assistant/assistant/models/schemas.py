from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    conversation_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)


class ToolCallTrace(BaseModel):
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)
    output_summary: dict[str, Any] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    iri: str
    label: str
    kind: str | None = None
    facts: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    intent: str
    answer: str
    tool_trace: list[ToolCallTrace]
    evidence: list[EvidenceItem]


class FeedbackRequest(BaseModel):
    conversation_id: str
    message_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = None
    expected_answer: str | None = None


class FeedbackResponse(BaseModel):
    message: str
    feedback_id: str


class ToolDescription(BaseModel):
    name: str
    description: str


class QuestionCategory(StrEnum):
    """Supported grounded QA question families."""

    NUTRIENT_LOOKUP = "nutrient_lookup"
    NUTRIENT_COMPARISON = "nutrient_comparison"
    FOOD_COMPOSITION = "food_composition"
    INGREDIENT_RELATION = "ingredient_relation"
    GEOGRAPHIC_PROVENANCE = "geographic_provenance"
    CULTURAL_CONTEXT = "cultural_context"
    MULTI_HOP = "multi_hop"
    NUTRIENT_SYNONYM = "nutrient_synonym"
    NUTRIENT_SUBSET = "nutrient_subset"
    COMMON_NAME = "common_name"


class GoldAnswer(BaseModel):
    """Graph-verifiable reference answer for one benchmark question."""

    canonical: str | list[str] | float
    variants: list[str] = Field(default_factory=list)
    unit: str | None = None
    tolerance: float | None = Field(default=None, ge=0)
    entity_iris: list[str] = Field(default_factory=list)


class BenchmarkQuestion(BaseModel):
    """Versioned benchmark item with executable evidence and provenance."""

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]+$")
    question: str = Field(min_length=1)
    category: QuestionCategory
    difficulty: Literal["simple", "moderate", "complex"]
    origin: Literal["graph-derived", "expert-authored"]
    split: Literal["development", "test"]
    answer: GoldAnswer
    sparql: str = Field(min_length=1)
    supporting_triples: list[str] = Field(min_length=1)
    source_iris: list[str] = Field(min_length=1)
    food_iris: list[str] = Field(min_length=1)


class ExternalGoldAnswer(BaseModel):
    """Graph-relative gold answer for an independently authored question."""

    canonical: str | list[str] | float | dict[str, Any] | None
    unit: str | None = None
    entity_iris: list[str] = Field(default_factory=list)


class ExternalBenchmarkQuestion(BaseModel):
    """Independently authored question adjudicated against a frozen release."""

    id: str = Field(pattern=r"^external\.[a-f0-9]{16}$")
    question: str = Field(min_length=1)
    category: str = Field(min_length=1)
    difficulty: Literal["simple", "moderate", "complex"]
    origin: Literal["independent-human-authored"]
    split: Literal["development", "test"]
    status: Literal[
        "answerable",
        "partially_answerable",
        "unsupported",
        "ambiguous",
    ]
    expected_behavior: Literal["answer", "partial_answer", "abstain", "clarify"]
    answer: ExternalGoldAnswer
    supporting_triples: list[str] = Field(default_factory=list)
    source_iris: list[str] = Field(default_factory=list)
    food_iris: list[str] = Field(default_factory=list)
    food_mentions: list[str] = Field(default_factory=list)
    author_code: str = Field(min_length=1)
    language: str = Field(min_length=1)
    adjudicator_note: str = ""


class RobustnessCase(BaseModel):
    """Paired noisy variant of one answerable benchmark question."""

    id: str = Field(pattern=r"^robustness\.[a-f0-9]{16}$")
    source_question_id: str
    clean_question: str
    question: str
    perturbation_type: Literal[
        "entity_typo",
        "missing_space",
        "case_noise",
        "grammatical_noise",
    ]
    category: QuestionCategory
    split: Literal["test"] = "test"
    expected_behavior: Literal["answer"] = "answer"
    answer: GoldAnswer
    sparql: str
    supporting_triples: list[str]
    source_iris: list[str]
    food_iris: list[str]


class AbstentionCase(BaseModel):
    """Grounded challenge whose requested relation is absent from the graph."""

    id: str = Field(pattern=r"^abstention\.[a-f0-9]{16}$")
    question: str
    challenge_type: Literal["unsupported_relation"] = "unsupported_relation"
    split: Literal["test"] = "test"
    expected_behavior: Literal["abstain"] = "abstain"
    reason: str
    food_iris: list[str] = Field(min_length=1)
    source_iris: list[str] = Field(min_length=1)


class ReleaseResponse(BaseModel):
    """Integrity metadata for the graph backing an assistant run."""

    release_version: str
    graph_file: str
    manifest_file: str
    size_bytes: int
    sha256: str
    triple_count: int | None
