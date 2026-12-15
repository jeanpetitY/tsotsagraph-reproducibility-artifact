from __future__ import annotations

from fastapi import APIRouter, Depends

from assistant.agent.service import GroundedAssistantService
from assistant.agent.tools import TOOL_DESCRIPTIONS
from assistant.benchmark.integrity import ReleaseIntegrity
from assistant.dependencies import (
    get_agent_service,
    get_feedback_store,
    get_release_integrity,
)
from assistant.memory.jsonl_store import JsonlStore
from assistant.models.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    ReleaseResponse,
    ToolDescription,
)


router = APIRouter(prefix="/assistant", tags=["Grounded QA"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    service: GroundedAssistantService = Depends(get_agent_service),
) -> ChatResponse:
    """Run the deterministic graph-retrieval baseline for one question."""
    result = service.chat(
        query=request.query,
        conversation_id=request.conversation_id,
        top_k=request.top_k,
    )
    return ChatResponse(
        conversation_id=result.conversation_id,
        message_id=result.message_id,
        intent=result.intent,
        answer=result.answer,
        tool_trace=result.tool_trace,
        evidence=result.evidence,
    )


@router.get("/tools", response_model=list[ToolDescription])
def tools() -> list[ToolDescription]:
    """List retrieval operations available to grounded runs."""
    return [ToolDescription(**item) for item in TOOL_DESCRIPTIONS]


@router.post("/feedback", response_model=FeedbackResponse)
def feedback(
    request: FeedbackRequest,
    store: JsonlStore = Depends(get_feedback_store),
) -> FeedbackResponse:
    """Store a human assessment of an assistant response."""
    record = store.append(request.model_dump())
    return FeedbackResponse(
        message="Feedback stored successfully.",
        feedback_id=record["id"],
    )


@router.get("/release", response_model=ReleaseResponse)
def release(
    integrity: ReleaseIntegrity = Depends(get_release_integrity),
) -> ReleaseResponse:
    """Return the verified immutable graph identity used by the API."""
    return ReleaseResponse(**integrity.as_dict())
