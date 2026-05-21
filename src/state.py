"""
State Schema — Pydantic validation models, graph state, and phase tracking.
"""

from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field


# =============================================================================
# Pydantic Schemas
# =============================================================================
class DeviationDataStructure(BaseModel):
    """Structured fields that LLM extracts from the user's query."""

    deviation_type: str | None = Field(default=None, description="minor, major, critical")
    product: str | None = Field(default=None, description="Product Code: example, ABC1010, FP0007")
    batch_number: str | None = Field(default=None, description="Batch ID: example, 1010456")
    area: str | None = Field(default=None, description="Area/Equipment where this incident took place, example, AR-101")
    site: str | None = Field(default=None, description="Site/Plant where this incident happened")
    process_step: str | None = Field(default=None, description="Step of the batch record, cleaning record, testing SOP, etc. that was deviated from")
    event_description: str | None = Field(default=None, description="Description of the event which is under investigation")
    event_details: str | None = Field(default=None, description="Details of the issue")


class DetailedAssessment(BaseModel):
    """LLM's judgment on event detail quality."""

    confidence_score: int = Field(
        ge=0, le=10,
        description="How confident are you that these details are sufficient "
        "to draft a meaningful root cause investigation? 0=nothing useful, 10=comprehensive.",
    )
    reasoning: str = Field(description="Brief explanation of the score — what do we have, what's missing?")
    critical_gaps: list[str] = Field(
        default_factory=list,
        description="Specific pieces of missing information that would most improve the investigation. "
        "Ordered by importance. Do NOT repeat information already provided.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="2-4 targeted questions to ask the user, derived from the critical gaps. "
        "Each question should be specific enough that the user can answer in one sentence. "
        "Do NOT ask about information already provided in the collected fields.",
    )


# =============================================================================
# Phase Enum
# =============================================================================
class PhaseStatus(str, Enum):
    INTAKE = "intake"
    CLARIFICATION = "clarification"
    RAG_RETRIEVAL = "rag_retrieval"
    DOC_READING = "doc_reading"
    RCA_DRAFT = "rca_draft"
    IMPACT_ASSESSMENT = "impact_assessment"
    CAPA_DRAFT = "capa_draft"
    DRAFT_ASSEMBLY = "draft_assembly"
    FINALIZE = "finalize"


# =============================================================================
# Graph State
# =============================================================================
class DeviationDataState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    current_phase: PhaseStatus

    # Deviation fields
    deviation_type: str | None
    product: str | None
    batch_number: str | None
    area: str | None
    site: str | None
    process_step: str | None
    event_description: str | None
    event_details: str | None

    # Clarification tracking
    missing: list[str]
    confidence_score: int
    noted_gaps: list[str]
    probe_round: int
    previous_questions: list[str]
    clarification_complete: bool

    # RAG
    retrieved_documents: Annotated[list[dict[str, Any]], operator.add]
    formatted_context: str | None

    # Scanned documents
    uploaded_paths: list[str]
    scanned_documents: Annotated[list[str], operator.add]

    # Drafts
    rca_draft: str | None
    impact_draft: str | None
    capa_draft: str | None
    full_draft: str | None

    # Human feedback
    user_feedback: str | None
    revision_target: str | None
    approved: bool
