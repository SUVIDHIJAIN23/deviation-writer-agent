"""Graph — Build, compile, and routing functions."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.config import INPUT_SUFFICIENCY_CUTOFF_SCORE, MAX_PROBE_ROUND
from src.nodes.clarification import clarification_node
from src.nodes.drafting import (
    capa_draft_node, draft_assembly_node,
    impact_assessment_draft_node, rca_draft_node,
)
from src.nodes.finalize import finalize_node
from src.nodes.intake import intake_node
from src.rag.pipeline import rag_retrieval_node
from src.state import DeviationDataState, PhaseStatus


# =============================================================================
# Routing Functions
# =============================================================================
def route_after_intake(state: DeviationDataState) -> str:
    missing = state.get("missing", [])
    probe_round = state.get("probe_round", 0)
    confidence = state.get("confidence_score", 0)
    if missing:
        return "clarification"
    if confidence < INPUT_SUFFICIENCY_CUTOFF_SCORE and probe_round < MAX_PROBE_ROUND:
        return "clarification"
    return "rag_retrieval"


def route_after_clarification(state: DeviationDataState) -> str:
    if state.get("clarification_complete", False):
        return "rag_retrieval"
    return "intake"


def route_after_rca_review(state: DeviationDataState) -> str:
    if state.get("user_feedback") and state.get("revision_target") == "rca":
        return "rca_draft"
    return "impact_assessment"


def route_after_impact_review(state: DeviationDataState) -> str:
    if state.get("user_feedback") and state.get("revision_target") == "impact":
        return "impact_assessment"
    return "capa_draft"


def route_after_capa_evaluate(state: DeviationDataState) -> str:
    if state.get("user_feedback") and state.get("revision_target") == "capa":
        return "capa_draft"
    return "draft_assembly"


def route_after_assembly_review(state: DeviationDataState) -> str:
    feedback = state.get("user_feedback")
    target = state.get("revision_target")
    if feedback and target:
        if target == "rca":
            return "rca_draft"
        elif target == "impact":
            return "impact_assessment"
        elif target == "capa":
            return "capa_draft"
        elif target == "full":
            return "draft_assembly"
    return "finalize"


# =============================================================================
# Build & Compile
# =============================================================================
def build_deviation_graph():
    builder = StateGraph(DeviationDataState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarification", clarification_node)
    builder.add_node("rag_retrieval", rag_retrieval_node)
    builder.add_node("rca_draft", rca_draft_node)
    builder.add_node("impact_assessment", impact_assessment_draft_node)
    builder.add_node("capa_draft", capa_draft_node)
    builder.add_node("draft_assembly", draft_assembly_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake)
    builder.add_conditional_edges("clarification", route_after_clarification)
    builder.add_edge("rag_retrieval", "rca_draft")
    builder.add_conditional_edges("rca_draft", route_after_rca_review)
    builder.add_conditional_edges("impact_assessment", route_after_impact_review)
    builder.add_conditional_edges("capa_draft", route_after_capa_evaluate)
    builder.add_conditional_edges("draft_assembly", route_after_assembly_review)
    builder.add_edge("finalize", END)

    return builder


def create_deviation_agent():
    builder = build_deviation_graph()
    checkpointer = MemorySaver()
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["rca_draft", "impact_assessment", "capa_draft", "draft_assembly", "finalize"],
        interrupt_after=["clarification"],
    )


# =============================================================================
# Initial State Helper
# =============================================================================
def create_initial_state(user_message: str) -> dict:
    return {
        "messages": [HumanMessage(content=user_message)],
        "current_phase": PhaseStatus.INTAKE,
        "deviation_type": None, "product": None, "batch_number": None,
        "area": None, "site": None, "process_step": None,
        "event_description": None, "event_details": None,
        "missing": [], "probe_round": 0, "previous_questions": [],
        "confidence_score": 0, "noted_gaps": [], "clarification_complete": False,
        "retrieved_documents": [], "uploaded_paths": [], "scanned_documents": [],
        "formatted_context": None,
        "rca_draft": None, "impact_draft": None, "capa_draft": None, "full_draft": None,
        "user_feedback": None, "revision_target": None, "approved": False,
    }
