"""Drafting Nodes — RCA, Impact Assessment, CAPA, and Draft Assembly."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.config import ModelRegistry
from src.prompts import (
    ASSEMBLY_HUMAN_MESSAGE, ASSEMBLY_REVISION_PROMPT, ASSEMBLY_SYSTEM_PROMPT,
    CAPA_HUMAN_MESSAGE, CAPA_REVISION_PROMPT, CAPA_SYSTEM_PROMPT,
    IMPACT_HUMAN_MESSAGE, IMPACT_REVISION_PROMPT, IMPACT_SYSTEM_PROMPT,
    RCA_HUMAN_MESSAGE, RCA_REVISION_PROMPT, RCA_SYSTEM_PROMPT,
)
from src.state import DeviationDataState, PhaseStatus


def _extract_content(response) -> str:
    """Handle Gemini's list-format content."""
    content = response.content
    if isinstance(content, list):
        return content[0].get("text", "") if content else ""
    return content


def _get_common_context(state: dict) -> dict:
    """Extract common fields used across all drafting prompts."""
    return {
        "deviation_type": state.get("deviation_type", "N/A"),
        "product": state.get("product", "N/A"),
        "batch_number": state.get("batch_number", "N/A"),
        "site": state.get("site", "N/A"),
        "area": state.get("area", "N/A"),
        "process_step": state.get("process_step", "N/A"),
        "event_description": state.get("event_description", "N/A"),
        "event_details": state.get("event_details", "N/A"),
    }


# =============================================================================
# RCA
# =============================================================================
def rca_draft_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="drafting")
    is_revision = state.get("revision_target") == "rca" and state.get("user_feedback")

    noted_gaps = state.get("noted_gaps", [])
    gaps_text = "\n".join(f"  - {g}" for g in noted_gaps) if noted_gaps else "None identified."
    rag_context = state.get("formatted_context", "No historical context retrieved.")

    if is_revision:
        messages = [
            SystemMessage(content=RCA_REVISION_PROMPT.format(
                current_draft=state.get("rca_draft", ""),
                feedback=state["user_feedback"],
            )),
            HumanMessage(content="Revise the Root Cause Analysis draft now."),
        ]
    else:
        messages = [
            SystemMessage(content=RCA_SYSTEM_PROMPT.format(noted_gaps=gaps_text, rag_context=rag_context)),
            HumanMessage(content=RCA_HUMAN_MESSAGE.format(**_get_common_context(state))),
        ]

    response = llm.invoke(messages)
    return {
        "current_phase": PhaseStatus.RCA_DRAFT,
        "rca_draft": _extract_content(response),
        "user_feedback": None,
        "revision_target": None,
        "messages": [AIMessage(content="Here is the Root Cause Analysis draft for your review.")],
    }


# =============================================================================
# IMPACT ASSESSMENT
# =============================================================================
def impact_assessment_draft_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="drafting")
    is_revision = state.get("revision_target") == "impact" and state.get("user_feedback")

    noted_gaps = state.get("noted_gaps", [])
    gaps_text = "\n".join(f"  - {g}" for g in noted_gaps) if noted_gaps else "None identified."
    rag_context = state.get("formatted_context", "No historical context retrieved.")

    if is_revision:
        messages = [
            SystemMessage(content=IMPACT_REVISION_PROMPT.format(
                rca_draft=state.get("rca_draft", "RCA not yet drafted."),
                current_draft=state.get("impact_draft", ""),
                feedback=state["user_feedback"],
            )),
            HumanMessage(content="Revise the Impact Assessment draft now."),
        ]
    else:
        messages = [
            SystemMessage(content=IMPACT_SYSTEM_PROMPT.format(
                rca_draft=state.get("rca_draft", "RCA not yet drafted."),
                noted_gaps=gaps_text,
                rag_context=rag_context,
            )),
            HumanMessage(content=IMPACT_HUMAN_MESSAGE.format(**_get_common_context(state))),
        ]

    response = llm.invoke(messages)
    return {
        "current_phase": PhaseStatus.IMPACT_ASSESSMENT,
        "impact_draft": _extract_content(response),
        "user_feedback": None,
        "revision_target": None,
        "messages": [AIMessage(content="Here is the Impact Assessment draft for your review.")],
    }


# =============================================================================
# CAPA
# =============================================================================
def capa_draft_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="drafting")
    is_revision = state.get("revision_target") == "capa" and state.get("user_feedback")

    rag_context = state.get("formatted_context", "No historical context retrieved.")

    if is_revision:
        messages = [
            SystemMessage(content=CAPA_REVISION_PROMPT.format(
                rca_draft=state.get("rca_draft", "RCA not yet drafted."),
                impact_draft=state.get("impact_draft", "Impact assessment not yet drafted."),
                current_draft=state.get("capa_draft", ""),
                feedback=state["user_feedback"],
            )),
            HumanMessage(content="Revise the CAPA draft now."),
        ]
    else:
        messages = [
            SystemMessage(content=CAPA_SYSTEM_PROMPT.format(
                rca_draft=state.get("rca_draft", "RCA not yet drafted."),
                impact_draft=state.get("impact_draft", "Impact assessment not yet drafted."),
                rag_context=rag_context,
            )),
            HumanMessage(content=CAPA_HUMAN_MESSAGE.format(**_get_common_context(state))),
        ]

    response = llm.invoke(messages)
    return {
        "current_phase": PhaseStatus.CAPA_DRAFT,
        "capa_draft": _extract_content(response),
        "user_feedback": None,
        "revision_target": None,
        "messages": [AIMessage(content="Here is the CAPA draft for your review.")],
    }


# =============================================================================
# DRAFT ASSEMBLY
# =============================================================================
def draft_assembly_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="drafting")
    is_revision = (
        state.get("user_feedback")
        and state.get("revision_target") in ("full", "rca", "impact", "capa")
    )

    if is_revision:
        messages = [
            SystemMessage(content=ASSEMBLY_REVISION_PROMPT.format(
                current_draft=state.get("full_draft", ""),
                feedback=state["user_feedback"],
            )),
            HumanMessage(content="Revise the assembled report now."),
        ]
    else:
        retrieved = state.get("retrieved_documents", [])
        referenced_prs = ", ".join(
            sorted(set(d.get("pr_id", "") for d in retrieved if d.get("pr_id")))
        ) or "None"

        messages = [
            SystemMessage(content=ASSEMBLY_SYSTEM_PROMPT),
            HumanMessage(content=ASSEMBLY_HUMAN_MESSAGE.format(
                **_get_common_context(state),
                rca_draft=state.get("rca_draft", "Not drafted."),
                impact_draft=state.get("impact_draft", "Not drafted."),
                capa_draft=state.get("capa_draft", "Not drafted."),
                referenced_prs=referenced_prs,
                rag_context=state.get("formatted_context", "N/A"),
            )),
        ]

    response = llm.invoke(messages)
    return {
        "current_phase": PhaseStatus.DRAFT_ASSEMBLY,
        "full_draft": _extract_content(response),
        "user_feedback": None,
        "revision_target": None,
        "messages": [AIMessage(content="Here is the assembled deviation report for your final review.")],
    }
