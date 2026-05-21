"""Clarification Node — Bounded multi-turn probing for event details."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.config import INPUT_SUFFICIENCY_CUTOFF_SCORE, MAX_PROBE_ROUND, ModelRegistry
from src.prompts import CLARIFICATION_MESSAGE_PROMPT, DETAIL_ASSESSMENT_PROMPT, MOVING_FORWARD_NOTE
from src.state import DeviationDataState, DeviationDataStructure, DetailedAssessment, PhaseStatus


def _extract_ai_content(response) -> str:
    """Handle Gemini's list-format content."""
    content = response.content
    if isinstance(content, list):
        return content[0].get("text", "") if content else ""
    return content


def clarification_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="extraction")

    missing = state.get("missing", [])
    probe_round = state.get("probe_round", 0)
    previous_questions = state.get("previous_questions", [])

    # Collected summary
    collected = {
        f: state.get(f)
        for f in DeviationDataStructure.model_fields
        if state.get(f) is not None
    }
    collected_summary = "\n".join(f"{k}: {v}" for k, v in collected.items()) or "Nothing yet"
    prev_q_text = "\n".join(f"- {q}" for q in previous_questions) or "Nothing yet"

    # Assess detail quality
    assessment = None
    if state.get("event_description") not in missing:
        assessment_messages = [
            SystemMessage(content=DETAIL_ASSESSMENT_PROMPT.format(
                collected_summary=collected_summary,
                previous_questions=prev_q_text,
            )),
            HumanMessage(content=f"Assess the sufficiency of these collected details:\n\n{collected_summary}"),
        ]
        assessment: DetailedAssessment = llm.with_structured_output(DetailedAssessment).invoke(assessment_messages)

    score = assessment.confidence_score if assessment else 0

    # Case 1: Sufficient and no missing → done
    if score >= INPUT_SUFFICIENCY_CUTOFF_SCORE and not missing:
        return {
            "confidence_score": score,
            "noted_gaps": [],
            "current_phase": PhaseStatus.CLARIFICATION,
            "clarification_complete": True,
        }

    # Case 2: Hit probe cap with no missing required fields → proceed with gaps
    if not missing and probe_round >= MAX_PROBE_ROUND:
        gaps = assessment.critical_gaps if assessment else []
        note = MOVING_FORWARD_NOTE.format(
            gaps="\n".join(f"  - {g}" for g in gaps) or "  - None identified"
        )
        return {
            "confidence_score": score,
            "messages": [AIMessage(content=note)],
            "noted_gaps": gaps,
            "current_phase": PhaseStatus.CLARIFICATION,
            "clarification_complete": True,
        }

    # Case 3: Need more info → compose clarification question
    follow_up_questions = assessment.follow_up_questions if assessment else []
    detail_reasoning = assessment.reasoning if assessment else "No assessment yet"

    compose_messages = [
        SystemMessage(content=CLARIFICATION_MESSAGE_PROMPT.format(
            probe_round=probe_round + 1,
            max_rounds=MAX_PROBE_ROUND,
            missing=", ".join(missing) if missing else "None",
            score=score,
            detail_reasoning=detail_reasoning,
            follow_up_questions="\n".join(f"- {q}" for q in follow_up_questions) or "None",
            collected_summary=collected_summary,
        )),
        HumanMessage(content="Compose the clarification response now"),
    ]

    ai_response = llm.invoke(compose_messages)
    updated_questions = previous_questions + follow_up_questions

    return {
        "current_phase": PhaseStatus.CLARIFICATION,
        "messages": [AIMessage(content=_extract_ai_content(ai_response))],
        "probe_round": probe_round + 1,
        "previous_questions": updated_questions,
        "confidence_score": score,
        "clarification_complete": False,
    }
