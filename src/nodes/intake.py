"""Intake Node — Extract structured fields from user's deviation description."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.config import REQUIRED_FIELDS, ModelRegistry
from src.prompts import INTAKE_PROMPT
from src.state import DeviationDataState, DeviationDataStructure, PhaseStatus


def intake_node(state: DeviationDataState, config: RunnableConfig) -> dict:

    llm = ModelRegistry.get(config=config, task="extraction")

    human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_input = human_messages[-1].content

    messages = [
        SystemMessage(content=INTAKE_PROMPT),
        HumanMessage(content=f"Extract deviation fields from:\n\n{user_input}"),
    ]

    extracted: DeviationDataStructure = llm.with_structured_output(DeviationDataStructure).invoke(messages)
    extracted_dict = extracted.model_dump()

    merged = {}
    for field_name in DeviationDataStructure.model_fields:
        new_val = extracted_dict.get(field_name)
        old_val = state.get(field_name)

        if field_name == "event_details":
            if old_val and new_val:
                merged[field_name] = f"{old_val} | {new_val}"
            else:
                merged[field_name] = old_val or new_val
        else:
            merged[field_name] = old_val if old_val is not None else new_val

    missing = [f for f in REQUIRED_FIELDS if merged.get(f) is None]

    return {
        "current_phase": PhaseStatus.INTAKE,
        **merged,
        "missing": missing,
    }
