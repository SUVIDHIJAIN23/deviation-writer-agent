"""
Deviation Writer Agent — CLI Entry Point
==========================================
Usage:
    python main.py
"""

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from src.config import DEFAULT_CONFIG, MAX_PROBE_ROUND
from src.graph import create_deviation_agent, create_initial_state
from src.state import DeviationDataStructure, PhaseStatus

load_dotenv()


def extract_ai_text(msg) -> str:
    content = msg.content
    if isinstance(content, list):
        return content[0].get("text", "") if content else ""
    return content


def run():
    graph = create_deviation_agent()
    config = DEFAULT_CONFIG.copy()

    print("=" * 60)
    print("DEVIATION WRITER AGENT")
    print("=" * 60)
    print("Describe a deviation. Type 'quit' to exit.\n")

    user_input = input("You: ").strip()
    if user_input.lower() == "quit":
        return

    result = graph.invoke(create_initial_state(user_input), config)

    while True:
        phase = result.get("current_phase")
        print(f"\n{'=' * 60}")
        print(f"Phase: {phase}")
        print(f"{'=' * 60}")

        if phase == PhaseStatus.FINALIZE:
            print("\n✅ Deviation report finalized!")
            ai_msgs = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
            if ai_msgs:
                print(f"   {extract_ai_text(ai_msgs[-1])}")
            break

        if phase == PhaseStatus.INTAKE:
            print("\nExtracted fields:")
            for f in DeviationDataStructure.model_fields:
                val = result.get(f)
                print(f"  {'✓' if val else '✗'} {f}: {val or '—'}")
            missing = result.get("missing", [])
            if missing:
                print(f"\nMissing required: {missing}")
            print(f"Confidence: {result.get('confidence_score', 0)}/10")
            print(f"Probe round: {result.get('probe_round', 0)}/{MAX_PROBE_ROUND}")

        if phase == PhaseStatus.CLARIFICATION:
            ai_msgs = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
            if ai_msgs:
                print(f"\nAgent: {extract_ai_text(ai_msgs[-1])}")

        if phase == PhaseStatus.RAG_RETRIEVAL:
            retrieved = result.get("retrieved_documents", [])
            print(f"\nRetrieved {len(retrieved)} chunks from "
                  f"{len(set(d.get('pr_id') for d in retrieved))} deviations")

        if phase == PhaseStatus.RCA_DRAFT:
            print("\n--- Root Cause Analysis Draft ---")
            print(result.get("rca_draft", "No draft available"))

        if phase == PhaseStatus.IMPACT_ASSESSMENT:
            print("\n--- Impact Assessment Draft ---")
            print(result.get("impact_draft", "No draft available"))

        if phase == PhaseStatus.CAPA_DRAFT:
            print("\n--- CAPA Draft ---")
            print(result.get("capa_draft", "No draft available"))

        if phase == PhaseStatus.DRAFT_ASSEMBLY:
            print("\n--- Full Deviation Report ---")
            draft = result.get("full_draft", "No draft available")
            if draft and len(draft) > 2000:
                print(draft[:2000])
                print(f"\n... [{len(draft) - 2000} more characters]")
            else:
                print(draft)

        # User input
        print("\nOptions: [enter]=approve  [text]=feedback  rca:/impact:/capa:/full:=revise  quit=exit\n")
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break

        revision_target = None
        feedback = None

        if user_input == "":
            pass
        elif user_input.lower().startswith("rca:"):
            revision_target, feedback = "rca", user_input[4:].strip()
        elif user_input.lower().startswith("impact:"):
            revision_target, feedback = "impact", user_input[7:].strip()
        elif user_input.lower().startswith("capa:"):
            revision_target, feedback = "capa", user_input[5:].strip()
        elif user_input.lower().startswith("full:"):
            revision_target, feedback = "full", user_input[5:].strip()
        else:
            feedback = user_input

        update = {"messages": [HumanMessage(content=user_input if user_input else "approved")]}
        if feedback:
            update["user_feedback"] = feedback
        if revision_target:
            update["revision_target"] = revision_target

        graph.update_state(config, update)
        result = graph.invoke(None, config)

    # Summary
    print("\n" + "=" * 60)
    print("FINAL STATE")
    print("=" * 60)
    for f in DeviationDataStructure.model_fields:
        print(f"  {f}: {result.get(f, '—')}")
    print(f"  confidence: {result.get('confidence_score', 0)}/10")
    print(f"  approved: {result.get('approved', False)}")


if __name__ == "__main__":
    run()
