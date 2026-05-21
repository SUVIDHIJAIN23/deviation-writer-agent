"""
Deviation Writer — Streamlit Frontend
=======================================
A professional chat-based interface for the deviation writer agent.

Run: streamlit run app.py

Prerequisites:
  pip install streamlit
"""

import streamlit as st
import uuid
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

from src.config import DEFAULT_CONFIG, MAX_PROBE_ROUND
from src.graph import create_deviation_agent, create_initial_state
from src.state import DeviationDataStructure, PhaseStatus


# =============================================================================
# Page Config
# =============================================================================
st.set_page_config(
    page_title="Deviation Writer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Custom CSS
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Global */
    .stApp {
        font-family: 'DM Sans', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #243746 0%, #164E78 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .main-header h1 {
        color: white;
        font-family: 'DM Sans', sans-serif;
        font-weight: 700;
        font-size: 1.6rem;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .main-header .subtitle {
        color: rgba(255,255,255,0.7);
        font-size: 0.85rem;
        margin: 0;
    }
    .header-accent {
        width: 4px;
        height: 40px;
        background: #FA4616;
        border-radius: 2px;
    }

    /* Phase indicator */
    .phase-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .phase-intake { background: #E8F4FD; color: #164E78; }
    .phase-clarification { background: #FFF3E0; color: #E65100; }
    .phase-rag { background: #E8F5E9; color: #2E7D32; }
    .phase-rca { background: #F3E5F5; color: #6A1B9A; }
    .phase-impact { background: #FCE4EC; color: #AD1457; }
    .phase-capa { background: #E0F2F1; color: #00695C; }
    .phase-assembly { background: #E8EAF6; color: #283593; }
    .phase-finalize { background: #E8F5E9; color: #1B5E20; }

    /* Chat messages */
    .chat-msg {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
        font-size: 0.92rem;
        line-height: 1.6;
    }
    .chat-agent {
        background: #F8F9FA;
        border-left: 3px solid #164E78;
    }
    .chat-user {
        background: #EBF5FB;
        border-left: 3px solid #FA4616;
    }
    .chat-system {
        background: #FFF8E1;
        border-left: 3px solid #F9A825;
        font-size: 0.85rem;
    }

    /* Draft panels */
    .draft-panel {
        background: #FAFBFC;
        border: 1px solid #E1E5E9;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.75rem 0;
    }
    .draft-panel h3 {
        color: #243746;
        font-size: 1rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #FA4616;
        display: inline-block;
    }

    /* Field cards */
    .field-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
        gap: 8px;
        margin: 0.75rem 0;
    }
    .field-card {
        background: white;
        border: 1px solid #E1E5E9;
        border-radius: 8px;
        padding: 10px 14px;
    }
    .field-card .label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #56687B;
        font-weight: 600;
    }
    .field-card .value {
        font-size: 0.9rem;
        color: #243746;
        font-weight: 500;
        margin-top: 2px;
    }
    .field-card .value.missing {
        color: #B0BEC5;
        font-style: italic;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-weight: 500;
        transition: all 0.2s;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #F8F9FA;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Helper Functions
# =============================================================================
def extract_ai_text(msg) -> str:
    content = msg.content
    if isinstance(content, list):
        return content[0].get("text", "") if content else ""
    return content


def get_phase_badge(phase) -> str:
    phase_map = {
        PhaseStatus.INTAKE: ("phase-intake", "📋 Intake"),
        PhaseStatus.CLARIFICATION: ("phase-clarification", "💬 Clarification"),
        PhaseStatus.RAG_RETRIEVAL: ("phase-rag", "🔍 RAG Retrieval"),
        PhaseStatus.RCA_DRAFT: ("phase-rca", "🔬 Root Cause Analysis"),
        PhaseStatus.IMPACT_ASSESSMENT: ("phase-impact", "⚡ Impact Assessment"),
        PhaseStatus.CAPA_DRAFT: ("phase-capa", "✅ CAPA"),
        PhaseStatus.DRAFT_ASSEMBLY: ("phase-assembly", "📄 Report Assembly"),
        PhaseStatus.FINALIZE: ("phase-finalize", "✅ Finalized"),
    }
    css_class, label = phase_map.get(phase, ("phase-intake", str(phase)))
    return f'<span class="phase-badge {css_class}">{label}</span>'


def render_field_cards(result):
    fields_html = '<div class="field-grid">'
    for f in DeviationDataStructure.model_fields:
        val = result.get(f)
        val_class = "" if val else "missing"
        val_display = val or "Not provided"
        label = f.replace("_", " ").title()
        fields_html += f'''
        <div class="field-card">
            <div class="label">{label}</div>
            <div class="value {val_class}">{val_display}</div>
        </div>'''
    fields_html += '</div>'
    st.markdown(fields_html, unsafe_allow_html=True)


# =============================================================================
# Session State Init
# =============================================================================
if "graph" not in st.session_state:
    st.session_state.graph = create_deviation_agent()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "started" not in st.session_state:
    st.session_state.started = False

if "config" not in st.session_state:
    config = DEFAULT_CONFIG.copy()
    config["configurable"]["thread_id"] = f"deviation-{uuid.uuid4().hex[:8]}"
    st.session_state.config = config

if "awaiting_feedback_phase" not in st.session_state:
    st.session_state.awaiting_feedback_phase = None


# =============================================================================
# Sidebar
# =============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Investigation Status")

    if st.session_state.result:
        result = st.session_state.result
        phase = result.get("current_phase")
        st.markdown(get_phase_badge(phase), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("##### Extracted Fields")
        for f in DeviationDataStructure.model_fields:
            val = result.get(f)
            icon = "✅" if val else "⬜"
            display = val if val else "—"
            st.markdown(f"{icon} **{f.replace('_', ' ').title()}:** {display}")

        st.markdown("---")
        confidence = result.get("confidence_score", 0)
        probe = result.get("probe_round", 0)
        st.metric("Detail Confidence", f"{confidence}/10")
        st.metric("Probe Rounds", f"{probe}/{MAX_PROBE_ROUND}")

        if result.get("retrieved_documents"):
            unique_prs = set(d.get("pr_id") for d in result["retrieved_documents"])
            st.metric("Historical Deviations", len(unique_prs))

        st.markdown("---")
        if st.button("🔄 New Investigation", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.result = None
            st.session_state.started = False
            config = DEFAULT_CONFIG.copy()
            config["configurable"]["thread_id"] = f"deviation-{uuid.uuid4().hex[:8]}"
            st.session_state.config = config
            st.session_state.graph = create_deviation_agent()
            st.rerun()
    else:
        st.info("Start by describing a deviation event.")


# =============================================================================
# Main Content
# =============================================================================

# Header
st.markdown("""
<div class="main-header">
    <div class="header-accent"></div>
    <div>
        <h1>Deviation Writer</h1>
        <p class="subtitle">AI-powered GMP deviation investigation assistant</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Chat history
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-msg chat-user">🧑‍🔬 <strong>You:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
    elif msg["role"] == "agent":
        st.markdown(f'<div class="chat-msg chat-agent">🤖 <strong>Agent:</strong> {msg["content"]}</div>', unsafe_allow_html=True)
    elif msg["role"] == "system":
        st.markdown(f'<div class="chat-msg chat-system">ℹ️ {msg["content"]}</div>', unsafe_allow_html=True)
    elif msg["role"] == "draft":
        with st.expander(f"📄 {msg.get('title', 'Draft')}", expanded=msg.get("expanded", False)):
            st.markdown(msg["content"])

# Show current phase content
if st.session_state.result:
    result = st.session_state.result
    phase = result.get("current_phase")

    # Show draft content based on phase
    if phase == PhaseStatus.RCA_DRAFT and result.get("rca_draft"):
        st.markdown('<div class="draft-panel"><h3>Root Cause Analysis Draft</h3>', unsafe_allow_html=True)
        st.markdown(result["rca_draft"])
        st.markdown('</div>', unsafe_allow_html=True)

    elif phase == PhaseStatus.IMPACT_ASSESSMENT and result.get("impact_draft"):
        st.markdown('<div class="draft-panel"><h3>Impact Assessment Draft</h3>', unsafe_allow_html=True)
        st.markdown(result["impact_draft"])
        st.markdown('</div>', unsafe_allow_html=True)

    elif phase == PhaseStatus.CAPA_DRAFT and result.get("capa_draft"):
        st.markdown('<div class="draft-panel"><h3>CAPA Draft</h3>', unsafe_allow_html=True)
        st.markdown(result["capa_draft"])
        st.markdown('</div>', unsafe_allow_html=True)

    elif phase == PhaseStatus.DRAFT_ASSEMBLY and result.get("full_draft"):
        st.markdown('<div class="draft-panel"><h3>Full Investigation Report</h3>', unsafe_allow_html=True)
        st.markdown(result["full_draft"])
        st.markdown('</div>', unsafe_allow_html=True)

    elif phase == PhaseStatus.FINALIZE:
        st.success("✅ Deviation report finalized and exported!")
        # Check if DOCX was generated
        import os
        batch = result.get("batch_number", "unknown")
        docx_path = os.path.join(os.getcwd(), f"deviation_report_{batch}.docx")
        if os.path.exists(docx_path):
            with open(docx_path, "rb") as f:
                st.download_button(
                    "📥 Download Deviation Report (DOCX)",
                    data=f.read(),
                    file_name=f"deviation_report_{batch}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )

# =============================================================================
# Input Area
# =============================================================================
if st.session_state.result and st.session_state.result.get("current_phase") == PhaseStatus.FINALIZE:
    pass  # No input needed after finalize
else:
    # Determine input context
    result = st.session_state.result
    phase = result.get("current_phase") if result else None

    if phase in (PhaseStatus.RCA_DRAFT, PhaseStatus.IMPACT_ASSESSMENT,
                 PhaseStatus.CAPA_DRAFT, PhaseStatus.DRAFT_ASSEMBLY):
        # Show approve + feedback options for draft phases
        col1, col2 = st.columns([1, 4])
        with col1:
            approve = st.button("✅ Approve", use_container_width=True, type="primary")
        with col2:
            # Revision target selector
            section_map = {
                "RCA": "rca", "Impact": "impact",
                "CAPA": "capa", "Full Report": "full",
            }
            selected_section = st.selectbox(
                "Revise section:",
                options=list(section_map.keys()),
                index=0,
                label_visibility="collapsed",
            )

        feedback_input = st.chat_input("Provide feedback or press Approve to continue...")

        if approve:
            st.session_state.chat_history.append({"role": "user", "content": "✅ Approved"})
            graph = st.session_state.graph
            config = st.session_state.config
            graph.update_state(config, {
                "messages": [HumanMessage(content="approved")],
            })
            result = graph.invoke(None, config)
            st.session_state.result = result

            # Add system message about phase transition
            new_phase = result.get("current_phase")
            st.session_state.chat_history.append({
                "role": "system",
                "content": f"Moved to {get_phase_badge(new_phase)}",
            })
            st.rerun()

        elif feedback_input:
            revision_target = section_map.get(selected_section, "rca")
            st.session_state.chat_history.append({
                "role": "user",
                "content": f"[{selected_section} revision] {feedback_input}",
            })

            graph = st.session_state.graph
            config = st.session_state.config
            graph.update_state(config, {
                "messages": [HumanMessage(content=feedback_input)],
                "user_feedback": feedback_input,
                "revision_target": revision_target,
            })
            result = graph.invoke(None, config)
            st.session_state.result = result

            # Show revision result
            ai_msgs = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
            if ai_msgs:
                st.session_state.chat_history.append({
                    "role": "agent",
                    "content": extract_ai_text(ai_msgs[-1]),
                })
            st.rerun()

    else:
        # Standard chat input for clarification / initial input
        placeholder = "Describe a deviation event..." if not st.session_state.started else "Respond to the agent's questions..."
        user_input = st.chat_input(placeholder)

        if user_input:
            st.session_state.chat_history.append({"role": "user", "content": user_input})

            graph = st.session_state.graph
            config = st.session_state.config

            if not st.session_state.started:
                # First message — initialize
                initial_state = create_initial_state(user_input)
                result = graph.invoke(initial_state, config)
                st.session_state.started = True
            else:
                # Subsequent messages — update and resume
                graph.update_state(config, {
                    "messages": [HumanMessage(content=user_input)],
                })
                result = graph.invoke(None, config)

            st.session_state.result = result

            # Extract and display agent response
            phase = result.get("current_phase")

            if phase == PhaseStatus.CLARIFICATION:
                ai_msgs = [m for m in result.get("messages", []) if isinstance(m, AIMessage)]
                if ai_msgs:
                    st.session_state.chat_history.append({
                        "role": "agent",
                        "content": extract_ai_text(ai_msgs[-1]),
                    })

            elif phase == PhaseStatus.RAG_RETRIEVAL:
                retrieved = result.get("retrieved_documents", [])
                unique_prs = set(d.get("pr_id") for d in retrieved)
                st.session_state.chat_history.append({
                    "role": "system",
                    "content": f"Retrieved {len(retrieved)} chunks from {len(unique_prs)} historical deviations.",
                })

            elif phase == PhaseStatus.INTAKE:
                missing = result.get("missing", [])
                confidence = result.get("confidence_score", 0)
                st.session_state.chat_history.append({
                    "role": "system",
                    "content": f"Fields extracted. Confidence: {confidence}/10. Missing: {', '.join(missing) if missing else 'None'}",
                })

            st.rerun()