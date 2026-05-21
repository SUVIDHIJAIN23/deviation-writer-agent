# Deviation Writer Agent

An agentic AI system that assists pharmaceutical quality investigators in drafting GMP deviation reports. Built with LangGraph, RAG, and human-in-the-loop feedback cycles.

## What It Does

Takes a one-sentence deviation description and produces a complete investigation report through guided conversation:

1. **Intake** — Extracts structured fields (product, batch, site, area, process step) from natural language
2. **Clarification** — Probes for investigation-critical details with bounded multi-turn questioning (max 3 rounds, LLM-assessed sufficiency scoring)
3. **RAG Retrieval** — Searches historical Trackwise deviations for similar events using section-level chunked embeddings
4. **Root Cause Analysis** — Drafts a 5-Why + Ishikawa investigation grounded in historical precedent
5. **Impact Assessment** — Evaluates patient safety, product quality, regulatory compliance, and data integrity
6. **CAPA** — Proposes SMART corrective and preventive actions traced to specific root cause findings
7. **Report Assembly** — Compiles all sections with cross-references, executive summary, and consistency checks
8. **Export** — Generates a formatted Word document with signature blocks

Every draft section supports **human feedback loops** — the investigator can revise any section before proceeding, and revisions are incorporated while preserving the investigation structure.

## Architecture

```
START → intake → [clarification ↔ intake] → rag_retrieval
      → rca_draft ↔ review → impact_assessment ↔ review
      → capa_draft ↔ review → draft_assembly ↔ review
      → finalize → END
```

**Key design patterns:**
- **Bounded probing loop** — Clarification uses LLM-assessed confidence scoring (0-10) with a hard cap to prevent infinite questioning
- **First-extraction-wins merge** — Intake preserves earlier field values; only `event_details` accumulates across rounds
- **Section-level RAG chunking** — Each deviation section (problem statement, root cause, etc.) is embedded independently for targeted retrieval
- **Two-mode drafting nodes** — Every drafting node handles both initial generation and feedback-driven revision through a single function
- **Configurable model routing** — Different LLM models for extraction (fast/cheap) vs drafting (capable) via `RunnableConfig`
- **Selective regulatory grounding** — CFR/ICH references are cited only when directly relevant to the deviation type

## Project Structure

```
RAG_PIPELINE/
├── app.py                       # Streamlit frontend
├── main.py                      # CLI entry point
├── requirements.txt
├── .env                         # API keys (not committed)
├── data/
│   └── data.csv                 # Trackwise deviation export
├── chroma_langchain_db/         # Vector store (not committed)
└── src/
    ├── config.py                # ModelRegistry, constants
    ├── state.py                 # DeviationDataState, Pydantic schemas
    ├── prompts.py               # All prompts + regulatory reference library
    ├── graph.py                 # StateGraph build, compile, routing
    ├── nodes/
    │   ├── intake.py            # Field extraction + merge logic
    │   ├── clarification.py     # Bounded multi-turn probing
    │   ├── drafting.py          # RCA, Impact, CAPA, Assembly nodes
    │   └── finalize.py          # DOCX export (python-docx)
    └── rag/
        └── pipeline.py          # Ingestion, vector store, retrieval
```

## Setup

```bash
# Clone
git clone https://github.com/SUVIDHIJAIN23/deviation-writer-agent.git
cd deviation-writer-agent

# Virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Environment variables
cp .env.example .env
# Add your GOOGLE_API_KEY to .env

# Ingest historical deviations (one-time)
python -c "
from dotenv import load_dotenv
load_dotenv('.env')
from src.rag.pipeline import data_ingestion_pipeline
data_ingestion_pipeline('./data/data.csv')
"

# Run CLI
python main.py

# Run Streamlit UI
streamlit run app.py
```

## Tech Stack

- **LangGraph** — Stateful agent orchestration with conditional edges, cycles, and interrupt checkpoints
- **LangChain** — LLM abstraction, structured output, message handling
- **ChromaDB** — Persistent vector store for historical deviation embeddings
- **Gemini** — LLM for extraction and drafting (configurable via ModelRegistry)
- **HuggingFace** — Local embeddings (all-MiniLM-L6-v2) for RAG
- **python-docx** — Word document generation with branded formatting
- **Streamlit** — Chat-based frontend with phase-aware UI
- **Pydantic** — Input validation and structured LLM output

## Regulatory Context

The system includes a regulatory reference library covering:
- 21 CFR Part 211 (cGMP for finished pharmaceuticals)
- ICH Q7 (GMP for APIs), Q9 (Quality Risk Management), Q10 (Pharmaceutical Quality System)
- ALCOA+ data integrity principles
- FDA Field Alert reporting criteria

References are cited selectively based on deviation type — a cleaning deviation cites 211.67, a lab deviation cites 211.160. The system does not blanket-cite regulations.

## Example Output

Starting from: *"Cleaning deviation on filter dryer FD-05 at Riverview. Visual inspection failure on the top dome."*

The agent:
1. Collected product, batch, swab results, recurrence history, spray ball status, and validation classification across 3 clarification rounds
2. Retrieved 10 chunks from 5 historical deviations (PR-177262, PR-177694, PR-179165, PR-179689, PR-181903)
3. Drafted a 5-Why RCA identifying spray ball dead zones + CAPA effectiveness gap as root cause
4. Produced an impact assessment correctly distinguishing post-production cleaning impact (batch released, equipment held)
5. Generated SMART CAPA actions including riboflavin spray coverage study, SOP revision, and validation master plan update
6. Assembled a cross-referenced report with regulatory citations and internal consistency flags
7. Exported to a formatted DOCX with Piramal brand styling and signature blocks

## Future Enhancements

- **Metadata tagging** — LLM-classified deviation categories (equipment type, deviation category, process stage, root cause category) during ingestion for targeted RAG filtering
- **OCR document reader** — Extract technical context from scanned SOPs and batch records
- **Persistent checkpointer** — SqliteSaver/PostgresSaver for chat history across sessions
- **User authentication** — OAuth/SSO integration for multi-user deployment
- **CAPA effectiveness tracking** — Link back to deviation records to validate whether CAPAs prevented recurrence
- **Evaluation framework** — LLM-scored rubric for RCA quality assessment and prompt iteration