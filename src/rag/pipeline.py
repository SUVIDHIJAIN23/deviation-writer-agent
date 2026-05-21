"""RAG Pipeline — Ingestion, vector store, query building, and retrieval node."""

from __future__ import annotations

import pandas as pd
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.state import DeviationDataState, PhaseStatus

SECTION_MAP = {
    "Problem Statement-RV": "problem_statement",
    "Immediate Action Taken-RV": "immediate_action",
    "Justification-RV": "justification",
    "Investigation Details-RV": "investigation_details",
    "Root Cause-RV": "root_cause",
    "Final Impact Assessment-RV": "impact_assessment",
}


def _safe_str(val) -> str:
    if pd.isna(val):
        return ""
    return str(val)


# =============================================================================
# 1. Ingestion
# =============================================================================
def data_ingestion_pipeline(
    csv_path: str,
    persist_directory: str = "./chroma_langchain_db",
    collection_name: str = "deviation_collection",
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=[". ", ", ", " ", ""],
    )
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} deviation records from {csv_path}")

    documents, ids = [], []
    for idx, row in df.iterrows():
        pr_id = str(row["PR ID"])
        project = str(row.get("Project Number-RV", ""))
        impact = _safe_str(row.get("Final Impact Assessment-RV", ""))
        full_text_context = " ".join(
            _safe_str(row.get(col, "")) for col in SECTION_MAP.keys()
        )[:400]

        for csv_col, section_name in SECTION_MAP.items():
            section_text = _safe_str(row.get(csv_col, ""))
            if not section_text:
                continue
            prefixed_text = f"{section_name.replace('_', ' ').title()}: {section_text}"
            meta_data = {
                "pr_id": pr_id, "project": project, "section_name": section_name,
                "impact": impact, "full_text_context": full_text_context,
            }
            chunks = splitter.create_documents(texts=[prefixed_text], metadatas=[meta_data])
            for j, chunk in enumerate(chunks):
                documents.append(chunk)
                ids.append(f"{pr_id}-{section_name}-{j}")

    print(f"Created {len(documents)} chunks from {len(df)} records")

    BATCH_SIZE = 20
    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]
        batch_metas = metadatas[i:i + BATCH_SIZE]
        batch_ids = ids[i:i + BATCH_SIZE]
        batch_embeddings = [embeddings.embed_query(t) for t in batch_texts]
        vector_store._collection.add(
            documents=batch_texts, embeddings=batch_embeddings,
            metadatas=batch_metas, ids=batch_ids,
        )
        print(f"  Batch {i // BATCH_SIZE + 1}: {len(batch_texts)} chunks added ✓")

    print(f"Total in collection: {vector_store._collection.count()}")
    return vector_store


# =============================================================================
# 2. Vector Store Loader
# =============================================================================
def load_vector_store(
    persist_directory: str = "./chroma_langchain_db",
    collection_name: str = "deviation_collection",
):
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return Chroma(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


_vector_store = None


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        _vector_store = load_vector_store()
    return _vector_store


# =============================================================================
# 3. Query Builder
# =============================================================================
def build_retrieval_query(state: DeviationDataState) -> str:
    parts = []
    for field in ["event_description", "event_details", "process_step", "area"]:
        if state.get(field):
            parts.append(state[field])
    return " ".join(parts) if parts else "Pharmaceutical deviation - GMP"


# =============================================================================
# 4. Document Formatter
# =============================================================================
def format_retrieval_docs(docs: list[Document]) -> str:
    by_pr: dict[str, list[Document]] = {}
    for doc in docs:
        pr_id = doc.metadata.get("pr_id", "unknown")
        by_pr.setdefault(pr_id, []).append(doc)

    section_order = [
        "problem_statement", "immediate_action", "justification",
        "investigation_details", "root_cause", "impact_assessment",
    ]

    blocks = []
    for pr_id, pr_docs in by_pr.items():
        project = pr_docs[0].metadata.get("project", "N/A")
        impact = pr_docs[0].metadata.get("impact", "N/A")
        header = f"[Historical Deviation PR-{pr_id} | Project: {project} | Impact: {impact}]"

        sorted_docs = sorted(
            pr_docs,
            key=lambda d: (
                section_order.index(d.metadata.get("section_name", ""))
                if d.metadata.get("section_name", "") in section_order else 99
            ),
        )
        sections = []
        for doc in sorted_docs:
            section = doc.metadata.get("section_name", "unknown").replace("_", " ").title()
            sections.append(f"  {section}: {doc.page_content}")
        blocks.append(f"{header}\n" + "\n".join(sections))

    return "\n\n---\n\n".join(blocks)


# =============================================================================
# 5. Retrieval Node
# =============================================================================
def rag_retrieval_node(state: DeviationDataState, config: RunnableConfig) -> dict:
    vector_store = get_vector_store()
    k = config.get("configurable", {}).get("rag_top_k", 10)
    query = build_retrieval_query(state)

    try:
        results = vector_store.similarity_search(query=query, k=k)
    except Exception as e:
        print(f"RAG Retrieval error: {e}")
        results = []

    formatted_context = format_retrieval_docs(results)

    retrieved_documents = [
        {
            "pr_id": doc.metadata.get("pr_id"),
            "project": doc.metadata.get("project"),
            "section_name": doc.metadata.get("section_name"),
            "impact": doc.metadata.get("impact"),
            "content": doc.page_content,
        }
        for doc in results
    ]

    return {
        "current_phase": PhaseStatus.RAG_RETRIEVAL,
        "formatted_context": formatted_context,
        "retrieved_documents": retrieved_documents,
        "messages": [
            AIMessage(content=f"Retrieved {len(results)} relevant chunks from "
                f"{len(set(d.metadata.get('pr_id') for d in results))} historical deviations.")
        ],
    }
