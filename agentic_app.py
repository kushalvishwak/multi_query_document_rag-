"""
agentic_app.py — Streamlit UI for the LangGraph Agentic RAG Pipeline.

Differences from app.py (original)
------------------------------------
- Uses AgentRAGPipeline (LangGraph) instead of SimpleRAGPipeline
- Shows the full agent execution trace (logs from every node)
- Shows which chunks were graded RELEVANT by the LLM-as-judge
- Displays self-correction info (retrieval retries / hallucination retries)
"""
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

import streamlit as st

from src.agents.graph import AgentRAGPipeline
from src.config.settings import settings
from src.utils.file_utils import ensure_directory

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic Multi-Document Policy Engine",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Agentic Multi-Document Policy Engine")
st.caption(
    "Powered by LangGraph multi-agent RAG · "
    "Supervisor → Ingest → Retrieve → Grade → Generate · "
    "Self-correcting loops for retrieval & hallucination"
)

ensure_directory(settings.upload_directory)

# ── Session state ─────────────────────────────────────────────────────────────

if "index_ready" not in st.session_state:
    st.session_state.index_ready = False
if "last_uploaded_file" not in st.session_state:
    st.session_state.last_uploaded_file = None
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("🤖 About This App")
    st.markdown(
        """
        The **Agentic Multi-Document Policy Engine** is an intelligent document Q&A system
        built with **LangGraph**. Unlike a standard RAG pipeline that follows
        a fixed linear flow, this system uses **multiple specialised AI agents**
        that work together, make decisions, and can **automatically self-correct**
        when retrieval quality or answer quality is poor.

        **What can you do with it?**
        Upload any PDF document — a company policy, a research paper, a legal
        contract, a product manual — and ask natural language questions. The
        agents will find the most relevant information and give you a precise,
        grounded answer.
        """
    )

    st.divider()
    st.subheader("Agent Architecture")
    st.markdown(
        """
        The pipeline is a **LangGraph StateGraph** with 5 nodes.
        Every node reads from and writes to a shared **AgentState** object
        that carries the query, retrieved chunks, graded chunks, answer,
        and full execution logs across the entire run.

        ---

        **Supervisor Node**
        The entry point of the graph. Reads the incoming request and
        decides the route:
        - If a new PDF is provided → sends to **Ingest Agent**
        - If the index is already built → sends directly to **Retrieval Agent**

        ---

        **Ingest Agent**
        *Tool: `load_and_index_pdf`*
        Runs the full document ingestion pipeline in one step:
        1. Loads every page of the PDF using **PyMuPDF**
        2. Falls back to **Groq Vision OCR** for scanned/image pages
        3. Splits pages into overlapping chunks
           (RecursiveCharacterTextSplitter, 500 chars, 100 overlap)
        4. Generates dense embeddings with **BGE-large-en-v1.5**
        5. Stores all chunks + embeddings in **ChromaDB** (cosine space)

        ---

        **Retrieval Agent**
        *Tools: `multi_query_retrieval` → `rerank_docs`*
        1. **Multi-query expansion** — the LLM generates 4 alternative
           phrasings of the user's question to cover different angles
           and vocabulary that might appear in the document
        2. Retrieves the top-K most similar chunks from ChromaDB for
           **each** phrasing (5 queries × top-5 = up to 25 unique chunks)
        3. Deduplicates across all query results
        4. **Reranks** by similarity score and keeps the top 15 chunks
           before passing them to the grader

        ---

        **Grade Node** *(LLM-as-Judge)*
        *Tool: `grade_documents`*
        Sends all retrieved chunks to the LLM with the original question.
        The LLM acts as a strict relevance judge — it returns only the
        chunk numbers that actually contain information useful for
        answering the question. Irrelevant chunks are discarded, so
        the generation agent works with clean, focused context only.

        ↩ **Self-correction loop 1:** If zero chunks are graded relevant,
        the graph loops back to the Retrieval Agent with a wider search
        (higher top-K, lower score threshold). Max **2 retries**.

        ---

        **Generation Agent**
        *Tools: `generate_answer` → `check_hallucination`*
        1. Builds a context string from the graded (relevant) chunks
        2. Sends context + question to the **Groq LLM** to generate
           a precise, document-grounded answer
        3. Runs a **hallucination check** — a second LLM call that
           verifies every factual claim in the answer is supported
           by the retrieved context. If not → HALLUCINATED verdict.

        ↩ **Self-correction loop 2:** If hallucination is detected,
        the graph loops back to Retrieval to fetch better context.
        Max **1 retry**.
        """
    )

# ── PDF Upload & Index ────────────────────────────────────────────────────────

uploaded_file = st.file_uploader("📄 Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    save_path = Path(settings.upload_directory) / uploaded_file.name
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.session_state.last_uploaded_file = str(save_path)

    if st.button("Analyse & Index Document", use_container_width=True):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("GROQ_API_KEY is not set.")
        else:
            with st.spinner("Ingest Agent running: loading · chunking · embedding · storing..."):
                try:
                    # Build (or rebuild) the pipeline with defaults from settings
                    pipeline = AgentRAGPipeline(
                        groq_api_key=api_key,
                        model_name=settings.groq_model,
                        top_k=5,
                        min_score=0.1,
                    )
                    # Run only the ingest phase (no query yet)
                    result = pipeline.run(
                        query="__index_only__",
                        pdf_path=str(save_path),
                    )
                    if result.get("ingest_done"):
                        st.session_state.pipeline = pipeline
                        st.session_state.index_ready = True
                        st.success(
                            f"✅ Indexed **{result['chunk_count']}** chunks from "
                            f"`{uploaded_file.name}`"
                        )
                        with st.expander("📋 Ingest trace"):
                            for log in result.get("logs", []):
                                st.text(log)
                    else:
                        st.error("Indexing failed — no chunks created.")
                except Exception as exc:
                    st.error(f"Ingest error: {exc}")

# ── Query ─────────────────────────────────────────────────────────────────────

st.divider()
query = st.text_area(
    "Ask a question about the indexed PDF",
    height=100,
    placeholder="e.g. What is the company address?",
)

if st.button("Run Agent", type="primary", use_container_width=True):
    if not st.session_state.index_ready:
        st.warning("Please upload and index a PDF first.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("GROQ_API_KEY is not set.")
        else:
            try:
                # Reuse pipeline if already built (keeps the index alive)
                pipeline: AgentRAGPipeline = st.session_state.pipeline
                if pipeline is None:
                    pipeline = AgentRAGPipeline(
                        groq_api_key=api_key,
                        model_name=settings.groq_model,
                        top_k=5,
                        min_score=0.1,
                    )
                    st.session_state.pipeline = pipeline

                with st.spinner("Agents running: Retrieve → Grade → Generate..."):
                    result = pipeline.run(query=query.strip())

                # ── Answer ────────────────────────────────────────────────
                st.subheader("💡 Answer")
                answer = result.get("answer", "")
                if answer:
                    st.write(answer)
                else:
                    st.warning(
                        "No answer could be generated. "
                        "The document may not contain information about this topic."
                    )

                # ── Self-correction stats ─────────────────────────────────
                col1, col2, col3 = st.columns(3)
                col1.metric("Retrieval retries", result.get("retry_count", 0))
                col2.metric(
                    "Hallucination retries",
                    result.get("hallucination_retry_count", 0),
                )
                col3.metric(
                    "Relevant chunks used",
                    len(result.get("graded_docs", [])),
                )

                # ── Agent execution trace ──────────────────────────────────
                with st.expander("🔍 Agent Execution Trace", expanded=False):
                    logs = result.get("logs", [])
                    if logs:
                        for log in logs:
                            # Colour-code by agent
                            if "Supervisor" in log:
                                st.info(log)
                            elif "IngestAgent" in log:
                                st.success(log)
                            elif "RetrievalAgent" in log:
                                st.info(log)
                            elif "GenerationAgent" in log:
                                st.success(log)
                            else:
                                st.text(log)
                    else:
                        st.info("No trace logs available.")

                # ── Relevant chunks (graded docs) ─────────────────────────
                graded = result.get("graded_docs", [])
                if graded:
                    with st.expander(
                        f"📚 Relevant Chunks used as context ({len(graded)})",
                        expanded=False,
                    ):
                        for idx, doc in enumerate(graded, start=1):
                            src = doc["metadata"].get(
                                "source_file",
                                doc["metadata"].get("source", "unknown"),
                            )
                            page = doc["metadata"].get("page", "?")
                            score = doc.get("similarity_score", 0.0)
                            st.markdown(
                                f"**Chunk {idx}** · `{src}` · page {page} · "
                                f"score `{score:.4f}`"
                            )
                            st.write(doc["content"][:500] + "...")
                            st.divider()

                # ── All retrieved (before grading) ────────────────────────
                retrieved = result.get("retrieved_docs", [])
                if retrieved:
                    with st.expander(
                        f"🗂️ All Retrieved Chunks (before grading) ({len(retrieved)})",
                        expanded=False,
                    ):
                        for idx, doc in enumerate(retrieved, start=1):
                            src = doc["metadata"].get(
                                "source_file",
                                doc["metadata"].get("source", "unknown"),
                            )
                            page = doc["metadata"].get("page", "?")
                            score = doc.get("similarity_score", 0.0)
                            graded_flag = (
                                "✅ RELEVANT"
                                if doc in graded
                                else "❌ filtered out"
                            )
                            st.markdown(
                                f"**Chunk {idx}** {graded_flag} · `{src}` · "
                                f"page {page} · score `{score:.4f}`"
                            )
                            st.write(doc["content"][:300] + "...")
                            st.divider()

            except Exception as exc:
                st.error(f"Agent error: {exc}")
                st.exception(exc)
