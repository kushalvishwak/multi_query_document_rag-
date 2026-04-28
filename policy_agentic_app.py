"""
policy_agentic_app.py — Streamlit UI for the Policy-Aware Agentic RAG Pipeline.

New vs agentic_app.py
----------------------
- Policy type selector (HR / IT / Finance / Legal / General)
- Auto-generated policy summary shown after indexing
- Pre-built query suggestions per policy type
- Structured answer card (Answer / Reference / Mandatory / Exceptions / Effective)
- Policy Citations section extracted from answer and chunk metadata
- Uses PolicyRAGPipeline (section/clause-aware chunking + policy tools)
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

import streamlit as st

from src.agents.policy_graph import PolicyRAGPipeline
from src.config.settings import settings
from src.utils.file_utils import ensure_directory

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic Multi-Document Policy Engine",
    page_icon="🏛️",
    layout="wide",
)

ensure_directory(settings.upload_directory)

# ── Global CSS + Hero Header ───────────────────────────────────────────────

st.markdown("""
<style>
/* ── Hide default Streamlit header/footer ────────────────────── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Page background ───────────────────────────────────── */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a4e 40%, #24243e 100%);
    background-attachment: fixed;
}

/* ── Hero banner ────────────────────────────────────────── */
.hero-banner {
    background: linear-gradient(120deg, #1a1a6e 0%, #2d2d9f 40%, #6b21a8 100%);
    border-radius: 18px;
    padding: 48px 40px 36px 40px;
    text-align: center;
    margin-bottom: 28px;
    box-shadow: 0 8px 40px rgba(107,33,168,0.45), 0 2px 12px rgba(0,0,0,0.4);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(139,92,246,0.3) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(59,130,246,0.25) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.5px;
    margin: 0 0 10px 0;
    text-shadow: 0 2px 16px rgba(139,92,246,0.6);
    position: relative; z-index: 1;
}
.hero-subtitle {
    font-size: 1.0rem;
    color: #c4b5fd;
    margin: 0;
    font-weight: 400;
    letter-spacing: 0.3px;
    position: relative; z-index: 1;
}
.hero-badge {
    display: inline-block;
    background: rgba(139,92,246,0.25);
    border: 1px solid rgba(139,92,246,0.5);
    color: #e9d5ff;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 14px 4px 0 4px;
    position: relative; z-index: 1;
}

/* ── Single spinner block ───────────────────────────── */
.agent-spinner-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 36px 24px 30px 24px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(16,185,129,0.2);
    border-radius: 16px;
    margin: 18px 0 22px 0;
}
.agent-spinner {
    width: 72px;
    height: 72px;
    border-radius: 50%;
    border: 3px solid rgba(16,185,129,0.15);
    border-top-color: #10b981;
    border-right-color: #34d399;
    animation: spin-ring 0.9s linear infinite;
    margin-bottom: 22px;
    box-shadow: 0 0 22px rgba(16,185,129,0.35);
}
.agent-spinner-done {
    width: 72px;
    height: 72px;
    border-radius: 50%;
    border: 3px solid #10b981;
    background: rgba(16,185,129,0.1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    margin-bottom: 22px;
    box-shadow: 0 0 18px rgba(16,185,129,0.3);
}
@keyframes spin-ring {
    from { transform: rotate(0deg); }
    to   { transform: rotate(360deg); }
}
.agent-steps {
    font-size: 0.9rem;
    font-weight: 500;
    color: #c4b5fd;
    letter-spacing: 0.5px;
    text-align: center;
}
.agent-steps .step-sep {
    color: #6d28d9;
    margin: 0 6px;
    font-weight: 700;
}
.agent-done-text {
    font-size: 0.9rem;
    font-weight: 600;
    color: #6ee7b7;
    text-align: center;
}

/* ── Answer card ─────────────────────────────────────────── */
.answer-card {
    background: linear-gradient(135deg, rgba(30,27,75,0.9) 0%, rgba(45,27,105,0.7) 100%);
    border: 1px solid rgba(139,92,246,0.4);
    border-radius: 14px;
    padding: 28px 32px;
    margin: 18px 0;
    box-shadow: 0 4px 24px rgba(139,92,246,0.15);
    color: #f1f5f9;
    line-height: 1.75;
    font-size: 0.97rem;
}
.answer-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 12px;
}

/* ── Citation tag ────────────────────────────────────────── */
.citation-tag {
    display: inline-block;
    background: rgba(59,130,246,0.18);
    border: 1px solid rgba(59,130,246,0.4);
    color: #93c5fd;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.78rem;
    font-weight: 600;
    margin: 3px 4px;
    font-family: monospace;
}

/* ── Metric cards ───────────────────────────────────────── */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 10px;
    padding: 12px 16px;
}

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a4e 100%) !important;
}
</style>

<div class="hero-banner">
  <div class="hero-title">🏛️ Agentic Multi-Document Policy Engine</div>
  <div class="hero-subtitle">Intelligent policy document Q&amp;A powered by LangGraph multi-agent RAG</div>
  <span class="hero-badge">🧠 LangGraph</span>
  <span class="hero-badge">🔍 Multi-Query RAG</span>
  <span class="hero-badge">⚖️ LLM-as-Judge</span>
  <span class="hero-badge">🔄 Self-Correcting</span>
  <span class="hero-badge">📎 Citation Aware</span>
</div>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────

for key, default in [
    ("index_ready", False),
    ("last_uploaded_file", None),
    ("policy_pipeline", None),
    ("policy_summary", ""),
    ("policy_type", "General"),
    ("indexed_docs", []),           # list of {name, chunks} dicts
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("🏛️ About This App")
    st.markdown(
        """
        The **Agentic Multi-Document Policy Engine** is an intelligent document
        Q&A system built with **LangGraph** and specialised for policy documents
        — HR policies, IT/cybersecurity policies, finance policies, legal &
        compliance documents, and general corporate policies.

        Upload any policy PDF and ask natural language questions.
        The agents find the relevant clauses, verify the answer, and present it
        in a structured format with section/clause citations.

        Handles simple questions too — "what is this document about?",
        "when does this take effect?", "who wrote this?" — not just policy-specific queries.
        """
    )

    st.divider()
    st.subheader("🏗️ Agent Architecture")
    st.markdown(
        """
        A **LangGraph StateGraph** with 5 specialised nodes sharing a single
        **PolicyAgentState** that carries query, policy type, retrieved chunks,
        graded chunks, answer, citations, and the full execution log.

        ---

        **🧭 Supervisor Node**
        Entry point. Decides:
        - New PDF provided → **Ingest Agent**
        - Index already built → **Retrieval Agent**

        ---

        **📥 Ingest Agent**
        *Tool: PolicyPDFIndexBuilder*
        Uses **PolicyDocumentChunker** instead of the generic character splitter:
        - Detects structural headers via regex (Section/Clause/Article N,
          dotted numeric titles like "4.2 Leave Policy", ALL-CAPS numbered
          headings like "4. DEFINITIONS")
        - Inserts break markers at each detected boundary so every chunk
          **starts at a section boundary** — no more split clauses
        - Stores the detected section title in chunk metadata for citation
        - Falls back to character splitting only for oversized sections
        - After indexing, immediately calls **generate_policy_summary**
          to produce a structured overview (purpose / scope / obligations /
          effective date) displayed in the UI

        ---

        **🔍 Retrieval Agent**
        *Tools: policy_multi_query_retrieval → rerank_docs*
        1. Sends the question to the LLM to generate 4 alternative phrasings
           **using policy vocabulary** — clause, provision, obligation,
           penalty, exception, effective date, shall, must — so searches
           like "can employees work from home?" also produce "remote work
           provision", "work from home clause obligations", etc.
        2. Runs each query against ChromaDB (5 queries × top-5 = up to 25
           unique chunks)
        3. Deduplicates and reranks by score, keeps top 15

        ---

        **⚖️ Grade Node** *(LLM-as-Judge)*
        *Tool: policy_grade_documents*
        Policy-aware grading rules:
        - Section/clause headers are RELEVANT (provide structural context)
        - Exception and condition clauses are RELEVANT to any policy question
        - Definition sections are RELEVANT when a defined term is queried
        - Pure boilerplate (blank signatures, lone page numbers) filtered out

        ↩ **Self-correction loop 1:** No relevant chunks → retry with wider
        search (higher top-K, lower threshold). Max **2 retries**.

        ---

        **✍️ Generation Agent**
        *Tools: policy_generate_answer → extract_policy_citations →
        policy_check_hallucination*

        1. Produces a **structured answer** with sections: Answer / Policy
           Reference / Applies To / Mandatory Requirements / Exceptions /
           Effective Date
        2. Extracts all section/clause citations from the answer and from
           chunk metadata
        3. Runs a **stricter hallucination check** that also flags:
           - Modal verb softening (must→should, shall→may)
           - Fabricated section numbers not present in context
           - Scope expansion (answer covers more people than policy states)

        ↩ **Self-correction loop 2:** Hallucination detected → retry
        retrieval for better context. Max **1 retry**.
        """
    )

# ── Main area — Upload & Index ─────────────────────────────────────────────────

# col_upload, col_type = st.columns([2, 1])

# with col_type:
#     POLICY_TYPES = ["HR Policy", "IT / Cybersecurity", "Finance", "Legal / Compliance", "General"]
#     policy_type = st.selectbox(
#         "📋 Policy Type",
#         options=POLICY_TYPES,
#         index=POLICY_TYPES.index(st.session_state.get("policy_type", "General")),
#         help="Select the type of policy document you are uploading.",
#     )
#     st.session_state.policy_type = policy_type

policy_type = st.session_state.get("policy_type", "General")  # keep state, not shown in UI

# ── Indexed documents panel + Clear button ─────────────────────────

if st.session_state.indexed_docs:
    docs_html = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;background:rgba(16,185,129,0.12);'
        f'border:1px solid rgba(16,185,129,0.35);border-radius:8px;padding:5px 12px;'
        f'font-size:0.82rem;color:#6ee7b7;margin:3px 4px;">'
        f'📄 {d["name"]} <span style="color:#94a3b8;">({d["chunks"]} chunks)</span></span>'
        for d in st.session_state.indexed_docs
    )
    st.markdown(
        f'<div style="margin-bottom:8px;"><strong style="color:#a78bfa;font-size:0.85rem;">'
        f'📚 Indexed Documents ({len(st.session_state.indexed_docs)})</strong>'
        f'<br><br>{docs_html}</div>',
        unsafe_allow_html=True,
    )
    if st.button("🗑️ Clear all indexed documents", use_container_width=False):
        st.session_state.indexed_docs = []
        st.session_state.index_ready = False
        st.session_state.policy_pipeline = None
        # Reset ChromaDB collection
        api_key = os.getenv("GROQ_API_KEY")
        if api_key:
            try:
                tmp = PolicyRAGPipeline(groq_api_key=api_key, model_name=settings.groq_model)
                tmp.index_builder.vector_store.reset_collection()
            except Exception:
                pass
        st.success("All documents cleared.")
        st.rerun()

# ── Multi-file uploader ──────────────────────────────────────────

uploaded_files = st.file_uploader(
    "📄 Upload Policy PDF(s)",
    type=["pdf"],
    accept_multiple_files=True,
    help="Upload one or more policy PDFs. Each will be indexed and queryable together.",
)

if uploaded_files:
    new_files = [
        f for f in uploaded_files
        if f.name not in {d["name"] for d in st.session_state.indexed_docs}
    ]
    if new_files:
        if st.button(
            f"⚡ Analyse & Index {len(new_files)} Document{'s' if len(new_files) > 1 else ''}",
            use_container_width=True,
            type="primary",
        ):
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                st.error("GROQ_API_KEY is not set.")
            else:
                # First doc of this batch resets only if collection is currently empty
                is_first_ever = len(st.session_state.indexed_docs) == 0

                for file_idx, uploaded_file in enumerate(new_files):
                    save_path = Path(settings.upload_directory) / uploaded_file.name
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    ingest_status = st.empty()
                    ingest_status.markdown(f"""
<div class="agent-spinner-wrap">
  <div class="agent-spinner"></div>
  <div class="agent-steps">
    <strong style="color:#e2e8f0;">{uploaded_file.name}</strong><br>
    Loading
    <span class="step-sep">→</span>
    Chunking
    <span class="step-sep">→</span>
    Embedding
    <span class="step-sep">→</span>
    Storing
  </div>
</div>
""", unsafe_allow_html=True)

                    try:
                        # Build pipeline once; reuse across files in batch
                        if st.session_state.policy_pipeline is None:
                            pipeline = PolicyRAGPipeline(
                                groq_api_key=api_key,
                                model_name=settings.groq_model,
                                top_k=5,
                                min_score=0.1,
                            )
                            st.session_state.policy_pipeline = pipeline
                        else:
                            pipeline = st.session_state.policy_pipeline

                        # Reset only for the very first document ever indexed
                        reset = is_first_ever and file_idx == 0

                        result = pipeline.run(
                            query="__index_only__",
                            pdf_path=str(save_path),
                            policy_type=policy_type,
                            reset_collection=reset,
                        )

                        if result.get("ingest_done"):
                            st.session_state.index_ready = True
                            st.session_state.indexed_docs.append(
                                {"name": uploaded_file.name, "chunks": result["chunk_count"]}
                            )
                            ingest_status.markdown(f"""
<div class="agent-spinner-wrap">
  <div class="agent-spinner-done">✅</div>
  <div class="agent-done-text">
    {result['chunk_count']} chunks indexed &nbsp;·&nbsp;
    <span style="color:#a78bfa;">{uploaded_file.name}</span>
  </div>
</div>
""", unsafe_allow_html=True)
                        else:
                            ingest_status.empty()
                            st.error(f"Indexing failed for {uploaded_file.name}")
                    except Exception as exc:
                        ingest_status.empty()
                        st.error(f"Ingest error ({uploaded_file.name}): {exc}")
                        st.exception(exc)
    else:
        st.info("All uploaded files are already indexed. Upload new files to add more.")

st.divider()

# ── Query Section ─────────────────────────────────────────────────────────────

st.subheader("💬 Ask the Policy Engine")

query = st.text_area(
    "Ask a question about the uploaded policy document:",
    height=100,
    placeholder="e.g. What are the penalties for non-compliance?",
)

if st.button("🚀 Ask Policy Engine", type="primary", use_container_width=True):
    if not st.session_state.index_ready:
        st.warning("Please upload and index a policy PDF first.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            st.error("GROQ_API_KEY is not set.")
        else:
            try:
                pipeline: PolicyRAGPipeline = st.session_state.policy_pipeline
                if pipeline is None:
                    pipeline = PolicyRAGPipeline(
                        groq_api_key=api_key,
                        model_name=settings.groq_model,
                        top_k=5,
                        min_score=0.1,
                    )
                    st.session_state.policy_pipeline = pipeline

                query_status = st.empty()
                query_status.markdown("""
<div class="agent-spinner-wrap">
  <div class="agent-spinner"></div>
  <div class="agent-steps">
    Retrieving
    <span class="step-sep">→</span>
    Grading
    <span class="step-sep">→</span>
    Generating
    <span class="step-sep">→</span>
    Verifying
  </div>
</div>
""", unsafe_allow_html=True)
                result = pipeline.run(
                    query=query.strip(),
                    policy_type=st.session_state.policy_type,
                )
                query_status.empty()

                # ── Answer card ───────────────────────────────────────
                answer = result.get("answer", "")
                if answer:
                    st.markdown("""
<div class="answer-card">
  <div class="answer-label">📜 Policy Answer</div>
""", unsafe_allow_html=True)
                    st.markdown(answer)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.warning(
                        "No answer could be generated. "
                        "The document may not contain information about this topic."
                    )

                # ── Policy citations ──────────────────────────────────────
                citations = result.get("policy_citations", [])
                if citations:
                    tags = "".join(f'<span class="citation-tag">📎 {c}</span>' for c in citations)
                    st.markdown(
                        f'<div style="margin:12px 0 4px 0;"><strong style="color:#a78bfa;">'
                        f'📎 Policy Citations</strong><br><br>{tags}</div>',
                        unsafe_allow_html=True,
                    )

                # ── Stats row ─────────────────────────────────────────────
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Relevant chunks", len(result.get("graded_docs", [])))
                col2.metric("Citations found", len(citations))
                col3.metric("Retrieval retries", result.get("retry_count", 0))
                col4.metric(
                    "Hallucination retries",
                    result.get("hallucination_retry_count", 0),
                )

                # ── Agent execution trace (commented out — uncomment to enable) ─
                # with st.expander("🔍 Agent Execution Trace", expanded=False):
                #     for log in result.get("logs", []):
                #         if "Supervisor" in log:
                #             st.info(log)
                #         elif "IngestAgent" in log:
                #             st.success(log)
                #         elif "RetrievalAgent" in log:
                #             st.info(log)
                #         elif "GenerationAgent" in log:
                #             st.success(log)
                #         else:
                #             st.text(log)

                # ── Relevant chunks (commented out — uncomment to enable) ────────
                # graded = result.get("graded_docs", [])
                # if graded:
                #     with st.expander(
                #         f"📚 Relevant Policy Chunks ({len(graded)})", expanded=False
                #     ):
                #         for idx, doc in enumerate(graded, start=1):
                #             src = doc["metadata"].get(
                #                 "source_file",
                #                 doc["metadata"].get("source", "unknown"),
                #             )
                #             page = doc["metadata"].get("page", "?")
                #             section = doc["metadata"].get("section_title", "")
                #             score = doc.get("similarity_score", 0.0)
                #             label = f"`{section}`" if section else "*no section detected*"
                #             st.markdown(
                #                 f"**Chunk {idx}** · {label} · "
                #                 f"`{src}` · page {page} · score `{score:.4f}`"
                #             )
                #             st.write(doc["content"][:500] + "...")
                #             st.divider()

                # ── All retrieved before grading (commented out — uncomment to enable)
                # retrieved = result.get("retrieved_docs", [])
                # if retrieved:
                #     with st.expander(
                #         f"🗂️ All Retrieved Chunks before Grading ({len(retrieved)})",
                #         expanded=False,
                #     ):
                #         for idx, doc in enumerate(retrieved, start=1):
                #             src = doc["metadata"].get(
                #                 "source_file",
                #                 doc["metadata"].get("source", "unknown"),
                #             )
                #             page = doc["metadata"].get("page", "?")
                #             section = doc["metadata"].get("section_title", "")
                #             score = doc.get("similarity_score", 0.0)
                #             flag = "✅ RELEVANT" if doc in graded else "❌ filtered"
                #             st.markdown(
                #                 f"**Chunk {idx}** {flag} · "
                #                 f"`{section or 'no section'}` · "
                #                 f"page {page} · score `{score:.4f}`"
                #             )
                #             st.write(doc["content"][:300] + "...")
                #             st.divider()

            except Exception as exc:
                st.error(f"Agent error: {exc}")
                st.exception(exc)
