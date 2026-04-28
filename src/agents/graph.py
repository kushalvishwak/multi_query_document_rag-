"""
AgentRAGPipeline — LangGraph multi-agent RAG pipeline.

Graph topology
--------------

    START
      │
      ▼
  supervisor ──────────────────────────┐
      │ (no pdf / index exists)         │ (pdf_path given, not yet indexed)
      ▼                                 ▼
  retrieve  ◄────────────────────── ingest
      │                                 │
      ▼                                 │
   grade  ──────────────────────────────┘
      │ (relevant docs found)
      ▼
  generate
      │ (grounded)
      ▼
    END

Self-correcting loops
─────────────────────
  • grade → retrieve   : no relevant chunks found → retry with wider search
                         (max MAX_RETRIEVAL_RETRIES times)
  • generate → retrieve : hallucination detected → retry retrieval
                         (max MAX_HALLUCINATION_RETRIES times)

Agents / Nodes
--------------
  supervisor   – routes: ingest vs retrieve
  ingest       – Tool: load_and_index_pdf
  retrieve     – Tools: multi_query_retrieval, rerank_docs
  grade        – Tool: grade_documents  (LLM-as-judge)
  generate     – Tools: generate_answer, hallucination_check
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path when running standalone
sys.path.append(str(Path(__file__).resolve().parents[2]))

from typing import Any, Dict

from langgraph.graph import END, StateGraph

from src.agents.state import AgentState
from src.agents.tools.ingest_tools import load_and_index_pdf
from src.agents.tools.retrieval_tools import grade_documents, multi_query_retrieval, rerank_docs
from src.agents.tools.generation_tools import check_hallucination, generate_answer
from src.config.settings import settings
from src.llm.groq_client import GroqLLM
from src.pipeline.indexing import PDFIndexBuilder
from src.retrieval.retriever import RAGRetriever


class AgentRAGPipeline:
    """
    Multi-agent RAG pipeline built with LangGraph.

    Parameters
    ----------
    groq_api_key      : Groq API key
    model_name        : Groq model (defaults to settings.groq_model)
    top_k             : Chunks per query per retrieval call
    min_score         : Minimum similarity score threshold
    """

    MAX_RETRIEVAL_RETRIES = 2    # grade → retrieve loops before giving up
    MAX_HALLUCINATION_RETRIES = 1  # generate → retrieve loops before giving up

    # ── Init ──────────────────────────────────────────────────────────────────

    def __init__(
        self,
        groq_api_key: str,
        model_name: str | None = None,
        top_k: int = 5,
        min_score: float = 0.1,
    ):
        print("[AgentPipeline] Initialising multi-agent RAG pipeline...")

        self.llm = GroqLLM(
            model_name=model_name or settings.groq_model,
            api_key=groq_api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )
        # PDFIndexBuilder owns VectorStore + EmbeddingManager
        self.index_builder = PDFIndexBuilder()

        # RAGRetriever holds a reference to the *same* VectorStore object,
        # so after reset_collection() + add_documents() the retriever
        # automatically sees the updated collection.
        self.retriever = RAGRetriever(
            self.index_builder.vector_store,
            self.index_builder.embedding_manager,
        )

        self.top_k = top_k
        self.min_score = min_score

        self.graph = self._compile_graph()
        print("[AgentPipeline] ✓ Ready")

    # ── Node functions ────────────────────────────────────────────────────────

    def _supervisor_node(self, state: AgentState) -> Dict:
        """Decide whether we need to ingest a new PDF or go straight to retrieval."""
        if state.get("pdf_path") and not state.get("ingest_done"):
            msg = "[Supervisor] 📋 PDF detected, not yet indexed → routing to Ingest Agent"
        else:
            msg = "[Supervisor] 🔍 Index ready → routing to Retrieval Agent"
        print(msg)
        return {"logs": [msg]}

    def _ingest_node(self, state: AgentState) -> Dict:
        """
        Ingest Agent — runs the full ingest pipeline via one tool call.

        Tool used:  load_and_index_pdf
        """
        logs = ["[IngestAgent] 🚀 Starting ingestion pipeline..."]
        print(logs[-1])

        logs.append(
            f"[IngestAgent] 🔧 Tool › load_and_index_pdf  "
            f"path='{state['pdf_path']}'"
        )
        print(logs[-1])

        result = load_and_index_pdf(
            self.index_builder, state["pdf_path"], reset=True
        )

        if result["success"]:
            msg = f"[IngestAgent] ✅ Indexed {result['chunk_count']} chunks successfully"
        else:
            msg = (
                f"[IngestAgent] ❌ Indexing failed — "
                f"{result.get('error', 'no chunks created')}"
            )
        logs.append(msg)
        print(msg)

        return {
            "ingest_done": result["success"],
            "chunk_count": result["chunk_count"],
            "logs": logs,
        }

    def _retrieve_node(self, state: AgentState) -> Dict:
        """
        Retrieval Agent — multi-query retrieval + score-based rerank.

        Tools used:
            1. multi_query_retrieval
            2. rerank_docs
        """
        retry = state.get("retry_count", 0)
        # Widen the net on each retry
        effective_top_k = self.top_k + retry * 3
        effective_min_score = max(0.0, self.min_score - retry * 0.05)

        logs = [
            f"[RetrievalAgent] 🔍 Retrieval attempt {retry + 1} "
            f"(top_k={effective_top_k}, min_score={effective_min_score:.2f})"
        ]
        print(logs[-1])

        # Tool 1
        logs.append(
            f"[RetrievalAgent] 🔧 Tool › multi_query_retrieval"
        )
        print(logs[-1])
        docs = multi_query_retrieval(
            query=state["query"],
            retriever=self.retriever,
            llm=self.llm,
            top_k=effective_top_k,
            min_score=effective_min_score,
        )
        logs.append(f"[RetrievalAgent] Retrieved {len(docs)} unique chunks")
        print(logs[-1])

        # Tool 2
        top_n = self.top_k * 3
        logs.append(f"[RetrievalAgent] 🔧 Tool › rerank_docs  (keep top {top_n})")
        print(logs[-1])
        reranked = rerank_docs(docs, top_n=top_n)
        logs.append(f"[RetrievalAgent] After rerank: {len(reranked)} chunks")
        print(logs[-1])

        return {
            "retrieved_docs": reranked,
            "logs": logs,
        }

    def _grade_node(self, state: AgentState) -> Dict:
        """
        Retrieval Agent (grader step) — LLM judges chunk relevance.

        Tool used:  grade_documents
        """
        logs = [
            f"[RetrievalAgent] 🔧 Tool › grade_documents  "
            f"(grading {len(state['retrieved_docs'])} chunks)"
        ]
        print(logs[-1])

        graded = grade_documents(
            state["query"], state["retrieved_docs"], self.llm
        )

        if graded:
            msg = (
                f"[RetrievalAgent] ✅ {len(graded)}/{len(state['retrieved_docs'])} "
                f"chunks graded RELEVANT"
            )
            new_retry = state.get("retry_count", 0)  # keep as-is — we succeeded
        else:
            new_retry = state.get("retry_count", 0) + 1
            if new_retry <= self.MAX_RETRIEVAL_RETRIES:
                msg = (
                    f"[RetrievalAgent] ⚠️  No relevant chunks — "
                    f"scheduling retry {new_retry}/{self.MAX_RETRIEVAL_RETRIES}"
                )
            else:
                msg = (
                    f"[RetrievalAgent] ❌ No relevant chunks after "
                    f"{self.MAX_RETRIEVAL_RETRIES} retries — ending"
                )

        logs.append(msg)
        print(msg)

        return {
            "graded_docs": graded,
            "retry_count": new_retry,
            "logs": logs,
        }

    def _generate_node(self, state: AgentState) -> Dict:
        """
        Generation Agent — produce answer + verify it is grounded.

        Tools used:
            1. generate_answer
            2. check_hallucination
        """
        hal_retry = state.get("hallucination_retry_count", 0)
        logs = [
            f"[GenerationAgent] ✍️  Generating answer from "
            f"{len(state['graded_docs'])} relevant chunks..."
        ]
        print(logs[-1])

        # Tool 1
        logs.append("[GenerationAgent] 🔧 Tool › generate_answer")
        print(logs[-1])
        answer = generate_answer(state["query"], state["graded_docs"], self.llm)
        logs.append(f"[GenerationAgent] Answer generated ({len(answer)} chars)")
        print(logs[-1])

        # Tool 2
        logs.append("[GenerationAgent] 🔧 Tool › check_hallucination")
        print(logs[-1])
        check = check_hallucination(
            state["query"], answer, state["graded_docs"], self.llm
        )

        if check["is_hallucinated"]:
            msg = (
                f"[GenerationAgent] ⚠️  Hallucination detected — "
                f"retry {hal_retry + 1}/{self.MAX_HALLUCINATION_RETRIES + 1}"
            )
        else:
            msg = "[GenerationAgent] ✅ Answer verified — grounded in context"
        logs.append(msg)
        print(msg)

        return {
            "answer": answer,
            "is_hallucinated": check["is_hallucinated"],
            "hallucination_retry_count": hal_retry + 1,
            "logs": logs,
        }

    # ── Routing functions ─────────────────────────────────────────────────────

    def _route_from_supervisor(self, state: AgentState) -> str:
        if state.get("pdf_path") and not state.get("ingest_done"):
            return "ingest"
        return "retrieve"

    def _route_from_grade(self, state: AgentState) -> str:
        if state["graded_docs"]:
            return "generate"
        # retry_count was already incremented inside _grade_node
        if state["retry_count"] <= self.MAX_RETRIEVAL_RETRIES:
            return "retrieve"
        return END

    def _route_from_generate(self, state: AgentState) -> str:
        if (
            state.get("is_hallucinated")
            and state.get("hallucination_retry_count", 0) <= self.MAX_HALLUCINATION_RETRIES
        ):
            return "retrieve"
        return END

    # ── Graph compilation ─────────────────────────────────────────────────────

    def _compile_graph(self):
        g = StateGraph(AgentState)

        # Register nodes
        g.add_node("supervisor", self._supervisor_node)
        g.add_node("ingest",     self._ingest_node)
        g.add_node("retrieve",   self._retrieve_node)
        g.add_node("grade",      self._grade_node)
        g.add_node("generate",   self._generate_node)

        # Entry point
        g.set_entry_point("supervisor")

        # Edges
        g.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            {"ingest": "ingest", "retrieve": "retrieve"},
        )
        g.add_edge("ingest",   "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges(
            "grade",
            self._route_from_grade,
            {"generate": "generate", "retrieve": "retrieve", END: END},
        )
        g.add_conditional_edges(
            "generate",
            self._route_from_generate,
            {END: END, "retrieve": "retrieve"},
        )

        return g.compile()

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, query: str, pdf_path: str | None = None) -> Dict[str, Any]:
        """
        Run the full agentic RAG pipeline.

        Parameters
        ----------
        query     : User's question
        pdf_path  : Path to a PDF to index first (optional — omit if already indexed)

        Returns
        -------
        Final AgentState dict with keys:
            answer       – LLM-generated answer
            graded_docs  – chunks used as context
            logs         – full execution trace
            ...plus all other state fields
        """
        print(f"\n{'=' * 60}")
        print(f"[AgentPipeline] ▶ Query : '{query}'")
        if pdf_path:
            print(f"[AgentPipeline] ▶ PDF   : '{pdf_path}'")
        print(f"{'=' * 60}")

        initial_state: AgentState = {
            "query":                    query,
            "pdf_path":                 pdf_path,
            "ingest_done":              False,
            "chunk_count":              0,
            "retrieved_docs":           [],
            "graded_docs":              [],
            "retry_count":              0,
            "answer":                   "",
            "is_hallucinated":          False,
            "hallucination_retry_count": 0,
            "logs":                     [],
        }

        result = self.graph.invoke(initial_state)
        print(f"[AgentPipeline] ✓ Pipeline complete")
        return result
