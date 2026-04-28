"""
PolicyRAGPipeline — LangGraph multi-agent RAG pipeline tuned for policy documents.

Differences from AgentRAGPipeline (graph.py)
---------------------------------------------
1. Uses PolicyPDFIndexBuilder  → section/clause-aware chunking
2. Uses policy-specific tools  → policy vocabulary in query expansion,
   policy-aware relevance grading, structured answer with citations,
   stricter hallucination check
3. Runs generate_policy_summary immediately after ingestion
4. Adds policy_type, policy_summary, policy_citations to state
5. Routes directly to END after ingest when query == "__index_only__"
   (avoids a wasteful retrieve-grade cycle for the index-only run)

Graph topology
--------------
    START
      │
      ▼
  supervisor ──────────────────────────────────────────┐
      │ (no pdf / already indexed)                      │ (pdf_path given, not indexed)
      ▼                                                 ▼
  retrieve  ◄──────────────────────────────────────  ingest
      │                                                 │ (__index_only__)
      ▼                                                 └──────────────────► END
   grade
      │ (relevant docs found)           ┌── retry (no relevant docs, max 2×) ──┘
      ▼
  generate
      │ (grounded)                      ┌── retry (hallucinated, max 1×) ──┘
      ▼
    END
"""

from __future__ import annotations

import operator
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from typing_extensions import TypedDict

sys.path.append(str(Path(__file__).resolve().parents[2]))

from langgraph.graph import END, StateGraph

from src.agents.tools.policy_tools import (
    extract_policy_citations,
    generate_policy_summary,
    policy_check_hallucination,
    policy_generate_answer,
    policy_grade_documents,
    policy_multi_query_retrieval,
)
from src.agents.tools.retrieval_tools import rerank_docs
from src.config.settings import settings
from src.llm.groq_client import GroqLLM
from src.pipeline.policy_indexing import PolicyPDFIndexBuilder
from src.retrieval.retriever import RAGRetriever


# ── State ─────────────────────────────────────────────────────────────────────

class PolicyAgentState(TypedDict):
    # ── Input ──────────────────────────────────────────────────
    query: str
    pdf_path: Optional[str]
    policy_type: str                      # HR Policy / IT / Finance / Legal / General
    reset_collection: bool                # True = wipe DB first; False = append

    # ── Ingest phase ───────────────────────────────────────────
    ingest_done: bool
    chunk_count: int
    policy_summary: str                   # Generated right after indexing

    # ── Retrieval phase ────────────────────────────────────────
    retrieved_docs: List[Dict[str, Any]]
    graded_docs: List[Dict[str, Any]]
    retry_count: int

    # ── Generation phase ───────────────────────────────────────
    answer: str
    policy_citations: List[str]           # Extracted section/clause references
    is_hallucinated: bool
    hallucination_retry_count: int

    # ── Execution trace ────────────────────────────────────────
    logs: Annotated[List[str], operator.add]  # reducer: append, never replace


# ── Pipeline ──────────────────────────────────────────────────────────────────

class PolicyRAGPipeline:
    """
    Multi-agent RAG pipeline for policy documents, built with LangGraph.

    Parameters
    ----------
    groq_api_key  : Groq API key
    model_name    : Groq model (defaults to settings.groq_model)
    top_k         : Chunks per query per retrieval call
    min_score     : Minimum similarity score threshold
    """

    MAX_RETRIEVAL_RETRIES = 2
    MAX_HALLUCINATION_RETRIES = 1

    # ── Init ──────────────────────────────────────────────────────────────────

    def __init__(
        self,
        groq_api_key: str,
        model_name: str | None = None,
        top_k: int = 5,
        min_score: float = 0.1,
    ):
        print("[PolicyPipeline] Initialising policy-aware multi-agent RAG pipeline...")

        self.llm = GroqLLM(
            model_name=model_name or settings.groq_model,
            api_key=groq_api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
        )
        self.index_builder = PolicyPDFIndexBuilder()
        self.retriever = RAGRetriever(
            self.index_builder.vector_store,
            self.index_builder.embedding_manager,
        )
        self.top_k = top_k
        self.min_score = min_score
        self.graph = self._compile_graph()
        print("[PolicyPipeline] ✓ Ready")

    # ── Nodes ─────────────────────────────────────────────────────────────────

    def _supervisor_node(self, state: PolicyAgentState) -> Dict:
        if state.get("pdf_path") and not state.get("ingest_done"):
            msg = (
                f"[Supervisor] 📋 PDF detected, not indexed → "
                f"Ingest Agent (policy_type='{state.get('policy_type', 'General')}')"
            )
        else:
            msg = (
                f"[Supervisor] 🔍 Index ready → "
                f"Retrieval Agent (policy_type='{state.get('policy_type', 'General')}')"
            )
        print(msg)
        return {"logs": [msg]}

    def _ingest_node(self, state: PolicyAgentState) -> Dict:
        """
        Ingest Agent
        ─────────────
        1. load_and_index_pdf  (PolicyPDFIndexBuilder — section-aware chunking)
        """
        logs = ["[IngestAgent] 🚀 Starting policy-aware ingestion..."]
        print(logs[-1])

        logs.append(
            f"[IngestAgent] 🔧 Tool › PolicyPDFIndexBuilder.build_from_single_pdf"
            f"  path='{state['pdf_path']}'"
        )
        print(logs[-1])

        try:
            chunk_count = self.index_builder.build_from_single_pdf(
                state["pdf_path"], reset_collection=state.get("reset_collection", True)
            )
            ingest_done = chunk_count > 0
        except Exception as e:
            msg = f"[IngestAgent] ❌ Ingestion failed: {e}"
            logs.append(msg)
            print(msg)
            return {"ingest_done": False, "chunk_count": 0, "policy_summary": "", "logs": logs}

        msg = f"[IngestAgent] ✅ Indexed {chunk_count} policy-aware chunks"
        logs.append(msg)
        print(msg)

        return {
            "ingest_done": ingest_done,
            "chunk_count": chunk_count,
            "policy_summary": "",
            "logs": logs,
        }

    def _retrieve_node(self, state: PolicyAgentState) -> Dict:
        """
        Retrieval Agent
        ────────────────
        1. policy_multi_query_retrieval  (policy vocabulary query expansion)
        2. rerank_docs                   (score-based, keep top_k×3)
        """
        retry = state.get("retry_count", 0)
        effective_top_k = self.top_k + retry * 3
        effective_min_score = max(0.0, self.min_score - retry * 0.05)

        logs = [
            f"[RetrievalAgent] 🔍 Retrieval attempt {retry + 1} "
            f"(top_k={effective_top_k}, min_score={effective_min_score:.2f})"
        ]
        print(logs[-1])

        # Tool 1
        logs.append("[RetrievalAgent] 🔧 Tool › policy_multi_query_retrieval")
        print(logs[-1])
        docs = policy_multi_query_retrieval(
            query=state["query"],
            policy_type=state.get("policy_type", "General"),
            retriever=self.retriever,
            llm_client=self.llm,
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

        return {"retrieved_docs": reranked, "logs": logs}

    def _grade_node(self, state: PolicyAgentState) -> Dict:
        """
        Grade Node (Retrieval Agent — LLM-as-judge step)
        ──────────────────────────────────────────────────
        Tool: policy_grade_documents
        """
        logs = [
            f"[RetrievalAgent] 🔧 Tool › policy_grade_documents  "
            f"(grading {len(state['retrieved_docs'])} chunks)"
        ]
        print(logs[-1])

        graded = policy_grade_documents(
            state["query"],
            state["retrieved_docs"],
            state.get("policy_type", "General"),
            self.llm,
        )

        if graded:
            new_retry = state.get("retry_count", 0)
            msg = (
                f"[RetrievalAgent] ✅ {len(graded)}/{len(state['retrieved_docs'])} "
                f"chunks graded RELEVANT"
            )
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
                    f"{self.MAX_RETRIEVAL_RETRIES} retries"
                )

        logs.append(msg)
        print(msg)
        return {"graded_docs": graded, "retry_count": new_retry, "logs": logs}

    def _generate_node(self, state: PolicyAgentState) -> Dict:
        """
        Generation Agent
        ─────────────────
        1. policy_generate_answer      (structured: answer / reference / exceptions)
        2. extract_policy_citations    (section/clause refs from answer + metadata)
        3. policy_check_hallucination  (stricter: modal verbs, citations, scope)
        """
        hal_retry = state.get("hallucination_retry_count", 0)
        logs = [
            f"[GenerationAgent] ✍️  Generating policy answer from "
            f"{len(state['graded_docs'])} relevant chunks..."
        ]
        print(logs[-1])

        # Tool 1
        logs.append("[GenerationAgent] 🔧 Tool › policy_generate_answer")
        print(logs[-1])
        answer = policy_generate_answer(
            state["query"],
            state["graded_docs"],
            state.get("policy_type", "General"),
            self.llm,
        )
        logs.append(f"[GenerationAgent] Answer generated ({len(answer)} chars)")
        print(logs[-1])

        # Tool 2
        logs.append("[GenerationAgent] 🔧 Tool › extract_policy_citations")
        print(logs[-1])
        citations = extract_policy_citations(answer, state["graded_docs"])
        logs.append(f"[GenerationAgent] ✅ {len(citations)} citations extracted")
        print(logs[-1])

        # Tool 3
        logs.append("[GenerationAgent] 🔧 Tool › policy_check_hallucination")
        print(logs[-1])
        check = policy_check_hallucination(
            state["query"], answer, state["graded_docs"], self.llm
        )

        if check["is_hallucinated"]:
            msg = (
                f"[GenerationAgent] ⚠️  Hallucination detected — "
                f"retry {hal_retry + 1}/{self.MAX_HALLUCINATION_RETRIES + 1}"
            )
        else:
            msg = "[GenerationAgent] ✅ Answer verified — grounded in policy context"
        logs.append(msg)
        print(msg)

        return {
            "answer": answer,
            "policy_citations": citations,
            "is_hallucinated": check["is_hallucinated"],
            "hallucination_retry_count": hal_retry + 1,
            "logs": logs,
        }

    # ── Routing ───────────────────────────────────────────────────────────────

    def _route_from_supervisor(self, state: PolicyAgentState) -> str:
        if state.get("pdf_path") and not state.get("ingest_done"):
            return "ingest"
        return "retrieve"

    def _route_from_ingest(self, state: PolicyAgentState) -> str:
        """After ingest: skip retrieval if this was an index-only run."""
        if state.get("query", "").strip() == "__index_only__":
            return END
        return "retrieve"

    def _route_from_grade(self, state: PolicyAgentState) -> str:
        if state["graded_docs"]:
            return "generate"
        if state["retry_count"] <= self.MAX_RETRIEVAL_RETRIES:
            return "retrieve"
        return END

    def _route_from_generate(self, state: PolicyAgentState) -> str:
        if (
            state.get("is_hallucinated")
            and state.get("hallucination_retry_count", 0) <= self.MAX_HALLUCINATION_RETRIES
        ):
            return "retrieve"
        return END

    # ── Graph compilation ─────────────────────────────────────────────────────

    def _compile_graph(self):
        g = StateGraph(PolicyAgentState)

        g.add_node("supervisor", self._supervisor_node)
        g.add_node("ingest",     self._ingest_node)
        g.add_node("retrieve",   self._retrieve_node)
        g.add_node("grade",      self._grade_node)
        g.add_node("generate",   self._generate_node)

        g.set_entry_point("supervisor")

        g.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            {"ingest": "ingest", "retrieve": "retrieve"},
        )
        g.add_conditional_edges(
            "ingest",
            self._route_from_ingest,
            {"retrieve": "retrieve", END: END},
        )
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

    def run(
        self,
        query: str,
        pdf_path: str | None = None,
        policy_type: str = "General",
        reset_collection: bool = True,
    ) -> Dict[str, Any]:
        """
        Run the full policy-agentic RAG pipeline.

        Parameters
        ----------
        query        : User's question (use "__index_only__" for ingest-only runs)
        pdf_path     : Path to PDF to index (None if already indexed)
        policy_type  : HR Policy / IT / Finance / Legal / Compliance / General

        Returns
        -------
        Final PolicyAgentState dict — key fields:
            answer           – structured policy answer
            policy_summary   – generated after ingest
            policy_citations – extracted section/clause references
            graded_docs      – chunks used as context
            logs             – full execution trace
        """
        print(f"\n{'=' * 60}")
        print(f"[PolicyPipeline] ▶ query='{query}' | policy_type='{policy_type}'")
        if pdf_path:
            print(f"[PolicyPipeline] ▶ pdf='{pdf_path}'")
        print(f"{'=' * 60}")

        initial_state: PolicyAgentState = {
            "query":                     query,
            "pdf_path":                  pdf_path,
            "policy_type":               policy_type,
            "reset_collection":          reset_collection,
            "ingest_done":               False,
            "chunk_count":               0,
            "policy_summary":            "",
            "retrieved_docs":            [],
            "graded_docs":               [],
            "retry_count":               0,
            "answer":                    "",
            "policy_citations":          [],
            "is_hallucinated":           False,
            "hallucination_retry_count": 0,
            "logs":                      [],
        }

        result = self.graph.invoke(initial_state)
        print("[PolicyPipeline] ✓ Pipeline complete")
        return result
