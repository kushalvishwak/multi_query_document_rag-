"""
AgentState — the single shared state object that flows through every node
in the LangGraph multi-agent RAG pipeline.

All node functions READ from this state and RETURN a partial dict that
LangGraph merges back into the state before calling the next node.

The `logs` field uses operator.add as a reducer so each node's log lines
are APPENDED (not replaced) — giving us a full execution trace at the end.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # ── Input ──────────────────────────────────────────────────
    query: str                          # User's question
    pdf_path: Optional[str]             # Path to PDF (None if index already built)

    # ── Ingest phase ───────────────────────────────────────────
    ingest_done: bool                   # True after PDF has been indexed
    chunk_count: int                    # How many chunks were stored

    # ── Retrieval phase ────────────────────────────────────────
    retrieved_docs: List[Dict[str, Any]]  # Raw docs from vector store
    graded_docs: List[Dict[str, Any]]     # Docs kept after LLM relevance grading
    retry_count: int                      # Retrieval retry counter (max 2)

    # ── Generation phase ───────────────────────────────────────
    answer: str                           # Final LLM answer
    is_hallucinated: bool                 # True if hallucination check failed
    hallucination_retry_count: int        # Hallucination retry counter (max 1)

    # ── Execution trace ────────────────────────────────────────
    # Annotated with operator.add → each node's list is APPENDED, not replaced
    logs: Annotated[List[str], operator.add]
