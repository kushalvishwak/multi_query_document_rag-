"""
Retrieval Tools — used by the Retrieval Agent node.

Tools
-----
multi_query_retrieval  :  Generate query variations with LLM → retrieve from ChromaDB
rerank_docs            :  Score-based reranking, keep top-N by similarity
grade_documents        :  LLM-as-judge — keeps only chunks relevant to the question
"""
from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.messages import HumanMessage


# ── Tool 1: Multi-query retrieval ──────────────────────────────────────────────

def multi_query_retrieval(
    query: str,
    retriever,
    llm,
    top_k: int = 5,
    min_score: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    1. Ask the LLM to generate N alternative phrasings of `query`.
    2. Retrieve top_k chunks from ChromaDB for each phrasing.
    3. Deduplicate and return all unique chunks above min_score.

    Relies on the existing RAGRetriever.multi_retrieve() which already
    implements deduplication and score-based sorting.
    """
    print(f"[RetrievalTool] multi_query_retrieval — query='{query}', top_k={top_k}, min_score={min_score}")
    sub_queries = llm.generate_multi_queries(query, n=4)
    all_queries = [query] + sub_queries
    docs = retriever.multi_retrieve(all_queries, top_k=top_k, score_threshold=min_score)
    print(f"[RetrievalTool] ✓ Retrieved {len(docs)} unique chunks")
    return docs


# ── Tool 2: Rerank ─────────────────────────────────────────────────────────────

def rerank_docs(docs: List[Dict[str, Any]], top_n: int = 15) -> List[Dict[str, Any]]:
    """
    Simple score-based reranking.
    Sorts by similarity_score descending and keeps the top_n chunks.
    This is a lightweight alternative to a cross-encoder reranker —
    it ensures the LLM grader only sees the most promising chunks.
    """
    print(f"[RetrievalTool] rerank_docs — keeping top {top_n} of {len(docs)} docs")
    sorted_docs = sorted(docs, key=lambda x: x["similarity_score"], reverse=True)
    reranked = sorted_docs[:top_n]
    print(f"[RetrievalTool] ✓ After rerank: {len(reranked)} chunks")
    return reranked


# ── Tool 3: LLM-as-judge relevance grader ──────────────────────────────────────

def grade_documents(
    query: str,
    docs: List[Dict[str, Any]],
    llm_client,
) -> List[Dict[str, Any]]:
    """
    Send all retrieved chunks to the LLM in a single batch call.
    The LLM returns the numbers of the chunks that are actually relevant
    to answering the question.  Irrelevant chunks are discarded so the
    generation agent works with clean, focused context.

    Returns
    -------
    List of relevant doc dicts (subset of `docs`).
    Falls back to returning all docs if the LLM call fails.
    """
    if not docs:
        print("[GradeTool] No docs to grade")
        return []

    print(f"[GradeTool] grade_documents — grading {len(docs)} chunks for query: '{query}'")

    # Build numbered chunk previews for the prompt
    chunks_text = ""
    for i, doc in enumerate(docs):
        preview = doc["content"][:300].replace("\n", " ").strip()
        chunks_text += f"\n[Chunk {i + 1}]: {preview}\n"

    prompt = (
        f"You are a relevance grader for a document Q&A system.\n\n"
        f"Question: {query}\n\n"
        f"Below are numbered document chunks:\n{chunks_text}\n"
        f"Task:\n"
        f"- Identify which chunk numbers contain information useful for answering the question.\n"
        f"- A chunk is relevant if it contains ANY information that helps answer the question, "
        f"even partially.\n"
        f"- Output ONLY a comma-separated list of relevant chunk numbers, e.g.: 1,3,5\n"
        f"- If NO chunks are relevant, output exactly: NONE\n\n"
        f"Relevant chunk numbers:"
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        output = response.content.strip()
        print(f"[GradeTool] LLM response: '{output}'")

        if output.upper() == "NONE" or not output:
            print("[GradeTool] ✓ 0 chunks graded relevant")
            return []

        # Parse "1,3,5" → [0, 2, 4] (0-based indices)
        relevant_indices = []
        for part in output.replace(" ", "").split(","):
            try:
                idx = int(part) - 1
                if 0 <= idx < len(docs):
                    relevant_indices.append(idx)
            except ValueError:
                pass

        relevant_docs = [docs[i] for i in relevant_indices]
        print(f"[GradeTool] ✓ {len(relevant_docs)}/{len(docs)} chunks graded RELEVANT")
        return relevant_docs

    except Exception as e:
        print(f"[GradeTool] ✗ Grading error: {e} — returning all docs as fallback")
        return docs
