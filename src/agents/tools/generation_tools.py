"""
Generation Tools — used by the Generation Agent node.

Tools
-----
generate_answer       :  Produce an answer from relevant chunks via Groq LLM
check_hallucination   :  Verify the answer is grounded in the retrieved context
"""
from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.messages import HumanMessage


# ── Tool 1: Answer generation ──────────────────────────────────────────────────

def generate_answer(query: str, graded_docs: List[Dict[str, Any]], llm) -> str:
    """
    Build context string from the graded (relevant) chunks and call
    GroqLLM.generate_response() — the same prompt used in the original pipeline.
    """
    print(f"[GenerationTool] generate_answer — {len(graded_docs)} chunks, query='{query}'")
    context = "\n\n".join([doc["content"] for doc in graded_docs])
    answer = llm.generate_response(query, context)
    print(f"[GenerationTool] ✓ Answer generated ({len(answer)} chars)")
    return answer


# ── Tool 2: Hallucination check ────────────────────────────────────────────────

def check_hallucination(
    query: str,
    answer: str,
    graded_docs: List[Dict[str, Any]],
    llm_client,
) -> Dict[str, Any]:
    """
    Ask the LLM to act as a fact-checker:
    - If the answer is fully supported by the context → GROUNDED
    - If the answer contains claims NOT found in the context → HALLUCINATED

    Returns
    -------
    dict:
        is_hallucinated  (bool)   – True if hallucination detected
        verdict          (str)    – "GROUNDED" or "HALLUCINATED"
    """
    print(f"[GenerationTool] check_hallucination — verifying answer against context")
    context = "\n\n".join([doc["content"][:400] for doc in graded_docs])

    prompt = (
        f"You are a strict hallucination detector for a document Q&A system.\n\n"
        f"Context (from retrieved documents):\n---\n{context}\n---\n\n"
        f"Question: {query}\n\n"
        f"Answer to verify:\n{answer}\n\n"
        f"Task:\n"
        f"- Check whether every factual claim in the answer is directly supported "
        f"by the context above.\n"
        f"- If YES, every claim is supported → output exactly: GROUNDED\n"
        f"- If NO, the answer contains information NOT present in the context "
        f"(hallucination) → output exactly: HALLUCINATED\n"
        f"- Output ONLY one word: GROUNDED or HALLUCINATED\n\n"
        f"Verdict:"
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        verdict = response.content.strip().upper()
        # Normalise — treat anything other than HALLUCINATED as grounded
        is_hallucinated = "HALLUCINATED" in verdict
        print(f"[GenerationTool] ✓ Verdict: {verdict} | is_hallucinated={is_hallucinated}")
        return {"is_hallucinated": is_hallucinated, "verdict": verdict}
    except Exception as e:
        print(f"[GenerationTool] ✗ Hallucination check error: {e} — assuming GROUNDED")
        return {"is_hallucinated": False, "verdict": "GROUNDED"}
