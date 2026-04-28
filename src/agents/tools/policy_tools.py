"""
Policy-specific tools used by PolicyRAGPipeline nodes.

Tools
-----
policy_multi_query_retrieval  — Query expansion with policy-domain vocabulary
policy_grade_documents        — LLM relevance judge aware of policy structure
policy_generate_answer        — Structured answer: rule / reference / exceptions
policy_check_hallucination    — Stricter check: flags modal softening & scope drift
extract_policy_citations      — Regex + metadata extraction of section references
generate_policy_summary       — Post-ingest structured policy summary
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage


# ── Citation regex — matches "Section 4", "Clause 7.1 – Title", etc. ──────────
_CITATION_RE = re.compile(
    r"\b(?:Section|Clause|Article|Chapter|Part)\s+[\d\.]+\b[^.\n]*",
    re.IGNORECASE,
)


# ── Tool 1: Policy-aware multi-query retrieval ─────────────────────────────────

def policy_multi_query_retrieval(
    query: str,
    policy_type: str,
    retriever,
    llm_client,
    top_k: int = 5,
    min_score: float = 0.1,
) -> List[Dict[str, Any]]:
    """
    Generate policy-domain query variations then retrieve from ChromaDB.

    The key difference from the generic version: the LLM knows the policy_type
    and is instructed to use policy-specific vocabulary — clause, provision,
    obligation, penalty, exception, effective date — rather than generic synonyms.
    This means "can employees work from home?" also expands to
    "remote work provision", "work from home clause obligations", etc.
    which are far more likely to match actual policy document text.
    """
    print(
        f"[PolicyRetrievalTool] policy_multi_query_retrieval — "
        f"query='{query}', policy_type='{policy_type}', top_k={top_k}"
    )

    prompt = (
        f"You are a {policy_type} policy document retrieval expert.\n\n"
        f"Original question: {query}\n\n"
        f"Generate 4 alternative search queries to find the relevant information "
        f"inside a {policy_type} policy document.\n\n"
        f"Rules:\n"
        f"- Use policy-specific vocabulary: clause, section, provision, article, rule, "
        f"obligation, restriction, penalty, exception, effective date, applicability, "
        f"compliance requirement, definition, shall, must, prohibited, entitled\n"
        f"- Include both formal/legal phrasings and plain-language phrasings\n"
        f"- Think about exact phrases that would appear verbatim in policy text\n"
        f"- Do NOT change the core intent of the original question\n\n"
        f"Output ONLY 4 alternative questions, one per line. No numbering, no labels."
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        sub_queries = [
            q.strip()
            for q in response.content.strip().split("\n")
            if q.strip()
        ][:4]
        print(f"[PolicyRetrievalTool] Generated {len(sub_queries)} policy query variations")
        for i, q in enumerate(sub_queries):
            print(f"  [{i+1}] {q}")
    except Exception as e:
        print(f"[PolicyRetrievalTool] Query generation error: {e}")
        sub_queries = []

    all_queries = [query] + sub_queries
    docs = retriever.multi_retrieve(all_queries, top_k=top_k, score_threshold=min_score)
    print(f"[PolicyRetrievalTool] ✓ Retrieved {len(docs)} unique chunks")
    return docs


# ── Tool 2: Policy-aware relevance grader ──────────────────────────────────────

def policy_grade_documents(
    query: str,
    docs: List[Dict[str, Any]],
    policy_type: str,
    llm_client,
) -> List[Dict[str, Any]]:
    """
    LLM-as-judge grader tuned for policy documents.

    Additional policy-specific grading rules vs generic grade_documents:
    - Chunks with section/clause headers are relevant even if they just
      establish scope — they provide the structural context needed to
      interpret other clauses
    - Exception and condition clauses are relevant to almost any policy question
    - Definition sections are relevant when the query uses a defined term
    - Boilerplate (signatures, table of contents entries, page headers)
      should be filtered out
    """
    if not docs:
        return []

    print(
        f"[PolicyGradeTool] policy_grade_documents — "
        f"grading {len(docs)} chunks for: '{query}'"
    )

    chunks_text = ""
    for i, doc in enumerate(docs):
        section = doc["metadata"].get("section_title", "")
        section_label = f" [Section: {section}]" if section else ""
        preview = doc["content"][:350].replace("\n", " ").strip()
        chunks_text += f"\n[Chunk {i + 1}]{section_label}: {preview}\n"

    prompt = (
        f"You are a relevance grader for a {policy_type} policy Q&A system.\n\n"
        f"Question: {query}\n\n"
        f"Document chunks:\n{chunks_text}\n"
        f"Grading rules:\n"
        f"- Mark as RELEVANT if the chunk contains ANY information useful for answering, "
        f"even partially\n"
        f"- Section/clause headers and scope statements are RELEVANT — they establish "
        f"which rules apply\n"
        f"- Exception and condition clauses are RELEVANT to most policy questions\n"
        f"- Definition sections are RELEVANT if the question uses a defined term\n"
        f"- Pure boilerplate (blank signature lines, lone page numbers, table of "
        f"contents entries with no content) are NOT relevant\n\n"
        f"Output ONLY a comma-separated list of relevant chunk numbers, e.g.: 1,3,5\n"
        f"If NO chunks are relevant, output exactly: NONE\n\n"
        f"Relevant chunk numbers:"
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        output = response.content.strip()
        print(f"[PolicyGradeTool] LLM verdict: '{output}'")

        if output.upper() == "NONE" or not output:
            print("[PolicyGradeTool] ✓ 0 chunks graded relevant")
            return []

        relevant_indices = []
        for part in output.replace(" ", "").split(","):
            try:
                idx = int(part) - 1
                if 0 <= idx < len(docs):
                    relevant_indices.append(idx)
            except ValueError:
                pass

        relevant_docs = [docs[i] for i in relevant_indices]
        print(
            f"[PolicyGradeTool] ✓ {len(relevant_docs)}/{len(docs)} chunks graded RELEVANT"
        )
        return relevant_docs

    except Exception as e:
        print(f"[PolicyGradeTool] ✗ Grading error: {e} — returning all docs as fallback")
        return docs


# ── Tool 3: Policy-structured answer generation ────────────────────────────────

def policy_generate_answer(
    query: str,
    graded_docs: List[Dict[str, Any]],
    policy_type: str,
    llm_client,
) -> str:
    """
    Generate a structured policy answer from relevant chunks.

    Output format (LLM fills in only what the context supports):
        ANSWER      — direct response to the question
        REFERENCE   — Section/Clause number and title
        APPLIES TO  — who or what this rule covers
        MANDATORY   — what must/shall be done (binding obligations)
        EXCEPTIONS  — conditions or exemptions, if any
        EFFECTIVE   — effective date or period, if stated
    """
    print(
        f"[PolicyGenerationTool] policy_generate_answer — "
        f"{len(graded_docs)} chunks, policy_type='{policy_type}', query='{query}'"
    )

    # ── Build labelled context — each chunk tagged with its source document ──
    source_files = []
    labelled_chunks = []
    for doc in graded_docs:
        src = doc["metadata"].get("source_file") or doc["metadata"].get("source", "Unknown Document")
        src_label = os.path.basename(src)  # just filename, no full path
        if src_label not in source_files:
            source_files.append(src_label)
        section = doc["metadata"].get("section_title", "")
        section_tag = f" | Section: {section}" if section else ""
        labelled_chunks.append(
            f"[SOURCE: {src_label}{section_tag}]\n{doc['content']}"
        )

    context = "\n\n---\n\n".join(labelled_chunks)
    multi_doc = len(source_files) > 1
    doc_list_str = "\n".join(f"  - {n}" for n in source_files)

    # ── Build prompt — multi-doc vs single-doc format ───────────────────────
    if multi_doc:
        format_instructions = (
            f"ANSWER FORMAT (multiple documents detected — organise by document):\n\n"
            f"**Overview:**\n"
            f"[2-3 sentence summary that directly answers the question across all documents]\n\n"
            + "".join(
                f"---\n\n"
                f"**Document {i+1}: {name}**\n\n"
                f"**What it covers:** [1-2 sentences about this document's purpose/scope]\n\n"
                f"**Key Rules & Requirements:**\n"
                f"[Bullet points of the most important rules, obligations, or policies — "
                f"use exact section numbers when available]\n\n"
                f"**Who it applies to:** [Scope from this document]\n\n"
                f"**Important Conditions / Exceptions:** [Any conditions or exceptions, or 'None stated']\n\n"
                for i, name in enumerate(source_files)
            ) +
            f"---\n\n"
            f"**Effective / Dates:** [Any dates or effective periods mentioned across all documents, or 'Not specified']"
        )
    else:
        format_instructions = (
            f"ANSWER FORMAT:\n\n"
            f"**Answer:**\n[Direct answer to the question]\n\n"
            f"**Policy Reference:** [Section/Clause number and title, or 'Not specified']\n\n"
            f"**Applies To:** [Who or what this applies to, or 'All, unless stated otherwise']\n\n"
            f"**Mandatory Requirements (must/shall):**\n"
            f"[Bullet points of binding obligations, or 'None specified']\n\n"
            f"**Exceptions / Conditions:** [Any exceptions or conditions, or 'None specified']\n\n"
            f"**Effective:** [Date, period, or condition, or 'Not specified']"
        )

    doc_note = (
        f"There are {len(source_files)} documents in context:\n{doc_list_str}\n"
        f"Each chunk is tagged with [SOURCE: filename]. Use these tags to correctly "
        f"attribute every fact to its source document.\n\n"
        if multi_doc else ""
    )

    prompt = (
        f"You are an expert {policy_type} policy analyst. "
        f"Answer the question using ONLY the policy context provided below.\n\n"
        f"{doc_note}"
        f"POLICY CONTEXT:\n---\n{context}\n---\n\n"
        f"QUESTION: {query}\n\n"
        f"INSTRUCTIONS:\n"
        f"1. Use ONLY information present in the context above\n"
        f"2. NEVER mix up facts from different documents — each fact must be clearly tied to its source\n"
        f"3. Preserve exact obligation language — do NOT soften 'must'/'shall' to 'should'/'may'\n"
        f"4. Always include section/clause numbers when they appear in context\n"
        f"5. If the question is general (e.g. 'what is this about'), give a clear overview per document\n\n"
        f"{format_instructions}\n\n"
        f"ANSWER:"
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        print(
            f"[PolicyGenerationTool] ✓ Answer generated ({len(response.content)} chars)"
        )
        return response.content
    except Exception as e:
        print(f"[PolicyGenerationTool] ✗ Generation error: {e}")
        raise


# ── Tool 4: Stricter policy hallucination check ────────────────────────────────

def policy_check_hallucination(
    query: str,
    answer: str,
    graded_docs: List[Dict[str, Any]],
    llm_client,
) -> Dict[str, Any]:
    """
    Stricter hallucination check for policy answers.

    Checks beyond the generic version:
    - Modal verb drift   : answer uses 'should'/'may' where context says 'must'/'shall'
    - Fabricated citations: answer cites a section/clause number not in context
    - Scope expansion    : answer applies the rule to more people than context states

    If any of these are true → HALLUCINATED verdict.
    """
    print("[PolicyGenerationTool] policy_check_hallucination — verifying answer")
    context = "\n\n".join([doc["content"][:400] for doc in graded_docs])

    prompt = (
        f"You are a strict policy hallucination detector.\n\n"
        f"Policy context:\n---\n{context}\n---\n\n"
        f"Question: {query}\n\n"
        f"Answer to verify:\n{answer}\n\n"
        f"Check ALL of the following:\n"
        f"1. FACTUAL ACCURACY: Every factual claim in the answer is supported by context\n"
        f"2. MODAL VERB ACCURACY: The answer does NOT soften 'must'/'shall' to "
        f"'should'/'may', and does NOT strengthen 'should' to 'must'\n"
        f"3. CITATION ACCURACY: Every section/clause number cited in the answer "
        f"actually appears in the context (no fabricated section numbers)\n"
        f"4. SCOPE ACCURACY: The answer does not apply rules to more people or "
        f"situations than the context specifies\n\n"
        f"If ALL four checks pass → output exactly: GROUNDED\n"
        f"If ANY check fails → output exactly: HALLUCINATED\n"
        f"Output ONLY one word.\n\n"
        f"Verdict:"
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        verdict = response.content.strip().upper()
        is_hallucinated = "HALLUCINATED" in verdict
        print(
            f"[PolicyGenerationTool] ✓ Verdict: {verdict} | "
            f"is_hallucinated={is_hallucinated}"
        )
        return {"is_hallucinated": is_hallucinated, "verdict": verdict}
    except Exception as e:
        print(f"[PolicyGenerationTool] ✗ Hallucination check error: {e} — assuming GROUNDED")
        return {"is_hallucinated": False, "verdict": "GROUNDED"}


# ── Tool 5: Extract policy citations from answer + chunk metadata ──────────────

def extract_policy_citations(
    answer: str, graded_docs: List[Dict[str, Any]]
) -> List[str]:
    """
    Compile a list of all section/clause references from two sources:
    1. Regex scan of the answer text for "Section X", "Clause Y", etc.
    2. section_title metadata from graded_docs that look like structural headers

    Returns a deduplicated sorted list.
    """
    citations: set[str] = set()

    # Source 1: answer text
    for match in _CITATION_RE.finditer(answer):
        citations.add(match.group(0).strip())

    # Source 2: chunk metadata
    for doc in graded_docs:
        title = doc.get("metadata", {}).get("section_title", "")
        if not title:
            continue
        # Keep if it looks like a structural heading
        if _CITATION_RE.search(title) or re.match(r"^\d+\.\d", title):
            citations.add(title.strip())

    result = sorted(list(citations))
    print(f"[CitationTool] ✓ Extracted {len(result)} citations")
    return result


# ── Tool 6: Post-ingest policy summary ────────────────────────────────────────

def generate_policy_summary(
    retriever,
    llm_client,
    policy_type: str,
) -> str:
    """
    Generate a structured policy summary immediately after indexing.

    Queries the vector store with four targeted searches (purpose, scope,
    effective date, key obligations) to surface the most informative
    introductory chunks, then asks the LLM to produce a structured summary.
    """
    print(f"[SummaryTool] generate_policy_summary — policy_type='{policy_type}'")

    summary_queries = [
        "purpose objective overview introduction of this policy",
        "scope applicability who this policy applies to",
        "effective date validity commencement",
        "key obligations requirements rules responsibilities",
    ]

    seen_ids: set[str] = set()
    summary_docs: List[Dict[str, Any]] = []
    for q in summary_queries:
        docs = retriever.retrieve(q, top_k=3, score_threshold=0.0)
        for doc in docs:
            if doc["id"] not in seen_ids:
                seen_ids.add(doc["id"])
                summary_docs.append(doc)

    if not summary_docs:
        return "Summary not available — document may not have been indexed yet."

    context = "\n\n".join([doc["content"][:500] for doc in summary_docs[:12]])

    prompt = (
        f"You are a {policy_type} policy analyst. Based on the document excerpts below, "
        f"produce a concise structured summary. Use ONLY information present in the text.\n\n"
        f"Document excerpts:\n---\n{context}\n---\n\n"
        f"Generate a structured summary:\n\n"
        f"**Policy Name:** [name of the policy, or 'Not specified']\n\n"
        f"**Purpose:** [1–2 sentences on what this policy is about]\n\n"
        f"**Applies To:** [who or what this policy covers]\n\n"
        f"**Effective Date:** [date, or 'Not specified']\n\n"
        f"**Key Obligations:**\n"
        f"• [3–5 most important rules or requirements as bullet points]\n\n"
        f"**Key Definitions:** [important defined terms, or 'None specified']\n\n"
        f"Be concise. Do not invent information not present in the excerpts."
    )

    try:
        response = llm_client.llm.invoke([HumanMessage(content=prompt)])
        print(f"[SummaryTool] ✓ Summary generated ({len(response.content)} chars)")
        return response.content
    except Exception as e:
        print(f"[SummaryTool] ✗ Summary generation error: {e}")
        return f"Summary generation failed: {e}"
