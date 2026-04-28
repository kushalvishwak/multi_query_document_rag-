"""
PolicyDocumentChunker — section/clause-aware chunker for policy documents.

How it differs from the generic DocumentChunker
------------------------------------------------
The generic DocumentChunker (RecursiveCharacterTextSplitter) splits purely
on character counts. For a policy document this means:
  - A clause like "Section 4.2 – Annual Leave" can be split across two chunks
  - The retriever never finds the full clause because its heading is in chunk N
    and its content is in chunk N+1
  - Similarity scoring is noisy because chunks contain mixed sections

This chunker instead:
  1. Scans each page for structural headers (Section / Clause / Article /
     Chapter / Part headings, dotted numeric titles like "4.2 Leave Policy",
     ALL-CAPS top-level numbered titles like "4. DEFINITIONS")
  2. Inserts a break marker BEFORE each detected header
  3. Splits on those markers so every chunk STARTS at a clean section boundary
  4. Falls back to RecursiveCharacterTextSplitter only when a single section
     exceeds chunk_size (e.g. a very long clause)
  5. Stores the detected section title in chunk.metadata['section_title']
     so the UI can display which clause/section each chunk came from

Compatible with VectorStore.add_documents() — returns LangChain Document objects.
"""

from __future__ import annotations

import re
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Constants ──────────────────────────────────────────────────────────────────

_SECTION_BREAK = "<<<POLICY_SECTION_BREAK>>>"

# Matches common policy structural headers at the START of a line.
# Three patterns in order of specificity:
#   1. Named keyword headers  — "Section 4", "Clause 7.1 – Title", "ARTICLE 3:"
#   2. Dotted numeric headers — "4.2 Leave Policy", "4.2.1 Sub-procedure"
#   3. Numbered ALL-CAPS      — "4. DEFINITIONS", "12. PENALTIES AND ENFORCEMENT"
_HEADER_RE = re.compile(
    r"(?m)^(?:"
    r"(?:Section|Clause|Article|Chapter|Part|SECTION|CLAUSE|ARTICLE|CHAPTER|PART)"
    r"\s+\d[\d\.]*\b[^\n]*"
    r"|"
    r"\d+\.\d[\d\.]*\s+[A-Z][^\n]+"
    r"|"
    r"\d+\.\s+[A-Z]{2}[A-Z\s\-\/]{2,}[^\n]*"
    r")"
)


# ── Chunker ────────────────────────────────────────────────────────────────────

class PolicyDocumentChunker:
    """
    Section/clause-aware chunker for policy PDFs.

    Parameters
    ----------
    chunk_size    : max chars per chunk (default 600 — slightly larger than
                    generic 500 because policy clauses tend to be verbose)
    chunk_overlap : overlap chars for the fallback splitter (default 100)
    """

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.fallback_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def split_documents(self, documents: List) -> List[Document]:
        """Split a list of page-level Documents into policy-aware chunks."""
        print(
            f"[PolicyChunker] Splitting {len(documents)} pages "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        all_chunks: List[Document] = []
        for doc in documents:
            all_chunks.extend(self._split_page(doc))

        # Assign global indices for traceability
        for i, chunk in enumerate(all_chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(all_chunks)
            chunk.metadata["chunk_chars"] = len(chunk.page_content)

        print(f"[PolicyChunker] ✓ Created {len(all_chunks)} policy-aware chunks")
        self._log_stats(all_chunks)
        return all_chunks

    # ── Internal ───────────────────────────────────────────────────────────────

    def _split_page(self, doc) -> List[Document]:
        text = doc.page_content
        base_meta = dict(doc.metadata)

        # Step 1 — insert break markers before each detected section header
        marked = _HEADER_RE.sub(
            lambda m: f"\n{_SECTION_BREAK}\n{m.group(0)}", text
        )

        # Step 2 — split on markers; discard empty segments
        sections = [s.strip() for s in marked.split(_SECTION_BREAK) if s.strip()]
        if not sections:
            return []

        # Step 3 — convert each section into one or more Document chunks
        chunks: List[Document] = []
        for section in sections:
            title = self._first_line(section)
            meta = {**base_meta, "section_title": title, "chunker": "policy"}

            if len(section) <= self.chunk_size:
                # Section fits in a single chunk — keep it whole
                chunks.append(Document(page_content=section, metadata=meta))
            else:
                # Section too long — sub-split with fallback character splitter
                sub_docs = self.fallback_splitter.create_documents(
                    [section],
                    metadatas=[{**meta, "chunker": "policy_fallback"}],
                )
                # Prefix continuation sub-chunks with truncated section title
                # so the retriever can always associate content with its section
                for i, sc in enumerate(sub_docs):
                    if i > 0 and title:
                        sc.page_content = f"[{title[:60]}...] {sc.page_content}"
                chunks.extend(sub_docs)

        return chunks

    @staticmethod
    def _first_line(text: str) -> str:
        line = text.split("\n")[0].strip()
        return line[:120] if len(line) > 120 else line

    def _log_stats(self, chunks: List[Document]) -> None:
        if not chunks:
            return
        sizes = [len(c.page_content) for c in chunks]
        titled = sum(1 for c in chunks if c.metadata.get("section_title"))
        print(
            f"[PolicyChunker] min={min(sizes)} | max={max(sizes)} | "
            f"avg={sum(sizes) // len(sizes)} chars | "
            f"{titled}/{len(chunks)} chunks with detected section title"
        )
        for c in chunks[:3]:
            title = c.metadata.get("section_title", "N/A")
            print(
                f"  [pg {c.metadata.get('page', '?')}] "
                f"'{title[:60]}' | {len(c.page_content)} chars"
            )
        if len(chunks) > 3:
            print(f"  ... and {len(chunks) - 3} more chunks")
