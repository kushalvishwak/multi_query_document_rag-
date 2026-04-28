"""
Ingest Tools — used by the Ingest Agent node.

Tool
----
load_and_index_pdf  :  Load PDF → chunk → embed → store in ChromaDB
                       (wraps the existing PDFIndexBuilder pipeline)
"""
from __future__ import annotations

from typing import Any, Dict

from src.pipeline.indexing import PDFIndexBuilder


def load_and_index_pdf(builder: PDFIndexBuilder, pdf_path: str, reset: bool = True) -> Dict[str, Any]:
    """
    Full ingest pipeline in one tool call:
      1. Load PDF pages (PyMuPDF + Groq Vision OCR fallback)
      2. Chunk documents (RecursiveCharacterTextSplitter)
      3. Generate embeddings (BGE model)
      4. Store in ChromaDB

    Returns
    -------
    dict with keys:
        chunk_count  (int)   – number of chunks stored
        success      (bool)  – True if at least one chunk was indexed
    """
    print(f"[IngestTool] load_and_index_pdf → path='{pdf_path}', reset={reset}")
    try:
        chunk_count = builder.build_from_single_pdf(pdf_path, reset_collection=reset)
        print(f"[IngestTool] ✓ Indexed {chunk_count} chunks")
        return {"chunk_count": chunk_count, "success": chunk_count > 0}
    except Exception as e:
        print(f"[IngestTool] ✗ Ingestion failed: {e}")
        return {"chunk_count": 0, "success": False, "error": str(e)}
