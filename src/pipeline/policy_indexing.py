"""
PolicyPDFIndexBuilder — identical contract to PDFIndexBuilder but uses
PolicyDocumentChunker (section/clause-aware) instead of the generic
DocumentChunker (character-based).

Nothing else changes: same Loader, EmbeddingManager, and VectorStore.
"""

from __future__ import annotations

from pathlib import Path

from src.config.settings import settings
from src.embeddings.manager import EmbeddingManager
from src.ingestion.loaders import PDFLoaderService
from src.ingestion.policy_chunker import PolicyDocumentChunker
from src.utils.file_utils import ensure_directory
from src.vectorstore.chroma_store import VectorStore


class PolicyPDFIndexBuilder:
    """
    Full ingest pipeline using the policy-aware chunker.

    Steps
    -----
    1. Load PDF pages     — PyMuPDF + Groq Vision OCR fallback
    2. Chunk (policy)     — PolicyDocumentChunker (section-boundary-aware)
    3. Embed              — BGE-large-en-v1.5
    4. Store              — ChromaDB (cosine space)
    """

    def __init__(self):
        self.loader = PDFLoaderService()
        self.chunker = PolicyDocumentChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedding_manager = EmbeddingManager(model_name=settings.embedding_model)
        self.vector_store = VectorStore(
            collection_name=settings.collection_name,
            persist_directory=settings.persist_directory,
        )

    def build_from_single_pdf(self, pdf_path: str, reset_collection: bool = True) -> int:
        """
        Run the full ingest pipeline for one PDF.

        Returns
        -------
        int — number of chunks indexed (0 means failure)
        """
        pdf_path = str(Path(pdf_path))
        print(f"\n{'=' * 50}")
        print(f"[PolicyIndexing] Starting: {pdf_path}")
        print(f"{'=' * 50}")

        # Step 1 — Load
        print("[PolicyIndexing] Step 1/4: Loading PDF...")
        documents = self.loader.load_pdf(pdf_path)
        if not documents:
            raise ValueError(f"No documents loaded from {pdf_path}")
        total_chars = sum(len(d.page_content) for d in documents)
        print(f"[PolicyIndexing] ✓ {len(documents)} pages, {total_chars} chars")

        # Step 2 — Chunk (policy-aware)
        print("[PolicyIndexing] Step 2/4: Policy-aware section chunking...")
        chunks = self.chunker.split_documents(documents)
        if not chunks:
            raise ValueError(f"No chunks created from {pdf_path}")
        print(f"[PolicyIndexing] ✓ {len(chunks)} policy chunks")

        texts = [c.page_content for c in chunks]
        if not any(t.strip() for t in texts):
            raise ValueError(f"Empty content in all chunks from {pdf_path}")

        # Step 3 — Embed
        print(f"[PolicyIndexing] Step 3/4: Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_manager.generate_embeddings(texts)

        # Step 4 — Store
        print("[PolicyIndexing] Step 4/4: Storing in ChromaDB...")
        if reset_collection:
            self.vector_store.reset_collection()
        self.vector_store.add_documents(chunks, embeddings)

        print(f"[PolicyIndexing] ✓ Complete — {len(chunks)} chunks indexed.")
        return len(chunks)
