from pathlib import Path
from src.config.settings import settings
from src.embeddings.manager import EmbeddingManager
from src.ingestion.chunker import DocumentChunker
from src.ingestion.loaders import PDFLoaderService
from src.vectorstore.chroma_store import VectorStore
from src.utils.file_utils import ensure_directory


class PDFIndexBuilder:
    def __init__(self):
        self.loader = PDFLoaderService()
        self.chunker = DocumentChunker(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        self.embedding_manager = EmbeddingManager(model_name=settings.embedding_model)
        self.vector_store = VectorStore(
            collection_name=settings.collection_name,
            persist_directory=settings.persist_directory,
        )

    def build_from_directory(self, pdf_directory: str, reset_collection: bool = True) -> int:
        ensure_directory(pdf_directory)
        documents = self.loader.load_directory(pdf_directory)
        if not documents:
            return 0
        chunks = self.chunker.split_documents(documents)
        texts = [doc.page_content for doc in chunks]
        embeddings = self.embedding_manager.generate_embeddings(texts)
        if reset_collection:
            self.vector_store.reset_collection()
        self.vector_store.add_documents(chunks, embeddings)
        return len(chunks)

    def build_from_single_pdf(self, pdf_path: str, reset_collection: bool = True) -> int:
        pdf_path = str(Path(pdf_path))
        print(f"\n{'='*50}")
        print(f"[Indexing] Starting pipeline for: {pdf_path}")
        print(f"{'='*50}")

        print(f"[Indexing] Step 1/4: Loading PDF...")
        documents = self.loader.load_pdf(pdf_path)
        if not documents:
            raise ValueError(f"No documents loaded from {pdf_path}")
        total_chars = sum(len(d.page_content) for d in documents)
        print(f"[Indexing] ✓ Loaded {len(documents)} pages, {total_chars} total characters")

        print(f"[Indexing] Step 2/4: Chunking documents...")
        chunks = self.chunker.split_documents(documents)
        if not chunks:
            raise ValueError(f"No chunks created from documents in {pdf_path}")
        print(f"[Indexing] ✓ Created {len(chunks)} chunks")
        for i, chunk in enumerate(chunks[:3]):
            print(f"  Chunk {i}: {len(chunk.page_content)} chars | Preview: {chunk.page_content[:80].strip()}...")
        if len(chunks) > 3:
            print(f"  ... and {len(chunks)-3} more chunks")

        texts = [doc.page_content for doc in chunks]
        if not texts or not any(text.strip() for text in texts):
            raise ValueError(f"No text content found in chunks from {pdf_path}")

        print(f"[Indexing] Step 3/4: Generating embeddings for {len(texts)} chunks...")
        embeddings = self.embedding_manager.generate_embeddings(texts)
        if len(embeddings) == 0:
            raise ValueError(f"Failed to generate embeddings for {pdf_path}")
        print(f"[Indexing] ✓ Generated embeddings: shape={embeddings.shape}")

        print(f"[Indexing] Step 4/4: Storing in ChromaDB...")
        if reset_collection:
            self.vector_store.reset_collection()
        self.vector_store.add_documents(chunks, embeddings)
        print(f"[Indexing] ✓ Pipeline complete! {len(chunks)} chunks indexed.")
        print(f"{'='*50}\n")
        return len(chunks)
