from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """
    Sentence-aware document chunker.
    Splits on paragraph → sentence → word boundaries to avoid cutting mid-sentence.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            # Priority order: paragraph -> sentence end -> clause -> word -> char
            separators=['\n\n', '\n', '. ', '? ', '! ', '; ', ', ', ' ', '']
        )

    def split_documents(self, documents) -> List:
        print(f"[Chunker] Splitting {len(documents)} documents (chunk_size={self.chunk_size}, overlap={self.chunk_overlap})")
        chunks = self.text_splitter.split_documents(documents)

        # Enrich metadata with chunk index and preview
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_index'] = i
            chunk.metadata['chunk_total'] = len(chunks)
            chunk.metadata['chunk_chars'] = len(chunk.page_content)

        print(f"[Chunker] ✓ Created {len(chunks)} chunks")
        self._log_chunk_stats(chunks)
        return chunks

    def _log_chunk_stats(self, chunks: List):
        if not chunks:
            return
        sizes = [len(c.page_content) for c in chunks]
        print(f"[Chunker] Stats: min={min(sizes)} | max={max(sizes)} | avg={sum(sizes)//len(sizes)} chars")
        print(f"[Chunker] Sample chunks:")
        for i, chunk in enumerate(chunks[:3]):
            preview = chunk.page_content[:120].replace('\n', ' ').strip()
            print(f"  [{i}] page={chunk.metadata.get('page','?')} | {len(chunk.page_content)} chars | '{preview}...'")
        if len(chunks) > 3:
            print(f"  ... and {len(chunks)-3} more chunks")
