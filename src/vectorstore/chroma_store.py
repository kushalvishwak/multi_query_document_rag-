import os
import uuid
from typing import Any, List
import chromadb
import numpy as np


class VectorStore:
    """Manages document embeddings in a ChromaDB vector store"""

    def __init__(self, collection_name: str = 'pdf_documents', persist_directory: str = './chroma_db'):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()

    def _initialize_store(self):
        os.makedirs(self.persist_directory, exist_ok=True)
        print(f"[VectorStore] Initializing ChromaDB at: {self.persist_directory}")
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                'description': 'PDF document embeddings for RAG',
                'hnsw:space': 'cosine'  # Use cosine similarity (scores range 0-1)
            }
        )
        print(f"[VectorStore] Collection '{self.collection_name}' ready. Count: {self.collection.count()}")

    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        if len(documents) != len(embeddings):
            raise ValueError('Number of documents must match number of embeddings')
        print(f"[VectorStore] Adding {len(documents)} documents with embeddings shape {embeddings.shape}")

        ids = []
        metadatas = []
        documents_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f'doc_{uuid.uuid4().hex[:8]}_{i}'
            ids.append(doc_id)
            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)
            documents_text.append(doc.page_content)
            embeddings_list.append(embedding.tolist())

        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=documents_text,
        )
        print(f"[VectorStore] ✓ Successfully stored {len(documents)} chunks. Total in collection: {self.collection.count()}")

    def reset_collection(self):
        print(f"[VectorStore] Resetting collection '{self.collection_name}'...")
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                'description': 'PDF document embeddings for RAG',
                'hnsw:space': 'cosine'
            }
        )
        print(f"[VectorStore] ✓ Collection reset. Fresh collection ready.")
