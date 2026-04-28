from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingManager:
    """Handles document embedding generation using SentenceTransformer"""

    # BGE models need a query prefix for retrieval tasks
    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = 'BAAI/bge-large-en-v1.5'):
        self.model_name = model_name
        self.is_bge = 'bge' in model_name.lower()
        self.model = None
        self._load_model()

    def _load_model(self):
        print(f"[Embeddings] Loading model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        print(f"[Embeddings] ✓ Model loaded (BGE mode: {self.is_bge})")

    def generate_embeddings(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        """Generate embeddings. For BGE models, prepend query prefix when encoding queries."""
        if not self.model:
            raise ValueError('Model not loaded')
        if self.is_bge and is_query:
            texts = [self.BGE_QUERY_PREFIX + t for t in texts]
            print(f"[Embeddings] BGE query prefix applied to {len(texts)} query(s)")
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
