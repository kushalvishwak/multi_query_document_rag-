from typing import Any, Dict, List
from src.embeddings.manager import EmbeddingManager
from src.vectorstore.chroma_store import VectorStore


class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def multi_retrieve(self, queries: List[str], top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """Retrieve docs for multiple query variations, deduplicate, and return all unique ranked results.
        NOTE: Does NOT cap at top_k — multi-query is meant to increase recall, so all unique docs
        above the score threshold are returned. The caller (pipeline) decides how many to use."""
        print(f"[Retriever] Multi-query retrieval: {len(queries)} queries, top_k={top_k}")
        seen_ids = set()
        all_docs = []

        for i, query in enumerate(queries):
            print(f"[Retriever] Query [{i+1}/{len(queries)}]: '{query}'")
            docs = self.retrieve(query, top_k=top_k, score_threshold=score_threshold)
            for doc in docs:
                if doc['id'] not in seen_ids:
                    seen_ids.add(doc['id'])
                    all_docs.append(doc)

        # Sort by similarity score descending
        # Cap at top_k * 3: generous enough to include all relevant chunks from
        # different query angles, but prevents flooding the LLM with irrelevant context
        all_docs.sort(key=lambda x: x['similarity_score'], reverse=True)
        max_docs = top_k * 3
        final_docs = all_docs[:max_docs]
        print(f"[Retriever] ✓ Multi-retrieve: {len(final_docs)} unique docs (cap={max_docs}) from {len(queries)} queries")
        return final_docs

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        print(f"[Retriever] Query: '{query}'")
        print(f"[Retriever] top_k={top_k}, score_threshold={score_threshold}")
        print(f"[Retriever] Total docs in collection: {self.vector_store.collection.count()}")

        query_embedding = self.embedding_manager.generate_embeddings([query], is_query=True)[0]
        print(f"[Retriever] Query embedding shape: {query_embedding.shape}")

        results = self.vector_store.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.vector_store.collection.count()),
        )

        retrieved_docs = []
        if results['documents'] and results['documents'][0]:
            documents = results['documents'][0]
            metadatas = results['metadatas'][0]
            distances = results['distances'][0]
            ids = results['ids'][0]

            print(f"[Retriever] Raw results: {len(documents)} docs")
            for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                # Cosine distance from ChromaDB ranges 0-2; similarity = 1 - distance
                similarity_score = 1 - distance
                print(f"  [{i+1}] distance={distance:.4f} | similarity={similarity_score:.4f} | page={metadata.get('page','?')} | chars={len(document)}")
                if similarity_score >= score_threshold:
                    retrieved_docs.append({
                        'id': doc_id,
                        'content': document,
                        'metadata': metadata,
                        'similarity_score': similarity_score,
                        'distance': distance,
                        'rank': i + 1,
                    })
                else:
                    print(f"    → Filtered out (score {similarity_score:.4f} < threshold {score_threshold})")

        print(f"[Retriever] ✓ Returning {len(retrieved_docs)} docs after filtering")
        return retrieved_docs
